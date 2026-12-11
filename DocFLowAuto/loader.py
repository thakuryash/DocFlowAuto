"""Read JPG, PNG, WEBP, and PDF into BGR arrays. Original files are only read.

Decoding shrinks a picture before it becomes a full-size array. A multi-page
PDF can stop after ``page_limit`` pages so one long file does not have to
land in memory all at once. ``next_page`` says where the following batch starts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps

from DocFLowAuto.files import MAX_FILE_BYTES, file_looks_signed, sha256_file
from DocFLowAuto.geometry import downscale_max_edge
from DocFLowAuto.models import LoadedPage

MAX_IMAGE_PIXELS = 40_000_000


@dataclass
class LoadOutcome:
    pages: list[LoadedPage]
    next_page: int | None = None


def load_file(path: Path, max_edge: int = 2200) -> list[LoadedPage]:
    return load_document(path, max_edge).pages


def load_document(
    path: Path,
    max_edge: int = 2200,
    page_start: int = 0,
    page_limit: int | None = None,
) -> LoadOutcome:
    path = Path(path)
    reason = _rejection_reason(path)
    if reason is not None:
        return LoadOutcome([_error(path, page_start, "", reason)])
    try:
        digest = sha256_file(path)
    except OSError:
        return LoadOutcome([_error(path, page_start, "", "The file could not be read.")])
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        if page_start > 0:
            return LoadOutcome([])
        return LoadOutcome([_load_raster(path, digest, max_edge)])
    if suffix == ".pdf":
        return _load_pdf(path, digest, max_edge, page_start, page_limit)
    return LoadOutcome([_error(path, page_start, digest, "This file type is not supported.")])


def _rejection_reason(path: Path) -> str | None:
    try:
        size = path.stat().st_size
    except OSError:
        return "The file could not be read."
    if size == 0:
        return "The file is empty."
    if size > MAX_FILE_BYTES:
        return "This file is larger than 80 MB, so it was left out."
    return None


def _load_raster(path: Path, digest: str, max_edge: int) -> LoadedPage:
    try:
        bgr = _decode_raster(path, max_edge)
    except Image.DecompressionBombError:
        return _error(path, 0, digest, "The image is too large to open safely.")
    except Exception:
        return _error(path, 0, digest, "The file is not a readable image.")
    if bgr.size == 0 or min(bgr.shape[:2]) < 2:
        return _error(path, 0, digest, "The image is empty.")
    bgr = downscale_max_edge(bgr, max_edge)
    return LoadedPage(
        source_path=path,
        page_index=0,
        image_bgr=bgr,
        sha256=digest,
        phash=perceptual_hash(bgr),
        page_count=1,
    )


def _load_pdf(
    path: Path,
    digest: str,
    max_edge: int,
    page_start: int = 0,
    page_limit: int | None = None,
) -> LoadOutcome:
    signed = file_looks_signed(path)
    try:
        document = pymupdf.open(path)
    except Exception:
        if signed:
            # The bytes can still be copied unchanged even when a preview fails.
            return LoadOutcome(
                [
                    LoadedPage(
                        source_path=path,
                        page_index=0,
                        image_bgr=None,
                        sha256=digest,
                        phash=None,
                        signed_pdf=True,
                        page_count=0,
                    )
                ]
            )
        return LoadOutcome([_error(path, 0, digest, "The PDF could not be read.")])
    try:
        if document.needs_pass:
            return LoadOutcome([_error(path, 0, digest, "This PDF is password protected and was not opened.")])
        if document.page_count == 0:
            return LoadOutcome([_error(path, 0, digest, "The PDF has no pages.")])
        if page_start >= document.page_count:
            return LoadOutcome([])
        stop = document.page_count if page_limit is None else min(document.page_count, page_start + page_limit)
        pages: list[LoadedPage] = []
        for index in range(page_start, stop):
            page = document[index]
            try:
                image = downscale_max_edge(_render_page(page, max_edge), max_edge)
                pages.append(
                    LoadedPage(
                        source_path=path,
                        page_index=index,
                        image_bgr=image,
                        sha256=digest,
                        phash=perceptual_hash(image),
                        signed_pdf=signed,
                        page_count=document.page_count,
                    )
                )
            except Exception:
                pages.append(
                    LoadedPage(
                        source_path=path,
                        page_index=index,
                        image_bgr=None,
                        sha256=digest,
                        phash=None,
                        signed_pdf=signed,
                        error=None if signed else "A PDF page could not be rendered.",
                        page_count=document.page_count,
                    )
                )
        next_page = stop if stop < document.page_count else None
        return LoadOutcome(pages, next_page)
    finally:
        document.close()


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Apply EXIF orientation, then composite transparency on white.

    Phone cameras store rotation in EXIF instead of moving pixels. Skipping
    that step is why a portrait scan opens on its side.
    """

    transposed = ImageOps.exif_transpose(image)
    if transposed is not None:
        image = transposed
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.getchannel("A"))
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")
    rgb = np.asarray(image)
    return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _decode_raster(path: Path, max_edge: int) -> np.ndarray:
    """Shrink while decoding so a large photo never becomes a full-size array.

    JPEG draft reads a smaller copy. A picture with more than 40 million
    pixels is refused, because loading it would be the thing that freezes
    the machine. The EXIF rotation is applied after that shrink.
    """

    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(path) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                image.draft("RGB", (max_edge, max_edge))
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise Image.DecompressionBombError("image too large")
            image.draft("RGB", (max_edge, max_edge))
            image.load()
            oriented = ImageOps.exif_transpose(image) or image
            oriented.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            return pil_to_bgr(oriented)
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit


def perceptual_hash(image: np.ndarray) -> str | None:
    try:
        import imagehash
    except ImportError:
        return None
    try:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return str(imagehash.phash(Image.fromarray(rgb)))
    except Exception:
        return None


def _render_page(page: pymupdf.Page, max_edge: int) -> np.ndarray:
    """Render only as large as the working size. A poster-sized page stays capped."""

    rectangle = page.rect
    long_edge = max(float(rectangle.width), float(rectangle.height), 1.0)
    scale = min(2.0, max_edge / long_edge)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False, colorspace=pymupdf.csRGB)
    # Copy before the pixmap object frees the buffer.
    array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n).copy()
    if pixmap.n == 1:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    if pixmap.n == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def _error(path: Path, page_index: int, digest: str, message: str) -> LoadedPage:
    return LoadedPage(
        source_path=path,
        page_index=page_index,
        image_bgr=None,
        sha256=digest,
        phash=None,
        error=message,
    )
