"""Read JPG, PNG, WEBP, and PDF into BGR arrays. Original files are only read."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps

from DocFLowAuto.files import file_looks_signed, sha256_file
from DocFLowAuto.geometry import downscale_max_edge
from DocFLowAuto.models import LoadedPage


def load_file(path: Path, max_edge: int = 2200) -> list[LoadedPage]:
    path = Path(path)
    try:
        digest = sha256_file(path)
    except OSError:
        return [_error(path, 0, "", "The file could not be read.")]
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return [_load_raster(path, digest, max_edge)]
    if suffix == ".pdf":
        return _load_pdf(path, digest, max_edge)
    return [_error(path, 0, digest, "This file type is not supported.")]


def _load_raster(path: Path, digest: str, max_edge: int) -> LoadedPage:
    try:
        with Image.open(path) as image:
            image.load()
            bgr = pil_to_bgr(image)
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


def _load_pdf(path: Path, digest: str, max_edge: int) -> list[LoadedPage]:
    signed = file_looks_signed(path)
    try:
        document = pymupdf.open(path)
    except Exception:
        if signed:
            # The bytes can still be copied unchanged even when a preview fails.
            return [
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
        return [_error(path, 0, digest, "The PDF could not be read.")]
    try:
        if document.needs_pass:
            return [_error(path, 0, digest, "This PDF is password protected and was not opened.")]
        if document.page_count == 0:
            return [_error(path, 0, digest, "The PDF has no pages.")]
        pages: list[LoadedPage] = []
        for index, page in enumerate(document):
            try:
                image = downscale_max_edge(_render_page(page), max_edge)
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
        return pages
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


def _render_page(page: pymupdf.Page) -> np.ndarray:
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False, colorspace=pymupdf.csRGB)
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
