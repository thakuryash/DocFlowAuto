"""Fit JPEG and PDF outputs under a measured byte limit.

Quality is searched from high to low at the current size. The image is made
smaller only after even the minimum quality is still too big. The returned
buffer is what will be written; callers also stat the file after writing.
"""

from __future__ import annotations

import cv2
import numpy as np
import pymupdf

from DocFLowAuto.models import JpegFit, PdfFit


def encode_jpeg(image: np.ndarray, quality: int) -> bytes:
    quality = int(np.clip(quality, 1, 95))
    ok, buffer = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality, int(cv2.IMWRITE_JPEG_OPTIMIZE), 1],
    )
    if not ok:
        raise ValueError("JPEG encoder failed")
    return buffer.tobytes()


def fit_jpeg(
    image: np.ndarray,
    max_bytes: int,
    min_quality: int,
    min_short_side: int,
) -> JpegFit | None:
    """Return the largest, highest-quality JPEG that fits, or None."""

    if max_bytes < 100 or min_quality < 1:
        return None
    height, width = image.shape[:2]
    scale = 1.0
    while True:
        resized = _resize(image, scale)
        short_side = min(resized.shape[:2])
        if short_side < min_short_side and scale < 1.0:
            return None
        try:
            fitted = _best_quality(
                lambda quality, page=resized: encode_jpeg(page, quality),
                min_quality,
                max_bytes,
            )
        except ValueError:
            return None
        if fitted is not None:
            data, quality = fitted
            return JpegFit(
                data=data,
                quality=quality,
                scale=scale,
                width=int(resized.shape[1]),
                height=int(resized.shape[0]),
            )
        next_scale = scale * 0.85
        next_short = min(height, width) * next_scale
        if next_short < min_short_side:
            return None
        scale = next_scale


def build_pdf(
    images: list[np.ndarray],
    max_bytes: int,
    min_quality: int,
    min_short_side: int,
) -> PdfFit | None:
    """Build one PDF whose file size is under ``max_bytes``.

    Every page uses the same scale and quality so a packet does not mix a
    sharp first page with an unreadable last page.
    """

    if not images or max_bytes < 100:
        return None
    short_side = min(min(image.shape[:2]) for image in images)
    scales = [1.0]
    scale = 1.0
    while short_side * scale * 0.85 >= min_short_side:
        scale *= 0.85
        scales.append(scale)
    for current in scales:
        resized = [_resize(image, current) for image in images]

        def encode(quality: int, pages: list[np.ndarray] = resized) -> bytes:
            payload = _assemble_pdf(pages, quality)
            if _page_count(payload) != len(pages):
                raise ValueError("PDF page count does not match the source pages")
            return payload

        try:
            fitted = _best_quality(encode, min_quality, max_bytes)
        except (ValueError, RuntimeError):
            return None
        if fitted is not None:
            data, quality = fitted
            return PdfFit(data=data, quality=quality, scale=current)
    return None


def _best_quality(encode, min_quality: int, max_bytes: int) -> tuple[bytes, int] | None:
    """Binary search the highest JPEG quality whose bytes fit.

    JPEG size is treated as monotonic in quality. A candidate is accepted only
    after its actual length is compared with the limit.
    """

    low = int(min_quality)
    high = 92
    best: tuple[bytes, int] | None = None
    while low <= high:
        mid = (low + high) // 2
        data = encode(mid)
        if len(data) <= max_bytes:
            best = (data, mid)
            low = mid + 1
        else:
            high = mid - 1
    return best


def _resize(image: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return image
    height, width = image.shape[:2]
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return np.ascontiguousarray(resized)


def _assemble_pdf(images: list[np.ndarray], quality: int) -> bytes:
    document = pymupdf.open()
    try:
        for image in images:
            encoded = encode_jpeg(image, quality)
            height, width = image.shape[:2]
            # 150 DPI keeps the page a sensible size when a portal viewer prints it.
            page = document.new_page(width=width * 72.0 / 150.0, height=height * 72.0 / 150.0)
            page.insert_image(page.rect, stream=encoded, keep_proportion=True)
        return document.tobytes(deflate=True, garbage=4)
    finally:
        document.close()


def _page_count(payload: bytes) -> int:
    document = pymupdf.open(stream=payload, filetype="pdf")
    try:
        return document.page_count
    finally:
        document.close()
