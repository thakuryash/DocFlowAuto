"""Open a photo for editing. The source file is only read.

PNG transparency is kept. JPEG is given an opaque alpha so later steps can
use one BGRA layout. PDF pages are rendered for editing and the PDF itself
is not rewritten.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps

MAX_EDGE = 6000


def load_raster(path: Path, max_edge: int = MAX_EDGE) -> tuple[np.ndarray, bool]:
    """Return BGRA pixels and whether they were scaled down to ``max_edge``."""

    path = Path(path)
    with Image.open(path) as image:
        image.load()
        transposed = ImageOps.exif_transpose(image)
        if transposed is not None:
            image = transposed
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        rgba = np.asarray(image)
    bgra = cv2.cvtColor(np.ascontiguousarray(rgba), cv2.COLOR_RGBA2BGRA)
    return _cap_edge(bgra, max_edge)


def pdf_page_count(path: Path) -> int:
    document = pymupdf.open(Path(path))
    try:
        if document.needs_pass:
            raise ValueError("This PDF is password protected and was not opened.")
        if document.page_count < 1:
            raise ValueError("The PDF has no pages.")
        return int(document.page_count)
    finally:
        document.close()


def render_pdf_page(path: Path, index: int, max_edge: int = 3000) -> np.ndarray:
    """Render one page to opaque BGRA. The file is not modified."""

    document = pymupdf.open(Path(path))
    try:
        if document.needs_pass:
            raise ValueError("This PDF is password protected and was not opened.")
        if index < 0 or index >= document.page_count:
            raise ValueError("That page is not in the PDF.")
        page = document[index]
        rectangle = page.rect
        long_edge = max(float(rectangle.width), float(rectangle.height), 1.0)
        zoom = min(4.0, max(0.5, max_edge / long_edge))
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False, colorspace=pymupdf.csRGB)
        array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n).copy()
        if pixmap.n == 1:
            bgr = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
        else:
            bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    finally:
        document.close()


def pdf_thumbnail(path: Path, index: int, edge: int = 140) -> np.ndarray:
    """Small BGR preview of one page."""

    page = render_pdf_page(path, index, max_edge=edge)
    return np.ascontiguousarray(page[:, :, :3])


def _cap_edge(image: np.ndarray, max_edge: int) -> tuple[np.ndarray, bool]:
    height, width = image.shape[:2]
    longest = max(height, width)
    if max_edge <= 0 or longest <= max_edge:
        return np.ascontiguousarray(image), False
    scale = max_edge / float(longest)
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return np.ascontiguousarray(resized), True
