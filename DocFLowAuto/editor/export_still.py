"""Encode one edited picture at an exact pixel size.

Quality may fall so the file can fit the byte limit. The width and height
do not. If the smallest acceptable quality is still too big, nothing is
returned and the message says what to change. Canvas zoom is not an input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from DocFLowAuto.compress import encode_jpeg

MIN_QUALITY = 40
BEST_QUALITY = 92


@dataclass(frozen=True)
class ExportPreset:
    name: str
    fmt: str
    max_bytes: int
    width: int = 0
    height: int = 0


@dataclass(frozen=True)
class ExportResult:
    ok: bool
    data: bytes | None
    width: int
    height: int
    message: str
    preview: np.ndarray | None = None


def default_presets() -> list[ExportPreset]:
    return [
        ExportPreset("PDF", "pdf", 1_000_000),
        ExportPreset("JPG", "jpg", 200_000),
        ExportPreset("Passport photo JPG", "jpg", 10_000, 350, 450),
    ]


def has_transparency(image_bgra: np.ndarray) -> bool:
    return bool(image_bgra[:, :, 3].min() < 255)


def composite_on(image_bgra: np.ndarray, background_bgr: tuple[int, int, int]) -> np.ndarray:
    """Flatten BGRA onto a solid colour. Opaque pixels stay as they are."""

    alpha = image_bgra[:, :, 3:4].astype(np.float32) / 255.0
    colour = np.array(background_bgr, dtype=np.float32)
    merged = image_bgra[:, :, :3].astype(np.float32) * alpha + colour * (1.0 - alpha)
    return np.ascontiguousarray(merged.astype(np.uint8))


def export_bgra(
    image_bgra: np.ndarray,
    fmt: str,
    max_bytes: int,
    background_bgr: tuple[int, int, int] = (255, 255, 255),
    keep_alpha: bool = True,
) -> ExportResult:
    """Encode ``image_bgra`` at its current width and height."""

    height, width = image_bgra.shape[:2]
    kind = fmt.lower().replace("jpeg", "jpg")
    transparent = has_transparency(image_bgra)
    if kind == "png" and keep_alpha:
        data = _encode_png(image_bgra)
        return _limit_result(data, width, height, max_bytes, "PNG")
    if kind == "png":
        data = _encode_png(composite_on(image_bgra, background_bgr))
        return _limit_result(data, width, height, max_bytes, "PNG")
    flat = composite_on(image_bgra, background_bgr) if transparent or kind in {"jpg", "pdf"} else image_bgra[:, :, :3]
    if flat.ndim == 3 and flat.shape[2] == 4:
        flat = composite_on(flat, background_bgr)
    if kind == "pdf":
        data, smallest = _encode_pdf_exact(flat, max_bytes)
        label = "PDF"
    else:
        data, smallest = _encode_jpeg_exact(flat, max_bytes)
        label = "JPEG"
    if data is None:
        return ExportResult(
            ok=False,
            data=None,
            width=width,
            height=height,
            message=(
                f"At {width} × {height} the smallest acceptable {label} is {_bytes(smallest)}, "
                f"which is over the {_bytes(max_bytes)} limit. "
                "Lower the width and height, or raise the maximum file size."
            ),
        )
    return ExportResult(
        ok=True,
        data=data,
        width=width,
        height=height,
        message=f"{width} × {height} · {_bytes(len(data))}",
    )


def write_if_within(path: Path, data: bytes, max_bytes: int) -> tuple[bool, str]:
    """Write the buffer, then delete it if the file on disk is over the limit."""

    path = Path(path)
    path.write_bytes(data)
    size = path.stat().st_size
    if max_bytes > 0 and size > max_bytes:
        path.unlink(missing_ok=True)
        return False, (
            f"The written file was {_bytes(size)}, over the {_bytes(max_bytes)} limit, so it was removed. "
            "Lower the width and height, or raise the maximum file size."
        )
    return True, f"{path.name} · {_bytes(size)}"


def same_file(left: Path, right: Path) -> bool:
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:
        return str(left) == str(right)


def _encode_jpeg_exact(image_bgr: np.ndarray, max_bytes: int) -> tuple[bytes | None, int]:
    if max_bytes <= 0:
        data = encode_jpeg(image_bgr, BEST_QUALITY)
        return data, len(data)
    best: bytes | None = None
    low, high = MIN_QUALITY, 95
    while low <= high:
        mid = (low + high) // 2
        data = encode_jpeg(image_bgr, mid)
        if len(data) <= max_bytes:
            best = data
            low = mid + 1
        else:
            high = mid - 1
    if best is not None:
        return best, len(best)
    smallest = encode_jpeg(image_bgr, MIN_QUALITY)
    return None, len(smallest)


def _encode_pdf_exact(image_bgr: np.ndarray, max_bytes: int) -> tuple[bytes | None, int]:
    if max_bytes <= 0:
        data = _assemble_pdf(image_bgr, BEST_QUALITY)
        return data, len(data)
    best: bytes | None = None
    low, high = MIN_QUALITY, 95
    while low <= high:
        mid = (low + high) // 2
        data = _assemble_pdf(image_bgr, mid)
        if len(data) <= max_bytes:
            best = data
            low = mid + 1
        else:
            high = mid - 1
    if best is not None:
        return best, len(best)
    smallest = _assemble_pdf(image_bgr, MIN_QUALITY)
    return None, len(smallest)


def _assemble_pdf(image_bgr: np.ndarray, quality: int) -> bytes:
    height, width = image_bgr.shape[:2]
    document = pymupdf.open()
    try:
        encoded = encode_jpeg(image_bgr, quality)
        page = document.new_page(width=width * 72.0 / 150.0, height=height * 72.0 / 150.0)
        page.insert_image(page.rect, stream=encoded, keep_proportion=True)
        return document.tobytes(deflate=True, garbage=4)
    finally:
        document.close()


def _encode_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
    if not ok:
        raise ValueError("PNG encoder failed")
    return buffer.tobytes()


def _limit_result(data: bytes, width: int, height: int, max_bytes: int, label: str) -> ExportResult:
    if max_bytes > 0 and len(data) > max_bytes:
        return ExportResult(
            ok=False,
            data=None,
            width=width,
            height=height,
            message=(
                f"This {label} is {_bytes(len(data))} at {width} × {height}. "
                f"{label} keeps these pixels, so it cannot be squeezed by lowering JPEG quality. "
                "Lower the width and height, or raise the maximum file size."
            ),
        )
    return ExportResult(ok=True, data=data, width=width, height=height, message=f"{width} × {height} · {_bytes(len(data))}")


def _bytes(size: int) -> str:
    return f"{int(size):,} bytes"
