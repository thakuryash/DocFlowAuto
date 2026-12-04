"""Optional local Tesseract. No network calls, and the recognized text is not stored.

OCR output can contain names and identity numbers. Callers may use it to score
keywords and must then drop the string. This module never writes it to a report.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_AVAILABLE: bool | None = None
_HINDI: bool | None = None


def ocr_available() -> bool:
    global _AVAILABLE
    if _AVAILABLE is None:
        _AVAILABLE = _probe()
    return _AVAILABLE


def hindi_available() -> bool:
    global _HINDI
    if not ocr_available():
        _HINDI = False
    if _HINDI is None:
        _HINDI = "hin" in _languages()
    return bool(_HINDI)


def ocr_status() -> str:
    if not ocr_available():
        return (
            "Local OCR is unavailable. Install Tesseract with English and Hindi, "
            "or set each document type yourself. Files are still processed."
        )
    if hindi_available():
        return "Local OCR is available for English and Hindi."
    return "Local OCR is available for English only. Hindi language data was not found."


def ocr_image(image_bgr: np.ndarray) -> str:
    """Return recognized text for immediate keyword checks. Callers must discard it."""

    if not ocr_available():
        return ""
    import pytesseract

    languages = "eng+hin" if hindi_available() else "eng"
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    picture = Image.fromarray(rgb)
    picture.thumbnail((1100, 1100))
    try:
        text = pytesseract.image_to_string(picture, lang=languages, timeout=12)
    except Exception:
        return ""
    return text or ""


def osd_observation(image_bgr: np.ndarray) -> tuple[int, float] | None:
    """Return ``(clockwise quarter-turns, confidence)`` from Tesseract OSD.

    The caller decides whether the confidence is high enough. A low score must
    not flip a page that is already upright.
    """

    if not ocr_available():
        return None
    import pytesseract

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    picture = Image.fromarray(rgb)
    picture.thumbnail((1600, 1600))
    try:
        osd = pytesseract.image_to_osd(picture, timeout=8)
    except Exception:
        return None
    rotate = _osd_field(osd, "Rotate")
    confidence = _osd_field(osd, "Orientation confidence")
    if rotate is None or confidence is None:
        return None
    try:
        degrees = int(float(rotate))
        score = float(confidence)
    except ValueError:
        return None
    if degrees not in {0, 90, 180, 270}:
        return None
    return degrees // 90, score


def osd_clockwise_turns(image_bgr: np.ndarray) -> int | None:
    """Return a high-confidence clockwise correction, or None."""

    observed = osd_observation(image_bgr)
    if observed is None or observed[1] < 4.0:
        return None
    return observed[0]


def _osd_field(osd: str, label: str) -> str | None:
    prefix = label + ":"
    for line in osd.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return None


def _probe() -> bool:
    try:
        import pytesseract
    except ImportError:
        return False
    custom = os.environ.get("TESSERACT_CMD")
    if custom:
        pytesseract.pytesseract.tesseract_cmd = custom
    elif shutil.which("tesseract") is None:
        windows_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if windows_default.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(windows_default)
        else:
            return False
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        return False
    return True


def _languages() -> set[str]:
    if not ocr_available():
        return set()
    import pytesseract

    try:
        return set(pytesseract.get_languages(config=""))
    except Exception:
        return set()
