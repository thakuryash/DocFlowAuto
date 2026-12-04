"""Flags for pages a person should look at before upload.

A normal form is mostly white paper, so a high average brightness is not a
defect. Blank and blurry pages are. Flags never block export by themselves;
they keep the page in review so it is not reported as clean.
"""

from __future__ import annotations

import cv2
import numpy as np

from DocFLowAuto.models import QualityFlag


def assess(image: np.ndarray) -> list[QualityFlag]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    flags: list[QualityFlag] = []
    focus = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if focus < 45:
        flags.append(QualityFlag("blur", "Image looks blurry and may be hard to read."))
    if min(height, width) < 500:
        flags.append(QualityFlag("small", "Image is small; fine print may not survive compression."))
    mean = float(gray.mean())
    spread = float(gray.std())
    if mean < 30:
        flags.append(QualityFlag("dark", "Image is very dark."))
    if mean > 248 and spread < 6:
        flags.append(QualityFlag("blank", "Image looks blank."))
    if _border_ink_fraction(gray) > 0.45:
        flags.append(
            QualityFlag(
                "edge",
                "Content runs off the edge and may be incomplete.",
            )
        )
    dark_fraction = float((gray < 25).mean())
    if dark_fraction > 0.28:
        flags.append(QualityFlag("obscured", "A large dark region may be covering the document."))
    return flags


def sharpness(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _border_ink_fraction(gray: np.ndarray) -> float:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _threshold, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if border.size == 0:
        return 0.0
    return float((border > 0).mean())
