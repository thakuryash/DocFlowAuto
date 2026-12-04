"""Conservative lighting correction.

The background estimate uses a large blur so seals, handwriting, and QR modules
stay in the detail layer. A small blur would treat those marks as shading and
wash them out. Nothing here is inpainting: pixels are rescaled, not replaced
with guessed content.
"""

from __future__ import annotations

import cv2
import numpy as np


def reduce_shadows(image: np.ndarray, strength: float = 0.45) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, green_red, blue_yellow = cv2.split(lab)
    height, width = lightness.shape[:2]
    kernel = max(51, (min(height, width) // 8) | 1)
    background = cv2.GaussianBlur(lightness, (kernel, kernel), 0)
    background = np.maximum(background, 1).astype(np.float32)
    normalized = np.clip(lightness.astype(np.float32) / background * 255.0, 0, 255)
    mixed = lightness.astype(np.float32) * (1.0 - strength) + normalized * strength
    merged = cv2.merge([np.clip(mixed, 0, 255).astype(np.uint8), green_red, blue_yellow])
    return np.ascontiguousarray(cv2.cvtColor(merged, cv2.COLOR_LAB2BGR))


def apply_clahe(image: np.ndarray, clip_limit: float = 1.5) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, green_red, blue_yellow = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    equalized = clahe.apply(lightness)
    # The original lightness stays in the majority so a red seal does not get
    # stretched into a different tone.
    blended = cv2.addWeighted(lightness, 0.62, equalized, 0.38, 0)
    merged = cv2.merge([blended, green_red, blue_yellow])
    return np.ascontiguousarray(cv2.cvtColor(merged, cv2.COLOR_LAB2BGR))


def apply_brightness_contrast(image: np.ndarray, brightness: int, contrast: int) -> np.ndarray:
    brightness = int(np.clip(brightness, -100, 100))
    contrast = int(np.clip(contrast, -100, 100))
    if brightness == 0 and contrast == 0:
        return image
    alpha = (100.0 + contrast) / 100.0
    beta = brightness * 1.2
    adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return np.ascontiguousarray(adjusted)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def enhance(image: np.ndarray) -> np.ndarray:
    corrected = reduce_shadows(image)
    return apply_clahe(corrected)
