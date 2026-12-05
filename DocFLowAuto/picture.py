"""Picture adjustments that used to be done by hand in Word.

Crop numbers are pixels cut from each edge. Resize can stay at the original
pixel size, follow a percent, or use a custom width and height. Nothing here
invents image content: a flip or a crop only moves or drops pixels that are
already in the scan.
"""

from __future__ import annotations

import cv2
import numpy as np

from DocFLowAuto.enhance import apply_brightness_contrast
from DocFLowAuto.models import PictureEdits, ProcessSettings
from DocFLowAuto.orient import rotate_clockwise
from DocFLowAuto.photo import conform_photo


def apply_picture(image: np.ndarray, edits: PictureEdits) -> np.ndarray:
    """Return a new image with crop, flip, color, and resize applied."""

    if image is None or image.size == 0 or _is_identity(edits):
        return image
    working = _trim(np.ascontiguousarray(image), edits)
    if edits.turns % 4:
        working = rotate_clockwise(working, edits.turns % 4)
    if edits.flip_horizontal:
        working = np.ascontiguousarray(cv2.flip(working, 1))
    if edits.flip_vertical:
        working = np.ascontiguousarray(cv2.flip(working, 0))
    working = apply_brightness_contrast(working, edits.brightness, edits.contrast)
    working = _recolor(working, edits.color_amount, edits.hue, edits.saturation)
    return _resize(working, edits)


def render_photo(source: np.ndarray, edits: PictureEdits, settings: ProcessSettings) -> np.ndarray:
    """Build the passport preview from the untouched crop plus the picture edits.

    Original-size mode still uses the passport width, height, and aspect.
    Percent and custom pixel modes keep the size the operator typed, including
    a size larger than the crop. The automatic fit never enlarges.
    """

    edited = apply_picture(source, edits)
    if edits.resize_mode == "original":
        photo, _notes, _review = conform_photo(edited, settings)
        return photo
    return edited


def stack_front_back(front: np.ndarray, back: np.ndarray, gap: int = 18) -> np.ndarray:
    """Place the front scan on top and the back scan under it, on one page."""

    width = max(int(front.shape[1]), int(back.shape[1]), 1)
    top = _fit_width(front, width)
    bottom = _fit_width(back, width)
    canvas = np.full((top.shape[0] + gap + bottom.shape[0], width, 3), 255, np.uint8)
    canvas[0 : top.shape[0]] = top
    canvas[top.shape[0] + gap :] = bottom
    return np.ascontiguousarray(canvas)


def limit_long_edge(image: np.ndarray, long_edge: int) -> np.ndarray:
    height, width = image.shape[:2]
    longest = max(height, width)
    if long_edge <= 0 or longest <= long_edge:
        return image
    scale = long_edge / float(longest)
    return np.ascontiguousarray(
        cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    )


def _is_identity(edits: PictureEdits) -> bool:
    return (
        edits.brightness == 0
        and edits.contrast == 0
        and edits.color_amount == 100
        and edits.hue == 0
        and edits.saturation == 0
        and edits.crop_left == 0
        and edits.crop_right == 0
        and edits.crop_top == 0
        and edits.crop_bottom == 0
        and not edits.flip_horizontal
        and not edits.flip_vertical
        and edits.turns % 4 == 0
        and edits.resize_mode == "original"
    )


def _trim(image: np.ndarray, edits: PictureEdits) -> np.ndarray:
    height, width = image.shape[:2]
    if min(height, width) < 17:
        return image
    left = min(max(0, int(edits.crop_left)), width - 16)
    right = min(max(0, int(edits.crop_right)), width - left - 16)
    top = min(max(0, int(edits.crop_top)), height - 16)
    bottom = min(max(0, int(edits.crop_bottom)), height - top - 16)
    if left == 0 and right == 0 and top == 0 and bottom == 0:
        return image
    return np.ascontiguousarray(image[top : height - bottom, left : width - right])


def _recolor(image: np.ndarray, amount: int, hue: int, saturation: int) -> np.ndarray:
    if amount == 100 and hue == 0 and saturation == 0:
        return image
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + (int(hue) % 360) * (180.0 / 360.0)) % 180.0
    scale = (int(amount) / 100.0) * ((100.0 + int(saturation)) / 100.0)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * scale, 0, 255)
    return np.ascontiguousarray(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR))


def _resize(image: np.ndarray, edits: PictureEdits) -> np.ndarray:
    height, width = image.shape[:2]
    if edits.resize_mode == "percent":
        scale = max(1, int(edits.percent)) / 100.0
        size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    elif edits.resize_mode == "pixels":
        target_w = max(1, int(edits.width) or width)
        target_h = max(1, int(edits.height) or height)
        size = (target_w, target_h)
    else:
        return image
    if size == (width, height):
        return image
    shrinking = size[0] < width or size[1] < height
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return np.ascontiguousarray(cv2.resize(image, size, interpolation=interpolation))


def _fit_width(image: np.ndarray, width: int) -> np.ndarray:
    height = image.shape[0]
    current = max(1, image.shape[1])
    if current == width:
        return image
    scale = width / float(current)
    target_h = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return np.ascontiguousarray(cv2.resize(image, (width, target_h), interpolation=interpolation))
