"""Draw a photo edit into real pixels.

The output size is the frame, in document pixels. There is no canvas-zoom
argument: the workspace can be magnified without changing this image.
"""

from __future__ import annotations

import cv2
import numpy as np

from DocFLowAuto.editor.geometry import FrameEdit, scale_x, scale_y
from DocFLowAuto.editor.state import Snapshot
from DocFLowAuto.models import PictureEdits
from DocFLowAuto.picture import apply_picture


def ensure_bgra(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("The image is empty.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    channels = image.shape[2]
    if channels == 4:
        return np.ascontiguousarray(image)
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    raise ValueError("The image is not a colour image.")


def rotation_bounds(width: int, height: int, degrees: float) -> tuple[int, int]:
    """Pixel size of the expanded canvas after a clockwise rotation."""

    if abs(degrees) < 1e-6:
        return int(width), int(height)
    _matrix, new_w, new_h = _rotation_matrix(width, height, degrees)
    return new_w, new_h


def orient_image(image: np.ndarray, snapshot: Snapshot) -> np.ndarray:
    """Flip, rotate, and recolour. The original array is not written to."""

    working = ensure_bgra(image)
    if snapshot.flip_h:
        working = cv2.flip(working, 1)
    if snapshot.flip_v:
        working = cv2.flip(working, 0)
    working = _rotate(working, snapshot.rotation)
    return _recolor(working, snapshot)


def render_frame(oriented_bgra: np.ndarray, edit: FrameEdit) -> np.ndarray:
    """Sample ``oriented_bgra`` through the crop frame. Returns BGRA."""

    source = ensure_bgra(oriented_bgra)
    width = max(1, int(round(edit.frame_w)))
    height = max(1, int(round(edit.frame_h)))
    zx = scale_x(edit) or 1.0
    zy = scale_y(edit) or 1.0
    matrix = np.array(
        [
            [1.0 / zx, 0.0, -edit.offset_x / zx],
            [0.0, 1.0 / zy, -edit.offset_y / zy],
        ],
        dtype=np.float32,
    )
    sampled = cv2.warpAffine(
        source,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return np.ascontiguousarray(sampled)


def render_output(original_bgra: np.ndarray, snapshot: Snapshot, width: int, height: int) -> np.ndarray:
    """Frame render, then a resize to the export size. Canvas zoom is not used."""

    frame = render_frame(orient_image(original_bgra, snapshot), snapshot.frame)
    width = max(1, int(width))
    height = max(1, int(height))
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    shrinking = width < frame.shape[1] or height < frame.shape[0]
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(frame, (width, height), interpolation=interpolation))


def _recolor(image: np.ndarray, snapshot: Snapshot) -> np.ndarray:
    if (
        snapshot.brightness == 0
        and snapshot.contrast == 0
        and snapshot.color_amount == 100
        and snapshot.hue == 0
        and snapshot.saturation == 0
    ):
        return image
    edits = PictureEdits(
        brightness=int(snapshot.brightness),
        contrast=int(snapshot.contrast),
        color_amount=int(snapshot.color_amount),
        hue=int(snapshot.hue),
        saturation=int(snapshot.saturation),
    )
    colour = apply_picture(np.ascontiguousarray(image[:, :, :3]), edits)
    return np.ascontiguousarray(np.dstack([colour, image[:, :, 3]]))


def _rotate(image: np.ndarray, degrees: float) -> np.ndarray:
    if abs(degrees) < 1e-6:
        return image
    height, width = image.shape[:2]
    matrix, new_w, new_h = _rotation_matrix(width, height, degrees)
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _rotation_matrix(width: int, height: int, degrees: float) -> tuple[np.ndarray, int, int]:
    center = (width / 2.0, height / 2.0)
    # OpenCV rotates counter-clockwise. Positive degrees in the editor are clockwise.
    matrix = cv2.getRotationMatrix2D(center, -float(degrees), 1.0)
    cosine = abs(float(matrix[0, 0]))
    sine = abs(float(matrix[0, 1]))
    new_w = max(1, int(round(height * sine + width * cosine)))
    new_h = max(1, int(round(height * cosine + width * sine)))
    matrix[0, 2] += new_w / 2.0 - center[0]
    matrix[1, 2] += new_h / 2.0 - center[1]
    return matrix, new_w, new_h
