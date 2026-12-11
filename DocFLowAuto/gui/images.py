"""Numpy images for Qt. The copy is owned by Qt, not by the array."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap


def bgra_to_qimage(image_bgra: np.ndarray) -> QImage:
    """Copy BGRA pixels into a QImage. Format_ARGB32 is B, G, R, A in memory."""

    array = np.ascontiguousarray(image_bgra)
    image = QImage(
        array.data,
        array.shape[1],
        array.shape[0],
        array.strides[0],
        QImage.Format.Format_ARGB32,
    )
    return image.copy()


def bgr_to_pixmap(image_bgr: np.ndarray, max_edge: int = 1400) -> QPixmap:
    if image_bgr is None or image_bgr.size == 0:
        return QPixmap()
    image = image_bgr
    height, width = image.shape[:2]
    long_edge = max(height, width)
    if long_edge > max_edge:
        scale = max_edge / float(long_edge)
        image = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())
