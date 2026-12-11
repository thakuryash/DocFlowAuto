"""Photo workspace. Handles are drawn in screen pixels on a frame that is in document pixels.

Dragging divides by the canvas zoom before the crop or resize math runs, so the
same handle does the same document edit at any view size. Photo zoom is a
property of the frame edit and does change the exported crop.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QWheelEvent
from PySide6.QtWidgets import QWidget

from DocFLowAuto.editor.geometry import (
    FrameEdit,
    crop_handle,
    document_delta,
    fit_view_scale,
    full_frame,
    hit_handle,
    pan,
    resize_handle,
    scale_x,
    scale_y,
)
from DocFLowAuto.gui.images import bgra_to_qimage


class PhotoCanvas(QWidget):
    previewed = Signal(object)
    drag_started = Signal()
    drag_finished = Signal(object)
    double_clicked = Signal()
    photo_zoom_steps = Signal(float)
    view_scale_changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(480, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)
        self._image = None
        self._qimage = None
        self.edit = full_frame(320, 240)
        self.view_scale = 1.0
        self.mode = "crop"
        self._drag: str | None = None
        self._last = QPointF()
        self._keep_fit = False

    def set_source(self, image_bgra: np.ndarray | None) -> None:
        self._image = None if image_bgra is None else np.ascontiguousarray(image_bgra)
        self._qimage = None if self._image is None else bgra_to_qimage(self._image)
        self.update()

    def set_edit(self, edit: FrameEdit) -> None:
        self.edit = edit
        self.update()

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def set_view_scale(self, scale: float, keep_fit: bool = False) -> None:
        self._keep_fit = keep_fit
        self.view_scale = max(0.05, min(8.0, float(scale)))
        self.view_scale_changed.emit(self.view_scale)
        self.update()

    def fit_view(self) -> None:
        if self.edit is None:
            return
        self.set_view_scale(
            fit_view_scale(self.edit.frame_w, self.edit.frame_h, self.width(), self.height()),
            keep_fit=True,
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._keep_fit or self._qimage is None:
            return
        scale = fit_view_scale(self.edit.frame_w, self.edit.frame_h, self.width(), self.height())
        if abs(scale - self.view_scale) <= 0.01:
            return
        self.view_scale = max(0.05, min(8.0, scale))
        self.view_scale_changed.emit(self.view_scale)
        self.update()

    def frame_origin(self) -> QPointF:
        frame_w = self.edit.frame_w * self.view_scale
        frame_h = self.edit.frame_h * self.view_scale
        return QPointF((self.width() - frame_w) / 2.0, (self.height() - frame_h) / 2.0)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor("#f7f4ee"))
        if self._qimage is None:
            painter.setPen(QColor("#5c6b7a"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a JPEG, PNG, or PDF")
            painter.end()
            return
        origin = self.frame_origin()
        self._paint_checker(painter, origin)
        self._paint_image(painter, origin)
        self._paint_outside(painter, origin)
        self._paint_frame(painter, origin)
        painter.end()

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps == 0 or self._qimage is None:
            event.ignore()
            return
        # Plain wheel is the view. Alt+wheel is the photo, which changes the crop.
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self.photo_zoom_steps.emit(steps)
        else:
            self.set_view_scale(self.view_scale * (1.1 ** steps))
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._qimage is not None:
            self._drag = None
            self.double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._qimage is None:
            return
        self._last = event.position()
        handle = self._handle_at(event.position())
        if handle:
            self._drag = handle
        elif self._over_photo(event.position()):
            self._drag = "pan"
        else:
            self._drag = None
            return
        self.drag_started.emit()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag is None:
            handle = self._handle_at(event.position())
            self.setCursor(self._cursor_for(handle) if handle else Qt.CursorShape.ArrowCursor)
            return
        position = event.position()
        dx, dy = document_delta(position.x() - self._last.x(), position.y() - self._last.y(), self.view_scale)
        self._last = position
        if self._drag == "pan":
            self.edit = pan(self.edit, dx, dy)
        elif self.mode == "resize":
            self.edit = resize_handle(self.edit, self._drag, dx, dy)
        else:
            self.edit = crop_handle(self.edit, self._drag, dx, dy)
        self.previewed.emit(self.edit)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag is not None:
            self.drag_finished.emit(self.edit)
        self._drag = None

    def _handle_at(self, position: QPointF) -> str | None:
        origin = self.frame_origin()
        return hit_handle(self.edit, position.x(), position.y(), origin.x(), origin.y(), self.view_scale, radius=10)

    def _over_photo(self, position: QPointF) -> bool:
        origin = self.frame_origin()
        frame = QRectF(origin.x(), origin.y(), self.edit.frame_w * self.view_scale, self.edit.frame_h * self.view_scale)
        if frame.contains(position):
            return True
        if self._qimage is None:
            return False
        image_rect = self._image_rect(origin)
        return image_rect.contains(position)

    def _image_rect(self, origin: QPointF) -> QRectF:
        assert self._qimage is not None
        width = self._qimage.width() * scale_x(self.edit) * self.view_scale
        height = self._qimage.height() * scale_y(self.edit) * self.view_scale
        return QRectF(
            origin.x() + self.edit.offset_x * self.view_scale,
            origin.y() + self.edit.offset_y * self.view_scale,
            width,
            height,
        )

    def _paint_checker(self, painter: QPainter, origin: QPointF) -> None:
        rect = self._image_rect(origin).intersected(QRectF(self.rect()))
        cell = 8
        left = int(rect.left())
        top = int(rect.top())
        painter.save()
        painter.setClipRect(rect)
        for y in range(top, int(rect.bottom()) + cell, cell):
            for x in range(left, int(rect.right()) + cell, cell):
                dark = ((x // cell) + (y // cell)) % 2 == 0
                painter.fillRect(x, y, cell, cell, QColor("#d9d2c5") if dark else QColor("#ffffff"))
        painter.restore()

    def _paint_image(self, painter: QPainter, origin: QPointF) -> None:
        painter.drawImage(self._image_rect(origin), self._qimage)

    def _paint_outside(self, painter: QPainter, origin: QPointF) -> None:
        frame = QRectF(origin.x(), origin.y(), self.edit.frame_w * self.view_scale, self.edit.frame_h * self.view_scale)
        path = QPainterPath()
        path.addRect(QRectF(self.rect()))
        path.addRect(frame)
        painter.save()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        painter.fillPath(path, QColor(28, 36, 48, 90))
        painter.restore()

    def _paint_frame(self, painter: QPainter, origin: QPointF) -> None:
        frame = QRectF(origin.x(), origin.y(), self.edit.frame_w * self.view_scale, self.edit.frame_h * self.view_scale)
        pen = QPen(QColor("#1f4b99"))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(frame)
        painter.setBrush(QColor("#ffffff"))
        for name, (hx, hy) in (
            ("nw", (0.0, 0.0)),
            ("n", (self.edit.frame_w / 2, 0.0)),
            ("ne", (self.edit.frame_w, 0.0)),
            ("e", (self.edit.frame_w, self.edit.frame_h / 2)),
            ("se", (self.edit.frame_w, self.edit.frame_h)),
            ("s", (self.edit.frame_w / 2, self.edit.frame_h)),
            ("sw", (0.0, self.edit.frame_h)),
            ("w", (0.0, self.edit.frame_h / 2)),
        ):
            sx = origin.x() + hx * self.view_scale
            sy = origin.y() + hy * self.view_scale
            painter.drawRect(QRectF(sx - 4, sy - 4, 8, 8))

    def _cursor_for(self, handle: str):
        cursors = {
            "nw": Qt.CursorShape.SizeFDiagCursor,
            "se": Qt.CursorShape.SizeFDiagCursor,
            "ne": Qt.CursorShape.SizeBDiagCursor,
            "sw": Qt.CursorShape.SizeBDiagCursor,
            "n": Qt.CursorShape.SizeVerCursor,
            "s": Qt.CursorShape.SizeVerCursor,
            "e": Qt.CursorShape.SizeHorCursor,
            "w": Qt.CursorShape.SizeHorCursor,
        }
        return cursors[handle]
