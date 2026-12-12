"""Drag a page or a photograph. Coordinates stay in image pixels.

The on-screen fit is only a view scale. A handle drag is divided by that
scale before it changes the crop, so the same handle means the same pixels
whether the picture is drawn large or small. Dragging the picture slides it
under the crop; the crop rectangle stays where it is on screen.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QWidget

_HANDLES = ("nw", "n", "ne", "e", "se", "s", "sw", "w")
_HANDLE_RADIUS = 10.0
_LENS_DIAMETER = 132.0
_LENS_ZOOM = 3.0


class EditCanvas(QWidget):
    """Show one image and optional editable geometry.

    ``mode`` is ``view``, ``corners``, or ``rect``. Signals fire when the
    mouse is released so a drag does not reprocess every pixel.
    """

    corners_edited = Signal(object)
    rect_edited = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 220)
        self.setMouseTracking(True)
        self._pixmap = QPixmap()
        self._image_size = (0, 0)
        self.mode = "view"
        self._corners: list[QPointF] = []
        self._rect: QRectF | None = None
        self._offset = QPointF()
        self._drag: str | None = None
        self._moved = False
        self._last = QPointF()

    def set_image(self, pixmap: QPixmap, pixel_size: tuple[int, int]) -> None:
        self._pixmap = pixmap
        self._image_size = pixel_size
        self._offset = QPointF()
        self.update()

    def set_corners(self, corners: tuple[tuple[float, float], ...] | None) -> None:
        if not corners or len(corners) != 4:
            self._corners = []
        else:
            self._corners = [QPointF(x, y) for x, y in corners]
        self._offset = QPointF()
        self.update()

    def set_rect(self, rect: tuple[int, int, int, int] | None) -> None:
        if rect is None:
            self._rect = None
        else:
            x, y, width, height = rect
            self._rect = QRectF(x, y, width, height)
        self._offset = QPointF()
        self.update()

    def _target(self) -> QRectF:
        if self._pixmap.isNull():
            return QRectF()
        area = QRectF(8, 8, max(1, self.width() - 16), max(1, self.height() - 16))
        image = QRectF(0, 0, self._pixmap.width(), self._pixmap.height())
        scale = min(area.width() / max(1, image.width()), area.height() / max(1, image.height()), 1.0)
        shown = QRectF(0, 0, image.width() * scale, image.height() * scale)
        shown.moveCenter(area.center())
        return shown

    def _scales(self) -> tuple[float, float]:
        target = self._target()
        width, height = self._image_size
        if width <= 0 or height <= 0 or target.width() <= 0 or target.height() <= 0:
            return 1.0, 1.0
        return target.width() / float(width), target.height() / float(height)

    def _to_widget(self, point: QPointF) -> QPointF:
        target = self._target()
        sx, sy = self._scales()
        if target.isNull():
            return QPointF()
        return QPointF(target.left() + point.x() * sx, target.top() + point.y() * sy) + self._offset

    def _to_image(self, point: QPointF) -> QPointF:
        target = self._target()
        sx, sy = self._scales()
        if sx <= 0 or sy <= 0 or target.isNull():
            return QPointF()
        shifted = point - self._offset
        width, height = self._image_size
        x = (shifted.x() - target.left()) / sx
        y = (shifted.y() - target.top()) / sy
        return QPointF(min(max(x, 0), max(0, width - 1)), min(max(y, 0), max(0, height - 1)))

    def _image_delta(self, widget_dx: float, widget_dy: float) -> tuple[float, float]:
        sx, sy = self._scales()
        return widget_dx / sx, widget_dy / sy

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f4f1ea"))
        target = self._target()
        if not self._pixmap.isNull() and not target.isNull():
            shown = target.translated(self._offset)
            painter.drawPixmap(shown, self._pixmap, QRectF(self._pixmap.rect()))
        if self.mode == "corners" and len(self._corners) == 4:
            self._paint_corners(painter)
        if self.mode == "rect" and self._rect is not None:
            self._paint_rect(painter)
        self._paint_lens(painter)
        painter.end()

    def _paint_corners(self, painter: QPainter) -> None:
        points = [self._to_widget(point) for point in self._corners]
        self._dim_outside(painter, points)
        pen = QPen(QColor("#1f4b99"), 2)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for index, point in enumerate(points):
            painter.drawLine(point, points[(index + 1) % 4])
        for name, point in self._corner_handles():
            self._draw_handle(painter, self._to_widget(point), name.startswith("e"))

    def _paint_rect(self, painter: QPainter) -> None:
        assert self._rect is not None
        top_left = self._to_widget(self._rect.topLeft())
        bottom_right = self._to_widget(self._rect.bottomRight())
        frame = QRectF(top_left, bottom_right).normalized()
        self._dim_outside(painter, [frame.topLeft(), frame.topRight(), frame.bottomRight(), frame.bottomLeft()])
        painter.setPen(QPen(QColor("#1f4b99"), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(frame)
        for _name, point in self._rect_handles():
            self._draw_handle(painter, self._to_widget(point), False)

    def _dim_outside(self, painter: QPainter, polygon: list[QPointF]) -> None:
        path = QPainterPath()
        path.addRect(QRectF(self.rect()))
        path.moveTo(polygon[0])
        for point in polygon[1:]:
            path.lineTo(point)
        path.closeSubpath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        painter.fillPath(path, QColor(28, 36, 48, 80))

    def _lens_center(self) -> QPointF | None:
        """The handle under the pointer. Panning the photo does not open the lens."""

        if self._drag is None or self._drag == "pan":
            return None
        if self.mode == "rect" and self._rect is not None:
            points = self._rect_handles()
        elif self.mode == "corners" and len(self._corners) == 4:
            points = self._corner_handles()
        else:
            return None
        for name, point in points:
            if name == self._drag:
                return self._to_widget(point)
        return None

    def _lens_box(self, center: QPointF) -> QRectF:
        """Keep the magnified circle beside the handle, inside the canvas."""

        diameter = _LENS_DIAMETER
        gap = 18.0
        origin_x = center.x() - diameter - gap
        origin_y = center.y() - diameter - gap
        if origin_x < 8:
            origin_x = center.x() + gap
        if origin_y < 8:
            origin_y = center.y() + gap
        origin_x = min(max(origin_x, 8), max(8, self.width() - diameter - 8))
        origin_y = min(max(origin_y, 8), max(8, self.height() - diameter - 8))
        return QRectF(origin_x, origin_y, diameter, diameter)

    def _paint_lens(self, painter: QPainter) -> None:
        center = self._lens_center()
        if center is None or self._pixmap.isNull():
            return
        lens = self._lens_box(center)
        image_point = self._to_image(center)
        width, height = self._image_size
        if width <= 0 or height <= 0:
            return
        sample = _LENS_DIAMETER / _LENS_ZOOM
        pixmap_x = image_point.x() / width * self._pixmap.width()
        pixmap_y = image_point.y() / height * self._pixmap.height()
        source = QRectF(pixmap_x - sample / 2, pixmap_y - sample / 2, sample, sample)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        clip = QPainterPath()
        clip.addEllipse(lens)
        painter.setClipPath(clip)
        painter.fillRect(lens, QColor("#ffffff"))
        painter.drawPixmap(lens, self._pixmap, source)
        painter.setClipping(False)
        painter.setPen(QPen(QColor("#1f4b99"), 3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(lens)
        mid = lens.center()
        for color, width in (("#ffffff", 3), ("#1f4b99", 1)):
            painter.setPen(QPen(QColor(color), width))
            painter.drawLine(QPointF(mid.x() - 12, mid.y()), QPointF(mid.x() + 12, mid.y()))
            painter.drawLine(QPointF(mid.x(), mid.y() - 12), QPointF(mid.x(), mid.y() + 12))
        painter.restore()

    def _draw_handle(self, painter: QPainter, point: QPointF, edge: bool) -> None:
        painter.setPen(QPen(QColor("#1f4b99"), 2))
        painter.setBrush(QColor("#ffffff"))
        size = 7 if edge else 8
        painter.drawRect(QRectF(point.x() - size / 2, point.y() - size / 2, size, size))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._pixmap.isNull():
            return
        self._last = event.position()
        self._moved = False
        if self.mode == "rect":
            if self._rect is None:
                self._rect = self._starter_rect()
            self._drag = self._hit_rect_handle(event.position()) or "pan"
        elif self.mode == "corners" and len(self._corners) == 4:
            self._drag = self._hit_corner_handle(event.position()) or "pan"
        else:
            self._drag = None
        if self._lens_center() is not None:
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag is None:
            self._update_cursor(event.position())
            return
        position = event.position()
        delta = position - self._last
        self._last = position
        if abs(delta.x()) > 0.5 or abs(delta.y()) > 0.5:
            self._moved = True
        if self.mode == "rect" and self._rect is not None:
            if self._drag == "pan":
                self._pan_rect(delta.x(), delta.y())
            else:
                self._resize_rect(self._drag, delta.x(), delta.y())
        elif self.mode == "corners" and self._corners:
            if self._drag == "pan":
                self._pan_corners(delta.x(), delta.y())
            elif self._drag.startswith("e"):
                self._move_edge(int(self._drag[1:]), delta.x(), delta.y())
            elif self._drag.startswith("c"):
                self._move_corner(int(self._drag[1:]), delta.x(), delta.y())
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        if self._drag is None:
            return
        moved = self._moved
        self._drag = None
        self._moved = False
        self.update()
        if not moved:
            return
        if self.mode == "corners" and len(self._corners) == 4:
            self.corners_edited.emit(tuple((point.x(), point.y()) for point in self._corners))
        if self.mode == "rect" and self._rect is not None:
            rect = self._rect.normalized()
            self.rect_edited.emit((int(rect.x()), int(rect.y()), int(rect.width()), int(rect.height())))

    def _update_cursor(self, position: QPointF) -> None:
        handle = None
        if self.mode == "rect" and self._rect is not None:
            handle = self._hit_rect_handle(position)
        elif self.mode == "corners" and len(self._corners) == 4:
            handle = self._hit_corner_handle(position)
        self.setCursor(Qt.CursorShape.SizeAllCursor if handle is None else Qt.CursorShape.CrossCursor)

    def _rect_handles(self) -> list[tuple[str, QPointF]]:
        assert self._rect is not None
        rect = self._rect.normalized()
        left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
        center_x = (left + right) / 2
        center_y = (top + bottom) / 2
        return [
            ("nw", QPointF(left, top)),
            ("n", QPointF(center_x, top)),
            ("ne", QPointF(right, top)),
            ("e", QPointF(right, center_y)),
            ("se", QPointF(right, bottom)),
            ("s", QPointF(center_x, bottom)),
            ("sw", QPointF(left, bottom)),
            ("w", QPointF(left, center_y)),
        ]

    def _corner_handles(self) -> list[tuple[str, QPointF]]:
        handles = [(f"c{index}", point) for index, point in enumerate(self._corners)]
        for index in range(4):
            start = self._corners[index]
            end = self._corners[(index + 1) % 4]
            handles.append((f"e{index}", QPointF((start.x() + end.x()) / 2, (start.y() + end.y()) / 2)))
        return handles

    def _hit_rect_handle(self, widget_point: QPointF) -> str | None:
        return self._nearest(self._rect_handles(), widget_point)

    def _hit_corner_handle(self, widget_point: QPointF) -> str | None:
        return self._nearest(self._corner_handles(), widget_point)

    def _nearest(self, handles: list[tuple[str, QPointF]], widget_point: QPointF) -> str | None:
        found = None
        best = _HANDLE_RADIUS
        for name, point in handles:
            widget = self._to_widget(point)
            distance = math.hypot(widget.x() - widget_point.x(), widget.y() - widget_point.y())
            if distance <= best:
                found = name
                best = distance
        return found

    def _resize_rect(self, handle: str, widget_dx: float, widget_dy: float) -> None:
        assert self._rect is not None
        ix, iy = self._image_delta(widget_dx, widget_dy)
        rect = self._rect.normalized()
        left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
        if "w" in handle:
            left += ix
        elif "e" in handle:
            right += ix
        if "n" in handle:
            top += iy
        elif "s" in handle:
            bottom += iy
        if right - left < 16:
            if "w" in handle:
                left = right - 16
            else:
                right = left + 16
        if bottom - top < 16:
            if "n" in handle:
                top = bottom - 16
            else:
                bottom = top + 16
        self._rect = self._clamp_rect(QRectF(left, top, right - left, bottom - top))

    def _pan_rect(self, widget_dx: float, widget_dy: float) -> None:
        assert self._rect is not None
        ix, iy = self._image_delta(widget_dx, widget_dy)
        proposed = QRectF(self._rect.normalized())
        proposed.translate(-ix, -iy)
        clamped = self._clamp_rect(proposed)
        applied_x = self._rect.normalized().x() - clamped.x()
        applied_y = self._rect.normalized().y() - clamped.y()
        sx, sy = self._scales()
        self._rect = clamped
        self._offset += QPointF(applied_x * sx, applied_y * sy)

    def _move_corner(self, index: int, widget_dx: float, widget_dy: float) -> None:
        ix, iy = self._image_delta(widget_dx, widget_dy)
        point = self._corners[index] + QPointF(ix, iy)
        self._corners[index] = self._clamp_point(point)

    def _move_edge(self, index: int, widget_dx: float, widget_dy: float) -> None:
        ix, iy = self._image_delta(widget_dx, widget_dy)
        delta = QPointF(ix, iy)
        self._corners[index] = self._clamp_point(self._corners[index] + delta)
        other = (index + 1) % 4
        self._corners[other] = self._clamp_point(self._corners[other] + delta)

    def _pan_corners(self, widget_dx: float, widget_dy: float) -> None:
        ix, iy = self._image_delta(widget_dx, widget_dy)
        ix, iy = self._limit_corner_pan(ix, iy)
        if ix == 0 and iy == 0:
            return
        delta = QPointF(-ix, -iy)
        self._corners = [point + delta for point in self._corners]
        sx, sy = self._scales()
        self._offset += QPointF(ix * sx, iy * sy)

    def _limit_corner_pan(self, ix: float, iy: float) -> tuple[float, float]:
        """Keep every corner inside the image while the picture slides."""

        width, height = self._image_size
        min_x = min(point.x() for point in self._corners)
        max_x = max(point.x() for point in self._corners)
        min_y = min(point.y() for point in self._corners)
        max_y = max(point.y() for point in self._corners)
        # Corners move by (-ix, -iy). ix is how far the picture moves right.
        ix = min(max(ix, -(width - 1 - max_x)), min_x)
        iy = min(max(iy, -(height - 1 - max_y)), min_y)
        return ix, iy

    def _starter_rect(self) -> QRectF:
        width, height = self._image_size
        rect_w = max(16, min(width * 0.35, width - 2))
        rect_h = max(16, min(rect_w * 45 / 35, height - 2))
        return self._clamp_rect(QRectF((width - rect_w) / 2, (height - rect_h) / 2, rect_w, rect_h))

    def _clamp_point(self, point: QPointF) -> QPointF:
        width, height = self._image_size
        return QPointF(min(max(point.x(), 0), max(0, width - 1)), min(max(point.y(), 0), max(0, height - 1)))

    def _clamp_rect(self, rect: QRectF) -> QRectF:
        width, height = self._image_size
        rect = rect.normalized()
        w = min(max(rect.width(), 16), max(16, width))
        h = min(max(rect.height(), 16), max(16, height))
        x = min(max(rect.x(), 0), max(0, width - w))
        y = min(max(rect.y(), 0), max(0, height - h))
        return QRectF(x, y, w, h)
