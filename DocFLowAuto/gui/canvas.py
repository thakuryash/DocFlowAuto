"""Drag the page corners or the photograph rectangle. Coordinates are pixels."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget


class EditCanvas(QWidget):
    """Show one image and optional editable geometry.

    ``mode`` is ``view``, ``corners``, or ``rect``. Signals fire when the
    mouse is released so a slider or a drag does not reprocess every pixel.
    """

    corners_edited = Signal(object)
    rect_edited = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 220)
        self._pixmap = QPixmap()
        self._image_size = (0, 0)
        self.mode = "view"
        self._corners: list[QPointF] = []
        self._rect: QRectF | None = None
        self._drag_corner = -1
        self._drag_rect = False
        self._drag_origin = QPointF()
        self._rect_origin = QRectF()
        self.setMouseTracking(True)

    def set_image(self, pixmap: QPixmap, pixel_size: tuple[int, int]) -> None:
        self._pixmap = pixmap
        self._image_size = pixel_size
        self.update()

    def set_corners(self, corners: tuple[tuple[float, float], ...] | None) -> None:
        if not corners or len(corners) != 4:
            self._corners = []
        else:
            self._corners = [QPointF(x, y) for x, y in corners]
        self.update()

    def set_rect(self, rect: tuple[int, int, int, int] | None) -> None:
        if rect is None:
            self._rect = None
        else:
            x, y, width, height = rect
            self._rect = QRectF(x, y, width, height)
        self.update()

    def _target(self) -> QRectF:
        if self._pixmap.isNull():
            return QRectF()
        area = QRectF(8, 8, max(1, self.width() - 16), max(1, self.height() - 16))
        image = QRectF(0, 0, self._pixmap.width(), self._pixmap.height())
        image.moveCenter(area.center())
        scale = min(area.width() / image.width(), area.height() / image.height(), 1.0)
        shown = QRectF(0, 0, image.width() * scale, image.height() * scale)
        shown.moveCenter(area.center())
        return shown

    def _to_widget(self, point: QPointF) -> QPointF:
        target = self._target()
        width, height = self._image_size
        if width <= 0 or height <= 0 or target.isNull():
            return QPointF()
        return QPointF(
            target.left() + point.x() / width * target.width(),
            target.top() + point.y() / height * target.height(),
        )

    def _to_image(self, point: QPointF) -> QPointF:
        target = self._target()
        width, height = self._image_size
        if target.width() <= 0 or target.height() <= 0:
            return QPointF()
        x = (point.x() - target.left()) / target.width() * width
        y = (point.y() - target.top()) / target.height() * height
        return QPointF(min(max(x, 0), width - 1), min(max(y, 0), height - 1))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f4f1ea"))
        target = self._target()
        if not self._pixmap.isNull() and not target.isNull():
            painter.drawPixmap(target.toRect(), self._pixmap)
        pen = QPen(QColor("#1f4b99"), 2)
        painter.setPen(pen)
        if self.mode == "corners" and len(self._corners) == 4:
            widget_points = [self._to_widget(point) for point in self._corners]
            for index, point in enumerate(widget_points):
                nxt = widget_points[(index + 1) % 4]
                painter.drawLine(point, nxt)
            painter.setBrush(QColor("#1f4b99"))
            for point in widget_points:
                painter.drawEllipse(point, 6, 6)
        if self.mode == "rect" and self._rect is not None:
            top_left = self._to_widget(self._rect.topLeft())
            bottom_right = self._to_widget(self._rect.bottomRight())
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(top_left, bottom_right))

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        image_point = self._to_image(event.position())
        if self.mode == "corners" and self._corners:
            self._drag_corner = self._nearest_corner(event.position())
        elif self.mode == "rect":
            if self._rect is None:
                self._rect = QRectF(image_point.x(), image_point.y(), 40, 52)
            self._drag_rect = True
            self._drag_origin = image_point
            self._rect_origin = QRectF(self._rect)

    def mouseMoveEvent(self, event) -> None:
        image_point = self._to_image(event.position())
        if self._drag_corner >= 0:
            self._corners[self._drag_corner] = image_point
            self.update()
        elif self._drag_rect and self._rect is not None:
            delta = image_point - self._drag_origin
            moved = QRectF(self._rect_origin)
            moved.translate(delta)
            self._rect = self._clamp_rect(moved)
            self.update()

    def mouseReleaseEvent(self, _event) -> None:
        if self._drag_corner >= 0:
            self._drag_corner = -1
            self.corners_edited.emit(tuple((point.x(), point.y()) for point in self._corners))
        if self._drag_rect and self._rect is not None:
            self._drag_rect = False
            rect = self._rect
            self.rect_edited.emit((int(rect.x()), int(rect.y()), int(rect.width()), int(rect.height())))

    def _nearest_corner(self, widget_point: QPointF) -> int:
        best = 0
        best_distance = 1e9
        for index, point in enumerate(self._corners):
            widget = self._to_widget(point)
            distance = (widget - widget_point).manhattanLength()
            if distance < best_distance:
                best = index
                best_distance = distance
        return best

    def _clamp_rect(self, rect: QRectF) -> QRectF:
        width, height = self._image_size
        x = min(max(rect.x(), 0), max(0, width - 16))
        y = min(max(rect.y(), 0), max(0, height - 16))
        w = min(max(rect.width(), 16), width - x)
        h = min(max(rect.height(), 16), height - y)
        return QRectF(x, y, w, h)
