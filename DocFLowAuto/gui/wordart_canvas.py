"""WordArt page. Selection handles live in page coordinates, then the canvas zoom scales the view."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QWidget

from DocFLowAuto.editor.geometry import document_delta, fit_view_scale
from DocFLowAuto.editor.wordart import (
    WordArtItem,
    handle_page_point,
    hit_text_body,
    hit_text_handle,
    move_item,
    render_page,
    resize_item,
    vector_to_local,
)


class WordArtCanvas(QWidget):
    previewed = Signal(object)
    drag_started = Signal()
    drag_finished = Signal(object)
    view_scale_changed = Signal(float)
    selection_changed = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(480, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)
        self.items: list[WordArtItem] = []
        self.selected = 0
        self.page_w = 800
        self.page_h = 500
        self.background: tuple[int, int, int] | None = None
        self.view_scale = 1.0
        self._drag: str | None = None
        self._last = QPointF()
        self._keep_fit = True

    def set_board(self, items: list[WordArtItem], width: int, height: int, background, selected: int) -> None:
        self.items = list(items)
        self.page_w = width
        self.page_h = height
        self.background = background
        self.selected = selected
        self.update()

    def set_view_scale(self, scale: float, keep_fit: bool = False) -> None:
        self._keep_fit = keep_fit
        self.view_scale = max(0.05, min(8.0, float(scale)))
        self.view_scale_changed.emit(self.view_scale)
        self.update()

    def fit_view(self) -> None:
        self.set_view_scale(
            fit_view_scale(self.page_w, self.page_h, self.width(), self.height()),
            keep_fit=True,
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._keep_fit:
            return
        scale = fit_view_scale(self.page_w, self.page_h, self.width(), self.height())
        if abs(scale - self.view_scale) <= 0.01:
            return
        self.view_scale = max(0.05, min(8.0, scale))
        self.view_scale_changed.emit(self.view_scale)
        self.update()

    def page_origin(self) -> QPointF:
        return QPointF(
            (self.width() - self.page_w * self.view_scale) / 2.0,
            (self.height() - self.page_h * self.view_scale) / 2.0,
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.fillRect(self.rect(), QColor("#f7f4ee"))
        origin = self.page_origin()
        page = QRectF(origin.x(), origin.y(), self.page_w * self.view_scale, self.page_h * self.view_scale)
        self._paint_checker(painter, page)
        preview = render_page(self.items, self.page_w, self.page_h, self.background)
        painter.drawImage(page, preview)
        painter.setPen(QPen(QColor("#1f4b99"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(page)
        if 0 <= self.selected < len(self.items):
            self._paint_handles(painter, origin, self.items[self.selected])
        painter.end()

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            event.ignore()
            return
        self.set_view_scale(self.view_scale * (1.1 ** steps))
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        page_x, page_y = self._page_point(event.position())
        self._last = event.position()
        if 0 <= self.selected < len(self.items):
            handle = hit_text_handle(self.items[self.selected], page_x, page_y, 10 / self.view_scale)
            if handle:
                self._drag = handle
                self.drag_started.emit()
                return
        for index in range(len(self.items) - 1, -1, -1):
            if hit_text_body(self.items[index], page_x, page_y):
                self.selected = index
                self.selection_changed.emit(index)
                self._drag = "move"
                self.drag_started.emit()
                self.update()
                return
        self._drag = None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag is None or not (0 <= self.selected < len(self.items)):
            return
        position = event.position()
        dx, dy = document_delta(position.x() - self._last.x(), position.y() - self._last.y(), self.view_scale)
        self._last = position
        item = self.items[self.selected]
        if self._drag == "move":
            item = move_item(item, dx, dy)
        else:
            local_dx, local_dy = vector_to_local(item, dx, dy)
            item = resize_item(item, self._drag, local_dx, local_dy)
        self.items[self.selected] = item
        self.previewed.emit(self.items)
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        if self._drag is not None:
            self.drag_finished.emit(self.items)
        self._drag = None

    def _page_point(self, position: QPointF) -> tuple[float, float]:
        origin = self.page_origin()
        return (position.x() - origin.x()) / self.view_scale, (position.y() - origin.y()) / self.view_scale

    def _paint_checker(self, painter: QPainter, page: QRectF) -> None:
        cell = 8
        painter.save()
        painter.setClipRect(page)
        left = int(page.left())
        top = int(page.top())
        for y in range(top, int(page.bottom()) + cell, cell):
            for x in range(left, int(page.right()) + cell, cell):
                dark = ((x // cell) + (y // cell)) % 2 == 0
                painter.fillRect(x, y, cell, cell, QColor("#d9d2c5") if dark else QColor("#ffffff"))
        painter.restore()

    def _paint_handles(self, painter: QPainter, origin: QPointF, item: WordArtItem) -> None:
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(QPen(QColor("#1f4b99"), 2))
        for name in ("nw", "n", "ne", "e", "se", "s", "sw", "w"):
            px, py = handle_page_point(item, name)
            sx = origin.x() + px * self.view_scale
            sy = origin.y() + py * self.view_scale
            painter.drawRect(QRectF(sx - 4, sy - 4, 8, 8))
