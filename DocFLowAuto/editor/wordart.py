"""Decorative text in page coordinates.

Handles and drags use the same transform the painter uses, so a rotated
word stays under its handles. Canvas zoom is applied by the widget after
these page coordinates are calculated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QTransform

from DocFLowAuto.editor.geometry import HANDLES

MIN_BOX = 20.0


@dataclass(frozen=True)
class WordArtItem:
    text: str = "WordArt"
    x: float = 48.0
    y: float = 48.0
    width: float = 360.0
    height: float = 120.0
    font_family: str = "Sans Serif"
    font_size: float = 48.0
    bold: bool = True
    italic: bool = False
    color: tuple[int, int, int] = (31, 75, 153)
    outline: int = 2
    outline_color: tuple[int, int, int] = (255, 255, 255)
    shadow: bool = True
    align: str = "center"
    rotation: float = 0.0


def item_transform(item: WordArtItem) -> QTransform:
    """Map local box coordinates onto the page. Positive rotation is clockwise."""

    transform = QTransform()
    transform.translate(item.x + item.width / 2.0, item.y + item.height / 2.0)
    transform.rotate(item.rotation)
    transform.translate(-item.width / 2.0, -item.height / 2.0)
    return transform


def local_handles(item: WordArtItem) -> dict[str, tuple[float, float]]:
    width, height = item.width, item.height
    return {
        "nw": (0.0, 0.0),
        "n": (width / 2.0, 0.0),
        "ne": (width, 0.0),
        "e": (width, height / 2.0),
        "se": (width, height),
        "s": (width / 2.0, height),
        "sw": (0.0, height),
        "w": (0.0, height / 2.0),
    }


def handle_page_point(item: WordArtItem, handle: str) -> tuple[float, float]:
    point = item_transform(item).map(QPointF(*local_handles(item)[handle]))
    return point.x(), point.y()


def page_to_local(item: WordArtItem, x: float, y: float) -> tuple[float, float]:
    inverse, _ok = item_transform(item).inverted()
    point = inverse.map(QPointF(x, y))
    return point.x(), point.y()


def vector_to_local(item: WordArtItem, dx: float, dy: float) -> tuple[float, float]:
    """Rotate a page-space drag into the text box so a side handle stays a side."""

    mapped = QTransform().rotate(-item.rotation).map(QPointF(dx, dy))
    return mapped.x(), mapped.y()


def hit_text_handle(item: WordArtItem, page_x: float, page_y: float, radius: float) -> str | None:
    found = None
    best = radius
    for name in HANDLES:
        hx, hy = handle_page_point(item, name)
        distance = math.hypot(hx - page_x, hy - page_y)
        if distance <= best:
            found = name
            best = distance
    return found


def hit_text_body(item: WordArtItem, page_x: float, page_y: float) -> bool:
    local_x, local_y = page_to_local(item, page_x, page_y)
    return 0.0 <= local_x <= item.width and 0.0 <= local_y <= item.height


def move_item(item: WordArtItem, dx: float, dy: float) -> WordArtItem:
    if dx == 0 and dy == 0:
        return item
    return replace(item, x=item.x + dx, y=item.y + dy)


def resize_item(item: WordArtItem, handle: str, dx: float, dy: float) -> WordArtItem:
    """Resize the box. Font size follows the height so the word scales with it."""

    x, y, width, height = item.x, item.y, item.width, item.height
    if "e" in handle:
        width += dx
    if "w" in handle:
        x += dx
        width -= dx
    if "s" in handle:
        height += dy
    if "n" in handle:
        y += dy
        height -= dy
    width = max(MIN_BOX, width)
    height = max(MIN_BOX, height)
    if "w" in handle:
        x = item.x + item.width - width
    if "n" in handle:
        y = item.y + item.height - height
    font = max(8.0, item.font_size * (height / item.height))
    return replace(item, x=x, y=y, width=width, height=height, font_size=font)


def render_page(
    items: list[WordArtItem],
    width: int,
    height: int,
    background: tuple[int, int, int] | None,
) -> QImage:
    """Paint the page at its real size. ``background`` None stays transparent."""

    image = QImage(max(1, int(width)), max(1, int(height)), QImage.Format.Format_ARGB32)
    if background is None:
        image.fill(QColor(0, 0, 0, 0))
    else:
        image.fill(QColor(*background))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    for item in items:
        _paint_item(painter, item)
    painter.end()
    return image


def qimage_to_bgra(image: QImage):
    """Copy a QImage into a BGRA array the encoders already understand."""

    import numpy as np

    converted = image.convertToFormat(QImage.Format.Format_ARGB32)
    pointer = converted.bits()
    # bits() borrows the QImage buffer. Copy before that image is freed.
    raw = np.frombuffer(pointer, dtype=np.uint8).reshape(converted.height(), converted.bytesPerLine())
    width = converted.width()
    pixels = raw[:, : width * 4].reshape(converted.height(), width, 4)
    return np.array(pixels, dtype=np.uint8, copy=True)


def _paint_item(painter: QPainter, item: WordArtItem) -> None:
    painter.save()
    painter.setTransform(item_transform(item), combine=True)
    font = QFont(item.font_family)
    font.setPixelSize(max(1, int(round(item.font_size))))
    font.setBold(item.bold)
    font.setItalic(item.italic)
    metrics = QFontMetricsF(font)
    text = item.text or " "
    text_width = metrics.horizontalAdvance(text)
    if item.align == "center":
        origin_x = (item.width - text_width) / 2.0
    elif item.align == "right":
        origin_x = item.width - text_width
    else:
        origin_x = 0.0
    baseline = (item.height + metrics.ascent() - metrics.descent()) / 2.0
    path = QPainterPath()
    path.addText(origin_x, baseline, font, text)
    if item.shadow:
        painter.save()
        painter.translate(max(2.0, item.font_size * 0.06), max(2.0, item.font_size * 0.06))
        painter.fillPath(path, QColor(0, 0, 0, 120))
        painter.restore()
    if item.outline > 0:
        pen = QPen(QColor(*item.outline_color))
        pen.setWidth(max(1, int(item.outline)))
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.strokePath(path, pen)
    painter.fillPath(path, QColor(*item.color))
    painter.restore()


def text_rect(item: WordArtItem) -> QRectF:
    return QRectF(item.x, item.y, item.width, item.height)
