"""WordArt tab. Text is edited in page pixels; canvas zoom is only the view."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from DocFLowAuto.editor.export_still import ExportPreset, default_presets, export_bgra
from DocFLowAuto.editor.state import History
from DocFLowAuto.editor.wordart import WordArtItem, qimage_to_bgra, render_page
from DocFLowAuto.gui.export_dialog import ExportDialog
from DocFLowAuto.gui.wordart_canvas import WordArtCanvas


@dataclass(frozen=True)
class ArtSnapshot:
    items: tuple[WordArtItem, ...]
    width: int = 800
    height: int = 500
    background: tuple[int, int, int] | None = None
    selected: int = 0


class WordArtTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.history = History(ArtSnapshot(items=(WordArtItem(),)))
        self._pending: ArtSnapshot | None = None
        self._loading = False
        self.presets = default_presets()
        self._build()
        self._show(self.history.current)
        self._shortcut(QKeySequence.StandardKey.Undo, self._undo)
        self._shortcut(QKeySequence.StandardKey.Redo, self._redo)

    def _build(self) -> None:
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        column = QVBoxLayout()
        self.canvas = WordArtCanvas()
        self.canvas.drag_started.connect(self._begin)
        self.canvas.previewed.connect(self._on_preview)
        self.canvas.drag_finished.connect(lambda _items: self._end())
        self.canvas.view_scale_changed.connect(self._sync_zoom)
        self.canvas.selection_changed.connect(self._select)
        self.status = QLabel("Canvas zoom changes only the view. PNG export can keep a transparent page.")
        self.status.setWordWrap(True)
        column.addWidget(self.canvas, stretch=1)
        column.addWidget(self.status)
        stage = QWidget()
        stage.setLayout(column)
        row.addWidget(stage, stretch=1)
        row.addWidget(self._tools())

    def _tools(self) -> QScrollArea:
        tools = QWidget()
        form = QFormLayout(tools)
        self.text = QLineEdit()
        self.text.editingFinished.connect(self._apply_fields)
        self.font = QComboBox()
        for family in self._families():
            self.font.addItem(family)
        self.font.currentTextChanged.connect(lambda _text: self._apply_fields())
        self.font_size = QSpinBox()
        self.font_size.setRange(8, 400)
        self.font_size.valueChanged.connect(lambda _value: self._apply_fields())
        self.bold = QCheckBox("Bold")
        self.italic = QCheckBox("Italic")
        self.bold.toggled.connect(lambda _checked: self._apply_fields())
        self.italic.toggled.connect(lambda _checked: self._apply_fields())
        self.color_button = QPushButton("Text colour")
        self.outline_button = QPushButton("Outline colour")
        self.color_button.clicked.connect(lambda: self._pick_color("color"))
        self.outline_button.clicked.connect(lambda: self._pick_color("outline"))
        self.outline = QSpinBox()
        self.outline.setRange(0, 24)
        self.outline.valueChanged.connect(lambda _value: self._apply_fields())
        self.shadow = QCheckBox("Shadow")
        self.shadow.toggled.connect(lambda _checked: self._apply_fields())
        self.align = QComboBox()
        self.align.addItems(["left", "center", "right"])
        self.align.currentTextChanged.connect(lambda _text: self._apply_fields())
        self.rotation = QDoubleSpinBox()
        self.rotation.setRange(-180, 180)
        self.rotation.valueChanged.connect(lambda _value: self._apply_fields())
        self.x = self._float()
        self.y = self._float()
        self.box_w = self._float(20, 4000, 360)
        self.box_h = self._float(20, 4000, 120)
        for box in (self.x, self.y, self.box_w, self.box_h):
            box.valueChanged.connect(lambda _value: self._apply_fields())
            box.editingFinished.connect(self._end)
        self.page_w = QSpinBox()
        self.page_h = QSpinBox()
        for box, value in ((self.page_w, 800), (self.page_h, 500)):
            box.setRange(32, 4000)
            box.setValue(value)
            box.editingFinished.connect(self._page_size)
        self.transparent = QCheckBox("Transparent page background")
        self.transparent.setChecked(True)
        self.transparent.toggled.connect(self._background_toggled)
        self.page_color = QPushButton("Page colour")
        self.page_color.clicked.connect(self._pick_page_color)
        self._page_background = (255, 255, 255)

        add = QPushButton("Add text")
        delete = QPushButton("Delete text")
        add.clicked.connect(self._add)
        delete.clicked.connect(self._delete)
        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(delete)

        self.canvas_zoom_label = QLabel("Canvas Zoom")
        self.canvas_slider = QSlider(Qt.Orientation.Horizontal)
        self.canvas_slider.setRange(10, 400)
        self.canvas_slider.setValue(100)
        self.canvas_slider.valueChanged.connect(self._zoom_changed)
        zoom_row = QHBoxLayout()
        fit = QPushButton("Fit to View")
        actual = QPushButton("100%")
        fit.clicked.connect(self.canvas.fit_view)
        actual.clicked.connect(lambda: self.canvas.set_view_scale(1))
        zoom_row.addWidget(fit)
        zoom_row.addWidget(actual)
        self.undo_button = QPushButton("Undo")
        self.redo_button = QPushButton("Redo")
        self.undo_button.clicked.connect(self._undo)
        self.redo_button.clicked.connect(self._redo)
        history = QHBoxLayout()
        history.addWidget(self.undo_button)
        history.addWidget(self.redo_button)
        export = QPushButton("Export")
        export.clicked.connect(self._export)

        form.addRow(buttons)
        form.addRow("Text", self.text)
        form.addRow("Font", self.font)
        form.addRow("Font size", self.font_size)
        form.addRow(self.bold)
        form.addRow(self.italic)
        form.addRow(self.color_button)
        form.addRow("Outline", self.outline)
        form.addRow(self.outline_button)
        form.addRow(self.shadow)
        form.addRow("Align", self.align)
        form.addRow("Rotation", self.rotation)
        form.addRow("X", self.x)
        form.addRow("Y", self.y)
        form.addRow("Width", self.box_w)
        form.addRow("Height", self.box_h)
        form.addRow("Page width", self.page_w)
        form.addRow("Page height", self.page_h)
        form.addRow(self.transparent)
        form.addRow(self.page_color)
        wheel_hint = QLabel("The wheel zooms the canvas. It does not change the export.")
        wheel_hint.setWordWrap(True)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(tools)
        pinned = QWidget()
        pinned_layout = QVBoxLayout(pinned)
        pinned_layout.setContentsMargins(0, 0, 0, 0)
        pinned_layout.addWidget(scroll, stretch=1)
        pinned_layout.addWidget(self.canvas_zoom_label)
        pinned_layout.addWidget(self.canvas_slider)
        pinned_layout.addLayout(zoom_row)
        pinned_layout.addWidget(wheel_hint)
        pinned_layout.addLayout(history)
        pinned_layout.addWidget(export)
        pinned.setMinimumWidth(280)
        pinned.setMaximumWidth(420)
        return pinned

    def _families(self) -> list[str]:
        installed = set(QFontDatabase.families())
        preferred = ["Arial", "Liberation Sans", "DejaVu Sans", "Sans Serif", "FreeSans"]
        found = [name for name in preferred if name in installed]
        if not found and installed:
            found = sorted(installed)[:12]
        return found or ["Sans Serif"]

    def _selected(self) -> WordArtItem | None:
        board = self.history.current
        if not board.items:
            return None
        index = min(max(0, board.selected), len(board.items) - 1)
        return board.items[index]

    def _replace_selected(self, item: WordArtItem) -> None:
        board = self.history.current
        items = list(board.items)
        if not items:
            return
        index = min(max(0, board.selected), len(items) - 1)
        items[index] = item
        self.history.current = replace(board, items=tuple(items), selected=index)
        self._push_canvas()

    def _select(self, index: int) -> None:
        if self._loading or not self.history.current.items:
            return
        self._begin()
        self.history.current = replace(self.history.current, selected=index)
        self._end()
        self._show_fields(self.history.current)

    def _apply_fields(self) -> None:
        if self._loading:
            return
        item = self._selected()
        if item is None:
            return
        self._begin()
        font = self.font_size.value()
        updated = replace(
            item,
            text=self.text.text(),
            font_family=self.font.currentText() or item.font_family,
            font_size=float(font),
            bold=self.bold.isChecked(),
            italic=self.italic.isChecked(),
            outline=self.outline.value(),
            shadow=self.shadow.isChecked(),
            align=self.align.currentText(),
            rotation=self.rotation.value(),
            x=self.x.value(),
            y=self.y.value(),
            width=max(20.0, self.box_w.value()),
            height=max(20.0, self.box_h.value()),
        )
        self._replace_selected(updated)
        self._end()

    def _pick_color(self, which: str) -> None:
        item = self._selected()
        if item is None:
            return
        current = item.color if which == "color" else item.outline_color
        picked = QColorDialog.getColor(QColor(*current), self, "Colour")
        if not picked.isValid():
            return
        rgb = (picked.red(), picked.green(), picked.blue())
        self._begin()
        if which == "color":
            self._replace_selected(replace(item, color=rgb))
        else:
            self._replace_selected(replace(item, outline_color=rgb))
        self._end()
        self._paint_color_buttons()

    def _page_size(self) -> None:
        if self._loading:
            return
        self._begin()
        self.history.current = replace(self.history.current, width=self.page_w.value(), height=self.page_h.value())
        self._push_canvas()
        self._end()

    def _background_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._begin()
        background = None if checked else self._page_background
        self.history.current = replace(self.history.current, background=background)
        self._push_canvas()
        self._end()

    def _pick_page_color(self) -> None:
        picked = QColorDialog.getColor(QColor(*self._page_background), self, "Page colour")
        if not picked.isValid():
            return
        self._page_background = (picked.red(), picked.green(), picked.blue())
        self.transparent.setChecked(False)
        self._paint_color_buttons()

    def _add(self) -> None:
        self._begin()
        board = self.history.current
        items = list(board.items) + [WordArtItem(text="WordArt", x=72, y=72)]
        self.history.current = replace(board, items=tuple(items), selected=len(items) - 1)
        self._end()
        self._show(self.history.current)

    def _delete(self) -> None:
        board = self.history.current
        if len(board.items) <= 1:
            return
        self._begin()
        items = list(board.items)
        del items[min(board.selected, len(items) - 1)]
        self.history.current = replace(board, items=tuple(items), selected=0)
        self._end()
        self._show(self.history.current)

    def _on_preview(self, items: list) -> None:
        board = self.history.current
        self.history.current = replace(board, items=tuple(items))
        self._show_fields(self.history.current)

    def _zoom_changed(self, value: int) -> None:
        if self._loading:
            return
        self.canvas.set_view_scale(value / 100.0)

    def _sync_zoom(self, scale: float) -> None:
        self._loading = True
        self.canvas_slider.setValue(int(round(scale * 100)))
        self._loading = False
        self.status.setText(
            f"Page {self.history.current.width} × {self.history.current.height} · "
            f"Canvas zoom {int(round(scale * 100))}%. The wheel zooms the view only."
        )

    def _show(self, board: ArtSnapshot) -> None:
        self._push_canvas()
        self._show_fields(board)
        self.undo_button.setEnabled(self.history.can_undo())
        self.redo_button.setEnabled(self.history.can_redo())

    def _push_canvas(self) -> None:
        board = self.history.current
        self.canvas.set_board(list(board.items), board.width, board.height, board.background, board.selected)

    def _show_fields(self, board: ArtSnapshot) -> None:
        item = self._selected()
        if item is None:
            return
        self._loading = True
        try:
            self.text.setText(item.text)
            index = self.font.findText(item.font_family)
            if index >= 0:
                self.font.setCurrentIndex(index)
            self.font_size.setValue(int(round(item.font_size)))
            self.bold.setChecked(item.bold)
            self.italic.setChecked(item.italic)
            self.outline.setValue(item.outline)
            self.shadow.setChecked(item.shadow)
            align_index = self.align.findText(item.align)
            if align_index >= 0:
                self.align.setCurrentIndex(align_index)
            self.rotation.setValue(item.rotation)
            self.x.setValue(item.x)
            self.y.setValue(item.y)
            self.box_w.setValue(item.width)
            self.box_h.setValue(item.height)
            self.page_w.setValue(board.width)
            self.page_h.setValue(board.height)
            self.transparent.setChecked(board.background is None)
        finally:
            self._loading = False
        self._paint_color_buttons()

    def _paint_color_buttons(self) -> None:
        item = self._selected()
        if item is None:
            return
        self._style_button(self.color_button, item.color)
        self._style_button(self.outline_button, item.outline_color)
        self._style_button(self.page_color, self._page_background)

    def _style_button(self, button: QPushButton, rgb: tuple[int, int, int]) -> None:
        red, green, blue = rgb
        ink = "#1c2430" if red + green + blue > 380 else "white"
        button.setStyleSheet(f"background: rgb({red}, {green}, {blue}); color: {ink};")

    def _export(self) -> None:
        board = self.history.current
        dialog = ExportDialog(self, self.presets, self._measure, None, board.width, board.height)
        dialog.keep_alpha.setChecked(board.background is None)
        dialog.exec()
        self.presets = dialog.edited_presets()

    def _measure(self, fmt: str, width: int, height: int, max_bytes: int, background: tuple, keep_alpha: bool):
        board = self.history.current
        page_background = None
        if fmt != "png" or not keep_alpha:
            # The dialog's background is BGR for the JPEG encoder. The painter uses RGB.
            page_background = board.background if board.background is not None else (background[2], background[1], background[0])
        image = render_page(list(board.items), width, height, page_background)
        raster = qimage_to_bgra(image)
        result = export_bgra(raster, fmt, max_bytes, background, keep_alpha and page_background is None)
        return replace(result, preview=raster)

    def _begin(self) -> None:
        if self._pending is None:
            self._pending = self.history.current

    def _end(self) -> None:
        if self._pending is None:
            return
        new = self.history.current
        self.history.current = self._pending
        self._pending = None
        self.history.commit(new)
        self.undo_button.setEnabled(self.history.can_undo())
        self.redo_button.setEnabled(self.history.can_redo())

    def _undo(self) -> None:
        self._end()
        self.history.undo()
        self._show(self.history.current)

    def _redo(self) -> None:
        self._end()
        self.history.redo()
        self._show(self.history.current)

    def _shortcut(self, key: QKeySequence.StandardKey, handler) -> None:
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(handler)

    def _float(self, low: float = -2000, high: float = 4000, value: float = 0) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(low, high)
        box.setDecimals(1)
        box.setValue(value)
        return box
