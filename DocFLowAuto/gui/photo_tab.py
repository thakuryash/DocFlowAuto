"""Photo edit tab. The batch crop stays on the Edit tab; this canvas is separate.

Numbers in the Size & Position panel are document pixels and photo zoom.
Canvas zoom only changes ``PhotoCanvas.view_scale``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from DocFLowAuto.editor.export_still import ExportPreset, default_presets, export_bgra
from DocFLowAuto.editor.geometry import (
    FrameEdit,
    full_frame,
    set_aspect,
    set_frame_size,
    set_lock,
    set_offset,
    set_photo_zoom,
    set_source_bounds,
    source_bounds,
    recenter_for_rotation,
)
from DocFLowAuto.editor.io import load_raster, pdf_page_count, pdf_thumbnail, render_pdf_page
from DocFLowAuto.editor.render import orient_image, render_output, rotation_bounds
from DocFLowAuto.editor.state import History, Snapshot, wrap_degrees
from DocFLowAuto.gui.export_dialog import ExportDialog
from DocFLowAuto.gui.images import bgr_to_pixmap
from DocFLowAuto.gui.photo_canvas import PhotoCanvas


@dataclass
class Session:
    image: np.ndarray
    history: History
    baseline: FrameEdit
    undo_mark: int
    initial: Snapshot
    name: str


class SizePositionPanel(QDialog):
    """Numeric crop, size, and photo zoom. Values stay in document pixels."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Size & Position")
        self.setModal(False)
        self.width = self._int(16, 8000)
        self.height = self._int(16, 8000)
        self.lock = QCheckBox("Lock aspect ratio")
        self.x = self._float()
        self.y = self._float()
        self.left = self._float()
        self.top = self._float()
        self.right = self._float()
        self.bottom = self._float()
        self.zoom = self._float(5, 800, 100)
        self.rotation = self._float(-180, 180, 0)
        form = QFormLayout(self)
        form.addRow("Width", self.width)
        form.addRow("Height", self.height)
        form.addRow(self.lock)
        form.addRow("X", self.x)
        form.addRow("Y", self.y)
        form.addRow("Left crop", self.left)
        form.addRow("Top crop", self.top)
        form.addRow("Right crop", self.right)
        form.addRow("Bottom crop", self.bottom)
        form.addRow("Photo zoom %", self.zoom)
        form.addRow("Rotation", self.rotation)
        note = QLabel("These numbers ignore canvas zoom. Left-button double-click opens this panel.")
        note.setWordWrap(True)
        form.addRow(note)

    def load(self, snapshot: Snapshot) -> None:
        frame = snapshot.frame
        left, top, right, bottom = source_bounds(frame)
        blockers = (
            self.width,
            self.height,
            self.lock,
            self.x,
            self.y,
            self.left,
            self.top,
            self.right,
            self.bottom,
            self.zoom,
            self.rotation,
        )
        for widget in blockers:
            widget.blockSignals(True)
        self.width.setValue(int(round(frame.frame_w)))
        self.height.setValue(int(round(frame.frame_h)))
        self.lock.setChecked(frame.lock_aspect)
        self.x.setValue(frame.offset_x)
        self.y.setValue(frame.offset_y)
        self.left.setValue(left)
        self.top.setValue(top)
        self.right.setValue(right)
        self.bottom.setValue(bottom)
        self.zoom.setValue(frame.photo_zoom * 100.0)
        self.rotation.setValue(snapshot.rotation)
        for widget in blockers:
            widget.blockSignals(False)

    def _int(self, low: int, high: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(low, high)
        return box

    def _float(self, low: float = -20000, high: float = 20000, value: float = 0) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(low, high)
        box.setDecimals(1)
        box.setValue(value)
        return box


class PhotoTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.session: Session | None = None
        self.source_path: Path | None = None
        self._pdf: Path | None = None
        self._page_index: int | None = None
        self._sessions: dict[int, Session] = {}
        self._pending: Snapshot | None = None
        self._loading = False
        self._image_key = None
        self._straighten_base = 0.0
        self.presets: list[ExportPreset] = default_presets()
        self._build()
        self._shortcut(QKeySequence.StandardKey.Undo, self._undo)
        self._shortcut(QKeySequence.StandardKey.Redo, self._redo)

    def load_array(self, image: np.ndarray, name: str = "Untitled", note: str = "The original file is not changed.") -> None:
        """Open pixels that are already in memory. Used by tests and by Open."""

        self._pdf = None
        self._page_index = None
        self._sessions = {}
        self.pages.hide()
        self._start_session(np.ascontiguousarray(image).copy(), name, note)

    def _build(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._pages_column())
        splitter.addWidget(self._stage())
        splitter.addWidget(self._tools())
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self.size_panel = SizePositionPanel(self)
        self._wire_panel()
        self._set_enabled(False)

    def _pages_column(self) -> QWidget:
        column = QWidget()
        layout = QVBoxLayout(column)
        open_button = QPushButton("Open photo or PDF")
        open_button.clicked.connect(self._open)
        self.pages = QListWidget()
        self.pages.setIconSize(QSize(72, 96))
        self.pages.setMinimumWidth(150)
        self.pages.currentRowChanged.connect(self._page_chosen)
        self.pages.hide()
        self.note = QLabel("Open a JPEG, PNG, or PDF. The original file is not changed.")
        self.note.setWordWrap(True)
        layout.addWidget(open_button)
        layout.addWidget(self.pages, stretch=1)
        layout.addWidget(self.note)
        return column

    def _stage(self) -> QWidget:
        column = QWidget()
        layout = QVBoxLayout(column)
        self.canvas = PhotoCanvas()
        self.canvas.drag_started.connect(self._begin)
        self.canvas.previewed.connect(self._on_preview_frame)
        self.canvas.drag_finished.connect(lambda _edit: self._end())
        self.canvas.double_clicked.connect(self._open_size_panel)
        self.canvas.photo_zoom_steps.connect(self._wheel_photo)
        self.canvas.view_scale_changed.connect(self._sync_canvas_slider)
        self.status = QLabel("Photo zoom changes the crop. Canvas zoom changes only the view.")
        self.status.setWordWrap(True)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.status)
        return column

    def _tools(self) -> QScrollArea:
        tools = QWidget()
        layout = QVBoxLayout(tools)
        self.crop_button = QPushButton("Crop")
        self.resize_button = QPushButton("Resize")
        for button in (self.crop_button, self.resize_button):
            button.setCheckable(True)
        self.crop_button.setChecked(True)
        group = QButtonGroup(self)
        group.setExclusive(True)
        group.addButton(self.crop_button)
        group.addButton(self.resize_button)
        self.crop_button.clicked.connect(lambda: self._set_mode("crop"))
        self.resize_button.clicked.connect(lambda: self._set_mode("resize"))
        modes = QHBoxLayout()
        modes.addWidget(self.crop_button)
        modes.addWidget(self.resize_button)
        layout.addWidget(self._heading("Mode"))
        layout.addLayout(modes)
        layout.addWidget(self._hint("Drag the photo to move it under the frame. Handles follow the mode."))

        presets = QHBoxLayout()
        for name, label in (("free", "Free"), ("square", "Square"), ("passport", "Passport")):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, choice=name: self._preset(choice))
            presets.addWidget(button)
        self.passport_w = QSpinBox()
        self.passport_h = QSpinBox()
        for box, value in ((self.passport_w, 35), (self.passport_h, 45)):
            box.setRange(1, 1000)
            box.setValue(value)
        ratio = QHBoxLayout()
        ratio.addWidget(QLabel("Passport ratio"))
        ratio.addWidget(self.passport_w)
        ratio.addWidget(QLabel(":"))
        ratio.addWidget(self.passport_h)
        layout.addWidget(self._heading("Crop shape"))
        layout.addLayout(presets)
        layout.addLayout(ratio)

        self.photo_zoom_label = QLabel("Photo Zoom")
        self.photo_slider = self._percent_slider()
        self.photo_slider.sliderPressed.connect(self._begin)
        self.photo_slider.valueChanged.connect(self._photo_slider_changed)
        self.photo_slider.sliderReleased.connect(self._end)
        layout.addWidget(self.photo_zoom_label)
        layout.addWidget(self.photo_slider)
        layout.addWidget(self._hint("Scales the photo inside the frame. Alt+wheel does this too."))

        self.canvas_zoom_label = QLabel("Canvas Zoom")
        self.canvas_slider = self._percent_slider()
        self.canvas_slider.setValue(100)
        self.canvas_slider.valueChanged.connect(self._canvas_slider_changed)
        zoom_buttons = QHBoxLayout()
        for label, handler in (
            ("Fit to View", self._fit),
            ("100%", lambda: self._set_canvas_zoom(1)),
            ("−", lambda: self._set_canvas_zoom(self.canvas.view_scale / 1.1)),
            ("+", lambda: self._set_canvas_zoom(self.canvas.view_scale * 1.1)),
        ):
            button = QPushButton(label)
            button.clicked.connect(handler)
            zoom_buttons.addWidget(button)
        layout.addWidget(self.canvas_zoom_label)
        layout.addWidget(self.canvas_slider)
        layout.addLayout(zoom_buttons)
        layout.addWidget(self._hint("Magnifies the workspace only. The wheel does this. Export ignores it."))

        turns = QHBoxLayout()
        left = QPushButton("Rotate left")
        right = QPushButton("Rotate right")
        left.clicked.connect(lambda: self._rotate(-90))
        right.clicked.connect(lambda: self._rotate(90))
        turns.addWidget(left)
        turns.addWidget(right)
        flips = QHBoxLayout()
        flip_h = QPushButton("Flip horizontal")
        flip_v = QPushButton("Flip vertical")
        flip_h.clicked.connect(lambda: self._flip(True))
        flip_v.clicked.connect(lambda: self._flip(False))
        flips.addWidget(flip_h)
        flips.addWidget(flip_v)
        self.straighten = QSlider(Qt.Orientation.Horizontal)
        self.straighten.setRange(-45, 45)
        self.straighten.sliderPressed.connect(self._straighten_pressed)
        self.straighten.valueChanged.connect(self._straighten_changed)
        self.straighten.sliderReleased.connect(self._end)
        layout.addWidget(self._heading("Rotate and flip"))
        layout.addLayout(turns)
        layout.addLayout(flips)
        layout.addWidget(QLabel("Straighten"))
        layout.addWidget(self.straighten)

        self.brightness = self._signed_slider()
        self.contrast = self._signed_slider()
        self.color_amount = self._signed_slider(0, 200, 100)
        self.hue = self._signed_slider(-180, 180, 0)
        self.saturation = self._signed_slider()
        layout.addWidget(self._heading("Colour"))
        for label, slider in (
            ("Brightness", self.brightness),
            ("Contrast", self.contrast),
            ("Colour amount", self.color_amount),
            ("Hue", self.hue),
            ("Saturation", self.saturation),
        ):
            layout.addWidget(QLabel(label))
            layout.addWidget(slider)
            slider.sliderPressed.connect(self._begin)
            slider.valueChanged.connect(self._colour_changed)
            slider.sliderReleased.connect(self._end)

        actions = QHBoxLayout()
        apply_crop = QPushButton("Apply Crop")
        cancel_crop = QPushButton("Cancel Crop")
        reset = QPushButton("Reset")
        apply_crop.clicked.connect(self._apply_crop)
        cancel_crop.clicked.connect(self._cancel_crop)
        reset.clicked.connect(self._reset)
        actions.addWidget(apply_crop)
        actions.addWidget(cancel_crop)
        actions.addWidget(reset)
        history = QHBoxLayout()
        self.undo_button = QPushButton("Undo")
        self.redo_button = QPushButton("Redo")
        self.undo_button.clicked.connect(self._undo)
        self.redo_button.clicked.connect(self._redo)
        history.addWidget(self.undo_button)
        history.addWidget(self.redo_button)
        export = QPushButton("Export")
        export.clicked.connect(self._export)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(tools)
        pinned = QWidget()
        pinned_layout = QVBoxLayout(pinned)
        pinned_layout.setContentsMargins(0, 0, 0, 0)
        pinned_layout.addWidget(scroll, stretch=1)
        pinned_layout.addLayout(actions)
        pinned_layout.addLayout(history)
        pinned_layout.addWidget(export)
        pinned.setMinimumWidth(280)
        pinned.setMaximumWidth(420)
        return pinned

    def _wire_panel(self) -> None:
        self.size_panel.width.valueChanged.connect(lambda value: self._resize_from_panel(width=value))
        self.size_panel.height.valueChanged.connect(lambda value: self._resize_from_panel(height=value))
        self.size_panel.lock.toggled.connect(self._lock_from_panel)
        self.size_panel.x.valueChanged.connect(lambda _value: self._position_from_panel())
        self.size_panel.y.valueChanged.connect(lambda _value: self._position_from_panel())
        for edge, box in (
            ("left", self.size_panel.left),
            ("top", self.size_panel.top),
            ("right", self.size_panel.right),
            ("bottom", self.size_panel.bottom),
        ):
            box.valueChanged.connect(lambda value, name=edge: self._edge_from_panel(name, value))
        self.size_panel.zoom.valueChanged.connect(self._zoom_from_panel)
        self.size_panel.rotation.valueChanged.connect(self._rotation_from_panel)
        for box in (
            self.size_panel.width,
            self.size_panel.height,
            self.size_panel.x,
            self.size_panel.y,
            self.size_panel.left,
            self.size_panel.top,
            self.size_panel.right,
            self.size_panel.bottom,
            self.size_panel.zoom,
            self.size_panel.rotation,
        ):
            box.editingFinished.connect(self._end)

    def _open(self) -> None:
        chosen, _filter = QFileDialog.getOpenFileName(
            self,
            "Open a photo or PDF",
            "",
            "Images and PDF (*.jpg *.jpeg *.png *.pdf)",
        )
        if chosen:
            self.open_path(Path(chosen))

    def open_path(self, path: Path) -> None:
        path = Path(path)
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                count = pdf_page_count(path)
                self.source_path = path
                self._pdf = path
                self._sessions = {}
                self._page_index = None
                self._fill_pages(count)
                self._show_page(0)
                return
            if suffix not in {".jpg", ".jpeg", ".png"}:
                self.note.setText("Open a JPEG, PNG, or PDF.")
                return
            image, scaled = load_raster(path)
        except Exception as exc:
            self.note.setText(str(exc))
            return
        self.source_path = path
        note = "The original file is not changed."
        if scaled:
            note += " This working copy was scaled to a 6000 pixel long edge. The file on disk was not."
        self.load_array(image, path.name, note)

    def _fill_pages(self, count: int) -> None:
        self.pages.blockSignals(True)
        self.pages.clear()
        for index in range(count):
            thumb = pdf_thumbnail(self._pdf, index)
            item = QListWidgetItem(f"Page {index + 1}")
            item.setIcon(QIcon(bgr_to_pixmap(thumb, max_edge=140)))
            self.pages.addItem(item)
        self.pages.setCurrentRow(0)
        self.pages.blockSignals(False)
        self.pages.show()

    def _page_chosen(self, index: int) -> None:
        if index >= 0 and not self._loading:
            self._show_page(index)

    def _show_page(self, index: int) -> None:
        if self._pdf is None:
            return
        if self.session is not None and self._page_index is not None:
            self._sessions[self._page_index] = self.session
        self._page_index = index
        if index in self._sessions:
            self.session = self._sessions[index]
            self._image_key = None
            self._apply_current()
            return
        try:
            image = render_pdf_page(self._pdf, index)
        except Exception as exc:
            self.note.setText(str(exc))
            return
        self._start_session(image, f"{self._pdf.name} page {index + 1}", "The PDF is not changed. Pick a page, then edit that page as an image.")

    def _start_session(self, image: np.ndarray, name: str, note: str) -> None:
        height, width = image.shape[:2]
        frame = full_frame(width, height)
        initial = Snapshot(frame=frame)
        self.session = Session(
            image=np.ascontiguousarray(image).copy(),
            history=History(initial),
            baseline=frame,
            undo_mark=0,
            initial=initial,
            name=name,
        )
        self._pending = None
        self._image_key = None
        self.note.setText(note)
        self._set_enabled(True)
        self._apply_current()
        self.canvas.fit_view()

    def _set_mode(self, mode: str) -> None:
        self.canvas.set_mode(mode)
        if mode == "crop" and self.session is not None:
            self.session.baseline = self.session.history.current.frame
            self.session.undo_mark = self.session.history.undo_depth()

    def _preset(self, name: str) -> None:
        if self.session is None:
            return
        self._begin()
        frame = set_aspect(
            self.session.history.current.frame,
            name,
            self.passport_w.value(),
            self.passport_h.value(),
        )
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._apply_current(rebuild=False)
        self._end()

    def _rotate(self, delta: float) -> None:
        if self.session is None:
            return
        self._change_rotation(self.session.history.current.rotation + delta, swap_frame=abs(delta) % 180 != 0)

    def _straighten_pressed(self) -> None:
        if self.session is None:
            return
        self._begin()
        rotation = self.session.history.current.rotation
        self._straighten_base = round(rotation / 90.0) * 90.0

    def _straighten_changed(self, value: int) -> None:
        if self._loading or self.session is None:
            return
        self._change_rotation(self._straighten_base + value, commit=False)

    def _flip(self, horizontal: bool) -> None:
        if self.session is None:
            return
        self._begin()
        current = self.session.history.current
        if horizontal:
            updated = replace(current, flip_h=not current.flip_h)
        else:
            updated = replace(current, flip_v=not current.flip_v)
        self.session.history.current = updated
        self._apply_current()
        self._end()

    def _colour_changed(self, _value: int) -> None:
        if self._loading or self.session is None:
            return
        current = self.session.history.current
        updated = replace(
            current,
            brightness=self.brightness.value(),
            contrast=self.contrast.value(),
            color_amount=self.color_amount.value(),
            hue=self.hue.value(),
            saturation=self.saturation.value(),
        )
        self.session.history.current = updated
        self._apply_current()

    def _photo_slider_changed(self, value: int) -> None:
        if self._loading or self.session is None:
            return
        frame = set_photo_zoom(self.session.history.current.frame, value / 100.0)
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._show_frame(frame)

    def _wheel_photo(self, steps: float) -> None:
        if self.session is None:
            return
        zoom = self.session.history.current.frame.photo_zoom * (1.1 ** steps)
        self._begin()
        frame = set_photo_zoom(self.session.history.current.frame, zoom)
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._show_frame(frame)
        self._end()

    def _canvas_slider_changed(self, value: int) -> None:
        if self._loading:
            return
        self.canvas.set_view_scale(value / 100.0)

    def _set_canvas_zoom(self, scale: float) -> None:
        self.canvas.set_view_scale(scale)

    def _fit(self) -> None:
        self.canvas.fit_view()

    def _sync_canvas_slider(self, scale: float) -> None:
        self._loading = True
        self.canvas_slider.setValue(int(round(scale * 100)))
        self._loading = False
        self._update_status()

    def _on_preview_frame(self, frame: FrameEdit) -> None:
        if self.session is None:
            return
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._show_frame(frame)

    def _resize_from_panel(self, width: int | None = None, height: int | None = None) -> None:
        if self._loading or self.session is None:
            return
        self._begin()
        frame = set_frame_size(self.session.history.current.frame, width=width, height=height)
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._show_frame(frame)

    def _lock_from_panel(self, checked: bool) -> None:
        if self._loading or self.session is None:
            return
        self._begin()
        frame = set_lock(self.session.history.current.frame, checked)
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._show_frame(frame)
        self._end()

    def _position_from_panel(self) -> None:
        if self._loading or self.session is None:
            return
        self._begin()
        frame = set_offset(self.session.history.current.frame, self.size_panel.x.value(), self.size_panel.y.value())
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._show_frame(frame)

    def _edge_from_panel(self, edge: str, value: float) -> None:
        if self._loading or self.session is None:
            return
        left, top, right, bottom = source_bounds(self.session.history.current.frame)
        values = {"left": left, "top": top, "right": right, "bottom": bottom}
        values[edge] = value
        self._begin()
        frame = set_source_bounds(self.session.history.current.frame, values["left"], values["top"], values["right"], values["bottom"])
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._show_frame(frame)

    def _zoom_from_panel(self, value: float) -> None:
        if self._loading or self.session is None:
            return
        self._begin()
        frame = set_photo_zoom(self.session.history.current.frame, value / 100.0)
        self.session.history.current = self.session.history.current.with_frame(frame)
        self._show_frame(frame)

    def _rotation_from_panel(self, value: float) -> None:
        if self._loading or self.session is None:
            return
        self._change_rotation(value, commit=False)

    def _change_rotation(self, degrees: float, swap_frame: bool = False, commit: bool = True) -> None:
        if self.session is None:
            return
        current = self.session.history.current
        src_h, src_w = self.session.image.shape[:2]
        old_w, old_h = rotation_bounds(src_w, src_h, current.rotation)
        new_rotation = wrap_degrees(degrees)
        new_w, new_h = rotation_bounds(src_w, src_h, new_rotation)
        frame = current.frame
        if swap_frame:
            frame = replace(frame, frame_w=frame.frame_h, frame_h=frame.frame_w)
            if frame.lock_aspect:
                frame = replace(frame, aspect_w=current.frame.aspect_h, aspect_h=current.frame.aspect_w)
        frame = recenter_for_rotation(frame, old_w, old_h, new_w, new_h)
        if commit:
            self._begin()
        self.session.history.current = replace(current, rotation=new_rotation, frame=frame)
        self._apply_current()
        if commit:
            self._end()

    def _apply_crop(self) -> None:
        if self.session is None:
            return
        self.session.baseline = self.session.history.current.frame
        self.session.undo_mark = self.session.history.undo_depth()
        self.note.setText("Crop kept. The original file is still unchanged.")

    def _cancel_crop(self) -> None:
        if self.session is None:
            return
        self._pending = None
        self.session.history.current = self.session.history.current.with_frame(self.session.baseline)
        self.session.history.truncate_undo(self.session.undo_mark)
        self._apply_current(rebuild=False)

    def _reset(self) -> None:
        if self.session is None:
            return
        self._begin()
        self.session.history.current = self.session.initial
        self._end()
        self.session.baseline = self.session.initial.frame
        self.session.undo_mark = self.session.history.undo_depth()
        self._apply_current()

    def _undo(self) -> None:
        if self.session is None:
            return
        self._end()
        self.session.history.undo()
        self._apply_current()

    def _redo(self) -> None:
        if self.session is None:
            return
        self._end()
        self.session.history.redo()
        self._apply_current()

    def _begin(self) -> None:
        if self.session is not None and self._pending is None:
            self._pending = self.session.history.current

    def _end(self) -> None:
        if self.session is None or self._pending is None:
            return
        new = self.session.history.current
        self.session.history.current = self._pending
        self._pending = None
        self.session.history.commit(new)
        self._update_history_buttons()

    def _open_size_panel(self) -> None:
        if self.session is None:
            return
        self._end()
        self.size_panel.load(self.session.history.current)
        self.size_panel.show()
        self.size_panel.raise_()
        self.size_panel.activateWindow()

    def _show_frame(self, frame: FrameEdit) -> None:
        self.canvas.set_edit(frame)
        self._loading = True
        try:
            self.photo_slider.setValue(int(round(frame.photo_zoom * 100)))
            if self.size_panel.isVisible():
                self.size_panel.load(self.session.history.current)
        finally:
            self._loading = False
        self._update_status()

    def _apply_current(self, rebuild: bool = True) -> None:
        if self.session is None:
            return
        snapshot = self.session.history.current
        key = (
            snapshot.rotation,
            snapshot.flip_h,
            snapshot.flip_v,
            snapshot.brightness,
            snapshot.contrast,
            snapshot.color_amount,
            snapshot.hue,
            snapshot.saturation,
        )
        if rebuild or key != self._image_key:
            self.canvas.set_source(orient_image(self.session.image, snapshot))
            self._image_key = key
        self.canvas.set_edit(snapshot.frame)
        self._loading = True
        try:
            self.photo_slider.setValue(int(round(snapshot.frame.photo_zoom * 100)))
            self.straighten.setValue(int(round(snapshot.rotation - round(snapshot.rotation / 90.0) * 90.0)))
            self.brightness.setValue(snapshot.brightness)
            self.contrast.setValue(snapshot.contrast)
            self.color_amount.setValue(snapshot.color_amount)
            self.hue.setValue(snapshot.hue)
            self.saturation.setValue(snapshot.saturation)
            if self.size_panel.isVisible():
                self.size_panel.load(snapshot)
        finally:
            self._loading = False
        self._update_status()
        self._update_history_buttons()

    def _export(self) -> None:
        if self.session is None:
            return
        frame = self.session.history.current.frame
        dialog = ExportDialog(
            self,
            self.presets,
            self._measure_export,
            self.source_path,
            int(round(frame.frame_w)),
            int(round(frame.frame_h)),
        )
        dialog.exec()
        self.presets = dialog.edited_presets()

    def _measure_export(self, fmt: str, width: int, height: int, max_bytes: int, background: tuple, keep_alpha: bool):
        raster = render_output(self.session.image, self.session.history.current, width, height)
        result = export_bgra(raster, fmt, max_bytes, background, keep_alpha)
        return replace(result, preview=raster)

    def _update_status(self) -> None:
        if self.session is None:
            return
        frame = self.session.history.current.frame
        mode = "Crop" if self.canvas.mode == "crop" else "Resize"
        self.status.setText(
            f"{mode} · {int(round(frame.frame_w))} × {int(round(frame.frame_h))} document pixels · "
            f"Photo zoom {int(round(frame.photo_zoom * 100))}% · "
            f"Canvas zoom {int(round(self.canvas.view_scale * 100))}%"
        )

    def _update_history_buttons(self) -> None:
        if self.session is None:
            self.undo_button.setEnabled(False)
            self.redo_button.setEnabled(False)
            return
        self.undo_button.setEnabled(self.session.history.can_undo())
        self.redo_button.setEnabled(self.session.history.can_redo())

    def _set_enabled(self, enabled: bool) -> None:
        self.undo_button.setEnabled(False)
        self.redo_button.setEnabled(False)
        if not enabled:
            return

    def _shortcut(self, key: QKeySequence.StandardKey, handler) -> None:
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(handler)

    def _heading(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("font-weight: 600;")
        return label

    def _hint(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        return label

    def _percent_slider(self) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(5, 800)
        slider.setValue(100)
        return slider

    def _signed_slider(self, low: int = -100, high: int = 100, value: int = 0) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(value)
        return slider
