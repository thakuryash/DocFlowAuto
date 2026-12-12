"""DocFlow Auto window. It calls the pipeline; it does not reimplement it."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QGridLayout,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from DocFLowAuto import __version__
from DocFLowAuto.compress import fit_jpeg
from DocFLowAuto.config import Profile, display_name, load_app_config
from DocFLowAuto.files import (
    BATCH_SIZE,
    PAGE_LIMIT,
    CatalogEntry,
    ScanResult,
    batch_bounds,
    batch_count,
    batch_status,
    describe_skips,
    insert_continuation,
)
from DocFLowAuto.gui.canvas import EditCanvas
from DocFLowAuto.gui.images import bgr_to_pixmap
from DocFLowAuto.gui.photo_tab import PhotoTab
from DocFLowAuto.gui.wordart_tab import WordArtTab
from DocFLowAuto.gui.workers import ExportWorker, LoadWorker, ProcessWorker, ScanWorker
from DocFLowAuto.models import (
    DocumentType,
    LoadedPage,
    PageResult,
    PictureEdits,
    ProcessSettings,
    ValidationStatus,
)
from DocFLowAuto.picture import render_photo, stack_front_back
from DocFLowAuto.ocr import ocr_status


class Section(QWidget):
    """A titled block on the right. The header hides or shows the settings under it."""

    def __init__(self, title: str, content: QWidget, opened: bool = True) -> None:
        super().__init__()
        self._title = title
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 4)
        layout.setSpacing(0)
        self.toggle = QPushButton()
        self.toggle.setObjectName("sectionToggle")
        self.toggle.setCheckable(True)
        self.toggle.setChecked(opened)
        self.toggle.toggled.connect(self._toggled)
        self.body = content
        self.body.setVisible(opened)
        self._retitle(opened)
        layout.addWidget(self.toggle)
        layout.addWidget(self.body)

    def _toggled(self, opened: bool) -> None:
        self.body.setVisible(opened)
        self._retitle(opened)

    def _retitle(self, opened: bool) -> None:
        self.toggle.setText(("Hide  " if opened else "Show  ") + self._title)


class FitLabel(QLabel):
    """Draw one picture as large as the space allows, without changing its shape.

    The source stays at full preview size. Resizing the tab only changes the
    copy on screen, so maximize means "use this window" rather than a new one.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source = QPixmap()
        self._drawn = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: #ffffff;")

    def set_source(self, pixmap: QPixmap) -> None:
        self._source = pixmap
        self._drawn = None
        self._rescale()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source.isNull() or self.width() < 2 or self.height() < 2:
            return
        size = self.size()
        if self._drawn == size:
            return
        self._drawn = size
        scaled = self._source.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        super().setPixmap(scaled)


@dataclass
class BatchItem:
    page: LoadedPage
    settings: ProcessSettings
    locked_type: DocumentType | None = None
    result: PageResult | None = None
    keep: bool = True
    photo_edits: PictureEdits = field(default_factory=PictureEdits)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"DocFlow Auto {__version__}")
        self.resize(1480, 940)
        self.setAcceptDrops(True)
        defaults, self.profiles = load_app_config()
        self.items: list[BatchItem] = []
        self.folder: Path | None = None
        self._entries: list[CatalogEntry] = []
        self._batch_index = 0
        self._skipped_result = ScanResult([], [], 0)
        self._continuation_placed = 0
        self._pending_scan: tuple[bool, ScanResult] | None = None
        self._run_id = 0
        self._worker: LoadWorker | ProcessWorker | ExportWorker | ScanWorker | None = None
        self._selected = -1
        self._removed: set[tuple[str, int]] = set()
        self._building = False
        self._reprocess_buttons: list[QPushButton] = []
        self._preview_focus: int | None = None
        self.one_page_on = False
        self.aadhaar_page = None
        self._build(defaults)
        self._apply_style()

    def _build(self, defaults: ProcessSettings) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.addLayout(self._toolbar())
        self.tabs = QTabWidget()
        self.tabs.addTab(self._edit_page(defaults), "Edit")
        self.tabs.addTab(self._preview_all_page(), "Preview all")
        self.photo_tab = PhotoTab()
        self.wordart_tab = WordArtTab()
        self.tabs.addTab(self.photo_tab, "Photo edit")
        self.tabs.addTab(self.wordart_tab, "WordArt")
        self.tabs.currentChanged.connect(self._tab_changed)
        layout.addWidget(self.tabs, stretch=1)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.status_label = QLabel("Open a folder of scans, or drop it here. Originals are not changed.")
        layout.addWidget(self.progress)
        layout.addWidget(self.status_label)
        self._sync_ocr_label()

    def _toolbar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        open_button = QPushButton("Open folder")
        open_button.clicked.connect(self._choose_folder)
        new_button = QPushButton("New batch")
        new_button.clicked.connect(self._new_batch)
        add_button = QPushButton("Add files")
        add_button.clicked.connect(self._choose_files)
        self.process_button = QPushButton("Process batch")
        self.process_button.clicked.connect(lambda: self._process(only_selected=False))
        self.reprocess_button = self._reprocess_button()
        self.export_button = QPushButton("Export")
        self.export_button.clicked.connect(self._export)
        output_button = QPushButton("Open output folder")
        output_button.clicked.connect(self._open_output)
        for button in (
            open_button,
            new_button,
            add_button,
            self.process_button,
            self.reprocess_button,
            self.export_button,
            output_button,
        ):
            row.addWidget(button)
        row.addStretch(1)
        return row

    def _table_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Keep", "File", "Page", "Type", "Status", "Notes"])
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.itemChanged.connect(self._keep_changed)
        layout.addWidget(self.table)
        self.batch_label = QLabel(
            "Open a folder. Files open in batches of 20 so a large folder does not load all at once."
        )
        self.batch_label.setWordWrap(True)
        layout.addWidget(self.batch_label)
        navigation = QHBoxLayout()
        self.prev_batch = QPushButton("Previous batch")
        self.next_batch = QPushButton("Next batch")
        self.skipped_button = QPushButton("Skipped files")
        self.prev_batch.clicked.connect(lambda: self._shift_batch(-1))
        self.next_batch.clicked.connect(lambda: self._shift_batch(1))
        self.skipped_button.clicked.connect(self._show_skipped)
        for button in (self.prev_batch, self.next_batch, self.skipped_button):
            navigation.addWidget(button)
        layout.addLayout(navigation)
        self._update_batch_controls()
        select_all = QPushButton("Select all")
        select_all.clicked.connect(lambda: self._set_keep_all(True))
        remove_all = QPushButton("Remove all")
        remove_all.clicked.connect(lambda: self._set_keep_all(False))
        remove = QPushButton("Remove from batch")
        remove.clicked.connect(self._remove_selected)
        for button in (select_all, remove_all, remove):
            layout.addWidget(button)
        return panel

    def _edit_page(self, defaults: ProcessSettings) -> QWidget:
        """Files on the left, a large crop in the middle, settings down the right."""

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        files = self._table_panel()
        files.setMinimumWidth(240)
        images = self._image_stage()
        settings = self._settings_column(defaults)
        settings.setMinimumWidth(300)
        settings.setMaximumWidth(420)
        splitter.addWidget(files)
        splitter.addWidget(images)
        splitter.addWidget(settings)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([280, 860, 340])
        layout.addWidget(splitter)
        self._active_target = "photo"
        return page

    def _image_stage(self) -> QWidget:
        stage = QWidget()
        layout = QVBoxLayout(stage)
        action_row = QHBoxLayout()
        self.reprocess_stage = self._reprocess_button()
        self.reprocess_stage.setMinimumHeight(36)
        action_row.addWidget(self.reprocess_stage)
        hint = QLabel("Applies the crop and page changes to the selected file.")
        hint.setWordWrap(True)
        action_row.addWidget(hint, stretch=1)
        layout.addLayout(action_row)
        views = QSplitter(Qt.Orientation.Horizontal)
        views.setChildrenCollapsible(False)
        self.corner_canvas = EditCanvas()
        self.corner_canvas.mode = "corners"
        self.corner_canvas.setMinimumSize(260, 360)
        self.corner_canvas.corners_edited.connect(self._corners_edited)
        self.photo_canvas = EditCanvas()
        self.photo_canvas.mode = "rect"
        self.photo_canvas.setMinimumSize(480, 420)
        self.photo_canvas.rect_edited.connect(self._rect_edited)
        corners = self._labeled("Page corners — drag a handle, or drag the photo to move it", self.corner_canvas)
        corners.setMaximumWidth(340)
        views.addWidget(corners)
        views.addWidget(self._labeled("Photograph — drag a handle to crop, or drag the photo to move it", self.photo_canvas))
        views.setStretchFactor(0, 1)
        views.setStretchFactor(1, 3)
        layout.addWidget(views, stretch=1)
        photo_row = QHBoxLayout()
        self.photo_label = QLabel("Passport photo")
        self.photo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo_label.setMinimumSize(120, 130)
        self.photo_label.setMaximumHeight(160)
        self.photo_size = QLabel("")
        self.photo_size.setWordWrap(True)
        caption = QVBoxLayout()
        caption.addWidget(QLabel("Passport photo"))
        caption.addWidget(self.photo_size)
        caption.addStretch(1)
        photo_row.addWidget(self.photo_label)
        photo_row.addLayout(caption, stretch=1)
        layout.addLayout(photo_row)
        return stage

    def _settings_column(self, defaults: ProcessSettings) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(4, 4, 4, 4)
        host_layout.addWidget(Section("Picture", self._picture_box(), True))
        host_layout.addWidget(Section("Page adjustments", self._controls(defaults), True))
        host_layout.addStretch(1)
        scroll.setWidget(host)
        return scroll

    def _preview_all_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.preview_stack = QStackedWidget()
        grid_page = QWidget()
        grid_layout = QVBoxLayout(grid_page)
        note = QLabel(
            "Processed pages in this batch. Maximize opens one large in this tab. Nothing is exported from here."
        )
        note.setWordWrap(True)
        grid_layout.addWidget(note)
        self.preview_grid = QGridLayout()
        self.preview_grid.setSpacing(12)
        host = QWidget()
        host.setLayout(self.preview_grid)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(host)
        grid_layout.addWidget(scroll, stretch=1)
        viewer = QWidget()
        viewer_layout = QVBoxLayout(viewer)
        bar = QHBoxLayout()
        back = QPushButton("Back to all pages")
        back.clicked.connect(self._close_preview)
        self.preview_prev = QPushButton("Previous")
        self.preview_next = QPushButton("Next")
        self.preview_prev.clicked.connect(lambda: self._step_preview(-1))
        self.preview_next.clicked.connect(lambda: self._step_preview(1))
        self.preview_edit = QPushButton("Edit this page")
        self.preview_edit.clicked.connect(self._edit_maximized)
        for button in (back, self.preview_prev, self.preview_next, self.preview_edit):
            bar.addWidget(button)
        bar.addStretch(1)
        viewer_layout.addLayout(bar)
        self.preview_caption = QLabel("")
        self.preview_caption.setWordWrap(True)
        viewer_layout.addWidget(self.preview_caption)
        self.preview_fit = FitLabel()
        viewer_layout.addWidget(self.preview_fit, stretch=1)
        self.preview_stack.addWidget(grid_page)
        self.preview_stack.addWidget(viewer)
        layout.addWidget(self.preview_stack, stretch=1)
        self._fill_preview_all()
        return page

    def _controls(self, defaults: ProcessSettings) -> QWidget:
        box = QWidget()
        outer = QVBoxLayout(box)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        reprocess_row = QHBoxLayout()
        reprocess_row.addWidget(self._reprocess_button())
        reprocess_row.addStretch(1)
        outer.addLayout(reprocess_row)
        actions = QGridLayout()
        actions.setHorizontalSpacing(8)
        actions.setVerticalSpacing(6)
        left = QPushButton("Rotate left")
        right = QPushButton("Rotate right")
        reset = QPushButton("Use automatic crop")
        flip_h = QPushButton("Flip horizontal")
        flip_v = QPushButton("Flip vertical")
        left.clicked.connect(lambda: self._rotate(-1))
        right.clicked.connect(lambda: self._rotate(1))
        reset.clicked.connect(self._reset_crop)
        flip_h.clicked.connect(lambda: self._flip(horizontal=True))
        flip_v.clicked.connect(lambda: self._flip(horizontal=False))
        for index, button in enumerate((left, right, flip_h, flip_v, reset)):
            actions.addWidget(button, index // 2, index % 2)
        outer.addLayout(actions)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        outer.addLayout(form)
        self.auto_crop = QCheckBox("Straighten the page")
        self.auto_crop.setChecked(defaults.auto_perspective)
        self.auto_rotate = QCheckBox("Turn sideways pages upright")
        self.auto_rotate.setChecked(defaults.auto_rotate)
        self.remove_margins = QCheckBox("Trim the background")
        self.remove_margins.setChecked(defaults.remove_margins)
        self.enhance = QCheckBox("Even out shadows")
        self.enhance.setChecked(defaults.enhance)
        self.use_ocr = QCheckBox("Read keywords with local Tesseract")
        self.use_ocr.setChecked(defaults.use_ocr)
        self.export_jpg = QCheckBox("Also write a JPEG of each page")
        self.export_jpg.setChecked(defaults.export_jpg)
        self.grayscale = QCheckBox("Grayscale document (photograph stays in color)")
        self.extract_photo = QCheckBox("Look for a passport photograph on this page")
        for box_widget in (
            self.auto_crop,
            self.auto_rotate,
            self.remove_margins,
            self.enhance,
            self.use_ocr,
            self.export_jpg,
            self.grayscale,
            self.extract_photo,
        ):
            form.addRow(box_widget)
        self.grayscale.stateChanged.connect(self._personal_changed)
        self.extract_photo.stateChanged.connect(self._personal_changed)
        self.jpeg_limit = self._bytes(defaults.jpeg_max_bytes)
        self.pdf_limit = self._bytes(defaults.pdf_max_bytes)
        self.photo_limit = self._bytes(defaults.photo_max_bytes)
        self.photo_width = self._bytes(defaults.photo_width, 40, 800)
        self.photo_height = self._bytes(defaults.photo_height, 50, 1000)
        form.addRow("JPEG limit (bytes)", self.jpeg_limit)
        form.addRow("PDF limit (bytes)", self.pdf_limit)
        form.addRow("Photo limit (bytes)", self.photo_limit)
        form.addRow("Photo width", self.photo_width)
        form.addRow("Photo height", self.photo_height)
        self.grouping = QComboBox()
        self.grouping.addItem("One PDF per document type", "by_type")
        self.grouping.addItem("One PDF per file", "per_file")
        form.addRow("Page grouping", self.grouping)
        return box

    def _reprocess_button(self) -> QPushButton:
        """One action, shown in more than one place so it stays in reach."""

        button = QPushButton("Reprocess selected")
        button.setToolTip("Apply the crop and page changes to the selected file.")
        button.clicked.connect(self._reprocess_selected)
        self._reprocess_buttons.append(button)
        return button

    def _reprocess_selected(self) -> None:
        self._process(only_selected=True)

    def _picture_box(self) -> QWidget:
        self._building = True
        box = QWidget()
        outer = QVBoxLayout(box)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        self.picture_target = QComboBox()
        self.picture_target.addItem("Passport photo", "photo")
        self.picture_target.addItem("This page", "page")
        self.picture_target.currentIndexChanged.connect(self._target_changed)
        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Edit"))
        target_row.addWidget(self.picture_target, stretch=1)
        outer.addLayout(target_row)
        self.original_size = QLabel("Original size appears after processing.")
        outer.addWidget(self.original_size)
        self.brightness = self._slider(-100, 100)
        self.contrast = self._slider(-100, 100)
        self.color_amount = self._slider(0, 200)
        self.color_amount.setValue(100)
        self.hue = self._slider(-180, 180)
        self.saturation = self._slider(-100, 100)
        for slider in (self.brightness, self.contrast, self.color_amount, self.hue, self.saturation):
            slider.sliderReleased.connect(self._picture_changed)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.addRow("Brightness", self.brightness)
        form.addRow("Contrast", self.contrast)
        form.addRow("Color amount", self.color_amount)
        form.addRow("Hue", self.hue)
        form.addRow("Saturation", self.saturation)
        outer.addLayout(form)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self.crop_left = self._spin(0, 0, 4000)
        self.crop_right = self._spin(0, 0, 4000)
        self.crop_top = self._spin(0, 0, 4000)
        self.crop_bottom = self._spin(0, 0, 4000)
        for label, widget, row, column in (
            ("Left", self.crop_left, 0, 0),
            ("Right", self.crop_right, 0, 2),
            ("Top", self.crop_top, 1, 0),
            ("Bottom", self.crop_bottom, 1, 2),
        ):
            grid.addWidget(QLabel(label), row, column)
            grid.addWidget(widget, row, column + 1)
            widget.editingFinished.connect(self._picture_changed)
        outer.addLayout(grid)
        self.resize_mode = QComboBox()
        self.resize_mode.addItem("Original pixels", "original")
        self.resize_mode.addItem("Percent", "percent")
        self.resize_mode.addItem("Custom width and height", "pixels")
        self.resize_mode.currentIndexChanged.connect(self._resize_mode_changed)
        self.resize_percent = self._spin(100, 10, 400)
        self.custom_width = self._spin(350, 16, 4000)
        self.custom_height = self._spin(450, 16, 4000)
        self.lock_aspect = QCheckBox("Lock aspect ratio")
        self.lock_aspect.setChecked(True)
        self.resize_percent.editingFinished.connect(self._picture_changed)
        self.custom_width.valueChanged.connect(self._width_edited)
        self.custom_width.editingFinished.connect(self._picture_changed)
        self.custom_height.editingFinished.connect(self._picture_changed)
        self.lock_aspect.stateChanged.connect(self._picture_changed)
        resize = QFormLayout()
        resize.setContentsMargins(0, 0, 0, 0)
        resize.addRow("Resize", self.resize_mode)
        resize.addRow("Percent", self.resize_percent)
        resize.addRow("Width", self.custom_width)
        resize.addRow("Height", self.custom_height)
        resize.addRow(self.lock_aspect)
        outer.addLayout(resize)
        self.compress_target = QComboBox()
        self.compress_target.addItem("Document", "document")
        self.compress_target.addItem("Web page", "web")
        compress = QFormLayout()
        compress.setContentsMargins(0, 0, 0, 0)
        compress.addRow("Compress", self.compress_target)
        outer.addLayout(compress)
        apply_row = QHBoxLayout()
        apply_picture = QPushButton("Apply picture")
        apply_picture.clicked.connect(self._apply_picture)
        apply_picture.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        apply_row.addWidget(apply_picture)
        apply_row.addStretch(1)
        outer.addLayout(apply_row)
        self.preview_aadhaar = QPushButton("Preview Aadhaar one page")
        self.preview_aadhaar.clicked.connect(self._preview_aadhaar_page)
        self.separate_aadhaar = QPushButton("Use separate pages")
        self.separate_aadhaar.clicked.connect(self._separate_aadhaar_pages)
        self.swap_aadhaar = QPushButton("Swap front and back")
        self.swap_aadhaar.clicked.connect(self._swap_aadhaar)
        self.swap_aadhaar.setEnabled(False)
        for button in (self.preview_aadhaar, self.swap_aadhaar, self.separate_aadhaar):
            outer.addWidget(button)
        self._resize_mode_changed()
        self._building = False
        return box

    def _labeled(self, title: str, widget: QWidget) -> QWidget:
        wrap = QWidget()
        layout = QVBoxLayout(wrap)
        heading = QLabel(title)
        heading.setWordWrap(True)
        layout.addWidget(heading)
        layout.addWidget(widget)
        return wrap

    def _slider(self, low: int, high: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(0)
        return slider

    def _bytes(self, value: int, low: int = 1000, high: int = 5_000_000) -> QSpinBox:
        box = self._spin(value, low, high)
        box.setSingleStep(1000)
        return box

    def _spin(self, value: int, low: int, high: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(low, high)
        box.setValue(value)
        return box

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #f7f4ee; color: #1c2430; font-size: 13px; }
            QPushButton { background: #1f4b99; color: white; padding: 6px 12px; border: none; border-radius: 4px; }
            QPushButton:disabled { background: #9aa6b8; }
            QPushButton#sectionToggle {
                background: #efeae2;
                color: #1c2430;
                text-align: left;
                font-weight: 600;
                padding: 8px 10px;
                border: 1px solid #d9d2c5;
                border-radius: 4px;
            }
            QPushButton#sectionToggle:checked { background: #e4ecf8; }
            QTabWidget::pane { border: 1px solid #d9d2c5; background: #f7f4ee; }
            QTabBar::tab { background: #efeae2; color: #1c2430; padding: 8px 16px; margin-right: 2px; }
            QTabBar::tab:selected { background: #1f4b99; color: white; }
            QFrame#previewCard { background: white; border: 1px solid #d9d2c5; border-radius: 6px; }
            QTableWidget { background: white; }
            QScrollArea { background: #f7f4ee; border: none; }
            QProgressBar { border: 1px solid #d9d2c5; height: 14px; }
            QProgressBar::chunk { background: #1f4b99; }
            """
        )

    def _sync_ocr_label(self) -> None:
        self.statusBar().showMessage(ocr_status())

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def _choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Folder of scans")
        if chosen:
            self._clear_batch()
            self.folder = Path(chosen)
            self._start_scan([self.folder], replace=True)

    def _new_batch(self) -> None:
        self._clear_batch()
        self.status_label.setText(
            "Ready for the next folder. Exported files stay in the previous Processed folder."
        )

    def _clear_batch(self) -> None:
        """Drop the on-screen list. Originals and the Processed folder stay on disk."""

        self._run_id += 1
        self._pending_scan = None
        if self._worker is not None:
            self._worker.requestInterruption()
            self._worker.wait(1500)
            self._worker = None
        self._release_items()
        self._entries.clear()
        self._batch_index = 0
        self._skipped_result = ScanResult([], [], 0)
        self._continuation_placed = 0
        self._removed.clear()
        self._selected = -1
        self.folder = None
        self._refresh_table()
        self._update_batch_controls()
        self.corner_canvas.set_image(QPixmap(), (1, 1))
        self.corner_canvas.set_corners(None)
        self.photo_canvas.set_image(QPixmap(), (1, 1))
        self.photo_canvas.set_rect(None)
        self.photo_label.setPixmap(QPixmap())
        self.photo_label.setText("No passport photograph on this page")
        self.photo_size.setText("")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._set_actions_enabled(True)
        self.one_page_on = False
        self.aadhaar_page = None
        self._preview_focus = None
        if hasattr(self, "preview_stack"):
            self.preview_stack.setCurrentIndex(0)
        self._fill_preview_all()

    def _tab_changed(self, _index: int) -> None:
        if self.tabs.tabText(self.tabs.currentIndex()) == "Preview all":
            self._fill_preview_all()

    def _fill_preview_all(self) -> None:
        if not hasattr(self, "preview_grid"):
            return
        if self._preview_focus is not None:
            self._show_maximized(self._preview_focus)
            return
        while self.preview_grid.count():
            item = self.preview_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        if not self.items and self.aadhaar_page is None:
            empty = QLabel("Open a folder. This tab shows the batch on screen, not the whole folder.")
            empty.setWordWrap(True)
            self.preview_grid.addWidget(empty, 0, 0)
            return
        columns = 3
        slot = 0
        if self.aadhaar_page is not None:
            self.preview_grid.addWidget(self._aadhaar_preview_card(), 0, 0)
            slot = 1
        for index, item in enumerate(self.items):
            place = slot + index
            self.preview_grid.addWidget(self._preview_card(index, item), place // columns, place % columns)
        self.preview_grid.setColumnStretch(columns, 1)

    def _aadhaar_preview_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("previewCard")
        card.setMinimumWidth(220)
        card.setMaximumWidth(340)
        layout = QVBoxLayout(card)
        picture = QLabel()
        picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        picture.setMinimumHeight(220)
        picture.setPixmap(bgr_to_pixmap(self.aadhaar_page, 480))
        layout.addWidget(picture)
        layout.addWidget(QLabel("Aadhaar one page"))
        layout.addWidget(QLabel("Front on top, back on the bottom. Not exported yet."))
        maximize = QPushButton("Maximize")
        maximize.clicked.connect(lambda: self._show_maximized(-1))
        layout.addWidget(maximize)
        return card

    def _preview_card(self, index: int, item: BatchItem) -> QWidget:
        card = QFrame()
        card.setObjectName("previewCard")
        card.setMinimumWidth(220)
        card.setMaximumWidth(340)
        layout = QVBoxLayout(card)
        image = None
        if item.result is not None and item.result.processed_bgr is not None:
            image = item.result.processed_bgr
        elif item.page.image_bgr is not None:
            image = item.page.image_bgr
        picture = QLabel()
        picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        picture.setMinimumHeight(180)
        if image is not None:
            picture.setPixmap(bgr_to_pixmap(image, 360))
        else:
            picture.setText("No preview")
        layout.addWidget(picture)
        result = item.result
        document_type = result.document_type if result else DocumentType.UNKNOWN
        status = result.status.value if result else "not processed"
        layout.addWidget(QLabel(item.page.source_path.name))
        layout.addWidget(QLabel(f"Page {item.page.page_index + 1} · {display_name(document_type, self.profiles)} · {status}"))
        if result is not None and result.photo_bgr is not None:
            layout.addWidget(QLabel("Passport photo is ready"))
        if result is not None and result.processed_bgr is not None:
            maximize = QPushButton("Maximize")
            maximize.clicked.connect(lambda _checked=False, row=index: self._show_maximized(row))
            layout.addWidget(maximize)
        open_button = QPushButton("Edit this page")
        open_button.clicked.connect(lambda _checked=False, row=index: self._open_for_edit(row))
        layout.addWidget(open_button)
        return card

    def _preview_sequence(self) -> list[int]:
        """Aadhaar first, then each page that already has a processed image."""

        sequence: list[int] = []
        if self.aadhaar_page is not None:
            sequence.append(-1)
        for index, item in enumerate(self.items):
            if item.result is not None and item.result.processed_bgr is not None:
                sequence.append(index)
        return sequence

    def _show_maximized(self, index: int) -> None:
        """Replace the preview grid with one large page. The window stays the same."""

        if not hasattr(self, "preview_stack"):
            return
        image, caption = self._maximized_content(index)
        if image is None:
            self._close_preview()
            return
        self._preview_focus = index
        self.preview_caption.setText(caption)
        self.preview_fit.set_source(bgr_to_pixmap(image, 2400))
        sequence = self._preview_sequence()
        position = sequence.index(index) if index in sequence else -1
        self.preview_prev.setEnabled(position > 0)
        self.preview_next.setEnabled(0 <= position < len(sequence) - 1)
        self.preview_edit.setEnabled(index >= 0)
        self.preview_stack.setCurrentIndex(1)

    def _maximized_content(self, index: int):
        if index == -1:
            if self.aadhaar_page is None:
                return None, ""
            return self.aadhaar_page, "Aadhaar one page. Front on top, back on the bottom."
        if not 0 <= index < len(self.items):
            return None, ""
        item = self.items[index]
        result = item.result
        if result is None or result.processed_bgr is None:
            return None, ""
        caption = (
            f"{item.page.source_path.name} · Page {item.page.page_index + 1} · "
            f"{display_name(result.document_type, self.profiles)} · {result.status.value}"
        )
        return result.processed_bgr, caption

    def _step_preview(self, delta: int) -> None:
        sequence = self._preview_sequence()
        if self._preview_focus not in sequence:
            return
        nxt = sequence.index(self._preview_focus) + delta
        if 0 <= nxt < len(sequence):
            self._show_maximized(sequence[nxt])

    def _close_preview(self) -> None:
        self._preview_focus = None
        if hasattr(self, "preview_stack"):
            self.preview_stack.setCurrentIndex(0)
        self._fill_preview_all()

    def _edit_maximized(self) -> None:
        if self._preview_focus is None or self._preview_focus < 0:
            return
        self._open_for_edit(self._preview_focus)

    def _open_for_edit(self, row: int) -> None:
        if not 0 <= row < len(self.items):
            return
        self.tabs.setCurrentIndex(0)
        self.table.selectRow(row)
        self._selected = row
        self._show_item(self.items[row])

    def _choose_files(self) -> None:
        chosen, _filter = QFileDialog.getOpenFileNames(
            self,
            "Scans",
            "",
            "Documents (*.jpg *.jpeg *.png *.webp *.pdf)",
        )
        if chosen:
            self._start_scan([Path(path) for path in chosen], replace=False)

    def dropEvent(self, event) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        self._start_scan(paths, replace=False)

    def _start_scan(self, paths: list[Path], replace: bool) -> None:
        """Count files in the background. Pixels are opened only for the batch on screen."""

        if not paths:
            return
        self._run_id += 1
        self._pending_scan = None
        self.progress.setRange(0, 0)
        self.status_label.setText("Looking through the files…")
        worker = ScanWorker(paths, self._run_id)
        worker.progress.connect(self._scan_progress)
        worker.finished_scan.connect(self._scan_ready)
        worker.failed.connect(self._worker_failed)
        self._scan_replace = replace
        self._start_worker(worker)

    def _scan_progress(self, run_id: int, looked: int, accepted: int, skipped: int) -> None:
        if run_id != self._run_id:
            return
        self.status_label.setText(
            f"Looking through the files… {looked} checked, {accepted} can be opened, {skipped} skipped."
        )

    def _scan_ready(self, run_id: int, result: ScanResult) -> None:
        if run_id != self._run_id:
            return
        self._pending_scan = (self._scan_replace, result)

    def _apply_scan(self, replace: bool, result: ScanResult) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        if replace:
            self._entries = [CatalogEntry(path) for path in result.accepted]
            self._skipped_result = result
            self._batch_index = 0
            self._continuation_placed = 0
            if not self._entries:
                self._release_items()
                self._refresh_table()
                self._update_batch_controls()
                self.status_label.setText(self._intake_message("No JPG, PNG, WEBP, or PDF files were found."))
                return
            self._load_current_batch()
            return
        before = len(self._entries)
        self._entries.extend(CatalogEntry(path) for path in result.accepted)
        self._skipped_result = ScanResult(
            [],
            list(self._skipped_result.skipped) + list(result.skipped),
            self._skipped_result.processed_skipped + result.processed_skipped,
        )
        if self.folder is None and result.accepted:
            self.folder = result.accepted[0].parent
        if not result.accepted:
            self._update_batch_controls()
            self.status_label.setText(self._intake_message("No new JPG, PNG, WEBP, or PDF files were found."))
            return
        start, end = batch_bounds(len(self._entries), self._batch_index)
        newcomers = [entry for index, entry in enumerate(self._entries) if start <= index < end and index >= before]
        if not self.items:
            self._batch_index = 0
            self._load_current_batch()
            return
        if newcomers:
            self._load_entries(newcomers)
            return
        first = before // BATCH_SIZE + 1
        self._update_batch_controls()
        self.status_label.setText(
            self._intake_message(
                f"Added {len(result.accepted)} file(s). They start in batch {first}. "
                "Use Next batch when this batch is done."
            )
        )

    def _load_current_batch(self) -> None:
        self._release_items()
        self._selected = -1
        self._refresh_table()
        self._fill_preview_all()
        self._continuation_placed = 0
        start, end = batch_bounds(len(self._entries), self._batch_index)
        self._load_entries(self._entries[start:end])

    def _load_entries(self, entries: list[CatalogEntry]) -> None:
        self._update_batch_controls()
        if not entries:
            self.status_label.setText(self._intake_message("This batch is empty."))
            return
        self._run_id += 1
        self.progress.setMaximum(len(entries))
        self.progress.setValue(0)
        jobs = [(entry.path, entry.page_start) for entry in entries]
        worker = LoadWorker(jobs, self._global_settings().max_working_edge, self._run_id, page_limit=PAGE_LIMIT)
        worker.loaded.connect(self._page_loaded)
        worker.file_done.connect(self._file_opened)
        worker.continued.connect(self._page_continued)
        worker.failed.connect(self._worker_failed)
        worker.finished_ok.connect(self._load_finished)
        self._start_worker(worker)

    def _file_opened(self, run_id: int, done: int, total: int) -> None:
        if run_id != self._run_id:
            return
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(done)
        count = max(1, batch_count(len(self._entries)))
        self.status_label.setText(
            f"Opening batch {self._batch_index + 1} of {count} · file {done} of {total}."
            + self._skip_suffix()
        )

    def _page_continued(self, run_id: int, path_str: str, next_page: int) -> None:
        if run_id != self._run_id:
            return
        self._entries, self._continuation_placed = insert_continuation(
            self._entries,
            self._batch_index,
            Path(path_str),
            next_page,
            self._continuation_placed,
        )
        self._update_batch_controls()

    def _load_finished(self, run_id: int) -> None:
        if run_id != self._run_id:
            return
        self._refresh_table()
        if self.tabs.tabText(self.tabs.currentIndex()) == "Preview all":
            self._fill_preview_all()
        self._update_batch_controls()
        extra = " A long PDF continues in the next batch." if self._continuation_placed else ""
        self.status_label.setText(self._intake_message(batch_status(len(self._entries), self._batch_index) + extra))

    def _shift_batch(self, delta: int) -> None:
        if self._worker is not None:
            return
        new_index = self._batch_index + delta
        if new_index < 0 or new_index >= batch_count(len(self._entries)):
            return
        if self._batch_has_unexported_work() and not self._confirm_leave_batch():
            return
        self._batch_index = new_index
        self._load_current_batch()

    def _batch_has_unexported_work(self) -> bool:
        return any(
            item.result is not None
            and item.keep
            and not item.result.exported
            and item.result.status in {ValidationStatus.OK, ValidationStatus.REVIEW}
            for item in self.items
        )

    def _confirm_leave_batch(self) -> bool:
        answer = QMessageBox.question(
            self,
            "Leave this batch",
            "This batch is still on screen. Leaving it drops these pages from the list. "
            "Export first if you need the files. The original scans stay on disk.",
        )
        return answer == QMessageBox.StandardButton.Yes

    def _show_skipped(self) -> None:
        QMessageBox.information(self, "Skipped files", describe_skips(self._skipped_result))

    def _intake_message(self, text: str) -> str:
        return text + self._skip_suffix()

    def _skip_suffix(self) -> str:
        skipped = len(self._skipped_result.skipped)
        processed = self._skipped_result.processed_skipped
        parts = []
        if skipped:
            parts.append(f"{skipped} skipped")
        if processed:
            parts.append(f"{processed} left in Processed")
        if not parts:
            return ""
        return " " + ", ".join(parts) + ". Use Skipped files for the list."

    def _release_items(self) -> None:
        """Drop pixel arrays before the list is thrown away so a big batch can be freed."""

        for item in self.items:
            item.page.image_bgr = None
            result = item.result
            if result is None:
                continue
            result.original_bgr = None
            result.oriented_bgr = None
            result.processed_bgr = None
            result.photo_bgr = None
            result.photo_source_bgr = None
        self.items.clear()

    def _update_batch_controls(self) -> None:
        if not hasattr(self, "batch_label"):
            return
        total = len(self._entries)
        count = batch_count(total)
        if total == 0:
            self.batch_label.setText(
                "Open a folder. Files open in batches of 20 so a large folder does not load all at once."
            )
        else:
            self.batch_label.setText(batch_status(total, self._batch_index))
        busy = self._worker is not None
        self.prev_batch.setEnabled(not busy and self._batch_index > 0)
        self.next_batch.setEnabled(not busy and self._batch_index + 1 < count)
        self.skipped_button.setEnabled(
            bool(self._skipped_result.skipped) or self._skipped_result.processed_skipped > 0
        )

    def _page_loaded(self, run_id: int, page: LoadedPage) -> None:
        if run_id != self._run_id:
            return
        try:
            removed_key = (str(page.source_path.resolve()), page.page_index)
        except OSError:
            removed_key = (str(page.source_path), page.page_index)
        if removed_key in self._removed:
            return
        item = BatchItem(page=page, settings=self._global_settings())
        if page.error:
            item.result = PageResult(
                source_path=page.source_path,
                page_index=page.page_index,
                sha256=page.sha256,
                status=ValidationStatus.ERROR,
                errors=[page.error],
                needs_type_review=False,
            )
        self.items.append(item)
        row = len(self.items) - 1
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.items))
        self._refresh_row(row)
        self.table.blockSignals(False)

    def _process(self, only_selected: bool) -> None:
        if self._worker is not None:
            return
        jobs = []
        indexes = [self._selected] if only_selected else range(len(self.items))
        for index in indexes:
            if index < 0 or index >= len(self.items):
                continue
            item = self.items[index]
            if not item.keep:
                continue
            self._apply_shared(item)
            jobs.append((index, item.page, item.settings, item.locked_type))
        if not jobs:
            self.status_label.setText("Nothing is selected to process.")
            return
        self._run_id += 1
        self.progress.setMaximum(len(jobs))
        self.progress.setValue(0)
        worker = ProcessWorker(jobs, self.profiles, self._run_id)
        worker.progressed.connect(self._on_progress)
        worker.item_ready.connect(self._item_ready)
        worker.duplicates_ready.connect(self._duplicates_ready)
        worker.failed.connect(self._worker_failed)
        self._start_worker(worker)

    def _item_ready(self, run_id: int, index: int, result: PageResult) -> None:
        if run_id != self._run_id or index >= len(self.items):
            return
        item = self.items[index]
        result.photo_edits = item.photo_edits
        if result.photo_source_bgr is not None:
            result.photo_bgr = render_photo(result.photo_source_bgr, item.photo_edits, item.settings)
        item.result = result
        self._refresh_row(index)
        if index == self._selected:
            self._show_item(item)
        self._mark_aadhaar_order()
        self._fill_preview_all()

    def _duplicates_ready(self, run_id: int, groups) -> None:
        if run_id != self._run_id:
            return
        self._refresh_table()
        from DocFLowAuto.duplicates import mark_duplicates

        groups = mark_duplicates([item.result for item in self.items if item.result is not None])
        if not groups:
            self.status_label.setText("Processing finished.")
            return
        lines = [group.note for group in groups]
        answer = QMessageBox.question(
            self,
            "Duplicates",
            "These look like duplicates. The suggested copy stays checked. "
            "Uncheck a row if you do not want it exported. Nothing is deleted.\n\n" + "\n".join(lines),
        )
        if answer == QMessageBox.StandardButton.Yes:
            keepers = {group.suggested_keep_id for group in groups}
            for item in self.items:
                if item.result and item.result.duplicate_group and item.result.item_id not in keepers:
                    item.keep = False
            self._refresh_table()
        self.status_label.setText("Processing finished. Review the duplicate rows before export.")

    def _export(self) -> None:
        if self._worker is not None or self.folder is None:
            self.status_label.setText("Open a folder and process it before exporting.")
            return
        chosen = [item for item in self.items if item.keep and item.result is not None]
        if not chosen:
            self.status_label.setText("Process the batch before exporting.")
            return
        pending = [item for item in chosen if item.result.status == ValidationStatus.PENDING]
        if pending:
            self.status_label.setText("Process every kept page before exporting.")
            return
        needs_review = [
            item
            for item in chosen
            if item.result.needs_type_review or item.result.status == ValidationStatus.REVIEW
        ]
        if needs_review:
            answer = QMessageBox.question(
                self,
                "Review before export",
                f"{len(needs_review)} page(s) still need a look. Export the kept pages anyway?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        output = self.folder / "Processed"
        settings = self._global_settings()
        self._run_id += 1
        worker = ExportWorker([item.result for item in chosen], output, settings, self.profiles, self._run_id)
        worker.finished_ok.connect(self._export_done)
        worker.failed.connect(self._worker_failed)
        self.status_label.setText("Exporting…")
        self._start_worker(worker)

    def _export_done(self, run_id: int, records, paths) -> None:
        if run_id != self._run_id:
            return
        by_id = {}
        exported = [item.result for item in self.items if item.keep and item.result is not None]
        for item_result, record in zip(exported, records):
            by_id[item_result.item_id] = record
        for item in self.items:
            if item.result and item.result.item_id in by_id:
                record = by_id[item.result.item_id]
                item.result.status = ValidationStatus(record.validation_status)
        self._refresh_table()
        errors = sum(1 for record in records if record.validation_status == "error")
        photo_entries = [
            entry
            for record in records
            for entry in record.outputs
            if entry.get("kind") == "photo"
        ]
        if photo_entries:
            written = ", ".join(
                f"{Path(str(entry['path'])).name} {entry['bytes']:,} bytes" for entry in photo_entries
            )
            photo_note = f"Saved {written}."
        else:
            reasons = []
            for item in self.items:
                if not item.keep or item.result is None:
                    continue
                result = item.result
                wanted = result.photo_bgr is not None or result.document_type in {
                    DocumentType.ST_DECLARATION,
                    DocumentType.PASSPORT_PHOTO,
                }
                if not wanted:
                    continue
                reasons.extend(result.errors or ["The passport photo was not written."])
            photo_note = reasons[0] if reasons else ""
        if 0 <= self._selected < len(self.items):
            self._show_item(self.items[self._selected])
        combined = self._show_combined_aadhaar()
        self.status_label.setText(
            f"Export finished in {self.folder / 'Processed'}. {combined} {photo_note} Errors: {errors}."
        )

    def _show_combined_aadhaar(self) -> str:
        """Show the saved front-and-back page. The two source rows stay separate."""

        if not self.one_page_on:
            return ""
        if self.aadhaar_page is not None:
            self._display_aadhaar_page()
        if self.folder is None:
            return "Aadhaar one page is ready in Preview all."
        jpg = self.folder / "Processed" / "JPGs" / "Aadhaar_front_and_back.jpg"
        pdf = self.folder / "Processed" / "PDFs" / "Aadhaar_front_and_back.pdf"
        if jpg.is_file():
            pixmap = QPixmap(str(jpg))
            if not pixmap.isNull():
                self.photo_canvas.set_image(pixmap, (pixmap.width(), pixmap.height()))
                self.photo_canvas.set_rect(None)
            return f"One Aadhaar page saved: {jpg}."
        if pdf.is_file():
            return f"One Aadhaar page saved: {pdf}."
        return "The two images were not combined. Keep exactly two rows, then export again."

    def _selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        self._selected = rows[0].row() if rows else -1
        if 0 <= self._selected < len(self.items):
            self._show_item(self.items[self._selected])

    def _photo_size_text(self, result: PageResult) -> str:
        """Byte size of the passport JPEG the next export will write."""

        settings = self._global_settings()
        height, width = result.photo_bgr.shape[:2]
        fitted = fit_jpeg(
            result.photo_bgr,
            settings.photo_max_bytes,
            settings.min_photo_quality,
            min(settings.photo_min_short_side, 64),
        )
        if fitted is None:
            return f"{width} × {height} · over {settings.photo_max_bytes:,} bytes"
        return f"{fitted.width} × {fitted.height} · {len(fitted.data):,} bytes"

    def _show_item(self, item: BatchItem) -> None:
        self._building = True
        result = item.result
        source = result.oriented_bgr if result and result.oriented_bgr is not None else item.page.image_bgr
        if source is not None:
            self.corner_canvas.set_image(bgr_to_pixmap(source), (source.shape[1], source.shape[0]))
            # A previous automatic crop stays out of this marker. The box starts
            # on the whole picture. Dragging it is what saves a manual crop.
            # Process, without that drag, still uses the automatic page crop.
            if item.settings.manual_corners:
                corners = item.settings.manual_corners
            else:
                height, width = source.shape[:2]
                corners = (
                    (0.0, 0.0),
                    (float(width - 1), 0.0),
                    (float(width - 1), float(height - 1)),
                    (0.0, float(height - 1)),
                )
            self.corner_canvas.set_corners(corners)
        else:
            self.corner_canvas.set_image(QPixmap(), (1, 1))
            self.corner_canvas.set_corners(None)
        processed = result.processed_bgr if result else None
        if processed is not None:
            self.photo_canvas.set_image(bgr_to_pixmap(processed), (processed.shape[1], processed.shape[0]))
            if item.settings.manual_photo_rect:
                rect = item.settings.manual_photo_rect
            else:
                rect = (0, 0, int(processed.shape[1]), int(processed.shape[0]))
            self.photo_canvas.set_rect(rect)
        else:
            self.photo_canvas.set_image(QPixmap(), (1, 1))
            self.photo_canvas.set_rect(None)
        if result and result.photo_bgr is not None:
            pixmap = bgr_to_pixmap(result.photo_bgr, 240)
            self.photo_label.setPixmap(pixmap)
            note = "Ready to export" if result.photo_export_allowed else "Preview only — confirm the crop"
            self.photo_label.setToolTip(note)
            self.photo_size.setText(self._photo_size_text(result))
        else:
            self.photo_label.setPixmap(QPixmap())
            self.photo_label.setText("No passport photograph on this page")
            self.photo_size.setText("")
        self.grayscale.setChecked(item.settings.grayscale)
        self.extract_photo.setChecked(
            not item.settings.suppress_photo and (item.settings.extract_photo or _type_extracts(item, self.profiles))
        )
        self._load_picture_controls()
        self._building = False

    def _corners_edited(self, corners) -> None:
        item = self._current()
        if item is None:
            return
        item.settings.manual_corners = tuple((float(x), float(y)) for x, y in corners)
        item.settings.manual_photo_rect = None
        item.settings.auto_perspective = False
        self.status_label.setText("Corners saved. Reprocess the selected page to apply them.")

    def _rect_edited(self, rect) -> None:
        item = self._current()
        if item is None:
            return
        item.settings.manual_photo_rect = tuple(int(value) for value in rect)
        item.settings.extract_photo = True
        self.status_label.setText("Photograph crop saved. Reprocess the selected page to apply it.")

    def _rotate(self, direction: int) -> None:
        item = self._current()
        if item is None:
            return
        if self._editing_photo():
            self._store_picture()
            item.photo_edits.turns = (item.photo_edits.turns + direction) % 4
            self._refresh_photo_preview()
            return
        self._store_picture()
        item.settings.clockwise_turns = (item.settings.clockwise_turns + direction) % 4
        item.settings.manual_corners = None
        item.settings.manual_photo_rect = None
        self._process(only_selected=True)

    def _flip(self, horizontal: bool) -> None:
        item = self._current()
        if item is None:
            return
        self._store_picture()
        edits = item.photo_edits if self._editing_photo() else item.settings.picture
        if horizontal:
            edits.flip_horizontal = not edits.flip_horizontal
        else:
            edits.flip_vertical = not edits.flip_vertical
        if self._editing_photo():
            self._refresh_photo_preview()
            return
        self._process(only_selected=True)

    def _editing_photo(self) -> bool:
        return hasattr(self, "picture_target") and self.picture_target.currentData() == "photo"

    def _edits_for(self, item: BatchItem, target: str | None = None) -> PictureEdits:
        chosen = target or ("photo" if self._editing_photo() else "page")
        if chosen == "photo":
            return item.photo_edits
        return item.settings.picture

    def _store_picture(self, target: str | None = None) -> None:
        if self._building or not hasattr(self, "crop_left"):
            return
        item = self._current()
        if item is None:
            return
        chosen = target or ("photo" if self._editing_photo() else "page")
        edits = self._edits_for(item, chosen)
        edits.color_amount = self.color_amount.value()
        edits.hue = self.hue.value()
        edits.saturation = self.saturation.value()
        edits.crop_left = self.crop_left.value()
        edits.crop_right = self.crop_right.value()
        edits.crop_top = self.crop_top.value()
        edits.crop_bottom = self.crop_bottom.value()
        edits.resize_mode = self.resize_mode.currentData()
        edits.percent = self.resize_percent.value()
        edits.width = self.custom_width.value()
        edits.height = self.custom_height.value()
        edits.lock_aspect = self.lock_aspect.isChecked()
        if chosen == "photo":
            edits.brightness = self.brightness.value()
            edits.contrast = self.contrast.value()
            if item.result is not None:
                item.result.photo_edits = item.photo_edits
        else:
            edits.brightness = 0
            edits.contrast = 0
            item.settings.brightness = self.brightness.value()
            item.settings.contrast = self.contrast.value()

    def _load_picture_controls(self) -> None:
        item = self._current()
        if item is None or not hasattr(self, "crop_left"):
            return
        edits = self._edits_for(item)
        self._building = True
        if self._editing_photo():
            self.brightness.setValue(edits.brightness)
            self.contrast.setValue(edits.contrast)
        else:
            self.brightness.setValue(item.settings.brightness)
            self.contrast.setValue(item.settings.contrast)
        self.color_amount.setValue(edits.color_amount)
        self.hue.setValue(edits.hue)
        self.saturation.setValue(edits.saturation)
        self.crop_left.setValue(edits.crop_left)
        self.crop_right.setValue(edits.crop_right)
        self.crop_top.setValue(edits.crop_top)
        self.crop_bottom.setValue(edits.crop_bottom)
        mode_index = max(0, self.resize_mode.findData(edits.resize_mode))
        self.resize_mode.setCurrentIndex(mode_index)
        self.resize_percent.setValue(edits.percent)
        self.custom_width.setValue(edits.width or self.custom_width.value())
        self.custom_height.setValue(edits.height or self.custom_height.value())
        self.lock_aspect.setChecked(edits.lock_aspect)
        self.original_size.setText(self._original_size_text(item))
        self._resize_mode_changed()
        self._building = False

    def _original_size_text(self, item: BatchItem) -> str:
        image = None
        if self._editing_photo() and item.result is not None and item.result.photo_source_bgr is not None:
            image = item.result.photo_source_bgr
        elif item.result is not None and item.result.processed_bgr is not None:
            image = item.result.processed_bgr
        else:
            image = item.page.image_bgr
        if image is None:
            return "Original size appears after processing."
        height, width = image.shape[:2]
        return f"Original {width} × {height} px"

    def _picture_changed(self) -> None:
        if self._building:
            return
        self._store_picture()
        if self._editing_photo():
            self._refresh_photo_preview()
        else:
            self.status_label.setText("Picture settings saved. Press Apply picture to update this page.")

    def _apply_picture(self) -> None:
        self._store_picture()
        if self._editing_photo():
            self._refresh_photo_preview()
            return
        self._process(only_selected=True)

    def _refresh_photo_preview(self) -> None:
        item = self._current()
        if item is None or item.result is None:
            self.status_label.setText("Process the page before editing the passport photo.")
            return
        result = item.result
        source = result.photo_source_bgr if result.photo_source_bgr is not None else result.photo_bgr
        if source is None:
            self.status_label.setText(
                "No passport photograph yet. Draw the rectangle, or tick Look for a passport photograph, then reprocess."
            )
            return
        result.photo_edits = item.photo_edits
        tuned = replace(
            item.settings,
            photo_width=self.photo_width.value(),
            photo_height=self.photo_height.value(),
            photo_max_bytes=self.photo_limit.value(),
        )
        result.photo_bgr = render_photo(source, item.photo_edits, tuned)
        result.photo_export_allowed = True
        pixmap = bgr_to_pixmap(result.photo_bgr, 240)
        self.photo_label.setPixmap(pixmap)
        self.photo_label.setToolTip("Ready to export")
        self.photo_size.setText(self._photo_size_text(result))
        self.original_size.setText(self._original_size_text(item))
        self.status_label.setText("Passport photo updated. The size under the photo is the file that will be saved.")

    def _target_changed(self) -> None:
        if self._building:
            return
        previous = self._active_target
        self._store_picture(previous)
        self._active_target = self.picture_target.currentData()
        self._load_picture_controls()

    def _resize_mode_changed(self) -> None:
        if not hasattr(self, "resize_mode"):
            return
        mode = self.resize_mode.currentData()
        self.resize_percent.setEnabled(mode == "percent")
        custom = mode == "pixels"
        self.custom_width.setEnabled(custom)
        self.custom_height.setEnabled(custom)
        self.lock_aspect.setEnabled(custom)
        if not self._building:
            self._picture_changed()

    def _width_edited(self, value: int) -> None:
        if self._building or not self.lock_aspect.isChecked() or not self.custom_width.isEnabled():
            return
        item = self._current()
        aspect = 35 / 45
        if item is not None and not self._editing_photo():
            image = item.result.processed_bgr if item.result is not None else item.page.image_bgr
            if image is not None and image.shape[0] > 0:
                aspect = image.shape[1] / float(image.shape[0])
        elif self._editing_photo():
            aspect = 35 / 45
        self._building = True
        self.custom_height.setValue(max(16, int(round(value / aspect))))
        self._building = False

    def _document_type_of(self, item: BatchItem) -> DocumentType | None:
        if item.locked_type is not None:
            return item.locked_type
        if item.result is not None:
            return item.result.document_type
        return None

    def _aadhaar_row_indexes(self) -> list[int]:
        return [
            index
            for index, item in enumerate(self.items)
            if item.keep and self._document_type_of(item) == DocumentType.AADHAAR
        ]

    def _page_image(self, index: int):
        result = self.items[index].result
        if result is None or result.processed_bgr is None:
            return None
        return result.processed_bgr

    def _aadhaar_pair_indexes(self) -> list[int]:
        """Two processed Aadhaar rows, or the only two kept processed rows."""

        typed = [index for index in self._aadhaar_row_indexes() if self._page_image(index) is not None]
        if len(typed) == 2:
            return typed
        kept = [
            index
            for index, item in enumerate(self.items)
            if item.keep and self._page_image(index) is not None
        ]
        if len(kept) == 2:
            return kept
        return []

    def _preview_aadhaar_page(self) -> None:
        indexes = self._aadhaar_pair_indexes()
        if len(indexes) != 2:
            self.status_label.setText(
                "Process the pages first, then keep exactly two images. "
                "The upper row is the front and the lower row is the back."
            )
            return
        front = self._page_image(indexes[0])
        back = self._page_image(indexes[1])
        self.one_page_on = True
        self.aadhaar_page = stack_front_back(front, back)
        self._mark_aadhaar_order()
        self._display_aadhaar_page()
        preview_index = next(
            (index for index in range(self.tabs.count()) if self.tabs.tabText(index) == "Preview all"),
            1,
        )
        self.tabs.setCurrentIndex(preview_index)
        self._fill_preview_all()
        self.status_label.setText(
            "Aadhaar one page is in Preview all. Front is on top. Export writes this page. "
            "Click the button again after you edit either side."
        )

    def _display_aadhaar_page(self) -> None:
        if self.aadhaar_page is None:
            return
        height, width = self.aadhaar_page.shape[:2]
        self.photo_canvas.set_image(bgr_to_pixmap(self.aadhaar_page), (width, height))
        self.photo_canvas.set_rect(None)

    def _separate_aadhaar_pages(self) -> None:
        self.one_page_on = False
        self.aadhaar_page = None
        for item in self.items:
            if item.result is not None:
                item.result.pair_order = 0
        self._fill_preview_all()
        self.status_label.setText("Aadhaar pages will export as separate files.")

    def _mark_aadhaar_order(self) -> None:
        if not self.one_page_on:
            for item in self.items:
                if item.result is not None:
                    item.result.pair_order = 0
            self._sync_aadhaar_buttons()
            return
        pair = self._aadhaar_pair_indexes()
        for item in self.items:
            if item.result is not None:
                item.result.pair_order = 0
        for order, index in enumerate(pair, start=1):
            item = self.items[index]
            item.locked_type = DocumentType.AADHAAR
            if item.result is not None:
                item.result.document_type = DocumentType.AADHAAR
                item.result.needs_type_review = False
                item.result.type_source = "manual"
                item.result.pair_order = order
            self.table.blockSignals(True)
            self._refresh_row(index)
            self.table.blockSignals(False)
        self._sync_aadhaar_buttons()

    def _sync_aadhaar_buttons(self) -> None:
        if not hasattr(self, "swap_aadhaar"):
            return
        self.swap_aadhaar.setEnabled(len(self._aadhaar_pair_indexes()) == 2)

    def _swap_aadhaar(self) -> None:
        indexes = self._aadhaar_pair_indexes()
        if len(indexes) != 2:
            self.status_label.setText("Swap needs exactly two kept rows.")
            return
        first, second = indexes
        self.items[first], self.items[second] = self.items[second], self.items[first]
        self._selected = first
        self._refresh_table()
        self.table.selectRow(first)
        self._mark_aadhaar_order()
        if self.one_page_on:
            self._preview_aadhaar_page()
            return
        self.status_label.setText("Swapped the Aadhaar rows. The upper row is now the front.")

    def _reset_crop(self) -> None:
        item = self._current()
        if item is None:
            return
        item.settings.manual_corners = None
        item.settings.manual_photo_rect = None
        item.settings.auto_perspective = True
        self._process(only_selected=True)

    def _personal_changed(self) -> None:
        if self._building:
            return
        item = self._current()
        if item is None:
            return
        checked = self.extract_photo.isChecked()
        item.settings.grayscale = self.grayscale.isChecked()
        item.settings.extract_photo = checked
        item.settings.suppress_photo = not checked
        self._apply_shared(item)

    def _apply_shared(self, item: BatchItem) -> None:
        shared = self._global_settings()
        item.settings = replace(
            item.settings,
            auto_perspective=self.auto_crop.isChecked() and item.settings.manual_corners is None,
            auto_rotate=self.auto_rotate.isChecked(),
            remove_margins=self.remove_margins.isChecked(),
            enhance=self.enhance.isChecked(),
            use_ocr=self.use_ocr.isChecked(),
            export_jpg=shared.export_jpg,
            jpeg_max_bytes=shared.jpeg_max_bytes,
            pdf_max_bytes=shared.pdf_max_bytes,
            photo_max_bytes=shared.photo_max_bytes,
            photo_width=shared.photo_width,
            photo_height=shared.photo_height,
            page_grouping=shared.page_grouping,
        )

    def _global_settings(self) -> ProcessSettings:
        base, _profiles = load_app_config()
        if not hasattr(self, "jpeg_limit"):
            return base
        return replace(
            base,
            jpeg_max_bytes=self.jpeg_limit.value(),
            pdf_max_bytes=self.pdf_limit.value(),
            photo_max_bytes=self.photo_limit.value(),
            photo_width=self.photo_width.value(),
            photo_height=self.photo_height.value(),
            export_jpg=self.export_jpg.isChecked(),
            page_grouping=self.grouping.currentData(),
            use_ocr=self.use_ocr.isChecked(),
            auto_perspective=self.auto_crop.isChecked(),
            auto_rotate=self.auto_rotate.isChecked(),
            remove_margins=self.remove_margins.isChecked(),
            enhance=self.enhance.isChecked(),
            compress_target=self.compress_target.currentData() if hasattr(self, "compress_target") else "document",
            stack_aadhaar=self.one_page_on,
        )

    def _refresh_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.items))
        for index in range(len(self.items)):
            self._refresh_row(index)
        self.table.blockSignals(False)

    def _refresh_row(self, index: int) -> None:
        item = self.items[index]
        result = item.result
        keep = QTableWidgetItem()
        keep.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        keep.setCheckState(Qt.CheckState.Checked if item.keep else Qt.CheckState.Unchecked)
        self.table.setItem(index, 0, keep)
        self.table.setItem(index, 1, QTableWidgetItem(item.page.source_path.name))
        self.table.setItem(index, 2, QTableWidgetItem(str(item.page.page_index + 1)))
        combo = QComboBox()
        for document_type in DocumentType:
            combo.addItem(display_name(document_type, self.profiles), document_type)
        current = result.document_type if result else DocumentType.UNKNOWN
        combo.blockSignals(True)
        combo.setCurrentIndex(max(0, combo.findData(current)))
        combo.blockSignals(False)
        combo.currentIndexChanged.connect(lambda _i, row=index, box=combo: self._type_changed(row, box))
        self.table.setCellWidget(index, 3, combo)
        status = result.status.value if result else "pending"
        self.table.setItem(index, 4, QTableWidgetItem(status))
        notes = ""
        if result:
            notes = "; ".join((result.errors + result.review_reasons + result.warnings)[:3])
        self.table.setItem(index, 5, QTableWidgetItem(notes))

    def _keep_changed(self, table_item: QTableWidgetItem) -> None:
        if table_item.column() != 0:
            return
        row = table_item.row()
        if 0 <= row < len(self.items):
            self.items[row].keep = table_item.checkState() == Qt.CheckState.Checked
            self._mark_aadhaar_order()

    def _set_keep_all(self, keep: bool) -> None:
        """Check or clear every Keep box. The rows stay in the list."""

        for item in self.items:
            item.keep = keep
        self._refresh_table()
        self._mark_aadhaar_order()
        if keep:
            self.status_label.setText("Every row in this batch is checked. Export will include them.")
        else:
            self.status_label.setText(
                "Every Keep box in this batch is cleared. Export will skip these rows. The files stay in the list."
            )

    def _type_changed(self, row: int, combo: QComboBox) -> None:
        if row >= len(self.items):
            return
        chosen = combo.currentData()
        item = self.items[row]
        item.locked_type = chosen
        if item.result:
            item.result.document_type = chosen
            item.result.needs_type_review = False
            item.result.type_source = "manual"
        profile = self.profiles.get(chosen)
        if profile is not None:
            item.settings.extract_photo = profile.extracts_photo
            item.settings.suppress_photo = False
        needs_photo = chosen in {DocumentType.ST_DECLARATION, DocumentType.PASSPORT_PHOTO} or bool(
            profile and profile.extracts_photo
        )
        if needs_photo:
            self._selected = row
            self.table.selectRow(row)
            self.status_label.setText("Looking for the passport photograph on this page.")
            self._process(only_selected=True)
            return
        self.status_label.setText("Type set by hand.")

    def _remove_selected(self) -> None:
        if not 0 <= self._selected < len(self.items):
            return
        page = self.items[self._selected].page
        try:
            removed_key = (str(page.source_path.resolve()), page.page_index)
        except OSError:
            removed_key = (str(page.source_path), page.page_index)
        self._removed.add(removed_key)
        del self.items[self._selected]
        self._selected = -1
        self._refresh_table()
        self._fill_preview_all()

    def _open_output(self) -> None:
        if self.folder is None:
            return
        target = self.folder / "Processed"
        target.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(target)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            os.system(f'open "{target}"')
        else:
            os.system(f'xdg-open "{target}"')

    def _current(self) -> BatchItem | None:
        if 0 <= self._selected < len(self.items):
            return self.items[self._selected]
        return None

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setMaximum(total)
        self.progress.setValue(done)

    def _worker_failed(self, message: str) -> None:
        self.status_label.setText(message)

    def _start_worker(self, worker) -> None:
        previous = self._worker
        if previous is not None and previous is not worker:
            previous.requestInterruption()
            previous.wait(1500)
        self._worker = worker
        self._set_actions_enabled(False)
        self._update_batch_controls()
        worker.finished.connect(self._worker_finished)
        worker.start()

    def _worker_finished(self) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self._set_actions_enabled(True)
        pending = self._pending_scan
        self._pending_scan = None
        if pending is not None:
            self._apply_scan(pending[0], pending[1])
            return
        self._update_batch_controls()

    def _set_actions_enabled(self, enabled: bool) -> None:
        if hasattr(self, "process_button"):
            self.process_button.setEnabled(enabled)
        if hasattr(self, "export_button"):
            self.export_button.setEnabled(enabled)
        for button in self._reprocess_buttons:
            button.setEnabled(enabled)

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            self._worker.requestInterruption()
            self._worker.wait(3000)
        event.accept()


def _type_extracts(item: BatchItem, profiles: dict[DocumentType, Profile]) -> bool:
    document_type = item.locked_type
    if document_type is None and item.result is not None:
        document_type = item.result.document_type
    profile = profiles.get(document_type) if document_type else None
    return bool(profile and profile.extracts_photo)


def run_app() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("DocFlow Auto")
    window = MainWindow()
    window.show()
    return app.exec()

