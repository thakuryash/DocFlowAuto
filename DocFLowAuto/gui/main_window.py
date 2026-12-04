"""DocFlow Auto window. It calls the pipeline; it does not reimplement it."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from DocFLowAuto import __version__
from DocFLowAuto.compress import fit_jpeg
from DocFLowAuto.config import Profile, display_name, load_app_config
from DocFLowAuto.files import iter_input_files
from DocFLowAuto.gui.canvas import EditCanvas
from DocFLowAuto.gui.images import bgr_to_pixmap
from DocFLowAuto.gui.workers import ExportWorker, LoadWorker, ProcessWorker
from DocFLowAuto.models import (
    DocumentType,
    LoadedPage,
    PageResult,
    ProcessSettings,
    ValidationStatus,
)
from DocFLowAuto.ocr import ocr_status


@dataclass
class BatchItem:
    page: LoadedPage
    settings: ProcessSettings
    locked_type: DocumentType | None = None
    result: PageResult | None = None
    keep: bool = True


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"DocFlow Auto {__version__}")
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        defaults, self.profiles = load_app_config()
        self.items: list[BatchItem] = []
        self.folder: Path | None = None
        self._run_id = 0
        self._worker: LoadWorker | ProcessWorker | ExportWorker | None = None
        self._selected = -1
        self._building = False
        self._build(defaults)
        self._apply_style()

    def _build(self, defaults: ProcessSettings) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.addLayout(self._toolbar())
        splitter = QSplitter()
        splitter.addWidget(self._table_panel())
        splitter.addWidget(self._preview_panel(defaults))
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, stretch=1)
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
        self.process_button = QPushButton("Process all")
        self.process_button.clicked.connect(lambda: self._process(only_selected=False))
        self.export_button = QPushButton("Export")
        self.export_button.clicked.connect(self._export)
        output_button = QPushButton("Open output folder")
        output_button.clicked.connect(self._open_output)
        for button in (open_button, new_button, add_button, self.process_button, self.export_button, output_button):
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
        remove = QPushButton("Remove from batch")
        remove.clicked.connect(self._remove_selected)
        layout.addWidget(remove)
        return panel

    def _preview_panel(self, defaults: ProcessSettings) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        views = QSplitter()
        self.corner_canvas = EditCanvas()
        self.corner_canvas.mode = "corners"
        self.corner_canvas.corners_edited.connect(self._corners_edited)
        self.photo_canvas = EditCanvas()
        self.photo_canvas.mode = "rect"
        self.photo_canvas.rect_edited.connect(self._rect_edited)
        views.addWidget(self._labeled("Page corners", self.corner_canvas))
        views.addWidget(self._labeled("Processed page and photograph crop", self.photo_canvas))
        layout.addWidget(views, stretch=1)
        self.photo_label = QLabel("Passport photo")
        self.photo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo_label.setMinimumHeight(120)
        self.photo_size = QLabel("")
        self.photo_size.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.photo_label)
        layout.addWidget(self.photo_size)
        layout.addWidget(self._controls(defaults))
        return panel

    def _controls(self, defaults: ProcessSettings) -> QWidget:
        box = QGroupBox("Adjustments")
        outer = QVBoxLayout(box)
        outer.setContentsMargins(12, 20, 12, 12)
        outer.setSpacing(8)
        rotate_row = QHBoxLayout()
        rotate_row.setSpacing(8)
        left = QPushButton("Rotate left")
        right = QPushButton("Rotate right")
        reset = QPushButton("Use automatic crop")
        left.clicked.connect(lambda: self._rotate(-1))
        right.clicked.connect(lambda: self._rotate(1))
        reset.clicked.connect(self._reset_crop)
        for button in (left, right, reset):
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            rotate_row.addWidget(button)
        rotate_row.addStretch(1)
        outer.addLayout(rotate_row)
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
        self.brightness = self._slider(-40, 40)
        self.contrast = self._slider(-40, 40)
        self.brightness.sliderReleased.connect(self._personal_changed)
        self.contrast.sliderReleased.connect(self._personal_changed)
        form.addRow("Brightness", self.brightness)
        form.addRow("Contrast", self.contrast)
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
        reprocess = QPushButton("Reprocess selected")
        reprocess.clicked.connect(lambda: self._process(only_selected=True))
        reprocess.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        reprocess_row = QHBoxLayout()
        reprocess_row.addWidget(reprocess)
        reprocess_row.addStretch(1)
        outer.addLayout(reprocess_row)
        return box

    def _labeled(self, title: str, widget: QWidget) -> QWidget:
        wrap = QWidget()
        layout = QVBoxLayout(wrap)
        layout.addWidget(QLabel(title))
        layout.addWidget(widget)
        return wrap

    def _slider(self, low: int, high: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(0)
        return slider

    def _bytes(self, value: int, low: int = 1000, high: int = 5_000_000) -> QSpinBox:
        box = QSpinBox()
        box.setRange(low, high)
        box.setValue(value)
        box.setSingleStep(1000)
        return box

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #f7f4ee; color: #1c2430; font-size: 13px; }
            QPushButton { background: #1f4b99; color: white; padding: 6px 12px; border: none; border-radius: 4px; }
            QPushButton:disabled { background: #9aa6b8; }
            QGroupBox {
                font-weight: 600;
                border: 1px solid #d9d2c5;
                border-radius: 4px;
                margin-top: 14px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                padding: 0 4px;
            }
            QTableWidget { background: white; }
            QProgressBar { border: 1px solid #d9d2c5; height: 14px; }
            QProgressBar::chunk { background: #1f4b99; }
            """
        )

    def _sync_ocr_label(self) -> None:
        self.statusBar().showMessage(ocr_status())

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        self._add_paths(paths)

    def _choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Folder of scans")
        if chosen:
            self._clear_batch()
            self.folder = Path(chosen)
            self._add_paths([self.folder])

    def _new_batch(self) -> None:
        self._clear_batch()
        self.status_label.setText(
            "Ready for the next folder. Exported files stay in the previous Processed folder."
        )

    def _clear_batch(self) -> None:
        """Drop the on-screen list. Originals and the Processed folder stay on disk."""

        self._run_id += 1
        self.items.clear()
        self._selected = -1
        self.folder = None
        self._refresh_table()
        self.corner_canvas.set_image(QPixmap(), (1, 1))
        self.corner_canvas.set_corners(None)
        self.photo_canvas.set_image(QPixmap(), (1, 1))
        self.photo_canvas.set_rect(None)
        self.photo_label.setPixmap(QPixmap())
        self.photo_label.setText("No passport photograph on this page")
        self.photo_size.setText("")
        self.progress.setValue(0)

    def _choose_files(self) -> None:
        chosen, _filter = QFileDialog.getOpenFileNames(
            self,
            "Scans",
            "",
            "Documents (*.jpg *.jpeg *.png *.webp *.pdf)",
        )
        if chosen:
            self._add_paths([Path(path) for path in chosen])

    def _add_paths(self, paths: list[Path]) -> None:
        files = iter_input_files(paths)
        if not files:
            self.status_label.setText("No JPG, PNG, WEBP, or PDF files were found.")
            return
        if self.folder is None:
            self.folder = files[0].parent
        self._run_id += 1
        worker = LoadWorker(files, self._global_settings().max_working_edge, self._run_id)
        worker.loaded.connect(self._page_loaded)
        worker.failed.connect(self._worker_failed)
        worker.finished_ok.connect(lambda: self.status_label.setText(f"{len(self.items)} page(s) in the batch."))
        self._start_worker(worker)

    def _page_loaded(self, run_id: int, page: LoadedPage) -> None:
        if run_id != self._run_id:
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
        self._refresh_table()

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
        self.items[index].result = result
        self._refresh_row(index)
        if index == self._selected:
            self._show_item(self.items[index])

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
        self.status_label.setText(
            f"Export finished in {self.folder / 'Processed'}. {photo_note} Errors: {errors}."
        )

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
            corners = result.corners if result else None
            if corners is None:
                height, width = source.shape[:2]
                pad_x, pad_y = width * 0.08, height * 0.08
                corners = (
                    (pad_x, pad_y),
                    (width - pad_x, pad_y),
                    (width - pad_x, height - pad_y),
                    (pad_x, height - pad_y),
                )
            self.corner_canvas.set_corners(corners)
        else:
            self.corner_canvas.set_image(QPixmap(), (1, 1))
            self.corner_canvas.set_corners(None)
        processed = result.processed_bgr if result else None
        if processed is not None:
            self.photo_canvas.set_image(bgr_to_pixmap(processed), (processed.shape[1], processed.shape[0]))
            self.photo_canvas.set_rect(result.photo_rect if result else None)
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
        self.brightness.setValue(item.settings.brightness)
        self.contrast.setValue(item.settings.contrast)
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
        item.settings.clockwise_turns = (item.settings.clockwise_turns + direction) % 4
        item.settings.manual_corners = None
        item.settings.manual_photo_rect = None
        self._process(only_selected=True)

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
        item.settings.brightness = self.brightness.value()
        item.settings.contrast = self.contrast.value()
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
        del self.items[self._selected]
        self._selected = -1
        self._refresh_table()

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
        self._worker = worker
        self.process_button.setEnabled(False)
        self.export_button.setEnabled(False)
        worker.finished.connect(self._worker_finished)
        worker.start()

    def _worker_finished(self) -> None:
        self._worker = None
        self.process_button.setEnabled(True)
        self.export_button.setEnabled(True)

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

