"""Measure an export before writing it.

The presets are editable. Saving stays on this dialog until the encoded file
fits, so a size that cannot be met is explained here instead of written.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from DocFLowAuto.editor.export_still import ExportPreset, ExportResult, same_file
from DocFLowAuto.gui.images import bgr_to_pixmap


class ExportDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        presets: list[ExportPreset],
        measure,
        source: Path | None,
        width: int,
        height: int,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.setModal(True)
        self.resize(520, 640)
        self._presets = presets
        self._measure = measure
        self._source = source
        self._result: ExportResult | None = None
        self._background = (255, 255, 255)

        self.format_box = QComboBox()
        self.format_box.addItem("JPG", "jpg")
        self.format_box.addItem("PNG", "png")
        self.format_box.addItem("PDF", "pdf")
        self.width_box = self._spin(width, 16, 8000)
        self.height_box = self._spin(height, 16, 8000)
        self.max_box = self._spin(200_000, 0, 20_000_000)
        self.max_box.setSingleStep(1000)
        self.keep_alpha = QCheckBox("Keep transparency (PNG)")
        self.keep_alpha.setChecked(True)
        self.background_button = QPushButton("JPG / PDF background")
        self.background_button.clicked.connect(self._pick_background)
        self._paint_background()

        form = QFormLayout()
        form.addRow("Format", self.format_box)
        form.addRow("Output width", self.width_box)
        form.addRow("Output height", self.height_box)
        form.addRow("Maximum bytes (0 = no limit)", self.max_box)
        form.addRow(self.keep_alpha)
        form.addRow(self.background_button)

        self.table = QTableWidget(len(presets), 5)
        self.table.setHorizontalHeaderLabels(["Name", "Format", "Max bytes", "Width", "Height"])
        for row, preset in enumerate(presets):
            self._set_row(row, preset)
        self.table.horizontalHeader().setStretchLastSection(True)
        use_preset = QPushButton("Use selected preset")
        use_preset.clicked.connect(self._use_preset)

        self.size_label = QLabel("Choose Measure to see the final size before saving.")
        self.size_label.setWordWrap(True)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(160)
        note = QLabel("Canvas zoom is not part of this file. Width and height are the exported pixels.")
        note.setWordWrap(True)

        measure_button = QPushButton("Measure")
        measure_button.clicked.connect(self.measure)
        save_button = QPushButton("Save")
        save_button.clicked.connect(self._save)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)
        actions = QHBoxLayout()
        actions.addWidget(measure_button)
        actions.addWidget(save_button)
        actions.addWidget(close_button)
        actions.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(QLabel("Presets — edit a cell, then use that row"))
        layout.addWidget(self.table)
        layout.addWidget(use_preset)
        layout.addWidget(note)
        layout.addWidget(self.size_label)
        layout.addWidget(self.preview, stretch=1)
        layout.addLayout(actions)

        for box in (self.format_box,):
            box.currentIndexChanged.connect(self._invalidate)
        for box in (self.width_box, self.height_box, self.max_box):
            box.valueChanged.connect(self._invalidate)
        self.keep_alpha.toggled.connect(self._invalidate)

    def edited_presets(self) -> list[ExportPreset]:
        presets: list[ExportPreset] = []
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0).text().strip() or "Preset"
            fmt = self.table.item(row, 1).text().strip().lower().replace("jpeg", "jpg")
            if fmt not in {"jpg", "png", "pdf"}:
                fmt = "jpg"
            presets.append(
                ExportPreset(
                    name=name,
                    fmt=fmt,
                    max_bytes=self._cell_int(row, 2, 200_000),
                    width=self._cell_int(row, 3, 0),
                    height=self._cell_int(row, 4, 0),
                )
            )
        return presets

    def measure(self) -> None:
        fmt = self.format_box.currentData()
        self._result = self._measure(
            fmt,
            self.width_box.value(),
            self.height_box.value(),
            self.max_box.value(),
            self._background,
            self.keep_alpha.isChecked(),
        )
        self.size_label.setText(self._result.message)
        if self.format_box.currentData() == "png" and self.keep_alpha.isChecked() and self._result.ok:
            self.size_label.setText(self._result.message + " PNG keeps transparency. The thumbnail below is on white.")
        self._show_preview(self._result)

    def _save(self) -> None:
        self.measure()
        if self._result is None or not self._result.ok or self._result.data is None:
            return
        fmt = self.format_box.currentData()
        suffix = ".jpg" if fmt == "jpg" else f".{fmt}"
        chosen, _filter = QFileDialog.getSaveFileName(self, "Save a copy", f"edited{suffix}", f"*{suffix}")
        if not chosen:
            return
        path = Path(chosen)
        if path.suffix.lower() not in {suffix, ".jpeg"} if fmt == "jpg" else path.suffix.lower() != suffix:
            path = path.with_suffix(suffix)
        if self._source is not None and same_file(path, self._source):
            self.size_label.setText("Choose a new file name. The original is left unchanged.")
            self._result = None
            return
        from DocFLowAuto.editor.export_still import write_if_within

        ok, message = write_if_within(path, self._result.data, self.max_box.value())
        self.size_label.setText(message)
        if ok:
            self.accept()

    def _use_preset(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            row = 0
        preset = self.edited_presets()[row]
        index = self.format_box.findData(preset.fmt)
        if index >= 0:
            self.format_box.setCurrentIndex(index)
        self.max_box.setValue(max(0, preset.max_bytes))
        if preset.width > 0:
            self.width_box.setValue(preset.width)
        if preset.height > 0:
            self.height_box.setValue(preset.height)
        self._invalidate()

    def _invalidate(self, *_args) -> None:
        self._result = None
        self.size_label.setText("Settings changed. Measure again before saving.")

    def _show_preview(self, result: ExportResult) -> None:
        if not result.ok or result.data is None:
            self.preview.clear()
            return
        image = result.preview
        if image is None and self.format_box.currentData() != "pdf":
            flag = cv2.IMREAD_UNCHANGED if self.format_box.currentData() == "png" else cv2.IMREAD_COLOR
            image = cv2.imdecode(np.frombuffer(result.data, np.uint8), flag)
        if image is None:
            self.preview.clear()
            return
        if image.ndim == 3 and image.shape[2] == 4:
            from DocFLowAuto.editor.export_still import composite_on

            image = composite_on(image, (255, 255, 255))
        self.preview.setPixmap(bgr_to_pixmap(image, max_edge=360))

    def _pick_background(self) -> None:
        from PySide6.QtWidgets import QColorDialog

        picked = QColorDialog.getColor(QColor(*self._background), self, "Background")
        if not picked.isValid():
            return
        self._background = (picked.blue(), picked.green(), picked.red())
        self._paint_background()
        self._invalidate()

    def _paint_background(self) -> None:
        red, green, blue = self._background[2], self._background[1], self._background[0]
        self.background_button.setStyleSheet(
            f"background: rgb({red}, {green}, {blue}); color: {'#1c2430' if red + green + blue > 380 else 'white'};"
        )

    def _set_row(self, row: int, preset: ExportPreset) -> None:
        values = [preset.name, preset.fmt, str(preset.max_bytes), str(preset.width), str(preset.height)]
        for column, value in enumerate(values):
            self.table.setItem(row, column, QTableWidgetItem(value))

    def _cell_int(self, row: int, column: int, default: int) -> int:
        try:
            return int(float(self.table.item(row, column).text().replace(",", "")))
        except (TypeError, ValueError, AttributeError):
            return default

    def _spin(self, value: int, low: int, high: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(low, high)
        box.setValue(int(value))
        return box
