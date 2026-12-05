"""The window can be constructed without a display. It is not driven here."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from DocFLowAuto.gui.main_window import MainWindow


def test_passport_size_is_shown_under_the_photo() -> None:
    from pathlib import Path

    import numpy as np

    from DocFLowAuto.gui.main_window import BatchItem
    from DocFLowAuto.models import LoadedPage, PageResult, ProcessSettings

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    image = np.full((180, 140, 3), (30, 60, 200), np.uint8)
    page = LoadedPage(Path("portrait.jpg"), 0, image, "d" * 64, None)
    result = PageResult(source_path=page.source_path, photo_bgr=image, photo_export_allowed=True)
    window.items = [BatchItem(page=page, settings=ProcessSettings(), result=result)]
    window._selected = 0
    window._show_item(window.items[0])
    assert "bytes" in window.photo_size.text()
    assert "×" in window.photo_size.text()
    window.close()
    app.processEvents()


def test_window_opens_offscreen() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    assert window.windowTitle().startswith("DocFlow Auto")
    assert window.table.columnCount() == 6
    assert window.crop_left.minimum() == 0
    assert window.stack_aadhaar.text().startswith("Aadhaar")
    assert window.compress_target.findData("web") >= 0
    window.close()
    app.processEvents()
