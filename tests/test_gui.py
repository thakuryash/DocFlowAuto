"""The window can be constructed without a display. It is not driven here."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from DocFLowAuto.gui.main_window import MainWindow


def test_window_opens_offscreen() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    assert window.windowTitle().startswith("DocFlow Auto")
    assert window.table.columnCount() == 6
    window.close()
    app.processEvents()
