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


def test_select_all_and_remove_all_set_every_keep_box() -> None:
    from pathlib import Path

    import numpy as np

    from DocFLowAuto.gui.main_window import BatchItem
    from DocFLowAuto.models import LoadedPage, ProcessSettings

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    image = np.full((20, 20, 3), 255, np.uint8)
    window.items = [
        BatchItem(page=LoadedPage(Path("one.jpg"), 0, image, "a" * 64, None), settings=ProcessSettings(), keep=True),
        BatchItem(page=LoadedPage(Path("two.jpg"), 0, image, "b" * 64, None), settings=ProcessSettings(), keep=False),
    ]
    window._refresh_table()
    window._set_keep_all(True)
    assert [item.keep for item in window.items] == [True, True]
    assert window.table.item(1, 0).checkState().name == "Checked"
    window._set_keep_all(False)
    assert [item.keep for item in window.items] == [False, False]
    assert window.table.item(0, 0).checkState().name == "Unchecked"
    window.close()
    app.processEvents()


def test_preview_all_lists_every_page() -> None:
    from pathlib import Path

    import numpy as np

    from DocFLowAuto.gui.main_window import BatchItem
    from DocFLowAuto.models import LoadedPage, ProcessSettings

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    image = np.full((30, 20, 3), 80, np.uint8)
    window.items = [
        BatchItem(page=LoadedPage(Path("one.jpg"), 0, image, "a" * 64, None), settings=ProcessSettings()),
        BatchItem(page=LoadedPage(Path("two.jpg"), 0, image, "b" * 64, None), settings=ProcessSettings()),
    ]
    window.tabs.setCurrentIndex(1)
    app.processEvents()
    assert window.preview_grid.count() == 2
    window._open_for_edit(1)
    assert window.tabs.currentIndex() == 0
    assert window._selected == 1
    window.close()
    app.processEvents()


def test_aadhaar_one_page_previews_before_export() -> None:
    from pathlib import Path

    import numpy as np

    from DocFLowAuto.gui.main_window import BatchItem
    from DocFLowAuto.models import DocumentType, LoadedPage, PageResult, ProcessSettings, ValidationStatus

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    front = np.full((40, 20, 3), (0, 0, 255), np.uint8)
    back = np.full((40, 20, 3), (255, 0, 0), np.uint8)

    def item(name: str, image: np.ndarray) -> BatchItem:
        page = LoadedPage(Path(name), 0, image, "e" * 64, None)
        result = PageResult(
            source_path=page.source_path,
            processed_bgr=image,
            document_type=DocumentType.UNKNOWN,
            status=ValidationStatus.OK,
            needs_type_review=False,
        )
        return BatchItem(page=page, settings=ProcessSettings(), result=result)

    window.items = [item("front.jpg", front), item("back.jpg", back)]
    window._preview_aadhaar_page()
    assert window.one_page_on is True
    assert window.aadhaar_page is not None
    assert window.aadhaar_page.shape[0] > front.shape[0]
    assert window.tabs.tabText(window.tabs.currentIndex()) == "Preview all"
    assert window.preview_grid.count() == 3
    window.close()
    app.processEvents()


def test_window_opens_offscreen() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    assert window.windowTitle().startswith("DocFlow Auto")
    assert window.table.columnCount() == 6
    assert window.crop_left.minimum() == 0
    assert window.preview_aadhaar.text().startswith("Preview")
    assert window.compress_target.findData("web") >= 0
    assert window.tabs.count() == 4
    assert window.tabs.tabText(1) == "Preview all"
    assert window.tabs.tabText(2) == "Photo edit"
    assert window.tabs.tabText(3) == "WordArt"
    assert window.photo_tab.photo_zoom_label.text() == "Photo Zoom"
    assert window.photo_tab.canvas_zoom_label.text() == "Canvas Zoom"
    assert window.wordart_tab.canvas_zoom_label.text() == "Canvas Zoom"
    assert window.photo_canvas.minimumHeight() >= 400
    window.close()
    app.processEvents()
