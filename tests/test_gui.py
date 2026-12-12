"""The window can be constructed without a display. It is not driven here."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPixmap
from PySide6.QtWidgets import QApplication, QPushButton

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


def test_preview_maximize_opens_in_the_same_tab() -> None:
    from pathlib import Path

    import numpy as np

    from DocFLowAuto.gui.main_window import BatchItem
    from DocFLowAuto.models import LoadedPage, PageResult, ProcessSettings

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    window.resize(1000, 760)
    processed = np.full((420, 300, 3), (20, 80, 140), np.uint8)
    other = np.full((200, 160, 3), (180, 40, 40), np.uint8)
    raw = np.full((30, 30, 3), 10, np.uint8)

    def item(name: str, image, ready):
        page = LoadedPage(Path(name), 0, raw, "a" * 64, None)
        result = PageResult(source_path=page.source_path, processed_bgr=image) if ready else None
        return BatchItem(page=page, settings=ProcessSettings(), result=result)

    window.items = [item("first.jpg", processed, True), item("plain.jpg", None, False), item("second.jpg", other, True)]
    window.tabs.setCurrentIndex(1)
    app.processEvents()
    labels = [button.text() for button in window.preview_stack.findChildren(QPushButton)]
    assert labels.count("Maximize") == 2
    window._show_maximized(1)
    assert window.preview_stack.currentIndex() == 0
    window._show_maximized(0)
    app.processEvents()
    assert window.preview_stack.currentIndex() == 1
    assert window.tabs.currentIndex() == 1
    assert "first.jpg" in window.preview_caption.text()
    assert window.preview_fit.pixmap() is not None
    assert not window.preview_fit.pixmap().isNull()
    assert window.preview_prev.isEnabled() is False
    window.preview_next.click()
    assert window._preview_focus == 2
    assert "second.jpg" in window.preview_caption.text()
    window._close_preview()
    assert window.preview_stack.currentIndex() == 0
    window.close()
    app.processEvents()


def test_processed_page_starts_with_the_whole_picture() -> None:
    from pathlib import Path

    import numpy as np

    from DocFLowAuto.gui.main_window import BatchItem
    from DocFLowAuto.models import LoadedPage, PageResult, ProcessSettings

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    image = np.full((80, 60, 3), 255, np.uint8)
    page = LoadedPage(Path("scan.jpg"), 0, image, "e" * 64, None)
    result = PageResult(
        source_path=page.source_path,
        oriented_bgr=image,
        processed_bgr=image,
        corners=((8, 8), (50, 8), (50, 70), (8, 70)),
    )
    item = BatchItem(page=page, settings=ProcessSettings(), result=result)
    window._show_item(item)
    xs = [point.x() for point in window.corner_canvas._corners]
    ys = [point.y() for point in window.corner_canvas._corners]
    assert min(xs) == 0 and max(xs) == 59
    assert min(ys) == 0 and max(ys) == 79
    assert window.photo_canvas._rect.getRect() == (0, 0, 60, 80)
    assert item.settings.manual_corners is None
    item.settings.manual_corners = ((1.0, 2.0), (10.0, 2.0), (10.0, 12.0), (1.0, 12.0))
    window._show_item(item)
    assert window.corner_canvas._corners[0].x() == 1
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
    assert window.process_button.text() == "Process batch"
    assert window.reprocess_button.text() == "Reprocess selected"
    assert window.reprocess_stage.text() == "Reprocess selected"
    assert len(window._reprocess_buttons) == 3
    window.reprocess_button.click()
    assert window.status_label.text() == "Nothing is selected to process."
    assert window.next_batch.text() == "Next batch"
    assert "batches of 20" in window.batch_label.text()
    window.close()
    app.processEvents()


def test_edit_page_crop_has_eight_handles_and_slides_the_photo() -> None:
    """The batch editor uses the same crop gesture as Photo edit."""

    app = QApplication.instance() or QApplication([])
    from DocFLowAuto.gui.canvas import EditCanvas

    canvas = EditCanvas()
    canvas.mode = "rect"
    canvas.resize(500, 400)
    pixmap = QPixmap(400, 300)
    pixmap.fill(QColor("#ffffff"))
    canvas.set_image(pixmap, (400, 300))
    canvas.set_rect((40, 30, 120, 90))
    names = [name for name, _point in canvas._rect_handles()]
    assert names == ["nw", "n", "ne", "e", "se", "s", "sw", "w"]
    for name, point in canvas._rect_handles():
        assert canvas._hit_rect_handle(canvas._to_widget(point)) == name
    east = canvas._to_widget(next(point for name, point in canvas._rect_handles() if name == "e"))
    before = canvas._rect.normalized()
    _mouse(canvas, QEvent.Type.MouseButtonPress, east.x(), east.y())
    _mouse(canvas, QEvent.Type.MouseMove, east.x() + 30, east.y())
    _mouse(canvas, QEvent.Type.MouseButtonRelease, east.x() + 30, east.y())
    assert canvas._rect.width() == before.width() + 30
    assert canvas._rect.x() == before.x()
    anchor = canvas._to_widget(canvas._rect.topLeft())
    center = canvas._to_widget(canvas._rect.center())
    _mouse(canvas, QEvent.Type.MouseButtonPress, center.x(), center.y())
    _mouse(canvas, QEvent.Type.MouseMove, center.x() + 24, center.y() + 12)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, center.x() + 24, center.y() + 12)
    slid = canvas._to_widget(canvas._rect.topLeft())
    assert slid.x() == anchor.x()
    assert slid.y() == anchor.y()
    assert canvas._rect.x() == before.x() - 24

    canvas.mode = "corners"
    canvas.set_corners(((10, 10), (200, 10), (200, 150), (10, 150)))
    top = canvas._to_widget(QPointF(105, 10))
    assert canvas._hit_corner_handle(top) == "e0"
    _mouse(canvas, QEvent.Type.MouseButtonPress, top.x(), top.y())
    _mouse(canvas, QEvent.Type.MouseMove, top.x(), top.y() + 20)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, top.x(), top.y() + 20)
    assert canvas._corners[0].y() == 30
    assert canvas._corners[1].y() == 30
    assert canvas._corners[2].y() == 150
    app.processEvents()


def test_zoom_lens_shows_only_while_a_crop_handle_is_dragged() -> None:
    app = QApplication.instance() or QApplication([])
    from DocFLowAuto.gui.canvas import EditCanvas

    canvas = EditCanvas()
    canvas.mode = "rect"
    canvas.resize(500, 400)
    canvas.show()
    pixmap = QPixmap(400, 300)
    pixmap.fill(QColor("#c47a3a"))
    canvas.set_image(pixmap, (400, 300))
    canvas.set_rect((40, 30, 120, 90))
    assert canvas._lens_center() is None
    corner = canvas._to_widget(next(point for name, point in canvas._rect_handles() if name == "nw"))
    _mouse(canvas, QEvent.Type.MouseButtonPress, corner.x(), corner.y())
    canvas.grab()
    center = canvas._lens_center()
    assert center is not None
    box = canvas._lens_box(center)
    assert box.width() == 132
    assert canvas.rect().contains(box.toRect())
    assert not box.contains(center)
    saved = []
    canvas.rect_edited.connect(lambda rect: saved.append(rect))
    _mouse(canvas, QEvent.Type.MouseButtonRelease, corner.x(), corner.y())
    assert canvas._lens_center() is None
    assert saved == []
    middle = canvas._to_widget(canvas._rect.center())
    _mouse(canvas, QEvent.Type.MouseButtonPress, middle.x(), middle.y())
    assert canvas._lens_center() is None
    _mouse(canvas, QEvent.Type.MouseButtonRelease, middle.x(), middle.y())
    app.processEvents()


def _mouse(widget, kind, x: float, y: float) -> None:
    event = QMouseEvent(
        kind,
        QPointF(x, y),
        QPointF(x, y),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, event)
