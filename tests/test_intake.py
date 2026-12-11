"""Folder intake stays a list of names until one batch is opened."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pymupdf
import pytest
from PIL import Image
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from DocFLowAuto.files import (
    CatalogEntry,
    SkippedFile,
    batch_bounds,
    batch_count,
    batch_status,
    describe_skips,
    insert_continuation,
    scan_inputs,
)
from DocFLowAuto.gui.main_window import MainWindow
from DocFLowAuto.loader import load_document, load_file


def test_scan_lists_supported_files_and_reports_the_rest(tmp_path: Path) -> None:
    Image.new("RGB", (12, 8), "white").save(tmp_path / "a.png")
    (tmp_path / "notes.txt").write_text("not a scan")
    (tmp_path / "empty.png").write_bytes(b"")
    processed = tmp_path / "Processed"
    processed.mkdir()
    (processed / "done.jpg").write_bytes(b"already exported")
    seen: list[int] = []
    result = scan_inputs([tmp_path], on_progress=lambda looked, _accepted, _skipped: seen.append(looked) or True)
    assert [path.name for path in result.accepted] == ["a.png"]
    reasons = {item.name: item.reason for item in result.skipped}
    assert reasons["notes.txt"] == "not a JPG, PNG, WEBP, or PDF"
    assert reasons["empty.png"] == "empty"
    assert result.processed_skipped == 1
    text = describe_skips(result)
    assert "notes.txt" in text
    assert "Processed" in text
    assert seen[-1] >= 1


def test_batches_cover_the_folder_without_overlap() -> None:
    assert batch_count(0) == 0
    assert batch_count(20) == 1
    assert batch_count(21) == 2
    assert batch_bounds(45, 0) == (0, 20)
    assert batch_bounds(45, 2) == (40, 45)
    assert "Batch 1 of 3" in batch_status(45, 0)
    assert "files 41–45 of 45" in batch_status(45, 2)


def test_long_pdf_is_queued_once_for_the_next_batch() -> None:
    entries = [CatalogEntry(Path(f"f{index:02d}.png")) for index in range(25)]
    updated, placed = insert_continuation(entries, 0, Path("book.pdf"), 20, 0)
    assert placed == 1
    assert updated[20] == CatalogEntry(Path("book.pdf"), 20)
    again, placed_again = insert_continuation(updated, 0, Path("book.pdf"), 20, placed)
    assert again == updated
    assert placed_again == placed


def test_pdf_opens_a_page_slice(tmp_path: Path) -> None:
    path = tmp_path / "many.pdf"
    document = pymupdf.open()
    for _ in range(3):
        document.new_page()
    document.save(path)
    document.close()
    first = load_document(path, page_limit=2)
    assert [page.page_index for page in first.pages] == [0, 1]
    assert first.next_page == 2
    assert max(first.pages[0].image_bgr.shape[:2]) <= 2200
    rest = load_document(path, page_start=2, page_limit=2)
    assert [page.page_index for page in rest.pages] == [2]
    assert rest.next_page is None


def test_wide_photo_is_shrunk_while_decoding(tmp_path: Path) -> None:
    path = tmp_path / "wide.jpg"
    Image.new("RGB", (2400, 800), (20, 40, 60)).save(path, quality=85)
    page = load_file(path, max_edge=600)[0]
    assert page.image_bgr is not None
    assert max(page.image_bgr.shape[:2]) <= 600


def test_window_loads_one_batch_then_the_next(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    for index in range(25):
        Image.new("RGB", (16, 12), (index, 30, 90)).save(tmp_path / f"scan_{index:02d}.png")
    paths = sorted(tmp_path.glob("*.png"))
    window = MainWindow()
    window.folder = tmp_path
    window._entries = [CatalogEntry(path) for path in paths]
    window._skipped_result = type(window._skipped_result)(
        [],
        [SkippedFile("notes.txt", "not a JPG, PNG, WEBP, or PDF")],
        2,
    )
    window._load_current_batch()
    _wait(window, app)
    assert len(window.items) == 20
    assert window.table.rowCount() == 20
    assert "Batch 1 of 2" in window.batch_label.text()
    assert "2 left in Processed" in window.status_label.text()
    assert window.skipped_button.isEnabled()
    assert window.next_batch.isEnabled()
    assert not window.prev_batch.isEnabled()
    window._shift_batch(1)
    _wait(window, app)
    assert len(window.items) == 5
    assert "Batch 2 of 2" in window.batch_label.text()
    assert window.prev_batch.isEnabled()
    assert not window.next_batch.isEnabled()
    window.close()
    app.processEvents()


def _wait(window: MainWindow, app: QApplication) -> None:
    worker = window._worker
    if worker is None:
        return
    loop = QEventLoop()
    QTimer.singleShot(20000, loop.quit)
    worker.finished.connect(loop.quit)
    if not worker.isFinished():
        loop.exec()
    app.processEvents()
    if window._worker is not None:
        pytest.fail("the batch was still opening")
