"""Photo edit and WordArt. Geometry tests do not need a window; the canvas tests do."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from DocFLowAuto.editor.export_still import export_bgra, write_if_within
from DocFLowAuto.editor.geometry import (
    HANDLES,
    crop_handle,
    document_delta,
    full_frame,
    hit_handle,
    pan,
    resize_handle,
    screen_handle,
    set_aspect,
    set_frame_size,
    set_photo_zoom,
    set_source_bounds,
    source_bounds,
)
from DocFLowAuto.editor.io import load_raster, pdf_page_count, render_pdf_page
from DocFLowAuto.editor.render import render_frame, render_output
from DocFLowAuto.editor.state import History, Snapshot
from DocFLowAuto.editor.wordart import WordArtItem, handle_page_point, page_to_local, qimage_to_bgra, render_page
from DocFLowAuto.gui.photo_canvas import PhotoCanvas
from DocFLowAuto.gui.photo_tab import PhotoTab
from DocFLowAuto.gui.wordart_canvas import WordArtCanvas


def _app():
    return QApplication.instance() or QApplication([])


def _solid(width: int, height: int, bgr: tuple[int, int, int], alpha: int = 255) -> np.ndarray:
    image = np.zeros((height, width, 4), np.uint8)
    image[:, :] = (*bgr, alpha)
    return image


def test_all_eight_handles_track_canvas_zoom() -> None:
    for view_scale in (1.0, 2.5):
        edit = full_frame(200, 160)
        for handle in HANDLES:
            sx, sy = screen_handle(edit, handle, 10, 20, view_scale)
            assert hit_handle(edit, sx, sy, 10, 20, view_scale) == handle
            # A screen drag is divided by the view scale before the edge moves.
            screen_dx = 20 * view_scale if handle in {"e", "w", "ne", "nw", "se", "sw"} else 0
            screen_dy = 16 * view_scale if handle in {"n", "s", "ne", "nw", "se", "sw"} else 0
            dx, dy = document_delta(screen_dx, screen_dy, view_scale)
            moved = crop_handle(edit, handle, dx, dy)
            assert (moved.frame_w, moved.frame_h) != (edit.frame_w, edit.frame_h)


def test_canvas_drag_uses_document_pixels() -> None:
    _app()
    canvas = PhotoCanvas()
    canvas.resize(600, 400)
    canvas.set_source(_solid(120, 100, (0, 0, 255)))
    edit = full_frame(120, 100)
    canvas.set_edit(edit)
    canvas.set_view_scale(2)
    canvas.set_mode("crop")
    origin = canvas.frame_origin()
    sx, sy = screen_handle(edit, "e", origin.x(), origin.y(), 2)
    _mouse(canvas, QEvent.Type.MouseButtonPress, sx, sy)
    _mouse(canvas, QEvent.Type.MouseMove, sx + 20, sy)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, sx + 20, sy)
    # 20 screen pixels at 2x view is 10 document pixels.
    assert canvas.edit.frame_w == pytest.approx(130)
    assert canvas.edit.frame_h == pytest.approx(100)


def test_photo_zoom_changes_crop_and_canvas_zoom_does_not() -> None:
    image = _solid(100, 80, (0, 0, 0))
    image[:, :20, 2] = 255
    image[:, :20, 3] = 255
    edit = full_frame(100, 80)
    full = render_frame(image, edit)
    zoomed = set_photo_zoom(edit, 2)
    close = render_frame(image, zoomed)
    assert zoomed.frame_w == edit.frame_w
    assert full[40, 5, 2] > 200
    assert close[40, 5, 2] < 20
    snapshot = Snapshot(frame=edit)
    exported = render_output(image, snapshot, 100, 80)
    assert exported.shape[1] == 100
    assert exported.shape[0] == 80
    assert "view" not in render_output.__code__.co_varnames


def test_resize_keeps_the_source_window_and_crop_does_not() -> None:
    edit = full_frame(100, 80)
    resized = resize_handle(edit, "e", 40, 0)
    assert resized.frame_w == pytest.approx(140)
    assert source_bounds(resized) == pytest.approx(source_bounds(edit))
    cropped = crop_handle(edit, "e", -20, 0)
    assert cropped.frame_w == pytest.approx(80)
    assert source_bounds(cropped)[2] == pytest.approx(80)


def test_passport_preset_uses_the_configured_ratio() -> None:
    edit = set_aspect(full_frame(400, 200), "passport", 35, 45)
    assert edit.frame_w / edit.frame_h == pytest.approx(35 / 45)
    assert edit.lock_aspect is True
    square = set_aspect(full_frame(400, 200), "square")
    assert square.frame_w == pytest.approx(square.frame_h)


def test_numeric_size_stays_in_sync_with_the_frame() -> None:
    edit = pan(full_frame(200, 100), -10, 5)
    again = set_source_bounds(edit, *source_bounds(edit))
    assert again.frame_w == pytest.approx(edit.frame_w)
    assert again.offset_x == pytest.approx(edit.offset_x)
    sized = set_frame_size(edit, width=150)
    assert sized.frame_w == pytest.approx(150)
    assert source_bounds(sized) == pytest.approx(source_bounds(edit))


def test_undo_restores_crop_zoom_rotation_and_colour() -> None:
    start = Snapshot(frame=full_frame(120, 80))
    history = History(start)
    history.commit(start.with_frame(crop_handle(start.frame, "e", -20, 0)))
    history.commit(history.current.with_frame(set_photo_zoom(history.current.frame, 1.4)))
    history.commit(history.current.with_frame(resize_handle(history.current.frame, "s", 0, 15)))
    moved = history.current.with_frame(pan(history.current.frame, 4, -3))
    from dataclasses import replace

    history.commit(replace(moved, rotation=12, brightness=8, contrast=-4))
    restored = history.undo()
    assert restored.rotation == 0
    assert restored.brightness == 0
    redone = history.redo()
    assert redone.rotation == 12
    assert redone.brightness == 8
    while history.can_undo():
        history.undo()
    assert history.current.frame.frame_w == pytest.approx(120)
    assert history.current.frame.photo_zoom == pytest.approx(1)


def test_png_export_keeps_transparency_and_jpeg_states_its_size(tmp_path: Path) -> None:
    image = np.zeros((24, 24, 4), np.uint8)
    image[6:18, 6:18] = (0, 255, 0, 255)
    edit = full_frame(24, 24)
    snapshot = Snapshot(frame=edit)
    raster = render_output(image, snapshot, 24, 24)
    png = export_bgra(raster, "png", 0, keep_alpha=True)
    assert png.ok
    decoded = cv2.imdecode(np.frombuffer(png.data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded.shape[:2] == (24, 24)
    assert decoded[0, 0, 3] == 0
    assert decoded[12, 12, 3] == 255
    jpg = export_bgra(raster, "jpg", 200_000, background_bgr=(255, 255, 255))
    assert jpg.ok
    assert jpg.width == 24 and jpg.height == 24
    assert len(jpg.data) <= 200_000
    flat = cv2.imdecode(np.frombuffer(jpg.data, np.uint8), cv2.IMREAD_COLOR)
    assert flat.shape[:2] == (24, 24)
    assert flat[0, 0].min() > 250
    path = tmp_path / "out.jpg"
    ok, _message = write_if_within(path, jpg.data, 200_000)
    assert ok
    assert path.stat().st_size == len(jpg.data)


def test_export_explains_when_the_byte_limit_cannot_be_met(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (180, 160, 4), dtype=np.uint8)
    noise[:, :, 3] = 255
    result = export_bgra(noise, "jpg", 400, background_bgr=(255, 255, 255))
    assert result.ok is False
    assert "180" in result.message or "160" in result.message
    assert "400" in result.message
    path = tmp_path / "too-big.jpg"
    path.write_bytes(b"x" * 50)
    ok, message = write_if_within(path, b"x" * 800, 400)
    assert ok is False
    assert not path.exists()
    assert "removed" in message


def test_pdf_page_selection_reads_the_chosen_page(tmp_path: Path) -> None:
    document = pymupdf.open()
    first = document.new_page(width=120, height=80)
    first.draw_rect(pymupdf.Rect(0, 0, 120, 80), color=(1, 0, 0), fill=(1, 0, 0))
    second = document.new_page(width=120, height=80)
    second.draw_rect(pymupdf.Rect(0, 0, 120, 80), color=(0, 0, 1), fill=(0, 0, 1))
    path = tmp_path / "pages.pdf"
    document.save(path)
    document.close()
    original = path.read_bytes()
    assert pdf_page_count(path) == 2
    red = render_pdf_page(path, 0, max_edge=200)
    blue = render_pdf_page(path, 1, max_edge=200)
    assert red[8, 8, 2] > red[8, 8, 0]
    assert blue[8, 8, 0] > blue[8, 8, 2]
    assert path.read_bytes() == original


def test_png_load_keeps_alpha_and_does_not_touch_the_file(tmp_path: Path) -> None:
    image = np.zeros((8, 8, 4), np.uint8)
    image[2:6, 2:6, 1] = 255
    image[2:6, 2:6, 3] = 255
    path = tmp_path / "mark.png"
    assert cv2.imwrite(str(path), image)
    before = path.read_bytes()
    loaded, scaled = load_raster(path)
    assert scaled is False
    assert loaded[0, 0, 3] == 0
    assert loaded[4, 4, 3] == 255
    render_frame(loaded, full_frame(8, 8))
    assert path.read_bytes() == before
    assert np.array_equal(loaded, load_raster(path)[0])


def test_left_double_click_opens_size_and_position() -> None:
    _app()
    tab = PhotoTab()
    tab.resize(900, 700)
    tab.load_array(_solid(100, 80, (20, 40, 200)))
    tab.canvas.resize(500, 400)
    center = tab.canvas.rect().center()
    _mouse(tab.canvas, QEvent.Type.MouseButtonDblClick, center.x(), center.y())
    assert tab.size_panel.isVisible()
    assert tab.size_panel.windowTitle() == "Size & Position"


def test_panel_width_and_drag_stay_synchronized() -> None:
    _app()
    tab = PhotoTab()
    tab.load_array(_solid(100, 80, (20, 40, 200)))
    tab._open_size_panel()
    tab.size_panel.width.setValue(80)
    tab.size_panel.width.editingFinished.emit()
    assert tab.canvas.edit.frame_w == pytest.approx(80)
    assert tab.session.history.current.frame.frame_w == pytest.approx(80)
    before = tab.canvas.view_scale
    tab._set_canvas_zoom(2)
    assert tab.canvas.view_scale == pytest.approx(2)
    assert tab.canvas.edit.frame_w == pytest.approx(80)
    tab._set_canvas_zoom(before)
    tab.photo_slider.sliderPressed.emit()
    tab.photo_slider.setValue(150)
    tab.photo_slider.sliderReleased.emit()
    assert tab.canvas.edit.photo_zoom == pytest.approx(1.5)
    assert tab.canvas.edit.frame_w == pytest.approx(80)
    assert tab.size_panel.zoom.value() == pytest.approx(150)
    tab.undo_button.click()
    assert tab.canvas.edit.photo_zoom == pytest.approx(1)


def test_wordart_png_is_transparent_and_handles_follow_rotation() -> None:
    _app()
    item = WordArtItem(text="Hello", x=10, y=10, width=200, height=80, font_size=36, rotation=0)
    page = render_page([item], 240, 120, None)
    pixels = qimage_to_bgra(page)
    assert pixels[0, 0, 3] == 0
    assert pixels[:, :, 3].max() > 0
    turned = WordArtItem(text="Hello", x=0, y=0, width=100, height=40, rotation=90)
    page_x, page_y = handle_page_point(turned, "e")
    local_x, local_y = page_to_local(turned, page_x, page_y)
    assert local_x == pytest.approx(turned.width)
    assert local_y == pytest.approx(turned.height / 2)
    assert page_x != pytest.approx(turned.x + turned.width)
    encoded = export_bgra(pixels, "png", 0, keep_alpha=True)
    decoded = cv2.imdecode(np.frombuffer(encoded.data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded[0, 0, 3] == 0


def test_wordart_drag_respects_canvas_zoom() -> None:
    _app()
    canvas = WordArtCanvas()
    canvas.resize(900, 700)
    item = WordArtItem(text="Hi", x=40, y=40, width=180, height=80)
    canvas.set_board([item], 400, 300, None, 0)
    canvas.set_view_scale(2)
    origin = canvas.page_origin()
    sx = origin.x() + (item.x + 20) * 2
    sy = origin.y() + (item.y + 20) * 2
    _mouse(canvas, QEvent.Type.MouseButtonPress, sx, sy)
    _mouse(canvas, QEvent.Type.MouseMove, sx + 20, sy + 10)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, sx + 20, sy + 10)
    assert canvas.items[0].x == pytest.approx(50)
    assert canvas.items[0].y == pytest.approx(45)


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
