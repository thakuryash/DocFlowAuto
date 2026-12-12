"""Synthetic pages only. Real customer scans are never stored in this tree."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from DocFLowAuto.compress import build_pdf, fit_jpeg
from DocFLowAuto.duplicates import mark_duplicates
from DocFLowAuto.enhance import enhance
from DocFLowAuto.export import export_batch, write_export_bytes
from DocFLowAuto.files import file_looks_signed
from DocFLowAuto.geometry import crop_content_bounds, find_document_quad, four_point_transform
from DocFLowAuto.loader import load_file
from DocFLowAuto.models import DocumentType, LoadedPage, PageResult, ProcessSettings, ValidationStatus
from DocFLowAuto.orient import choose_clockwise_turns, projection_clockwise_turns, rotate_clockwise
from DocFLowAuto.photo import extract_passport_photo
from DocFLowAuto.pipeline import prepare_image, process_page


def _lines(width: int, height: int) -> np.ndarray:
    image = np.full((height, width, 3), 245, np.uint8)
    for y in range(40, height - 40, 28):
        cv2.line(image, (36, y), (width - 36, y), (20, 20, 20), 2)
    cv2.rectangle(image, (36, 36), (width - 36, height - 36), (20, 20, 20), 3)
    return image


def _settings(**overrides) -> ProcessSettings:
    base = dict(use_ocr=False, enhance=False, auto_rotate=False, remove_margins=False, auto_perspective=False)
    base.update(overrides)
    return ProcessSettings(**base)


def test_sideways_page_is_turned(tmp_path: Path) -> None:
    upright = _lines(900, 500)
    sideways = rotate_clockwise(upright, 1)
    turns = projection_clockwise_turns(sideways)
    assert turns in {1, 3}
    restored = rotate_clockwise(sideways, turns)
    assert horizontal_score(restored) > horizontal_score(sideways)


def test_upright_page_is_not_flipped_by_a_weak_osd_guess() -> None:
    upright = _lines(900, 500)
    assert choose_clockwise_turns(upright, (2, 0.35)) == 0


def test_osd_breaks_a_sideways_tie() -> None:
    vertical = rotate_clockwise(_lines(900, 500), 1)
    assert choose_clockwise_turns(vertical, (3, 1.67)) == 3


def test_perspective_page_is_lifted_off_the_background() -> None:
    canvas = np.full((1000, 800, 3), 70, np.uint8)
    quad = np.array([[140, 120], [680, 90], [710, 900], [120, 860]], np.int32)
    cv2.fillConvexPoly(canvas, quad, (250, 250, 250))
    for offset in range(180, 820, 40):
        cv2.line(canvas, (180, offset), (640, offset - 20), (15, 15, 15), 2)
    found = find_document_quad(canvas)
    assert found is not None
    warped = four_point_transform(canvas, found)
    assert warped.shape[0] * warped.shape[1] < canvas.shape[0] * canvas.shape[1] * 0.85
    assert float(warped.mean()) > 160


def test_wide_white_margin_is_removed_and_a_normal_margin_is_kept() -> None:
    wide = np.full((1000, 800, 3), 255, np.uint8)
    cv2.rectangle(wide, (160, 200), (640, 800), (30, 30, 30), -1)
    cropped, did = crop_content_bounds(wide)
    assert did
    assert cropped.shape[0] < wide.shape[0] - 80
    assert cropped.shape[1] < wide.shape[1] - 80

    normal = _lines(800, 1000)
    kept, did_keep = crop_content_bounds(normal)
    assert kept.shape == normal.shape
    assert did_keep is False


def test_manual_photo_crop_is_the_printed_rectangle() -> None:
    page = np.full((800, 700, 3), 250, np.uint8)
    page[80:230, 500:620] = (40, 80, 140)
    extraction = extract_passport_photo(page, manual_rect=(500, 80, 120, 150))
    assert extraction.confident
    assert extraction.image is not None
    assert extraction.image.shape[0] == 150
    assert extraction.image.shape[1] == 120
    assert extraction.image.mean() < 180


def test_extracted_photo_exports_even_when_the_row_type_is_unset(tmp_path: Path) -> None:
    photo = np.full((160, 120, 3), (30, 80, 140), np.uint8)
    result = PageResult(
        source_path=tmp_path / "scan.png",
        sha256="f" * 64,
        processed_bgr=np.full((400, 300, 3), 240, np.uint8),
        photo_bgr=photo,
        photo_export_allowed=False,
        document_type=DocumentType.UNKNOWN,
        needs_type_review=False,
        status=ValidationStatus.OK,
    )
    output = tmp_path / "out"
    export_batch([result], output, _settings())
    written = output / "Photo" / "Passport_Photo.jpg"
    assert written.is_file()
    assert written.stat().st_size <= 10_000
    written.unlink()
    export_batch([result], output, _settings())
    assert written.is_file()


def test_reexport_replaces_passport_photo(tmp_path: Path) -> None:
    page = np.full((800, 700, 3), 248, np.uint8)
    page[80:230, 500:620] = (40, 80, 140)
    noisy = np.random.default_rng(4).integers(0, 255, (420, 320, 3), dtype=np.uint8)

    def _result(name: str, photo: np.ndarray) -> PageResult:
        return PageResult(
            source_path=tmp_path / name,
            sha256="e" * 64,
            processed_bgr=page,
            photo_bgr=photo,
            photo_export_allowed=True,
            document_type=DocumentType.ST_DECLARATION,
            needs_type_review=False,
            status=ValidationStatus.OK,
        )

    output = tmp_path / "out"
    first = _result("first.png", page[80:230, 500:620])
    first.photo_source_bgr = np.full((500, 400, 3), (20, 40, 180), np.uint8)
    export_batch([first], output, _settings(photo_width=350, photo_height=450, photo_min_short_side=110))
    second_settings = _settings(photo_width=80, photo_height=100, photo_min_short_side=110)
    export_batch([first], output, second_settings)
    written = sorted((output / "Photo").glob("Passport_Photo*.jpg"))
    assert [path.name for path in written] == ["Passport_Photo.jpg", "Passport_Photo_2.jpg"]
    assert all(path.stat().st_size <= 10_000 for path in written)
    first_image = cv2.imread(str(written[0]))
    second_image = cv2.imread(str(written[1]))
    assert second_image.shape[1] < first_image.shape[1]


def test_declaration_export_writes_passport_photo_without_a_prior_crop(tmp_path: Path) -> None:
    page = np.full((800, 700, 3), 248, np.uint8)
    cv2.rectangle(page, (40, 40), (660, 760), (20, 20, 20), 2)
    page[80:230, 500:620] = (40, 80, 140)
    result = PageResult(
        source_path=tmp_path / "form.png",
        sha256="d" * 64,
        processed_bgr=page,
        document_type=DocumentType.ST_DECLARATION,
        needs_type_review=False,
        status=ValidationStatus.OK,
    )
    records = export_batch([result], tmp_path / "out", _settings())
    written = list((tmp_path / "out" / "Photo").glob("Passport_Photo.jpg"))
    assert len(written) == 1
    assert written[0].stat().st_size <= 10_000
    assert any(item["kind"] == "photo" for item in records[0].outputs)


def test_aadhaar_face_is_not_extracted_unless_asked(tmp_path: Path) -> None:
    page = _lines(800, 1000)
    cv2.rectangle(page, (40, 700), (180, 900), (50, 60, 90), -1)
    loaded = LoadedPage(tmp_path / "aadhaar_card.png", 0, page, "a" * 64, None)
    result = process_page(loaded, _settings(), locked_type=DocumentType.AADHAAR)
    assert result.photo_bgr is None
    assert result.photo_export_allowed is False


def test_grayscale_does_not_touch_the_photograph(tmp_path: Path) -> None:
    page = np.full((800, 700, 3), 245, np.uint8)
    cv2.rectangle(page, (40, 40), (660, 760), (20, 20, 20), 2)
    page[80:230, 500:620] = (30, 40, 180)
    loaded = LoadedPage(tmp_path / "self_declaration.png", 0, page, "b" * 64, None)
    settings = _settings(grayscale=True, manual_photo_rect=(500, 80, 120, 150))
    result = process_page(loaded, settings, locked_type=DocumentType.ST_DECLARATION)
    assert result.photo_bgr is not None
    assert abs(int(result.photo_bgr[:, :, 2].mean()) - int(result.photo_bgr[:, :, 0].mean())) > 30
    processed = result.processed_bgr
    assert processed is not None
    assert np.allclose(processed[:, :, 0], processed[:, :, 1])


def test_exact_duplicate_is_suggested_and_originals_remain(tmp_path: Path) -> None:
    image = _lines(700, 500)
    first = tmp_path / "copy_a.png"
    second = tmp_path / "copy_b.png"
    cv2.imwrite(str(first), image)
    cv2.imwrite(str(second), image)
    pages = [load_file(path)[0] for path in (first, second)]
    results = [process_page(page, _settings(auto_rotate=True)) for page in pages]
    groups = mark_duplicates(results)
    assert len(groups) == 1
    assert groups[0].kind == "exact"
    assert sum(item.suggested_keep for item in results) == 1
    assert first.is_file() and second.is_file()


def test_invalid_file_is_an_error_and_is_not_exported(tmp_path: Path) -> None:
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"this is not a picture")
    page = load_file(bad)[0]
    result = process_page(page, _settings())
    assert result.status == ValidationStatus.ERROR
    records = export_batch([result], tmp_path / "Processed", _settings())
    assert records[0].validation_status == "error"
    assert records[0].outputs == []
    assert list((tmp_path / "Processed" / "PDFs").glob("*.pdf")) == []


def test_jpeg_and_photo_byte_limits() -> None:
    noisy = np.random.default_rng(1).integers(0, 255, (900, 700, 3), dtype=np.uint8)
    fitted = fit_jpeg(noisy, 200_000, 35, 480)
    assert fitted is not None
    assert len(fitted.data) <= 200_000
    photo = np.random.default_rng(2).integers(0, 255, (220, 180, 3), dtype=np.uint8)
    small = fit_jpeg(photo, 10_000, 25, 110)
    assert small is not None
    assert len(small.data) <= 10_000
    impossible = fit_jpeg(noisy, 400, 80, 480)
    assert impossible is None


def test_multipage_pdf_stays_under_the_limit() -> None:
    pages = [_lines(800, 1000), _lines(800, 1000)]
    built = build_pdf(pages, 1_000_000, 35, 480)
    assert built is not None
    assert len(built.data) <= 1_000_000
    document = pymupdf.open(stream=built.data, filetype="pdf")
    try:
        assert document.page_count == 2
    finally:
        document.close()


def test_module_grid_survives_enhancement() -> None:
    grid = np.full((240, 240, 3), 230, np.uint8)
    for row in range(0, 240, 16):
        for col in range(0, 240, 16):
            if (row // 16 + col // 16) % 2 == 0:
                grid[row + 2 : row + 14, col + 2 : col + 14] = 15
    result = enhance(grid)
    dark = result[4:12, 4:12].mean()
    light = result[4:12, 20:28].mean()
    assert dark < 80
    assert light > 160


def test_export_refuses_to_overwrite_a_source(tmp_path: Path) -> None:
    source = tmp_path / "scan.jpg"
    source.write_bytes(b"original-bytes")
    with pytest.raises(Exception):
        write_export_bytes(source, b"new", {source.resolve()}, 200_000)
    assert source.read_bytes() == b"original-bytes"


def test_signed_pdf_is_copied_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "packet.pdf"
    document = pymupdf.open()
    page = document.new_page(width=400, height=500)
    page.insert_text((72, 72), "synthetic packet")
    document.save(path)
    document.close()
    path.write_bytes(path.read_bytes() + b"\n% /Type /Sig /ByteRange [0 1 2 3]\n")
    original = path.read_bytes()
    assert file_looks_signed(path)
    loaded = load_file(path)[0]
    assert loaded.signed_pdf
    result = process_page(loaded, _settings())
    records = export_batch([result], tmp_path / "out", _settings())
    written = list((tmp_path / "out" / "PDFs").glob("*.pdf"))
    copied = [path for path in written if path.name != "ALLPDF.pdf"]
    assert len(copied) == 1
    assert copied[0].read_bytes() == original
    assert (tmp_path / "out" / "PDFs" / "ALLPDF.pdf").is_file()
    assert records[0].validation_status == "review"


def test_password_pdf_is_not_opened(tmp_path: Path) -> None:
    path = tmp_path / "locked.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner-secret")
    document.close()
    loaded = load_file(path)[0]
    assert loaded.error is not None
    assert "password" in loaded.error.lower()
    result = process_page(loaded, _settings())
    assert result.status == ValidationStatus.ERROR


def test_report_does_not_store_a_number_printed_on_the_page(tmp_path: Path) -> None:
    image = _lines(800, 600)
    cv2.putText(image, "999988887777", (80, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    path = tmp_path / "form.png"
    cv2.imwrite(str(path), image)
    loaded = load_file(path)[0]
    result = process_page(loaded, _settings(use_ocr=True, auto_rotate=True, auto_perspective=True))
    records = export_batch([result], tmp_path / "out", _settings())
    from DocFLowAuto.report import write_report as _write

    json_path, _csv = _write(tmp_path / "out", records)
    text = json_path.read_text(encoding="utf-8")
    assert "999988887777" not in text
    payload = json.loads(text)
    assert payload["items"][0]["source_filename"] == "form.png"
    assert "source_path" not in payload["items"][0]


def test_failed_compression_is_not_marked_successful(tmp_path: Path) -> None:
    image = np.random.default_rng(3).integers(0, 255, (900, 700, 3), dtype=np.uint8)
    loaded = LoadedPage(tmp_path / "noise.png", 0, image, "c" * 64, None)
    settings = _settings(jpeg_max_bytes=500, pdf_max_bytes=800, min_jpeg_quality=80, document_min_short_side=600)
    result = process_page(loaded, settings, locked_type=DocumentType.BONAFIDE)
    records = export_batch([result], tmp_path / "out", settings)
    assert records[0].validation_status == "error"
    assert records[0].outputs == []
    assert "successful" not in " ".join(records[0].warnings).lower()


def test_exif_orientation_is_applied(tmp_path: Path) -> None:
    from PIL import Image

    image = Image.new("RGB", (360, 80), (255, 255, 255))
    path = tmp_path / "turned.jpg"
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    loaded = load_file(path)[0]
    assert loaded.image_bgr is not None
    assert loaded.image_bgr.shape[0] > loaded.image_bgr.shape[1]


def test_core_import_does_not_load_qt() -> None:
    script = "import DocFLowAuto.pipeline, sys; raise SystemExit(0 if 'PySide6' not in sys.modules else 1)"
    completed = subprocess.run([sys.executable, "-c", script], check=False)
    assert completed.returncode == 0


def test_prepare_image_on_a_flat_page_keeps_the_lines() -> None:
    page = _lines(900, 700)
    prepared = prepare_image(page, _settings(auto_rotate=True, auto_perspective=True, remove_margins=True, enhance=True))
    assert prepared.image.size > 0
    assert prepared.image.mean() > 150


def horizontal_score(image: np.ndarray) -> float:
    from DocFLowAuto.orient import horizontal_line_score

    return horizontal_line_score(image)


def test_unknown_files_are_not_merged(tmp_path: Path) -> None:
    outputs = []
    items = []
    for name in ("one.png", "two.png"):
        image = _lines(700, 800)
        path = tmp_path / name
        cv2.imwrite(str(path), image)
        loaded = load_file(path)[0]
        items.append(process_page(loaded, _settings()))
    records = export_batch(items, tmp_path / "out", _settings(page_grouping="by_type"))
    names = sorted(path.name for path in (tmp_path / "out" / "PDFs").glob("*.pdf"))
    assert names == ["ALLPDF.pdf", "Unknown_one.pdf", "Unknown_two.pdf"]
    assert pymupdf.open(tmp_path / "out" / "PDFs" / "ALLPDF.pdf").page_count == 2
    assert all(record.validation_status in {"ok", "review"} for record in records)
    assert outputs == []
