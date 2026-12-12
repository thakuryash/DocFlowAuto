"""Picture edits and the two-sided Aadhaar page. Synthetic pixels only."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from DocFLowAuto.export import export_batch
from DocFLowAuto.models import DocumentType, PageResult, PictureEdits, ProcessSettings, ValidationStatus
from DocFLowAuto.picture import apply_picture, stack_front_back
from DocFLowAuto.pipeline import prepare_image


def test_crop_and_flip_use_the_pixels_already_in_the_image() -> None:
    image = np.zeros((40, 30, 3), np.uint8)
    image[:, 0] = (0, 0, 255)
    cropped = apply_picture(image, PictureEdits(crop_left=1))
    assert cropped.shape == (40, 29, 3)
    assert int(cropped[:, 0, 2].max()) == 0
    flipped = apply_picture(image, PictureEdits(flip_horizontal=True))
    assert int(flipped[:, -1, 2].min()) == 255


def test_resize_percent_and_custom_pixels() -> None:
    image = np.full((40, 20, 3), 10, np.uint8)
    half = apply_picture(image, PictureEdits(resize_mode="percent", percent=50))
    assert half.shape[1] == 10
    assert half.shape[0] == 20
    exact = apply_picture(image, PictureEdits(resize_mode="pixels", width=35, height=45))
    assert (exact.shape[1], exact.shape[0]) == (35, 45)


def test_unchanged_color_settings_keep_the_pixels() -> None:
    image = np.full((24, 16, 3), (20, 40, 60), np.uint8)
    edited = apply_picture(image, PictureEdits())
    assert edited is image


def test_page_crop_is_applied_with_the_other_picture_settings() -> None:
    settings = ProcessSettings(
        use_ocr=False,
        enhance=False,
        auto_rotate=False,
        remove_margins=False,
        auto_perspective=False,
    )
    settings.picture.crop_top = 15
    prepared = prepare_image(np.full((80, 60, 3), 255, np.uint8), settings)
    assert prepared.image.shape[0] == 65


def test_front_sits_above_the_back() -> None:
    front = np.full((20, 10, 3), (0, 0, 255), np.uint8)
    back = np.full((20, 10, 3), (255, 0, 0), np.uint8)
    stacked = stack_front_back(front, back, gap=4)
    assert stacked.shape[0] == 44
    assert int(stacked[0, 0, 2]) == 255
    assert int(stacked[-1, 0, 0]) == 255
    assert int(stacked[20, 0, 0]) == 255


def test_two_aadhaar_images_export_as_one_page(tmp_path: Path) -> None:
    front = np.full((180, 140, 3), (0, 0, 220), np.uint8)
    back = np.full((180, 140, 3), (220, 0, 0), np.uint8)
    pages = []
    for name, image, order in (("front.png", front, 1), ("back.png", back, 2)):
        pages.append(
            PageResult(
                source_path=tmp_path / name,
                sha256="a" * 64,
                processed_bgr=image,
                document_type=DocumentType.AADHAAR,
                needs_type_review=False,
                status=ValidationStatus.OK,
                pair_order=order,
            )
        )
    settings = ProcessSettings(
        use_ocr=False,
        export_jpg=True,
        stack_aadhaar=True,
        enhance=False,
        auto_rotate=False,
    )
    export_batch(pages, tmp_path / "out", settings)
    pdfs = list((tmp_path / "out" / "PDFs").glob("*.pdf"))
    assert sorted(path.name for path in pdfs) == ["ALLPDF.pdf", "Aadhaar_front_and_back.pdf"]
    document = pymupdf.open(tmp_path / "out" / "PDFs" / "Aadhaar_front_and_back.pdf")
    assert document.page_count == 1
    assert len(list((tmp_path / "out" / "JPGs").glob("*.jpg"))) == 1
    preview = document[0].get_pixmap(matrix=pymupdf.Matrix(0.4, 0.4))
    pixels = np.frombuffer(preview.samples, dtype=np.uint8).reshape(preview.height, preview.width, preview.n)
    assert int(pixels[2, 2, 0]) > int(pixels[-3, 2, 0])


def test_two_kept_unknown_images_become_one_aadhaar_page(tmp_path: Path) -> None:
    pages = []
    for name, color in (("WhatsApp1.jpg", (0, 0, 200)), ("WhatsApp2.jpg", (200, 0, 0))):
        pages.append(
            PageResult(
                source_path=tmp_path / name,
                sha256="c" * 64,
                processed_bgr=np.full((100, 80, 3), color, np.uint8),
                document_type=DocumentType.UNKNOWN,
                needs_type_review=True,
                status=ValidationStatus.REVIEW,
            )
        )
    settings = ProcessSettings(use_ocr=False, export_jpg=True, stack_aadhaar=True, page_grouping="per_file")
    output = tmp_path / "out"
    export_batch(pages, output, settings)
    export_batch(pages, output, settings)
    pdfs = list((output / "PDFs").glob("*.pdf"))
    jpgs = list((output / "JPGs").glob("*.jpg"))
    assert sorted(path.name for path in pdfs) == ["ALLPDF.pdf", "Aadhaar_front_and_back.pdf"]
    assert [path.name for path in jpgs] == ["Aadhaar_front_and_back.jpg"]
    assert pymupdf.open(pdfs[0]).page_count == 1


def test_extra_document_stays_out_of_the_aadhaar_page(tmp_path: Path) -> None:
    def page(name: str, document_type: DocumentType) -> PageResult:
        return PageResult(
            source_path=tmp_path / name,
            sha256="d" * 64,
            processed_bgr=np.full((90, 70, 3), 180, np.uint8),
            document_type=document_type,
            needs_type_review=False,
            status=ValidationStatus.OK,
        )

    export_batch(
        [
            page("front.png", DocumentType.AADHAAR),
            page("back.png", DocumentType.AADHAAR),
            page("bonafide.png", DocumentType.BONAFIDE),
        ],
        tmp_path / "out",
        ProcessSettings(use_ocr=False, export_jpg=False, stack_aadhaar=True),
    )
    names = sorted(path.name for path in (tmp_path / "out" / "PDFs").glob("*.pdf"))
    assert names == ["ALLPDF.pdf", "Aadhaar_front_and_back.pdf", "Bonafide.pdf"]
    assert pymupdf.open(tmp_path / "out" / "PDFs" / "ALLPDF.pdf").page_count == 2


def test_passport_edge_crop_is_what_gets_exported(tmp_path: Path) -> None:
    source = np.zeros((120, 80, 3), np.uint8)
    source[:, 40:] = (255, 0, 0)
    result = PageResult(
        source_path=tmp_path / "portrait.png",
        sha256="b" * 64,
        processed_bgr=source,
        photo_bgr=source,
        photo_source_bgr=source,
        photo_export_allowed=True,
        photo_edits=PictureEdits(crop_left=40, resize_mode="pixels", width=30, height=40),
        document_type=DocumentType.PASSPORT_PHOTO,
        needs_type_review=False,
        status=ValidationStatus.OK,
    )
    export_batch([result], tmp_path / "out", ProcessSettings(use_ocr=False, export_jpg=False))
    saved = cv2.imread(str(tmp_path / "out" / "Photo" / "Passport_Photo.jpg"))
    assert saved is not None
    assert saved.shape[1] <= 30
    assert int(saved[:, :, 0].mean()) > 200
