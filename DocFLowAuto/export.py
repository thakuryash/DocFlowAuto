"""Write the Processed folder. Original paths are never opened for writing."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pymupdf

from DocFLowAuto.compress import build_pdf, fit_jpeg
from DocFLowAuto.config import Profile, default_profiles, display_name
from DocFLowAuto.errors import ExportError
from DocFLowAuto.files import safe_stem, sha256_file
from DocFLowAuto.models import DocumentType, ExportRecord, PageResult, ProcessSettings, ValidationStatus
from DocFLowAuto.photo import conform_photo, extract_passport_photo
from DocFLowAuto.picture import limit_long_edge, render_photo, stack_front_back


def unique_path(directory: Path, filename: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    for number in range(2, 5000):
        nxt = directory / f"{stem}_{number}{suffix}"
        if not nxt.exists():
            return nxt
    raise ExportError("Too many existing files with this name.")


def write_export_bytes(path: Path, data: bytes, sources: set[Path], max_bytes: int) -> int:
    """Write ``data`` only when it is not an original and it meets the limit."""

    resolved = path.resolve()
    if resolved in sources:
        raise ExportError("Refusing to overwrite an original file.")
    if path.suffix.lower() not in {".jpg", ".jpeg", ".pdf"}:
        raise ExportError("Unexpected export type.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    size = path.stat().st_size
    if size != len(data) or size > max_bytes:
        path.unlink(missing_ok=True)
        raise ExportError("The written file did not meet the size check.")
    return size


def export_batch(
    items: list[PageResult],
    output_dir: Path,
    settings: ProcessSettings,
    profiles: dict[DocumentType, Profile] | None = None,
) -> list[ExportRecord]:
    profiles = profiles or default_profiles()
    output_dir = Path(output_dir)
    pdf_dir = output_dir / "PDFs"
    jpg_dir = output_dir / "JPGs"
    photo_dir = output_dir / "Photo"
    for folder in (pdf_dir, jpg_dir, photo_dir):
        folder.mkdir(parents=True, exist_ok=True)
    sources = {item.source_path.resolve() for item in items if item.source_path}
    outputs: dict[str, list[dict[str, object]]] = defaultdict(list)
    errors: dict[str, list[str]] = defaultdict(list)
    reviews: dict[str, list[str]] = defaultdict(list)

    _assign_aadhaar_order(items, settings)
    _export_signed(items, pdf_dir, settings, profiles, sources, outputs, errors)
    _export_pdf_groups(items, pdf_dir, settings, profiles, sources, outputs, errors, reviews)
    _export_all_pdf(items, pdf_dir, sources, outputs, reviews)
    _export_jpgs(items, jpg_dir, settings, profiles, sources, outputs, errors, reviews)
    _export_photos(items, photo_dir, settings, sources, outputs, errors, reviews)
    return _records(items, profiles, outputs, errors, reviews)


def _export_signed(items, pdf_dir, settings, profiles, sources, outputs, errors) -> None:
    grouped: dict[Path, list[PageResult]] = {}
    for item in items:
        if item.signed_pdf and not item.exclude_from_export:
            grouped.setdefault(item.source_path, []).append(item)
    for path, group in grouped.items():
        ids = [item.item_id for item in group]
        if not path.is_file():
            for item_id in ids:
                errors[item_id].append("The signed PDF could not be read, so it was not copied.")
            continue
        size = path.stat().st_size
        if size > settings.pdf_max_bytes:
            message = (
                f"Signed PDF is {size} bytes, over the {settings.pdf_max_bytes} byte limit. "
                "It was not rewritten, because that would invalidate the signature."
            )
            for item_id in ids:
                errors[item_id].append(message)
            continue
        destination = unique_path(pdf_dir, _pdf_name(group[0], profiles))
        try:
            written = write_export_bytes(destination, path.read_bytes(), sources, settings.pdf_max_bytes)
        except ExportError as exc:
            for item_id in ids:
                errors[item_id].append(str(exc))
            continue
        if sha256_file(destination) != sha256_file(path):
            destination.unlink(missing_ok=True)
            for item_id in ids:
                errors[item_id].append("The signed PDF copy did not match the original, so it was removed.")
            continue
        relative = f"PDFs/{destination.name}"
        for item in group:
            outputs[item.item_id].append({"path": relative, "bytes": written, "kind": "pdf"})


def _export_pdf_groups(items, pdf_dir, settings, profiles, sources, outputs, errors, reviews) -> None:
    for group in _groups(items, settings):
        images = _images_for_group(group, settings)
        if not images:
            for item in group:
                errors[item.item_id].append("A page had no processed image, so its PDF was not written.")
            continue
        stacked = _is_stacked_aadhaar(group, images, settings)
        if stacked:
            for item in group:
                reviews[item.item_id].append(
                    "Aadhaar front is on the top and the back is on the bottom of one page."
                )
        _jpeg_limit, pdf_limit = _document_byte_limits(settings)
        built = build_pdf(images, pdf_limit, settings.min_jpeg_quality, settings.document_min_short_side)
        if built is None:
            message = (
                f"PDF could not be kept under {pdf_limit} bytes "
                "without dropping below the minimum quality."
            )
            for item in group:
                errors[item.item_id].append(message)
            continue
        if stacked:
            destination = pdf_dir / f"{STACKED_AADHAAR_NAME}.pdf"
        else:
            destination = unique_path(pdf_dir, _pdf_name(group[0], profiles))
        try:
            written = write_export_bytes(destination, built.data, sources, pdf_limit)
        except ExportError as exc:
            for item in group:
                errors[item.item_id].append(str(exc))
            continue
        relative = f"PDFs/{destination.name}"
        for item in group:
            outputs[item.item_id].append({"path": relative, "bytes": written, "kind": "pdf"})
            if built.quality <= settings.min_jpeg_quality:
                reviews[item.item_id].append("PDF is at the minimum JPEG quality. Check that the text is still readable.")


def _export_all_pdf(items, pdf_dir, sources, outputs, reviews) -> None:
    """Write PDFs/ALLPDF.pdf beside the individual files.

    Each exported PDF keeps its own pages. This file is those pages in one
    document, in filename order, so the folder has a single copy of the set.
    It is not held to the portal size limit; the separate PDFs still are.
    """

    parts = sorted(
        (path for path in pdf_dir.glob("*.pdf") if path.name != "ALLPDF.pdf"),
        key=lambda path: path.name.lower(),
    )
    if not parts:
        return
    merged = pymupdf.open()
    try:
        for path in parts:
            source = pymupdf.open(path)
            try:
                merged.insert_pdf(source)
            finally:
                source.close()
        if merged.page_count == 0:
            return
        payload = merged.tobytes(garbage=4, deflate=True)
    except Exception:
        for item in items:
            if item.processed_bgr is not None or item.signed_pdf:
                reviews[item.item_id].append("ALLPDF.pdf could not be built. The separate PDFs were still written.")
        return
    finally:
        merged.close()
    destination = pdf_dir / "ALLPDF.pdf"
    try:
        written = write_export_bytes(destination, payload, sources, max(len(payload), 1))
    except ExportError as exc:
        for item in items:
            reviews[item.item_id].append(f"ALLPDF.pdf was not written. {exc}")
        return
    relative = "PDFs/ALLPDF.pdf"
    owners = [item.item_id for item in items if item.item_id in outputs or item.signed_pdf]
    if not owners:
        owners = [item.item_id for item in items if item.processed_bgr is not None]
    for item_id in owners:
        outputs[item_id].append({"path": relative, "bytes": written, "kind": "pdf"})


def _export_jpgs(items, jpg_dir, settings, profiles, sources, outputs, errors, reviews) -> None:
    if not settings.export_jpg:
        return
    jpeg_limit, _pdf_limit = _document_byte_limits(settings)
    for group in _groups(items, settings):
        images = _images_for_group(group, settings)
        stacked = _is_stacked_aadhaar(group, images, settings)
        owners = [group[0]] if stacked else [item for item in group if item.processed_bgr is not None]
        pages = images
        for index, (item, image) in enumerate(zip(owners, pages), start=1):
            fitted = fit_jpeg(
                image,
                jpeg_limit,
                settings.min_jpeg_quality,
                settings.document_min_short_side,
            )
            if fitted is None:
                targets = group if stacked else [item]
                for target in targets:
                    errors[target.item_id].append(
                        f"JPEG could not be kept under {jpeg_limit} bytes "
                        "without dropping below the minimum quality."
                    )
                continue
            if stacked:
                destination = jpg_dir / f"{STACKED_AADHAAR_NAME}.jpg"
            else:
                filename = _jpg_name(item, profiles, index, len(group))
                destination = unique_path(jpg_dir, filename)
            try:
                written = write_export_bytes(destination, fitted.data, sources, jpeg_limit)
            except ExportError as exc:
                targets = group if stacked else [item]
                for target in targets:
                    errors[target.item_id].append(str(exc))
                continue
            targets = group if stacked else [item]
            for target in targets:
                outputs[target.item_id].append({"path": f"JPGs/{destination.name}", "bytes": written, "kind": "jpg"})
                if fitted.quality <= settings.min_jpeg_quality:
                    reviews[target.item_id].append(
                        "JPEG is at the minimum quality. Check that the text is still readable."
                    )


def _export_photos(items, photo_dir, settings, sources, outputs, errors, reviews) -> None:
    photos = []
    for item in items:
        if item.exclude_from_export or item.signed_pdf:
            continue
        # A portrait the operator already extracted is saved even when the row
        # type was not set back to the self-declaration. The type check used
        # to skip that photo with no message.
        named = item.document_type in {DocumentType.PASSPORT_PHOTO, DocumentType.ST_DECLARATION}
        if item.photo_bgr is None and not named:
            continue
        if named:
            _fill_passport_photo(item, settings, reviews)
        if item.photo_bgr is None:
            errors[item.item_id].append(
                "Passport photo was not found on this page. Select the self-declaration, "
                "draw the photograph rectangle, reprocess, and export again."
            )
            continue
        photos.append(item)
    for item in photos:
        prepared = _photo_for_settings(item, settings)
        if prepared is None:
            errors[item.item_id].append("Passport photo could not be prepared with the current settings.")
            continue
        fitted = fit_jpeg(
            prepared,
            settings.photo_max_bytes,
            settings.min_photo_quality,
            _photo_floor(settings),
        )
        if fitted is None:
            errors[item.item_id].append(
                f"Passport photo could not be kept under {settings.photo_max_bytes} bytes "
                "without dropping below the minimum quality. It was not exported."
            )
            continue
        destination = unique_path(photo_dir, "Passport_Photo.jpg")
        try:
            written = write_export_bytes(destination, fitted.data, sources, settings.photo_max_bytes)
        except ExportError as exc:
            errors[item.item_id].append(str(exc))
            continue
        outputs[item.item_id].append({"path": f"Photo/{destination.name}", "bytes": written, "kind": "photo"})
        if fitted.quality <= settings.min_photo_quality or fitted.scale < 0.85:
            reviews[item.item_id].append(
                "Passport photo was reduced to meet the size limit. Check that the face is still clear."
            )


def _photo_floor(settings: ProcessSettings) -> int:
    """Shortest side still worth saving under the 10000 byte cap.

    A floor of 110 refused a normal phone portrait: at the minimum quality it
    was still over 10000 bytes, and the next smaller size fell under 110, so
    the file was skipped. 64 is low enough for that cap and still recognizable.
    """

    return min(settings.photo_min_short_side, 64)


def _photo_for_settings(item: PageResult, settings: ProcessSettings) -> np.ndarray | None:
    """Apply the width, height, and aspect that are on screen right now.

    The stored portrait is the crop before it was resized. A second export can
    then follow a new photo width or height instead of repeating the first file.
    """

    source = item.photo_source_bgr if item.photo_source_bgr is not None else item.photo_bgr
    if source is None:
        return None
    photo = render_photo(source, item.photo_edits, settings)
    item.photo_bgr = photo
    return photo


def _fill_passport_photo(item: PageResult, settings: ProcessSettings, reviews) -> None:
    """Fill a missing passport file when the operator has already named the page.

    Process All runs before the type is chosen, so the declaration is still
    Unknown and no portrait is stored. Export then has to find it.
    """

    if item.photo_bgr is not None and item.photo_export_allowed:
        return
    if item.photo_bgr is not None:
        item.photo_export_allowed = True
        reviews[item.item_id].append("Passport photo was exported from the crop on screen. Open Photo/Passport_Photo.jpg and check it.")
        return
    image = item.processed_bgr
    if image is None:
        return
    if item.document_type == DocumentType.PASSPORT_PHOTO:
        item.photo_source_bgr = image
        photo, _notes, review = conform_photo(image, settings)
        item.photo_bgr = photo
        item.photo_export_allowed = True
        reviews[item.item_id].extend(review)
        return
    extraction = extract_passport_photo(image, search="upper_right", accept_unconfirmed=True)
    if extraction.image is None:
        extraction = extract_passport_photo(image, search="full", accept_unconfirmed=True)
    if extraction.image is None:
        return
    item.photo_source_bgr = extraction.image
    photo, _notes, review = conform_photo(extraction.image, settings)
    item.photo_bgr = photo
    item.photo_rect = extraction.rect
    item.photo_export_allowed = True
    reviews[item.item_id].extend(review)
    if not extraction.confident:
        reviews[item.item_id].append(
            "Passport photo used the photograph box on the declaration. Open Photo/Passport_Photo.jpg and check it."
        )


STACKED_AADHAAR_NAME = "Aadhaar_front_and_back"


def _assign_aadhaar_order(items: list[PageResult], settings: ProcessSettings) -> None:
    """Pick the front and the back when one Aadhaar page was requested.

    Two kept images are enough. A phone photo often stays Unknown, and the
    one-page box is what tells us those two rows are the card. Extra kept
    rows are left alone unless exactly two of them are already Aadhaar.
    """

    for item in items:
        item.pair_order = 0
    if not settings.stack_aadhaar:
        return
    eligible = [
        item
        for item in items
        if not item.exclude_from_export
        and not item.signed_pdf
        and item.processed_bgr is not None
        and item.document_type != DocumentType.PASSPORT_PHOTO
    ]
    typed = [item for item in eligible if item.document_type == DocumentType.AADHAAR]
    chosen = typed if len(typed) == 2 else eligible if len(eligible) == 2 else []
    for order, item in enumerate(chosen, start=1):
        item.document_type = DocumentType.AADHAAR
        item.needs_type_review = False
        item.pair_order = order


def _document_byte_limits(settings: ProcessSettings) -> tuple[int, int]:
    """Document keeps the portal limits. Web is the smaller on-screen size."""

    if settings.compress_target == "web":
        return min(settings.jpeg_max_bytes, 100_000), min(settings.pdf_max_bytes, 500_000)
    return settings.jpeg_max_bytes, settings.pdf_max_bytes


def _is_stacked_aadhaar(group: list[PageResult], images: list[np.ndarray], settings: ProcessSettings) -> bool:
    return bool(
        settings.stack_aadhaar
        and len(group) == 2
        and len(images) == 1
        and all(item.pair_order for item in group)
    )


def _images_for_group(group: list[PageResult], settings: ProcessSettings) -> list[np.ndarray]:
    images = [item.processed_bgr for item in group if item.processed_bgr is not None]
    if (
        settings.stack_aadhaar
        and len(group) == 2
        and len(images) == 2
        and all(item.document_type == DocumentType.AADHAAR for item in group)
    ):
        ordered = sorted(group, key=lambda item: (item.pair_order or 99, item.source_path.name.lower()))
        images = [stack_front_back(ordered[0].processed_bgr, ordered[1].processed_bgr)]
    if settings.compress_target == "web":
        images = [limit_long_edge(image, 1600) for image in images]
    return images


def _groups(items: list[PageResult], settings: ProcessSettings) -> list[list[PageResult]]:
    active = []
    for item in items:
        if item.exclude_from_export or item.signed_pdf:
            continue
        if item.document_type == DocumentType.PASSPORT_PHOTO:
            continue
        if item.status == ValidationStatus.ERROR and item.processed_bgr is None:
            continue
        if item.processed_bgr is None:
            continue
        active.append(item)
    active.sort(key=lambda item: (item.pair_order or 99, item.source_path.name.lower(), item.page_index))
    grouped: list[list[PageResult]] = []
    index: dict[tuple, int] = {}
    for item in active:
        if settings.stack_aadhaar and item.pair_order:
            key = (DocumentType.AADHAAR, "__front_back__")
        elif settings.page_grouping == "per_file" or item.document_type == DocumentType.UNKNOWN:
            key = (item.document_type, str(item.source_path.resolve()))
        else:
            key = (item.document_type, "")
        if key not in index:
            index[key] = len(grouped)
            grouped.append([item])
        else:
            grouped[index[key]].append(item)
    return grouped


def _pdf_name(item: PageResult, profiles: dict[DocumentType, Profile]) -> str:
    if item.document_type == DocumentType.UNKNOWN:
        return f"Unknown_{safe_stem(item.source_path.name)}.pdf"
    profile = profiles.get(item.document_type)
    if profile is None or not profile.pdf_name:
        return f"{item.document_type.value}.pdf"
    return profile.pdf_name


def _jpg_name(item: PageResult, profiles, page_number: int, group_size: int) -> str:
    if item.document_type == DocumentType.UNKNOWN:
        base = f"Unknown_{safe_stem(item.source_path.name)}"
    else:
        profile = profiles.get(item.document_type)
        base = Path(profile.jpg_name).stem if profile and profile.jpg_name else item.document_type.value
    if group_size > 1 and page_number > 1:
        return f"{base}_p{page_number}.jpg"
    return f"{base}.jpg"


def _records(items, profiles, outputs, errors, reviews) -> list[ExportRecord]:
    records: list[ExportRecord] = []
    for item in items:
        extra_errors = errors.get(item.item_id, [])
        extra_reviews = reviews.get(item.item_id, [])
        if item.duplicate_note:
            extra_reviews.append(item.duplicate_note)
        item.errors.extend(message for message in extra_errors if message not in item.errors)
        item.review_reasons.extend(message for message in extra_reviews if message not in item.review_reasons)
        item.output_files = [str(entry["path"]) for entry in outputs.get(item.item_id, [])]
        item.output_bytes = int(sum(int(entry["bytes"]) for entry in outputs.get(item.item_id, [])))
        if item.exclude_from_export:
            status = "excluded"
        elif extra_errors or item.errors or (item.status == ValidationStatus.ERROR and not item.output_files):
            status = "error"
        elif item.review_reasons or item.needs_type_review or item.quality_flags:
            status = "review"
        else:
            status = "ok"
        item.status = ValidationStatus(status)
        item.exported = status in {"ok", "review"} and bool(item.output_files)
        warnings = _unique(item.warnings + item.review_reasons + item.errors)
        records.append(
            ExportRecord(
                source_filename=item.source_path.name,
                source_page=item.page_index + 1,
                document_type=display_name(item.document_type, profiles),
                validation_status=status,
                warnings=warnings,
                outputs=outputs.get(item.item_id, []),
            )
        )
    return records


def _unique(messages: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for message in messages:
        if message and message not in seen:
            seen.add(message)
            ordered.append(message)
    return ordered
