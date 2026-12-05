"""Turn one loaded page into a processed image. No files are written here."""

from __future__ import annotations

import logging

import numpy as np

from DocFLowAuto.config import Profile, default_profiles, display_name
from DocFLowAuto.enhance import apply_brightness_contrast, enhance, to_grayscale
from DocFLowAuto.geometry import (
    crop_content_bounds,
    ensure_bgr,
    find_document_quad,
    four_point_transform,
    order_points,
)
from DocFLowAuto.models import (
    DocumentType,
    LoadedPage,
    PageResult,
    PreparedImage,
    ProcessSettings,
    ValidationStatus,
)
from DocFLowAuto.ocr import osd_observation
from DocFLowAuto.orient import (
    choose_clockwise_turns,
    horizontal_line_score,
    rotate_clockwise,
    straighten_small_skew,
)
from DocFLowAuto.photo import conform_photo, extract_passport_photo
from DocFLowAuto.picture import apply_picture
from DocFLowAuto.quality import assess
from DocFLowAuto.classify import classify_document

logger = logging.getLogger("docflow")


def prepare_image(image_bgr: np.ndarray, settings: ProcessSettings) -> PreparedImage:
    """Crop, straighten, and enhance one image.

    Grayscale is applied later, after a passport photograph has been copied
    from the color page. The photograph has to keep its original background.
    """

    image = ensure_bgr(image_bgr).copy()
    warnings: list[str] = []
    review: list[str] = []
    corners = None
    if settings.clockwise_turns:
        image = rotate_clockwise(image, settings.clockwise_turns)

    osd = osd_observation(image) if settings.use_ocr and settings.auto_rotate else None
    turns = 0
    if settings.auto_rotate:
        if _sideways_tie(image) and (osd is None or osd[1] < 2.0):
            review.append(
                "The page looks sideways and the two rotations scored the same. Use the rotate buttons if it is wrong."
            )
        turns = choose_clockwise_turns(image, osd)
        if turns:
            image = rotate_clockwise(image, turns)

    # Corners are stored in this space: after quarter-turns, before the warp.
    oriented = image.copy()
    if settings.manual_corners is not None:
        try:
            points = np.array(settings.manual_corners, dtype=np.float32)
            image = four_point_transform(image, points)
            corners = _as_corners(order_points(points))
        except ValueError:
            review.append("The manual crop was not a usable four-sided page, so it was not applied.")
    elif settings.auto_perspective:
        quad = find_document_quad(image)
        if quad is not None:
            before = image.shape[0] * image.shape[1]
            try:
                image = four_point_transform(image, quad)
                corners = _as_corners(quad)
                after = image.shape[0] * image.shape[1]
                if after < before * 0.22:
                    review.append("Most of the frame was removed. Check that the page is complete.")
            except ValueError:
                warnings.append("The detected page boundary could not be warped.")

    if settings.remove_margins:
        image, _cropped = crop_content_bounds(image)

    skew = 0.0
    if settings.auto_rotate:
        image, skew = straighten_small_skew(image)
        if abs(skew) >= 0.4 and settings.remove_margins:
            image, _cropped = crop_content_bounds(image)

    if settings.enhance:
        image = enhance(image)
    image = apply_brightness_contrast(image, settings.brightness, settings.contrast)
    image = apply_picture(image, settings.picture)
    return PreparedImage(
        image=image,
        corners=corners,
        warnings=warnings,
        review_reasons=review,
        quality_flags=[],
        clockwise_turns=turns,
        skew_degrees=skew,
        oriented=oriented,
    )


def process_page(
    page: LoadedPage,
    settings: ProcessSettings,
    profiles: dict[DocumentType, Profile] | None = None,
    locked_type: DocumentType | None = None,
) -> PageResult:
    profiles = profiles or default_profiles()
    result = PageResult(
        source_path=page.source_path,
        page_index=page.page_index,
        sha256=page.sha256,
        phash=page.phash,
        signed_pdf=page.signed_pdf,
        original_bgr=page.image_bgr,
    )
    if page.signed_pdf:
        return _finish_signed(page, result, settings, profiles, locked_type)
    if page.error or page.image_bgr is None:
        result.errors.append(page.error or "The file could not be read.")
        result.status = ValidationStatus.ERROR
        result.needs_type_review = False
        return result
    try:
        prepared = prepare_image(page.image_bgr, settings)
    except Exception:
        logger.error("Processing failed (%s)", "unexpected")
        result.errors.append("Unexpected processing failure.")
        result.status = ValidationStatus.ERROR
        result.needs_type_review = False
        return result
    color_image = prepared.image
    result.corners = prepared.corners
    result.oriented_bgr = prepared.oriented
    result.warnings.extend(prepared.warnings)
    result.review_reasons.extend(prepared.review_reasons)
    _apply_classification(result, page, color_image, settings, profiles, locked_type)
    _apply_photo(result, color_image, settings, profiles)
    if settings.grayscale and result.document_type != DocumentType.PASSPORT_PHOTO:
        color_image = to_grayscale(color_image)
    result.processed_bgr = color_image
    result.quality_flags = assess(color_image)
    for flag in result.quality_flags:
        result.review_reasons.append(flag.message)
    _set_status(result)
    return result


def _finish_signed(page, result, settings, profiles, locked_type) -> PageResult:
    result.processed_bgr = page.image_bgr
    result.warnings.append(
        "This PDF has a digital signature. It will be copied unchanged. "
        "Recompressing it would invalidate the signature."
    )
    result.review_reasons.append("Signed PDF was not modified. Confirm it is the document you want to upload.")
    if page.image_bgr is None:
        result.warnings.append("A preview could not be rendered. The original file can still be copied if it is under the size limit.")
    _apply_classification(result, page, None, settings, profiles, locked_type)
    _set_status(result)
    return result


def _apply_classification(result, page, image, settings, profiles, locked_type) -> None:
    if locked_type is not None:
        result.document_type = locked_type
        result.type_confidence = 1.0
        result.type_source = "manual"
        result.needs_type_review = False
        result.type_suggestion = None
        return
    classification = classify_document(
        page.source_path.name,
        image,
        use_ocr=settings.use_ocr and image is not None,
        profiles=profiles,
    )
    result.document_type = classification.document_type
    result.type_confidence = classification.confidence
    result.type_source = classification.source
    result.needs_type_review = classification.needs_review
    result.type_suggestion = classification.suggestion
    if classification.suggestion:
        result.review_reasons.append(classification.suggestion)
    elif classification.needs_review:
        result.review_reasons.append(
            f"{display_name(classification.document_type, profiles)} was not assigned automatically."
        )


def _apply_photo(result, color_image, settings, profiles) -> None:
    if color_image is None:
        return
    profile = profiles.get(result.document_type)
    if result.document_type == DocumentType.PASSPORT_PHOTO and settings.manual_photo_rect is None:
        result.photo_source_bgr = color_image
        photo, notes, review = conform_photo(color_image, settings)
        result.photo_bgr = photo
        result.photo_export_allowed = True
        result.warnings.extend(notes)
        result.review_reasons.extend(review)
        return
    wants_photo = bool(settings.manual_photo_rect) or (
        not settings.suppress_photo and (settings.extract_photo or bool(profile and profile.extracts_photo))
    )
    if not wants_photo:
        return
    search = "full" if settings.extract_photo or settings.manual_photo_rect is not None else "upper_right"
    extraction = extract_passport_photo(color_image, manual_rect=settings.manual_photo_rect, search=search)
    for note in extraction.warnings:
        if note.startswith("More than one face"):
            result.review_reasons.append(note)
        else:
            result.warnings.append(note)
    result.photo_rect = extraction.rect
    if extraction.image is None:
        result.review_reasons.append(extraction.warnings[0] if extraction.warnings else "No passport photograph was found.")
        return
    result.photo_source_bgr = extraction.image
    photo, notes, review = conform_photo(extraction.image, settings)
    result.photo_bgr = photo
    result.photo_export_allowed = extraction.confident
    result.warnings.extend(notes)
    result.review_reasons.extend(review)
    if not extraction.confident:
        result.review_reasons.append("The photograph crop needs a person to confirm it before export.")


def _set_status(result: PageResult) -> None:
    if result.errors:
        result.status = ValidationStatus.ERROR
    elif result.review_reasons or result.needs_type_review or result.quality_flags:
        result.status = ValidationStatus.REVIEW
    else:
        result.status = ValidationStatus.OK


def _sideways_tie(image: np.ndarray) -> bool:
    scores = [horizontal_line_score(rotate_clockwise(image, turn)) for turn in range(4)]
    if scores[0] <= 0:
        return False
    return (
        scores[1] > scores[0] * 1.15
        and scores[3] > scores[0] * 1.15
        and abs(scores[1] - scores[3]) <= 0.15 * max(scores[1], scores[3], 1.0)
    )


def _as_corners(points: np.ndarray) -> tuple[tuple[float, float], ...]:
    ordered = order_points(points)
    return tuple((float(x), float(y)) for x, y in ordered)
