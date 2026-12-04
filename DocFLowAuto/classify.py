"""Assign a document type only when the evidence is one-sided.

A filename hint is enough, because the operator named the file. OCR must hit a
strong keyword and no competing profile. Layout clues are suggestions. The
recognized text is dropped before this function returns.
"""

from __future__ import annotations

import cv2
import numpy as np

from DocFLowAuto.config import Profile, default_profiles
from DocFLowAuto.models import Classification, DocumentType
from DocFLowAuto.ocr import ocr_available, ocr_image
from DocFLowAuto.photo import find_photo_candidates


def classify_document(
    filename: str,
    image_bgr: np.ndarray | None = None,
    *,
    use_ocr: bool = True,
    profiles: dict[DocumentType, Profile] | None = None,
) -> Classification:
    table = profiles or default_profiles()
    filename_hits = _filename_hits(filename, table)
    if len(filename_hits) == 1:
        document_type, confidence = next(iter(filename_hits.items()))
        return Classification(document_type, confidence, "filename", False, None)
    if len(filename_hits) > 1:
        names = ", ".join(table[item].display_name for item in filename_hits)
        return Classification(
            DocumentType.UNKNOWN,
            0.4,
            "filename",
            True,
            f"Filename matches more than one type: {names}. Choose the type manually.",
        )

    if image_bgr is not None and use_ocr and ocr_available():
        text = " ".join(ocr_image(image_bgr).lower().split())
        try:
            scores = {
                document_type: score
                for document_type, profile in table.items()
                if (score := _keyword_score(text, profile)) > 0
            }
        finally:
            text = ""
        if scores:
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            best_type, best_score = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            if best_score >= 0.75 and best_score - second >= 0.12:
                return Classification(best_type, best_score, "ocr", False, None)
            suggestion = ", ".join(f"{table[item].display_name} ({score:.2f})" for item, score in ranked[:3])
            return Classification(
                DocumentType.UNKNOWN,
                best_score,
                "ocr",
                True,
                f"OCR is uncertain: {suggestion}. Choose the type manually.",
            )

    if image_bgr is not None:
        hint = _layout_hint(image_bgr)
        if hint:
            return Classification(DocumentType.UNKNOWN, 0.2, "layout", True, hint)
    if image_bgr is not None and use_ocr and not ocr_available():
        return Classification(
            DocumentType.UNKNOWN,
            0.0,
            "none",
            True,
            "Type was not set. Local OCR is unavailable, so choose the document type manually.",
        )
    return Classification(
        DocumentType.UNKNOWN,
        0.0,
        "none",
        True,
        "Type was not set. Choose the document type manually.",
    )


def _filename_hits(filename: str, profiles: dict[DocumentType, Profile]) -> dict[DocumentType, float]:
    raw = filename.lower()
    normalized = raw.replace("_", " ").replace("-", " ")
    hits: dict[DocumentType, float] = {}
    for document_type, profile in profiles.items():
        for hint in profile.filename_hints:
            hint_raw = hint.lower()
            hint_norm = hint_raw.replace("_", " ").replace("-", " ")
            if hint_raw in raw or hint_norm in normalized:
                hits[document_type] = 0.95
                break
    return hits


def _keyword_score(text: str, profile: Profile) -> float:
    if not text:
        return 0.0
    strong = sum(1 for word in profile.strong_keywords if word.lower() in text)
    weak = sum(1 for word in profile.weak_keywords if word.lower() in text)
    if strong == 0 and weak == 0:
        return 0.0
    if strong:
        return min(0.93, 0.8 + 0.05 * strong + 0.02 * weak)
    return min(0.7, 0.4 + 0.15 * weak)


def _layout_hint(image_bgr: np.ndarray) -> str | None:
    if find_photo_candidates(image_bgr, search="upper_right"):
        return (
            "The upper right looks like a pasted photograph, which is common on the "
            "ST self declaration. The type was not assigned."
        )
    if _has_qr_pattern(image_bgr):
        return "A QR-style pattern is present, which is common on Aadhaar cards. The type was not assigned."
    return None


def _has_qr_pattern(image_bgr: np.ndarray) -> bool:
    """Detect a QR outline without decoding it.

    Decoding an Aadhaar QR would pull the identity number into memory. Detection
    only asks whether a finder pattern is present.
    """

    try:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        edge = max(height, width)
        if edge > 700:
            scale = 700.0 / edge
            gray = cv2.resize(gray, (int(width * scale), int(height * scale)))
        found = cv2.QRCodeDetector().detect(gray)
    except Exception:
        return False
    if isinstance(found, tuple):
        return bool(found[0])
    return bool(found)
