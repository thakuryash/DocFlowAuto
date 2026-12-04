"""Document profiles and the optional local JSON file.

Profiles are data, not code paths, so a portal that renames a hint does not
require an edit in the classifier. The JSON file is read once at startup.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

from DocFLowAuto.models import DocumentType, ProcessSettings

CONFIG_FILENAME = "docflow_config.json"


@dataclass(frozen=True)
class Profile:
    type: DocumentType
    display_name: str
    pdf_name: str
    jpg_name: str
    filename_hints: tuple[str, ...]
    strong_keywords: tuple[str, ...]
    weak_keywords: tuple[str, ...]
    extracts_photo: bool = False


def default_profiles() -> dict[DocumentType, Profile]:
    """Return the built-in portal packet.

    Strong keywords are specific enough to assign a type on their own when no
    other profile also matches. Weak keywords only contribute to a suggestion.
    """

    return {
        DocumentType.AADHAAR: Profile(
            type=DocumentType.AADHAAR,
            display_name="Aadhaar Card",
            pdf_name="Aadhaar.pdf",
            jpg_name="Aadhaar.jpg",
            filename_hints=("aadhaar", "aadhar", "uidai"),
            strong_keywords=("aadhaar", "aadhar", "uidai", "आधार"),
            weak_keywords=("unique identification",),
        ),
        DocumentType.BONAFIDE: Profile(
            type=DocumentType.BONAFIDE,
            display_name="Bonafide Himachali Certificate",
            pdf_name="Bonafide.pdf",
            jpg_name="Bonafide.jpg",
            filename_hints=("bonafide", "bona fide", "himachali"),
            strong_keywords=("bonafide", "bona fide", "himachali", "हिमाचली"),
            weak_keywords=("himachal",),
        ),
        DocumentType.ST_DECLARATION: Profile(
            type=DocumentType.ST_DECLARATION,
            display_name="ST Self Declaration",
            pdf_name="Self_Declaration.pdf",
            jpg_name="Self_Declaration.jpg",
            filename_hints=(
                "self declaration",
                "self_declaration",
                "st declaration",
                "st_declaration",
                "scheduled tribe",
            ),
            strong_keywords=(
                "self declaration",
                "self-declaration",
                "scheduled tribe",
                "अनुसूचित जनजाति",
                "स्वघोषणा",
            ),
            weak_keywords=("declaration",),
            extracts_photo=True,
        ),
        DocumentType.PARIVAR: Profile(
            type=DocumentType.PARIVAR,
            display_name="Parivar Register",
            pdf_name="Parivar_Register.pdf",
            jpg_name="Parivar_Register.jpg",
            filename_hints=("parivar", "parivaar", "family register"),
            strong_keywords=("parivar register", "परिवार रजिस्टर", "family register"),
            weak_keywords=("parivar", "परिवार"),
        ),
        DocumentType.PASSPORT_PHOTO: Profile(
            type=DocumentType.PASSPORT_PHOTO,
            display_name="Passport Photograph",
            pdf_name="",
            jpg_name="Passport_Photo.jpg",
            filename_hints=(
                "passport photo",
                "passport_photo",
                "passport-photo",
                "id_photo",
                "id photo",
            ),
            strong_keywords=("passport photograph", "passport photo", "passport size"),
            weak_keywords=(),
        ),
    }


def display_name(document_type: DocumentType, profiles: dict[DocumentType, Profile] | None = None) -> str:
    if document_type == DocumentType.UNKNOWN:
        return "Unknown Document"
    table = profiles or default_profiles()
    profile = table.get(document_type)
    if profile is None:
        return document_type.value
    return profile.display_name


_SETTING_FIELDS = {item.name for item in fields(ProcessSettings)}
_INT_FIELDS = {
    "brightness",
    "contrast",
    "clockwise_turns",
    "jpeg_max_bytes",
    "pdf_max_bytes",
    "photo_max_bytes",
    "photo_width",
    "photo_height",
    "photo_aspect_w",
    "photo_aspect_h",
    "min_jpeg_quality",
    "min_photo_quality",
    "document_min_short_side",
    "photo_min_short_side",
    "max_working_edge",
}
_BOOL_FIELDS = {
    "grayscale",
    "auto_perspective",
    "auto_rotate",
    "remove_margins",
    "enhance",
    "extract_photo",
    "suppress_photo",
    "export_jpg",
    "use_ocr",
}


def load_app_config(path: Path | None = None) -> tuple[ProcessSettings, dict[DocumentType, Profile]]:
    """Load ``docflow_config.json`` from the working directory when it exists.

    Unknown keys and wrong types are ignored so a hand-edited file cannot
    crash startup. Manual crop fields are not accepted from disk.
    """

    settings = ProcessSettings()
    profiles = default_profiles()
    config_path = path if path is not None else Path.cwd() / CONFIG_FILENAME
    if not config_path.is_file():
        return settings, profiles
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return settings, profiles
    if not isinstance(data, dict):
        return settings, profiles
    settings = _apply_setting_overrides(settings, data)
    profiles = _apply_profile_overrides(profiles, data.get("profiles"))
    return settings, profiles


def _apply_setting_overrides(settings: ProcessSettings, data: dict) -> ProcessSettings:
    updates: dict[str, object] = {}
    for key, value in data.items():
        if key not in _SETTING_FIELDS or key in {"manual_corners", "manual_photo_rect"}:
            continue
        if key in _INT_FIELDS and isinstance(value, int) and not isinstance(value, bool):
            updates[key] = value
        elif key in _BOOL_FIELDS and isinstance(value, bool):
            updates[key] = value
        elif key == "page_grouping" and value in {"by_type", "per_file"}:
            updates[key] = value
    if not updates:
        return settings
    updated = replace(settings, **updates)
    if updated.jpeg_max_bytes < 1000 or updated.pdf_max_bytes < 1000 or updated.photo_max_bytes < 500:
        return settings
    if updated.max_working_edge < 600:
        return settings
    if not (1 <= updated.min_jpeg_quality <= 95 and 1 <= updated.min_photo_quality <= 95):
        return settings
    return updated


def _apply_profile_overrides(profiles: dict[DocumentType, Profile], raw: object) -> dict[DocumentType, Profile]:
    if not isinstance(raw, dict):
        return profiles
    updated = dict(profiles)
    for name, payload in raw.items():
        if not isinstance(name, str) or not isinstance(payload, dict):
            continue
        document_type = _type_from_name(name)
        if document_type is None or document_type not in updated:
            continue
        current = updated[document_type]
        hints = _string_tuple(payload.get("filename_hints"))
        strong = _string_tuple(payload.get("strong_keywords"))
        weak = _string_tuple(payload.get("weak_keywords"))
        updated[document_type] = replace(
            current,
            filename_hints=hints if hints is not None else current.filename_hints,
            strong_keywords=strong if strong is not None else current.strong_keywords,
            weak_keywords=weak if weak is not None else current.weak_keywords,
        )
    return updated


def _string_tuple(value: object) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        return None
    words = []
    for item in value:
        if isinstance(item, str) and item.strip():
            words.append(item.strip())
    return tuple(words) if words else None


def _type_from_name(name: str) -> DocumentType | None:
    for member in DocumentType:
        if member.value == name:
            return member
    return None
