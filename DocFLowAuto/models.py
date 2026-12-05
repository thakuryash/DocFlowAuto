"""Data the pipeline passes around. Images stay in memory; paths stay local."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np


class ValidationStatus(str, Enum):
    PENDING = "pending"
    OK = "ok"
    REVIEW = "review"
    ERROR = "error"
    EXCLUDED = "excluded"


class DocumentType(str, Enum):
    AADHAAR = "aadhaar"
    BONAFIDE = "bonafide"
    ST_DECLARATION = "st_declaration"
    PARIVAR = "parivar"
    PASSPORT_PHOTO = "passport_photo"
    UNKNOWN = "unknown"


@dataclass
class PictureEdits:
    """Word-style picture adjustments for one image.

    Crop values are pixels removed from each edge. ``resize_mode`` is
    ``original``, ``percent``, or ``pixels``. Color amount 100 leaves the
    color alone; 0 removes it.
    """

    brightness: int = 0
    contrast: int = 0
    color_amount: int = 100
    hue: int = 0
    saturation: int = 0
    crop_left: int = 0
    crop_right: int = 0
    crop_top: int = 0
    crop_bottom: int = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    turns: int = 0
    resize_mode: str = "original"
    width: int = 0
    height: int = 0
    percent: int = 100
    lock_aspect: bool = True


@dataclass
class ProcessSettings:
    """Knobs for one processing run.

    Size limits are bytes, matching the portal rules exactly:
    200000 for a document JPEG, 1000000 for a PDF, 10000 for the passport photo.
    """

    grayscale: bool = False
    brightness: int = 0
    contrast: int = 0
    auto_perspective: bool = True
    auto_rotate: bool = True
    remove_margins: bool = True
    enhance: bool = True
    clockwise_turns: int = 0
    manual_corners: tuple[tuple[float, float], ...] | None = None
    manual_photo_rect: tuple[int, int, int, int] | None = None
    extract_photo: bool = False
    suppress_photo: bool = False
    export_jpg: bool = True
    jpeg_max_bytes: int = 200_000
    pdf_max_bytes: int = 1_000_000
    photo_max_bytes: int = 10_000
    photo_width: int = 350
    photo_height: int = 450
    photo_aspect_w: int = 35
    photo_aspect_h: int = 45
    min_jpeg_quality: int = 35
    min_photo_quality: int = 25
    document_min_short_side: int = 480
    photo_min_short_side: int = 110
    page_grouping: str = "by_type"
    use_ocr: bool = True
    max_working_edge: int = 2200
    picture: PictureEdits = field(default_factory=PictureEdits)
    compress_target: str = "document"
    stack_aadhaar: bool = False


@dataclass
class QualityFlag:
    code: str
    message: str


@dataclass
class LoadedPage:
    source_path: Path
    page_index: int
    image_bgr: np.ndarray | None
    sha256: str
    phash: str | None
    signed_pdf: bool = False
    error: str | None = None
    page_count: int = 1


@dataclass
class Classification:
    document_type: DocumentType
    confidence: float
    source: str
    needs_review: bool
    suggestion: str | None = None


@dataclass
class PreparedImage:
    image: np.ndarray
    corners: tuple[tuple[float, float], ...] | None
    warnings: list[str]
    review_reasons: list[str]
    quality_flags: list[QualityFlag]
    clockwise_turns: int
    skew_degrees: float
    oriented: np.ndarray | None = None


@dataclass
class PhotoExtraction:
    image: np.ndarray | None
    rect: tuple[int, int, int, int] | None
    confident: bool
    warnings: list[str]


@dataclass
class JpegFit:
    data: bytes
    quality: int
    scale: float
    width: int
    height: int


@dataclass
class PdfFit:
    data: bytes
    quality: int
    scale: float


@dataclass
class PageResult:
    source_path: Path
    page_index: int = 0
    sha256: str = ""
    phash: str | None = None
    signed_pdf: bool = False
    original_bgr: np.ndarray | None = None
    oriented_bgr: np.ndarray | None = None
    processed_bgr: np.ndarray | None = None
    photo_bgr: np.ndarray | None = None
    photo_source_bgr: np.ndarray | None = None
    photo_rect: tuple[int, int, int, int] | None = None
    photo_export_allowed: bool = False
    photo_edits: PictureEdits = field(default_factory=PictureEdits)
    pair_order: int = 0
    document_type: DocumentType = DocumentType.UNKNOWN
    type_confidence: float = 0.0
    type_source: str = "none"
    type_suggestion: str | None = None
    needs_type_review: bool = True
    warnings: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    quality_flags: list[QualityFlag] = field(default_factory=list)
    status: ValidationStatus = ValidationStatus.PENDING
    exclude_from_export: bool = False
    duplicate_group: str | None = None
    duplicate_note: str | None = None
    suggested_keep: bool = True
    corners: tuple[tuple[float, float], ...] | None = None
    output_files: list[str] = field(default_factory=list)
    output_bytes: int = 0
    exported: bool = False

    @property
    def item_id(self) -> str:
        return f"{self.source_path.resolve()}#{self.page_index}"


@dataclass
class ExportRecord:
    source_filename: str
    source_page: int
    document_type: str
    validation_status: str
    warnings: list[str]
    outputs: list[dict[str, object]]


@dataclass
class DuplicateGroup:
    kind: str
    item_ids: list[str]
    suggested_keep_id: str
    note: str


def item_id(path: Path, page_index: int) -> str:
    return f"{path.resolve()}#{page_index}"
