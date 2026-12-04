"""Find the printed portrait on a declaration. The face box is only a check.

The pixels that are saved are the photograph rectangle already printed on the
form. The face detector does not generate, retouch, or replace a face, and it
does not run on Aadhaar or Bonafide pages unless the operator asks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from DocFLowAuto.models import PhotoExtraction, ProcessSettings

_CASCADE: cv2.CascadeClassifier | None = None


def haar_path() -> str | None:
    candidates: list[Path] = []
    try:
        candidates.append(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    except Exception:
        pass
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        root = Path(meipass)
        candidates.append(root / "cv2" / "data" / "haarcascade_frontalface_default.xml")
        candidates.append(root / "haarcascade_frontalface_default.xml")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def detect_faces(image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    global _CASCADE
    path = haar_path()
    if path is None:
        return []
    if _CASCADE is None:
        _CASCADE = cv2.CascadeClassifier(path)
    if _CASCADE.empty():
        return []
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    found = _CASCADE.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(36, 36))
    if found is None or len(found) == 0:
        return []
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in found]


def find_photo_candidates(
    image_bgr: np.ndarray,
    search: str = "upper_right",
) -> list[tuple[int, int, int, int, float]]:
    """Return portrait-shaped blobs as ``(x, y, w, h, score)``."""

    height, width = image_bgr.shape[:2]
    if search == "upper_right":
        x0, y0, x1, y1 = int(width * 0.48), 0, width, int(height * 0.62)
    else:
        x0, y0, x1, y1 = 0, 0, width, height
    if x1 - x0 < 40 or y1 - y0 < 40:
        return []
    roi = image_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = np.where(gray < 205, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    roi_area = float(gray.shape[0] * gray.shape[1])
    target = 35.0 / 45.0
    raw: list[tuple[int, int, int, int, float]] = []
    for contour in contours:
        x, y, rect_w, rect_h = cv2.boundingRect(contour)
        if rect_w < 36 or rect_h < 48:
            continue
        aspect = rect_w / float(rect_h)
        if not 0.55 <= aspect <= 1.15:
            continue
        area = rect_w * rect_h
        if area < 0.03 * roi_area or area > 0.9 * roi_area:
            continue
        crop = roi[y : y + rect_h, x : x + rect_w]
        variance = float(crop.var())
        if variance < 40:
            continue
        aspect_score = max(0.0, 1.0 - abs(aspect - target) * 2.5)
        raw.append((x + x0, y + y0, rect_w, rect_h, aspect_score + min(variance / 500.0, 1.5)))
    raw.extend(_edge_photo_rects(roi, x0, y0))
    raw.sort(key=lambda item: item[4], reverse=True)
    kept: list[tuple[int, int, int, int, float]] = []
    for candidate in raw:
        if all(rect_iou(candidate, other) < 0.55 for other in kept):
            kept.append(candidate)
        if len(kept) == 8:
            break
    return kept


def _edge_photo_rects(
    roi: np.ndarray,
    x0: int,
    y0: int,
) -> list[tuple[int, int, int, int, float]]:
    """Rectangles drawn around a printed photograph border.

    A brightness mask merges the portrait with nearby handwriting. The border
    is a closed edge, so the contour keeps the photograph rather than the face.
    """

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 100)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    found = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    rects: list[tuple[int, int, int, int, float]] = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        if perimeter < 80:
            continue
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        if len(approx) < 4 or len(approx) > 6:
            continue
        x, y, rect_w, rect_h = cv2.boundingRect(contour)
        if rect_w < 40 or rect_h < 50:
            continue
        aspect = rect_w / float(rect_h)
        if not 0.62 <= aspect <= 1.05:
            continue
        fill = cv2.contourArea(contour) / float(rect_w * rect_h)
        if fill < 0.45:
            continue
        target = 35.0 / 45.0
        score = 1.4 + max(0.0, 1.0 - abs(aspect - target) * 3.0)
        rects.append((x + x0, y + y0, rect_w, rect_h, score))
    return rects


def extract_passport_photo(
    image_bgr: np.ndarray,
    manual_rect: tuple[int, int, int, int] | None = None,
    search: str = "upper_right",
    accept_unconfirmed: bool = False,
) -> PhotoExtraction:
    if manual_rect is not None:
        clipped = clip_rect(manual_rect, image_bgr.shape[1], image_bgr.shape[0])
        if clipped is None:
            return PhotoExtraction(None, None, False, ["The photograph crop is outside the page."])
        return PhotoExtraction(_crop(image_bgr, clipped), clipped, True, [])

    candidates = find_photo_candidates(image_bgr, search=search)
    faces = [face for face in detect_faces(image_bgr) if _face_in_search(face, image_bgr.shape, search)]
    if not faces:
        if accept_unconfirmed and candidates:
            chosen = max(candidates, key=lambda item: item[4])
            rect = clip_rect(chosen[:4], image_bgr.shape[1], image_bgr.shape[0])
            if rect is not None:
                return PhotoExtraction(
                    _crop(image_bgr, rect),
                    rect,
                    False,
                    ["No face was confirmed. The photograph rectangle on the page was used."],
                )
        message = "No passport photograph was confirmed on this page."
        if haar_path() is None:
            message = "Face detector data was not found. Draw the photograph crop manually."
        elif search == "upper_right":
            message = "No face was confirmed in the upper-right photograph area."
        return PhotoExtraction(None, None, False, [message])

    containing = []
    for candidate in candidates:
        if any(_contains_face(candidate, face) for face in faces):
            containing.append(candidate)
    warnings: list[str] = []
    if len(faces) > 1:
        warnings.append("More than one face was found. Check that the photograph is the correct one.")
    if containing:
        target = 35.0 / 45.0
        chosen = min(containing, key=lambda item: (abs(item[2] / float(item[3]) - target), item[2] * item[3]))
        rect = clip_rect(chosen[:4], image_bgr.shape[1], image_bgr.shape[0])
        if rect is None:
            return PhotoExtraction(None, None, False, ["The photograph crop could not be read."])
        return PhotoExtraction(_crop(image_bgr, rect), rect, True, warnings)

    face = max(faces, key=lambda item: item[2] * item[3])
    estimated = clip_rect(_estimate_photo(face), image_bgr.shape[1], image_bgr.shape[0])
    warnings.append("The photograph boundary was estimated from the face. Adjust the crop before export.")
    if estimated is None:
        return PhotoExtraction(None, None, False, warnings)
    # Not confident: the preview can show it, and export will not write it.
    return PhotoExtraction(_crop(image_bgr, estimated), estimated, False, warnings)


def conform_photo(image_bgr: np.ndarray, settings: ProcessSettings) -> tuple[np.ndarray, list[str], list[str]]:
    """Fit a photograph to the configured aspect and maximum size.

    The image is never enlarged. Padding would invent a background. A large
    trim is refused so an operator can draw the crop instead.
    """

    warnings: list[str] = []
    review: list[str] = []
    image = np.ascontiguousarray(image_bgr)
    if settings.photo_aspect_w > 0 and settings.photo_aspect_h > 0:
        target = settings.photo_aspect_w / float(settings.photo_aspect_h)
        height, width = image.shape[:2]
        current = width / float(height)
        if abs(current - target) / target > 0.02:
            if current > target:
                new_width = max(1, int(round(height * target)))
                trim = (width - new_width) / float(width)
                x = (width - new_width) // 2
                proposed = image[:, x : x + new_width]
            else:
                new_height = max(1, int(round(width / target)))
                trim = (height - new_height) / float(height)
                y = (height - new_height) // 2
                proposed = image[y : y + new_height, :]
            if trim <= 0.15 and proposed.size:
                image = np.ascontiguousarray(proposed)
                warnings.append("Photograph was trimmed slightly to the configured aspect ratio.")
            else:
                review.append(
                    "Photograph was not forced to the configured aspect ratio because that would remove too much of it."
                )
    height, width = image.shape[:2]
    limit_w = max(1, settings.photo_width)
    limit_h = max(1, settings.photo_height)
    scale = min(limit_w / float(width), limit_h / float(height), 1.0)
    if scale < 0.999:
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    elif width < limit_w * 0.7 or height < limit_h * 0.7:
        warnings.append("Photograph is smaller than the requested output size and was not enlarged.")
    return np.ascontiguousarray(image), warnings, review


def rect_iou(first: tuple[int, ...], second: tuple[int, ...]) -> float:
    ax, ay, aw, ah = first[:4]
    bx, by, bw, bh = second[:4]
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    if union <= 0:
        return 0.0
    return intersection / float(union)


def clip_rect(rect: tuple[int, ...], width: int, height: int) -> tuple[int, int, int, int] | None:
    x, y, rect_w, rect_h = (int(round(value)) for value in rect[:4])
    x2 = min(width, x + rect_w)
    y2 = min(height, y + rect_h)
    x = max(0, x)
    y = max(0, y)
    if x2 - x < 16 or y2 - y < 16:
        return None
    return x, y, x2 - x, y2 - y


def _crop(image: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    x, y, rect_w, rect_h = rect
    return np.ascontiguousarray(image[y : y + rect_h, x : x + rect_w].copy())


def _contains_face(rect: tuple[int, ...], face: tuple[int, int, int, int]) -> bool:
    x, y, rect_w, rect_h = rect[:4]
    fx, fy, fw, fh = face
    center_x = fx + fw / 2.0
    center_y = fy + fh / 2.0
    if not (x <= center_x <= x + rect_w and y <= center_y <= y + rect_h):
        return False
    return rect_w * rect_h > fw * fh * 1.25


def _face_in_search(face: tuple[int, int, int, int], shape: tuple, search: str) -> bool:
    if search != "upper_right":
        return True
    height, width = shape[:2]
    fx, fy, fw, fh = face
    return (fx + fw / 2.0) > width * 0.40 and (fy + fh / 2.0) < height * 0.62


def _estimate_photo(face: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    fx, fy, fw, fh = face
    photo_h = int(fh / 0.46)
    photo_w = int(photo_h * 35 / 45)
    center_x = fx + fw / 2.0
    center_y = fy + fh * 0.45
    return int(center_x - photo_w / 2), int(center_y - photo_h * 0.42), photo_w, photo_h
