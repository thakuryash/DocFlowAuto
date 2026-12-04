"""Paper boundary, perspective crop, and white-margin removal.

Detection runs on a smaller copy and the four corners are scaled back, so a
12 megapixel phone photo does not make the contour step slow. The warp never
inpaints missing paper: empty areas stay white and are cropped away later.
"""

from __future__ import annotations

import cv2
import numpy as np


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(image)


def downscale_max_edge(image: np.ndarray, max_edge: int) -> np.ndarray:
    height, width = image.shape[:2]
    edge = max(height, width)
    if edge <= max_edge or max_edge < 32:
        return image
    scale = max_edge / float(edge)
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return np.ascontiguousarray(resized)


def order_points(points: np.ndarray) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left."""

    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points)
    if not _quad_is_usable(rect, image.shape):
        raise ValueError("Crop is too small")
    top_left, top_right, bottom_right, bottom_left = rect
    width = int(
        round(
            max(
                np.linalg.norm(bottom_right - bottom_left),
                np.linalg.norm(top_right - top_left),
            )
        )
    )
    height = int(
        round(
            max(
                np.linalg.norm(top_right - bottom_right),
                np.linalg.norm(top_left - bottom_left),
            )
        )
    )
    # Do not scale a tiny or broken quad up to a fake page.
    if width < 20 or height < 20 or not np.isfinite([width, height]).all():
        raise ValueError("Crop is too small")
    width = min(width, int(image.shape[1] * 2))
    height = min(height, int(image.shape[0] * 2))
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    # Constant white, not replication. Replication would smear the border and
    # invent ink that was never on the page.
    warped = cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return np.ascontiguousarray(warped)


def find_document_quad(image: np.ndarray) -> np.ndarray | None:
    """Find a page photographed against a background.

    A flatbed scan that already fills the frame is rejected on purpose. Warping
    that rectangle would only resample the scan.
    """

    height, width = image.shape[:2]
    scale = 900.0 / max(height, width) if max(height, width) > 900 else 1.0
    small = image if scale == 1.0 else cv2.resize(image, (int(width * scale), int(height * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    candidates = _edge_quads(small) + _paper_quads(small)
    band = _text_band_quad(gray)
    if band is not None:
        candidates.append(band)
    best_score = 1.15
    best: np.ndarray | None = None
    for quad in candidates:
        score = _quad_score(quad, small.shape)
        if score < 0:
            score = _text_band_score(quad, small.shape)
        if score < 0:
            continue
        # A quad that still contains a lot of desk or another sheet is not the page.
        brightness = _page_brightness_score(gray, quad)
        if brightness < 0:
            continue
        score += brightness
        if score > best_score:
            best_score = score
            best = quad
    if best is None:
        return None
    return order_points(best.astype(np.float32) / scale)


def crop_content_bounds(image: np.ndarray, padding: int = 14) -> tuple[np.ndarray, bool]:
    """Cut away a uniform surround, then extra white margin inside the page.

    Dark desk around a photo and white scanner margin are different problems.
    A full-bleed picture is left alone: its border is not a uniform margin.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    if height < 16 or width < 16:
        return image, False
    border = np.concatenate(
        [
            gray[:8, :].ravel(),
            gray[-8:, :].ravel(),
            gray[:, :8].ravel(),
            gray[:, -8:].ravel(),
        ]
    )
    border_median = float(np.median(border))
    if border_median >= 200:
        mask = _ink_mask(gray)
    elif border_median <= 140:
        light = (gray > max(150, border_median + 50)).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
        mask = cv2.morphologyEx(light, cv2.MORPH_CLOSE, kernel)
        # Keep a single page-shaped blob. Specks of glare are not the page.
        mask = _largest_component(mask)
    else:
        return image, False
    cropped = _crop_mask(image, mask, padding)
    if cropped is None:
        return image, False
    return cropped, True


def _crop_mask(image: np.ndarray, mask: np.ndarray, padding: int) -> np.ndarray | None:
    ys, xs = np.where(mask > 0)
    if xs.size < 40:
        return None
    height, width = mask.shape[:2]
    x0 = max(0, int(xs.min()) - padding)
    y0 = max(0, int(ys.min()) - padding)
    x1 = min(width, int(xs.max()) + 1 + padding)
    y1 = min(height, int(ys.max()) + 1 + padding)
    if x0 <= 1 and y0 <= 1 and x1 >= width - 1 and y1 >= height - 1:
        return None
    # A normal paper margin is kept. Only a large empty surround is removed,
    # otherwise the letterhead and a QR quiet zone get clipped.
    excess = max(x0 / width, (width - x1) / width, y0 / height, (height - y1) / height)
    if excess < 0.10:
        return None
    area_ratio = ((x1 - x0) * (y1 - y0)) / float(height * width)
    if area_ratio < 0.12 or area_ratio > 0.98:
        return None
    return np.ascontiguousarray(image[y0:y1, x0:x1].copy())


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _threshold, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        41,
        12,
    )
    mask = cv2.bitwise_or(otsu, adaptive)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    # Label 0 is the background.
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + int(np.argmax(areas))
    return np.where(labels == keep, 255, 0).astype(np.uint8)


def _text_band_quad(gray: np.ndarray) -> np.ndarray | None:
    """Axis-aligned page rectangle from the main block of horizontal rules.

    Phone photos often contain the desk, a laptop, and another sheet. Those
    are not part of the long printed rules on the page. The band is expanded
    while the center of the frame stays as bright as the page, which keeps a
    letterhead that sits just above the first rule and a QR code just below
    the last one.
    """

    height, width = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 30, 100)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=60,
        minLineLength=max(40, int(width * 0.35)),
        maxLineGap=24,
    )
    if lines is None:
        return None
    samples: list[tuple[float, float]] = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
        if angle < 12 or angle > 168:
            samples.append(((y1 + y2) / 2.0, float(np.hypot(x2 - x1, y2 - y1))))
    if len(samples) < 4:
        return None
    samples.sort()
    groups: list[list[tuple[float, float]]] = [[samples[0]]]
    for item in samples[1:]:
        if item[0] - groups[-1][-1][0] > height * 0.12:
            groups.append([item])
        else:
            groups[-1].append(item)
    best = max(groups, key=lambda group: sum(length for _y, length in group))
    if sum(length for _y, length in best) < width * 0.8:
        return None
    y0 = min(y for y, _length in best)
    y1 = max(y for y, _length in best)
    center = gray[:, int(width * 0.2) : int(width * 0.8)]
    row = np.convolve(center.mean(axis=1), np.ones(15) / 15.0, mode="same")
    page_level = float(np.median(row[int(y0) : int(y1) + 1]))
    floor = page_level - 40.0
    up_limit = max(0.0, y0 - height * 0.22)
    while y0 > up_limit and row[max(0, int(y0) - 4)] > floor:
        y0 -= 4
    down_limit = min(height - 1.0, y1 + height * 0.22)
    while y1 < down_limit and row[min(height - 1, int(y1) + 4)] > floor:
        y1 += 4
    y0 = int(max(0, y0 - height * 0.015))
    y1 = int(min(height - 1, y1 + height * 0.02))
    if y1 - y0 < height * 0.25:
        return None
    region = gray[y0:y1, :]
    columns = np.convolve(region.mean(axis=0), np.ones(15) / 15.0, mode="same")
    page_col = float(np.percentile(columns, 70))
    inside = columns > page_col - 45
    xs = np.where(inside)[0]
    if xs.size < 20:
        return None
    x0 = int(max(0, xs.min() - width * 0.01))
    x1 = int(min(width - 1, xs.max() + width * 0.01))
    if x1 - x0 < width * 0.35:
        return None
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def _text_band_score(points: np.ndarray, shape: tuple) -> float:
    height, width = shape[:2]
    rect = order_points(points)
    area = cv2.contourArea(rect)
    coverage = area / float(height * width)
    if coverage < 0.18 or coverage > 0.96:
        return -1.0
    return 1.4 + min(coverage, 0.8)


def _page_brightness_score(gray: np.ndarray, points: np.ndarray) -> float:
    height, width = gray.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.round(order_points(points)).astype(np.int32)
    if polygon.shape != (4, 2):
        return -1.0
    cv2.fillConvexPoly(mask, polygon, 255)
    inside = gray[mask > 0]
    if inside.size < 100:
        return -1.0
    page_white = float(np.percentile(inside, 75))
    dark_fraction = float((inside < page_white - 48).mean())
    if dark_fraction > 0.32:
        return -1.0
    return 1.6 - dark_fraction


def _contours(binary: np.ndarray):
    found = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return found[0] if len(found) == 2 else found[1]


def _edge_quads(image: np.ndarray) -> list[np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    quads: list[np.ndarray] = []
    for contour in _contours(edges):
        quad = _quad_from_contour(contour)
        if quad is not None:
            quads.append(quad)
    return quads


def _paper_quads(image: np.ndarray) -> list[np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _threshold, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    foreground = gray[mask > 0]
    background = gray[mask == 0]
    if foreground.size and background.size and float(foreground.mean()) < float(background.mean()):
        mask = cv2.bitwise_not(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    quads: list[np.ndarray] = []
    for contour in _contours(mask):
        quad = _quad_from_contour(contour)
        if quad is not None:
            quads.append(quad)
    return quads


def _quad_from_contour(contour: np.ndarray) -> np.ndarray | None:
    area = cv2.contourArea(contour)
    if area < 1000:
        return None
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        return approx.reshape(4, 2).astype(np.float32)
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype(np.float32)
    box_area = cv2.contourArea(box)
    if box_area <= 1:
        return None
    if area / box_area < 0.82:
        return None
    return box


def _quad_score(points: np.ndarray, shape: tuple) -> float:
    height, width = shape[:2]
    rect = order_points(points)
    if not _quad_is_usable(rect, shape):
        return -1.0
    area = cv2.contourArea(rect)
    coverage = area / float(height * width)
    # A quad that is basically the whole frame is a scan, not a page on a desk.
    if coverage > 0.94 or coverage < 0.12:
        return -1.0
    top_left, top_right, bottom_right, bottom_left = rect

    def corner_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        first = a - b
        second = c - b
        denom = float(np.linalg.norm(first) * np.linalg.norm(second))
        if denom < 1e-6:
            return 0.0
        cosine = float(np.clip(np.dot(first, second) / denom, -1.0, 1.0))
        return float(np.degrees(np.arccos(cosine)))

    angles = [
        corner_angle(bottom_left, top_left, top_right),
        corner_angle(top_left, top_right, bottom_right),
        corner_angle(top_right, bottom_right, bottom_left),
        corner_angle(bottom_right, bottom_left, top_left),
    ]
    if any(angle < 55 or angle > 125 for angle in angles):
        return -1.0
    rectangularity = 1.0 - (sum(abs(angle - 90.0) for angle in angles) / 360.0)
    coverage_bonus = min(coverage, 0.85)
    full_frame_penalty = max(0.0, coverage - 0.9) * 4.0
    return rectangularity * 2.2 + coverage_bonus - full_frame_penalty


def _quad_is_usable(rect: np.ndarray, shape: tuple) -> bool:
    if rect.shape != (4, 2) or not np.isfinite(rect).all():
        return False
    area = cv2.contourArea(rect.astype(np.float32))
    if area < 400:
        return False
    contour = rect.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(contour):
        return False
    height, width = shape[:2]
    xs = rect[:, 0]
    ys = rect[:, 1]
    if xs.min() < -width * 0.05 or ys.min() < -height * 0.05:
        return False
    if xs.max() > width * 1.05 or ys.max() > height * 1.05:
        return False
    return True
