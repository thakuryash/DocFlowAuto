"""Quarter-turns and small skew.

Projection scoring can tell a sideways page from an upright one because text
lines pile ink onto a few rows. It cannot tell upside down from upright: both
still have horizontal lines. Upside-down correction is left to Tesseract OSD
when that program is installed, and otherwise to the operator.
"""

from __future__ import annotations

import cv2
import numpy as np


def rotate_clockwise(image: np.ndarray, quarters: int) -> np.ndarray:
    quarters %= 4
    if quarters == 0:
        return image
    code = {
        1: cv2.ROTATE_90_CLOCKWISE,
        2: cv2.ROTATE_180,
        3: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }[quarters]
    return np.ascontiguousarray(cv2.rotate(image, code))


def rotate_degrees(image: np.ndarray, clockwise_degrees: float) -> np.ndarray:
    """Rotate without clipping corners. New corners are white, not invented ink."""

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    # OpenCV's positive angle is counter-clockwise.
    matrix = cv2.getRotationMatrix2D(center, -clockwise_degrees, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    new_width = int((height * sine) + (width * cosine))
    new_height = int((height * cosine) + (width * sine))
    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]
    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return np.ascontiguousarray(rotated)


def horizontal_line_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.shape[0] < 16 or gray.shape[1] < 16:
        return 0.0
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _threshold, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    row_ink = binary.sum(axis=1).astype(np.float64)
    if row_ink.size < 8:
        return 0.0
    return float(row_ink.var())


def choose_clockwise_turns(image: np.ndarray, osd: tuple[int, float] | None = None) -> int:
    """Pick a quarter turn. OSD breaks ties and can correct upside-down pages.

    Projection cannot tell 90 degrees from 270 on a table, because both leave
    horizontal rules, and it cannot tell upright from upside down. OSD is used
    only when its confidence clears a threshold so a weak guess cannot spin a
    page that is already the right way up.
    """

    scores = [horizontal_line_score(rotate_clockwise(image, turn)) for turn in range(4)]
    if osd is not None:
        turns, confidence = osd
        turns %= 4
        if confidence >= 4.0:
            return turns
        # 180 degrees needs a stronger score. A weak upside-down guess on an
        # upright Aadhaar page was observed around 0.3 and must be ignored.
        if confidence >= 2.0 and turns in {1, 3}:
            return turns
        if confidence >= 2.5 and turns == 0:
            return turns
        sideways_tie = (
            scores[1] > scores[0] * 1.15
            and scores[3] > scores[0] * 1.15
            and abs(scores[1] - scores[3]) <= 0.15 * max(scores[1], scores[3], 1.0)
        )
        if confidence >= 1.3 and turns in {1, 3} and sideways_tie:
            return turns
    return projection_clockwise_turns(image)


def projection_clockwise_turns(image: np.ndarray) -> int:
    """Return 0, 1, or 3. Never 2: a 180 degree flip is not decided here."""

    scores = [horizontal_line_score(rotate_clockwise(image, turn)) for turn in (0, 1, 3)]
    mapping = {0: 0, 1: 1, 2: 3}
    best_index = int(np.argmax(scores))
    best_turn = mapping[best_index]
    if best_turn != 0 and scores[best_index] > scores[0] * 1.25:
        return best_turn
    return 0


def straighten_small_skew(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Fix a few degrees of skew. Both signs are tried; the clearer one is kept.

    Measuring the sign of a Hough line in image coordinates is easy to get
    backwards because the y axis points down. Scoring both directions avoids
    that class of bug, and a correction that does not help is discarded.
    """

    angle = _horizontal_skew_degrees(image)
    if abs(angle) < 0.4 or abs(angle) > 12:
        return image, 0.0
    base = horizontal_line_score(image)
    options = [(image, 0.0, base)]
    for signed in (angle, -angle):
        rotated = rotate_degrees(image, signed)
        options.append((rotated, signed, horizontal_line_score(rotated)))
    chosen = max(options, key=lambda item: item[2])
    if chosen[2] < base * 1.03:
        return image, 0.0
    return chosen[0], float(chosen[1])


def _horizontal_skew_degrees(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_length = max(40, min(height, width) // 5)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=60,
        minLineLength=min_length,
        maxLineGap=16,
    )
    if lines is None:
        return 0.0
    samples: list[tuple[float, float]] = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        if abs(angle) <= 15:
            length = float(np.hypot(x2 - x1, y2 - y1))
            samples.append((angle, length))
    if len(samples) < 4:
        return 0.0
    median = _weighted_median(samples)
    deviations = [abs(angle - median) for angle, _weight in samples]
    if float(np.median(deviations)) > 3.0:
        return 0.0
    return median


def _weighted_median(samples: list[tuple[float, float]]) -> float:
    ordered = sorted(samples, key=lambda item: item[0])
    total = sum(weight for _angle, weight in ordered)
    if total <= 0:
        return 0.0
    running = 0.0
    for angle, weight in ordered:
        running += weight
        if running >= total / 2.0:
            return float(angle)
    return float(ordered[-1][0])
