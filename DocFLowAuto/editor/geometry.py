"""Crop, resize, and zoom in document pixels.

The frame is the crop window in image coordinates. Canvas zoom is only a
display scale: screen drags are divided by it before they reach these
functions, so a handle moved at 200% view changes the same document edges
as that handle moved at 100%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

HANDLES = ("nw", "n", "ne", "e", "se", "s", "sw", "w")
MIN_FRAME = 16.0
ZOOM_MIN = 0.05
ZOOM_MAX = 8.0


@dataclass(frozen=True)
class FrameEdit:
    """Placement of the source image under a crop frame.

    ``photo_zoom`` scales the image inside the frame. ``stretch_x`` and
    ``stretch_y`` let a free resize change width and height separately.
    ``offset`` is the image origin in frame pixels. None of these fields
    describe the on-screen canvas zoom.
    """

    frame_w: float
    frame_h: float
    offset_x: float = 0.0
    offset_y: float = 0.0
    photo_zoom: float = 1.0
    stretch_x: float = 1.0
    stretch_y: float = 1.0
    lock_aspect: bool = False
    aspect_w: float = 1.0
    aspect_h: float = 1.0


def full_frame(width: float, height: float) -> FrameEdit:
    """Show the whole image at one source pixel per frame pixel."""

    return FrameEdit(frame_w=max(MIN_FRAME, float(width)), frame_h=max(MIN_FRAME, float(height)))


def scale_x(edit: FrameEdit) -> float:
    return edit.photo_zoom * edit.stretch_x


def scale_y(edit: FrameEdit) -> float:
    return edit.photo_zoom * edit.stretch_y


def document_delta(screen_dx: float, screen_dy: float, view_scale: float) -> tuple[float, float]:
    """Convert a screen drag into frame pixels.

    Canvas zoom changes ``view_scale`` only. Photo zoom is not involved.
    """

    scale = view_scale if abs(view_scale) > 1e-6 else 1.0
    return screen_dx / scale, screen_dy / scale


def handle_points(edit: FrameEdit) -> dict[str, tuple[float, float]]:
    width, height = edit.frame_w, edit.frame_h
    return {
        "nw": (0.0, 0.0),
        "n": (width / 2.0, 0.0),
        "ne": (width, 0.0),
        "e": (width, height / 2.0),
        "se": (width, height),
        "s": (width / 2.0, height),
        "sw": (0.0, height),
        "w": (0.0, height / 2.0),
    }


def screen_handle(
    edit: FrameEdit,
    handle: str,
    origin_x: float,
    origin_y: float,
    view_scale: float,
) -> tuple[float, float]:
    x, y = handle_points(edit)[handle]
    return origin_x + x * view_scale, origin_y + y * view_scale


def hit_handle(
    edit: FrameEdit,
    x: float,
    y: float,
    origin_x: float,
    origin_y: float,
    view_scale: float,
    radius: float = 8.0,
) -> str | None:
    """Return the handle under a screen point, if the click is within ``radius``."""

    found = None
    best = radius
    for name in HANDLES:
        sx, sy = screen_handle(edit, name, origin_x, origin_y, view_scale)
        distance = math.hypot(sx - x, sy - y)
        if distance <= best:
            found = name
            best = distance
    return found


def fit_view_scale(frame_w: float, frame_h: float, view_w: float, view_h: float, padding: float = 48.0) -> float:
    """Canvas zoom that fits the frame in the widget. It does not change the frame."""

    available_w = max(1.0, view_w - padding)
    available_h = max(1.0, view_h - padding)
    return min(available_w / max(frame_w, 1.0), available_h / max(frame_h, 1.0))


def pan(edit: FrameEdit, dx: float, dy: float) -> FrameEdit:
    """Move the photo under the frame. The frame size stays put."""

    if dx == 0 and dy == 0:
        return edit
    return replace(edit, offset_x=edit.offset_x + dx, offset_y=edit.offset_y + dy)


def source_bounds(edit: FrameEdit) -> tuple[float, float, float, float]:
    """Left, top, right, and bottom of the frame in source pixels."""

    zx = scale_x(edit) or 1.0
    zy = scale_y(edit) or 1.0
    left = -edit.offset_x / zx
    top = -edit.offset_y / zy
    return left, top, left + edit.frame_w / zx, top + edit.frame_h / zy


def set_source_bounds(edit: FrameEdit, left: float, top: float, right: float, bottom: float) -> FrameEdit:
    """Set the crop edges. Photo zoom stays, so the frame grows or shrinks."""

    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top
    zx = scale_x(edit) or 1.0
    zy = scale_y(edit) or 1.0
    width = max(MIN_FRAME, (right - left) * zx)
    height = max(MIN_FRAME, (bottom - top) * zy)
    return replace(edit, frame_w=width, frame_h=height, offset_x=-left * zx, offset_y=-top * zy)


def set_photo_zoom(edit: FrameEdit, zoom: float) -> FrameEdit:
    """Scale the photo around the frame center. The frame itself does not move."""

    zoom = min(ZOOM_MAX, max(ZOOM_MIN, float(zoom)))
    if math.isclose(zoom, edit.photo_zoom):
        return edit
    center_x = edit.frame_w / 2.0
    center_y = edit.frame_h / 2.0
    source_x = (center_x - edit.offset_x) / (scale_x(edit) or 1.0)
    source_y = (center_y - edit.offset_y) / (scale_y(edit) or 1.0)
    return replace(
        edit,
        photo_zoom=zoom,
        offset_x=center_x - source_x * zoom * edit.stretch_x,
        offset_y=center_y - source_y * zoom * edit.stretch_y,
    )


def set_offset(edit: FrameEdit, x: float, y: float) -> FrameEdit:
    return replace(edit, offset_x=float(x), offset_y=float(y))


def recenter_for_rotation(edit: FrameEdit, old_w: float, old_h: float, new_w: float, new_h: float) -> FrameEdit:
    """Keep the image center in the frame when a rotation changes its bounds."""

    zx = scale_x(edit) or 1.0
    zy = scale_y(edit) or 1.0
    center_x = edit.offset_x + old_w * zx / 2.0
    center_y = edit.offset_y + old_h * zy / 2.0
    return replace(edit, offset_x=center_x - new_w * zx / 2.0, offset_y=center_y - new_h * zy / 2.0)


def set_lock(edit: FrameEdit, locked: bool) -> FrameEdit:
    """Lock keeps the current frame shape. Unlock leaves the pixels alone."""

    if not locked:
        return replace(edit, lock_aspect=False)
    return replace(edit, lock_aspect=True, aspect_w=edit.frame_w, aspect_h=edit.frame_h)


def set_frame_size(edit: FrameEdit, width: float | None = None, height: float | None = None) -> FrameEdit:
    """Resize the photo. The source window stays, so this is not a crop."""

    new_w = edit.frame_w if width is None else max(MIN_FRAME, float(width))
    new_h = edit.frame_h if height is None else max(MIN_FRAME, float(height))
    if edit.lock_aspect and edit.aspect_h:
        if width is not None:
            new_h = max(MIN_FRAME, new_w * edit.aspect_h / edit.aspect_w)
        elif height is not None:
            new_w = max(MIN_FRAME, new_h * edit.aspect_w / edit.aspect_h)
    return _scale_frame(edit, new_w, new_h)


def crop_handle(edit: FrameEdit, handle: str, dx: float, dy: float) -> FrameEdit:
    """Move a crop edge. The photo stays still and the window changes."""

    proposed = _crop_free(edit, handle, dx, dy)
    if proposed is edit or not edit.lock_aspect:
        return proposed
    return _fit_aspect(edit, proposed, handle)


def resize_handle(edit: FrameEdit, handle: str, dx: float, dy: float) -> FrameEdit:
    """Scale the photo from a handle. The same source pixels stay in the frame."""

    width, height = edit.frame_w, edit.frame_h
    dw = dx if "e" in handle else (-dx if "w" in handle else 0.0)
    dh = dy if "s" in handle else (-dy if "n" in handle else 0.0)
    new_w = max(MIN_FRAME, width + dw)
    new_h = max(MIN_FRAME, height + dh)
    if edit.lock_aspect and edit.aspect_w and edit.aspect_h:
        if handle in ("e", "w"):
            new_h = max(MIN_FRAME, new_w * edit.aspect_h / edit.aspect_w)
        elif handle in ("n", "s"):
            new_w = max(MIN_FRAME, new_h * edit.aspect_w / edit.aspect_h)
        else:
            rel_w = abs(new_w - width) / width
            rel_h = abs(new_h - height) / height
            if rel_w >= rel_h:
                new_h = max(MIN_FRAME, new_w * edit.aspect_h / edit.aspect_w)
            else:
                new_w = max(MIN_FRAME, new_h * edit.aspect_w / edit.aspect_h)
    return _scale_frame(edit, new_w, new_h)


def set_aspect(edit: FrameEdit, name: str, passport_w: float = 35.0, passport_h: float = 45.0) -> FrameEdit:
    """Crop the current frame to Free, Square, or a passport ratio.

    The largest matching rectangle is kept and centered. The photo is not scaled.
    """

    if name == "free":
        return replace(edit, lock_aspect=False)
    if name == "square":
        aspect_w, aspect_h = 1.0, 1.0
    else:
        aspect_w = max(1.0, float(passport_w))
        aspect_h = max(1.0, float(passport_h))
    ratio = aspect_w / aspect_h
    current = edit.frame_w / edit.frame_h
    if current > ratio:
        new_w = edit.frame_h * ratio
        new_h = edit.frame_h
    else:
        new_w = edit.frame_w
        new_h = edit.frame_w / ratio
    new_w = max(MIN_FRAME, new_w)
    new_h = max(MIN_FRAME, new_h)
    dx = (edit.frame_w - new_w) / 2.0
    dy = (edit.frame_h - new_h) / 2.0
    return replace(
        edit,
        frame_w=new_w,
        frame_h=new_h,
        offset_x=edit.offset_x - dx,
        offset_y=edit.offset_y - dy,
        lock_aspect=True,
        aspect_w=aspect_w,
        aspect_h=aspect_h,
    )


def _scale_frame(edit: FrameEdit, new_w: float, new_h: float) -> FrameEdit:
    """Scale the frame and the photo together so the crop contents stay."""

    if math.isclose(new_w, edit.frame_w) and math.isclose(new_h, edit.frame_h):
        return edit
    sx = new_w / edit.frame_w
    sy = new_h / edit.frame_h
    return replace(
        edit,
        frame_w=new_w,
        frame_h=new_h,
        stretch_x=edit.stretch_x * sx,
        stretch_y=edit.stretch_y * sy,
        offset_x=edit.offset_x * sx,
        offset_y=edit.offset_y * sy,
    )


def _crop_free(edit: FrameEdit, handle: str, dx: float, dy: float) -> FrameEdit:
    width, height = edit.frame_w, edit.frame_h
    offset_x, offset_y = edit.offset_x, edit.offset_y
    if "w" in handle:
        dx = min(dx, width - MIN_FRAME)
        width -= dx
        offset_x -= dx
    elif "e" in handle:
        dx = max(dx, MIN_FRAME - width)
        width += dx
    if "n" in handle:
        dy = min(dy, height - MIN_FRAME)
        height -= dy
        offset_y -= dy
    elif "s" in handle:
        dy = max(dy, MIN_FRAME - height)
        height += dy
    if width == edit.frame_w and height == edit.frame_h and offset_x == edit.offset_x and offset_y == edit.offset_y:
        return edit
    return replace(edit, frame_w=width, frame_h=height, offset_x=offset_x, offset_y=offset_y)


def _fit_aspect(before: FrameEdit, proposed: FrameEdit, handle: str) -> FrameEdit:
    ratio = before.aspect_w / before.aspect_h if before.aspect_h else 1.0
    width, height = proposed.frame_w, proposed.frame_h
    offset_x, offset_y = proposed.offset_x, proposed.offset_y
    if handle in ("e", "w"):
        height = max(MIN_FRAME, width / ratio)
        offset_y = before.offset_y - (height - before.frame_h) / 2.0
    elif handle in ("n", "s"):
        width = max(MIN_FRAME, height * ratio)
        offset_x = before.offset_x - (width - before.frame_w) / 2.0
    else:
        rel_w = abs(width - before.frame_w) / before.frame_w
        rel_h = abs(height - before.frame_h) / before.frame_h
        if rel_w >= rel_h:
            target_h = max(MIN_FRAME, width / ratio)
            if "n" in handle:
                offset_y -= target_h - height
            height = target_h
        else:
            target_w = max(MIN_FRAME, height * ratio)
            if "w" in handle:
                offset_x -= target_w - width
            width = target_w
    return replace(before, frame_w=width, frame_h=height, offset_x=offset_x, offset_y=offset_y)
