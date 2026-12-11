"""Undo snapshots for one photo.

A snapshot is the document edit, not a bitmap. Canvas zoom is absent on
purpose: undoing must restore crop, size, position, photo zoom, rotation,
and colour without changing how far the workspace is zoomed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from DocFLowAuto.editor.geometry import FrameEdit


@dataclass(frozen=True)
class Snapshot:
    frame: FrameEdit
    rotation: float = 0.0
    flip_h: bool = False
    flip_v: bool = False
    brightness: int = 0
    contrast: int = 0
    color_amount: int = 100
    hue: int = 0
    saturation: int = 0

    def with_frame(self, frame: FrameEdit) -> Snapshot:
        return replace(self, frame=frame)


def wrap_degrees(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


class History:
    """One undo stack. ``commit`` ignores a snapshot equal to the current one."""

    def __init__(self, current: Snapshot) -> None:
        self.current = current
        self._undo: list[Snapshot] = []
        self._redo: list[Snapshot] = []

    def commit(self, new: Snapshot) -> None:
        if new == self.current:
            return
        self._undo.append(self.current)
        self.current = new
        self._redo.clear()

    def undo(self) -> Snapshot:
        if not self._undo:
            return self.current
        self._redo.append(self.current)
        self.current = self._undo.pop()
        return self.current

    def redo(self) -> Snapshot:
        if not self._redo:
            return self.current
        self._undo.append(self.current)
        self.current = self._redo.pop()
        return self.current

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_depth(self) -> int:
        return len(self._undo)

    def truncate_undo(self, depth: int) -> None:
        del self._undo[max(0, depth) :]
        self._redo.clear()
