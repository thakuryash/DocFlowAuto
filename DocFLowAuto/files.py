"""Finding input files and hashing them without keeping a second copy.

A folder scan only looks at names and sizes. Opening the pixels is the slow,
memory-heavy part, so the window does that later, one batch at a time.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".pdf"}
BATCH_SIZE = 20
PAGE_LIMIT = 20
MAX_FILE_BYTES = 80 * 1024 * 1024
_PROGRESS_EVERY = 25


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_looks_signed(path: Path) -> bool:
    """Return True when the PDF has a digital-signature dictionary.

    A signed file has a ``/ByteRange`` covering the bytes that were hashed
    and a ``/Sig`` field. Re-saving that file would break the signature, so
    callers copy the original bytes instead of rebuilding the PDF.
    """

    has_range = False
    has_sig = False
    try:
        handle = path.open("rb")
    except OSError:
        return False
    with handle:
        previous = b""
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            data = previous + chunk
            if b"/ByteRange" in data:
                has_range = True
            if b"/Sig" in data:
                has_sig = True
            if has_range and has_sig:
                return True
            previous = data[-64:]
    return False


@dataclass(frozen=True)
class SkippedFile:
    """One file that was not opened, with a reason the window can show."""

    name: str
    reason: str


@dataclass(frozen=True)
class ScanResult:
    """Supported files, files we refused, and how many Processed files were left out."""

    accepted: list[Path]
    skipped: list[SkippedFile]
    processed_skipped: int = 0


@dataclass(frozen=True)
class CatalogEntry:
    """One file to open, and the first PDF page that belongs in this batch."""

    path: Path
    page_start: int = 0


def iter_input_files(paths: list[Path]) -> list[Path]:
    """Collect supported files. ``Processed`` folders are skipped.

    Exports live in a ``Processed`` directory next to the scans. Skipping that
    name stops a second run from picking up its own output.
    """

    return scan_inputs(paths).accepted


def scan_inputs(
    paths: list[Path],
    on_progress=None,
    max_bytes: int = MAX_FILE_BYTES,
) -> ScanResult:
    """List files without decoding them.

    ``on_progress(looked, accepted, skipped)`` may return False to stop early.
    Unsupported, empty, and oversized files are counted as skipped. A folder
    named Processed is not searched, because that is where exports are written.
    """

    accepted: list[Path] = []
    skipped: list[SkippedFile] = []
    seen: set[str] = set()
    counts = {"processed": 0, "looked": 0, "stop": False}

    def note() -> bool:
        counts["looked"] += 1
        if counts["stop"]:
            return False
        if on_progress is None:
            return True
        if counts["looked"] % _PROGRESS_EVERY != 0:
            return True
        decision = on_progress(counts["looked"], len(accepted), len(skipped))
        if decision is False:
            counts["stop"] = True
            return False
        return True

    for raw in paths:
        if counts["stop"]:
            break
        path = Path(raw)
        if path.is_dir():
            _scan_folder(path, path, accepted, skipped, seen, max_bytes, counts, note)
        else:
            extra = _consider(path, accepted, skipped, seen, max_bytes, explicit=True)
            counts["processed"] += extra
            if not note():
                break
    if on_progress is not None and not counts["stop"]:
        on_progress(counts["looked"], len(accepted), len(skipped))
    accepted.sort(key=lambda item: str(item).lower())
    return ScanResult(accepted, skipped, counts["processed"])


def batch_count(total: int, size: int = BATCH_SIZE) -> int:
    if total <= 0:
        return 0
    return (total + size - 1) // size


def batch_bounds(total: int, index: int, size: int = BATCH_SIZE) -> tuple[int, int]:
    """Return the half-open file range for one batch. An empty range means past the end."""

    if total <= 0 or index < 0:
        return 0, 0
    start = index * size
    if start >= total:
        return total, total
    return start, min(total, start + size)


def batch_status(total: int, index: int, size: int = BATCH_SIZE) -> str:
    count = batch_count(total, size)
    if count == 0:
        return "No supported files to open."
    start, end = batch_bounds(total, index, size)
    return (
        f"Batch {index + 1} of {count} · files {start + 1}–{end} of {total}. "
        "Process batch handles the files on screen. Next batch loads the following ones."
    )


def describe_skips(result: ScanResult, example_limit: int = 8) -> str:
    """Group skipped files by reason so a large folder does not become a huge list."""

    lines: list[str] = []
    if result.processed_skipped:
        lines.append(f"{result.processed_skipped} file(s) in Processed folders were left out.")
    groups: dict[str, list[str]] = {}
    for item in result.skipped:
        groups.setdefault(item.reason, []).append(item.name)
    if not lines and not groups:
        return "Nothing was skipped."
    for reason in sorted(groups):
        names = groups[reason]
        lines.append(f"{len(names)} {reason}")
        for name in names[:example_limit]:
            lines.append(f"  {name}")
        extra = len(names) - example_limit
        if extra > 0:
            lines.append(f"  and {extra} more")
    return "\n".join(lines)


def insert_continuation(
    entries: list[CatalogEntry],
    batch_index: int,
    path: Path,
    next_page: int,
    placed: int,
    batch_size: int = BATCH_SIZE,
) -> tuple[list[CatalogEntry], int]:
    """Queue the rest of a long PDF at the front of the next batch, once."""

    entry = CatalogEntry(Path(path), next_page)
    if entry in entries:
        return entries, placed
    insert_at = min((batch_index + 1) * batch_size, len(entries)) + placed
    updated = list(entries)
    updated.insert(insert_at, entry)
    return updated, placed + 1


def _scan_folder(folder, root, accepted, skipped, seen, max_bytes, counts, note) -> None:
    try:
        children = list(folder.iterdir())
    except OSError:
        skipped.append(SkippedFile(folder.name, "could not be read"))
        note()
        return
    for child in children:
        if counts["stop"]:
            return
        try:
            is_dir = child.is_dir()
        except OSError:
            skipped.append(SkippedFile(child.name, "could not be read"))
            note()
            continue
        if is_dir:
            if child.name.lower() == "processed" and child.resolve() != root.resolve():
                counts["processed"] += _count_files(child)
                note()
                continue
            _scan_folder(child, root, accepted, skipped, seen, max_bytes, counts, note)
            continue
        counts["processed"] += _consider(child, accepted, skipped, seen, max_bytes, explicit=False)
        if not note():
            return


def _consider(path: Path, accepted, skipped, seen, max_bytes, explicit: bool) -> int:
    if explicit and any(part.lower() == "processed" for part in path.parts[:-1]):
        return 1
    try:
        if not path.is_file():
            return 0
        size = path.stat().st_size
    except OSError:
        skipped.append(SkippedFile(path.name, "could not be read"))
        return 0
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        skipped.append(SkippedFile(path.name, "not a JPG, PNG, WEBP, or PDF"))
        return 0
    if size == 0:
        skipped.append(SkippedFile(path.name, "empty"))
        return 0
    if size > max_bytes:
        skipped.append(SkippedFile(path.name, "larger than 80 MB"))
        return 0
    try:
        key = str(path.resolve())
    except OSError:
        skipped.append(SkippedFile(path.name, "could not be read"))
        return 0
    if key in seen:
        return 0
    seen.add(key)
    accepted.append(path)
    return 0


def _count_files(folder: Path) -> int:
    total = 0
    try:
        children = list(folder.iterdir())
    except OSError:
        return 0
    for child in children:
        try:
            if child.is_dir():
                total += _count_files(child)
            elif child.is_file():
                total += 1
        except OSError:
            continue
    return total


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
    cleaned = cleaned.strip("._") or "document"
    return cleaned[:80]
