"""Finding input files and hashing them without keeping a second copy."""

from __future__ import annotations

import hashlib
from pathlib import Path

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".pdf"}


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


def iter_input_files(paths: list[Path]) -> list[Path]:
    """Collect supported files. ``Processed`` folders are skipped.

    Exports live in a ``Processed`` directory next to the scans. Skipping that
    name stops a second run from picking up its own output.
    """

    found: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        path = Path(raw)
        candidates = _walk(path) if path.is_dir() else [path]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if _inside_processed(candidate, stop_at=path if path.is_dir() else None):
                continue
            key = str(candidate.resolve())
            if key in seen:
                continue
            seen.add(key)
            found.append(candidate)
    found.sort(key=lambda item: str(item).lower())
    return found


def _walk(folder: Path) -> list[Path]:
    files: list[Path] = []
    for child in sorted(folder.rglob("*")):
        if not child.is_file():
            continue
        if any(part.lower() == "processed" for part in child.relative_to(folder).parts[:-1]):
            continue
        files.append(child)
    return files


def _inside_processed(candidate: Path, stop_at: Path | None) -> bool:
    if stop_at is not None:
        return False
    return any(part.lower() == "processed" for part in candidate.parts[:-1])


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
    cleaned = cleaned.strip("._") or "document"
    return cleaned[:80]
