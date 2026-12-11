"""Background work so the window stays responsive.

Each run has an id. The window ignores a result when a newer run has started.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from DocFLowAuto.config import Profile
from DocFLowAuto.duplicates import mark_duplicates
from DocFLowAuto.export import export_batch
from DocFLowAuto.files import PAGE_LIMIT, scan_inputs
from DocFLowAuto.loader import load_document
from DocFLowAuto.models import DocumentType, LoadedPage, PageResult, ProcessSettings
from DocFLowAuto.pipeline import process_page
from DocFLowAuto.report import write_report


class ScanWorker(QThread):
    """List a folder without decoding. Progress is file counts, not pixels."""

    progress = Signal(int, int, int, int)
    finished_scan = Signal(int, object)
    failed = Signal(str)

    def __init__(self, paths: list[Path], run_id: int) -> None:
        super().__init__()
        self.paths = paths
        self.run_id = run_id

    def run(self) -> None:
        try:
            def on_progress(looked: int, accepted: int, skipped: int) -> bool:
                self.progress.emit(self.run_id, looked, accepted, skipped)
                return not self.isInterruptionRequested()

            result = scan_inputs(self.paths, on_progress=on_progress)
        except Exception:
            self.failed.emit("The folder could not be read.")
            return
        if self.isInterruptionRequested():
            return
        self.finished_scan.emit(self.run_id, result)


class LoadWorker(QThread):
    """Open one batch. A long PDF reports the next page instead of loading the rest."""

    loaded = Signal(int, object)
    file_done = Signal(int, int, int)
    continued = Signal(int, str, int)
    failed = Signal(str)
    finished_ok = Signal(int)

    def __init__(
        self,
        jobs: list[tuple[Path, int]],
        max_edge: int,
        run_id: int,
        page_limit: int = PAGE_LIMIT,
    ) -> None:
        super().__init__()
        self.jobs = jobs
        self.max_edge = max_edge
        self.run_id = run_id
        self.page_limit = page_limit

    def run(self) -> None:
        total = len(self.jobs)
        try:
            for done, (path, page_start) in enumerate(self.jobs, start=1):
                if self.isInterruptionRequested():
                    return
                outcome = load_document(path, self.max_edge, page_start=page_start, page_limit=self.page_limit)
                for page in outcome.pages:
                    if self.isInterruptionRequested():
                        return
                    self.loaded.emit(self.run_id, page)
                if outcome.next_page is not None:
                    self.continued.emit(self.run_id, str(path), int(outcome.next_page))
                self.file_done.emit(self.run_id, done, total)
        except Exception:
            self.failed.emit("A file could not be opened.")
        self.finished_ok.emit(self.run_id)


class ProcessWorker(QThread):
    progressed = Signal(int, int)
    item_ready = Signal(int, int, object)
    duplicates_ready = Signal(int, object)
    failed = Signal(str)

    def __init__(
        self,
        jobs: list[tuple[int, LoadedPage, ProcessSettings, DocumentType | None]],
        profiles: dict[DocumentType, Profile],
        run_id: int,
    ) -> None:
        super().__init__()
        self.jobs = jobs
        self.profiles = profiles
        self.run_id = run_id

    def run(self) -> None:
        results: list[PageResult] = []
        try:
            total = len(self.jobs)
            for done, (index, page, settings, locked) in enumerate(self.jobs, start=1):
                if self.isInterruptionRequested():
                    return
                result = process_page(page, settings, self.profiles, locked)
                results.append(result)
                self.item_ready.emit(self.run_id, index, result)
                self.progressed.emit(done, total)
            groups = mark_duplicates(results)
        except Exception:
            self.failed.emit("Processing stopped because of an unexpected failure.")
            return
        self.duplicates_ready.emit(self.run_id, groups)


class ExportWorker(QThread):
    finished_ok = Signal(int, object, object)
    failed = Signal(str)

    def __init__(
        self,
        items: list[PageResult],
        output_dir: Path,
        settings: ProcessSettings,
        profiles: dict[DocumentType, Profile],
        run_id: int,
    ) -> None:
        super().__init__()
        self.items = items
        self.output_dir = output_dir
        self.settings = settings
        self.profiles = profiles
        self.run_id = run_id

    def run(self) -> None:
        try:
            records = export_batch(self.items, self.output_dir, self.settings, self.profiles)
            json_path, csv_path = write_report(self.output_dir, records)
        except Exception:
            self.failed.emit("Export stopped because of an unexpected failure.")
            return
        self.finished_ok.emit(self.run_id, records, (json_path, csv_path))
