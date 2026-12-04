"""Background work so the window stays responsive.

Each run has an id. The window ignores a result when a newer run has started.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from DocFLowAuto.config import Profile
from DocFLowAuto.duplicates import mark_duplicates
from DocFLowAuto.export import export_batch
from DocFLowAuto.loader import load_file
from DocFLowAuto.models import DocumentType, LoadedPage, PageResult, ProcessSettings
from DocFLowAuto.pipeline import process_page
from DocFLowAuto.report import write_report


class LoadWorker(QThread):
    loaded = Signal(int, object)
    failed = Signal(str)
    finished_ok = Signal()

    def __init__(self, paths: list[Path], max_edge: int, run_id: int) -> None:
        super().__init__()
        self.paths = paths
        self.max_edge = max_edge
        self.run_id = run_id

    def run(self) -> None:
        try:
            for path in self.paths:
                if self.isInterruptionRequested():
                    return
                for page in load_file(path, self.max_edge):
                    self.loaded.emit(self.run_id, page)
        except Exception:
            self.failed.emit("A file could not be opened.")
        self.finished_ok.emit()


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
