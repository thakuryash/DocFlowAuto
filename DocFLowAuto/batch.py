"""Folder batch used by the command line. The window calls the same functions."""

from __future__ import annotations

from pathlib import Path

from DocFLowAuto.config import Profile, load_app_config
from DocFLowAuto.duplicates import mark_duplicates
from DocFLowAuto.export import export_batch
from DocFLowAuto.files import describe_skips, scan_inputs
from DocFLowAuto.loader import load_file
from DocFLowAuto.models import DocumentType, PageResult, ProcessSettings
from DocFLowAuto.pipeline import process_page
from DocFLowAuto.report import write_report


def run_folder(
    folder: Path,
    output: Path | None = None,
    settings: ProcessSettings | None = None,
    profiles: dict[DocumentType, Profile] | None = None,
) -> int:
    folder = Path(folder)
    if settings is None or profiles is None:
        loaded_settings, loaded_profiles = load_app_config()
        settings = settings or loaded_settings
        profiles = profiles or loaded_profiles
    output_dir = Path(output) if output is not None else folder / "Processed"
    scanned = scan_inputs([folder])
    files = scanned.accepted
    if scanned.skipped or scanned.processed_skipped:
        print(describe_skips(scanned))
    if not files:
        print("No supported documents were found in that folder.")
        return 1
    items: list[PageResult] = []
    for path in files:
        for page in load_file(path, settings.max_working_edge):
            items.append(process_page(page, settings, profiles))
    groups = mark_duplicates(items)
    if groups:
        print(f"Duplicate groups found: {len(groups)}. No original file was deleted.")
    records = export_batch(items, output_dir, settings, profiles)
    write_report(output_dir, records)
    errors = sum(1 for record in records if record.validation_status == "error")
    reviews = sum(1 for record in records if record.validation_status == "review")
    print(f"Exported to {output_dir}. Errors: {errors}. Needs review: {reviews}.")
    return 1 if errors else 0
