"""Processing report. Filenames are included; recognized text is not."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from DocFLowAuto import __version__
from DocFLowAuto.models import ExportRecord


def write_report(output_dir: Path, records: list[ExportRecord]) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "application": "DocFlow Auto",
        "version": __version__,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "items": [
            {
                "source_filename": record.source_filename,
                "source_page": record.source_page,
                "document_type": record.document_type,
                "validation_status": record.validation_status,
                "warnings": record.warnings,
                "outputs": record.outputs,
            }
            for record in records
        ],
    }
    json_path = output_dir / "processing_report.json"
    csv_path = output_dir / "processing_report.csv"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "source_filename",
                "source_page",
                "document_type",
                "validation_status",
                "output_files",
                "output_bytes",
                "warnings",
            ]
        )
        for record in records:
            files = "; ".join(str(item["path"]) for item in record.outputs)
            total = sum(int(item["bytes"]) for item in record.outputs)
            writer.writerow(
                [
                    record.source_filename,
                    record.source_page,
                    record.document_type,
                    record.validation_status,
                    files,
                    total,
                    " | ".join(record.warnings),
                ]
            )
    return json_path, csv_path
