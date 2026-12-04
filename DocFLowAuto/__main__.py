"""Start the window, or process one folder from the command line."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="docflow-auto",
        description="Prepare scanned documents offline for a government portal upload.",
    )
    parser.add_argument("--process", type=Path, help="Process a folder and exit, without opening the window.")
    parser.add_argument("--output", type=Path, help="Output folder. The default is <input>/Processed.")
    parser.add_argument("--no-ocr", action="store_true", help="Do not run local Tesseract.")
    parser.add_argument("--grayscale", action="store_true", help="Write document pages in grayscale.")
    parser.add_argument("--grouping", choices=("by_type", "per_file"), default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    if args.process:
        from DocFLowAuto.batch import run_folder
        from DocFLowAuto.config import load_app_config

        settings, profiles = load_app_config()
        if args.no_ocr:
            settings.use_ocr = False
        if args.grayscale:
            settings.grayscale = True
        if args.grouping:
            settings.page_grouping = args.grouping
        return run_folder(args.process, args.output, settings, profiles)
    from DocFLowAuto.gui.main_window import run_app

    return run_app()


if __name__ == "__main__":
    sys.exit(main())
