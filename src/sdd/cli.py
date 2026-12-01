"""Command-line interface for read-only, bounded sensitive-data discovery."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

from . import __version__

DETECTORS = frozenset({"email", "phone", "taj", "dob", "person"})
WARNING_STATUSES = frozenset({
    "SCANNED_PARTIAL_WITH_WARNINGS",
    "SCANNED_PARTIAL_OCR_WITH_WARNINGS",
    "SCANNED_PARTIAL_WITH_FALLBACK",
})
ERROR_STATUSES = frozenset({
    "ERROR", "UNSUPPORTED_READER", "UNSUPPORTED_BINARY_CONTENT",
})
PROBLEMS = WARNING_STATUSES | ERROR_STATUSES


def parser():
    p = argparse.ArgumentParser(
        prog="sdd",
        description="Read-only, bounded personal identifier discovery for Linux",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = p.add_subparsers(dest="command", required=True)
    scan = commands.add_parser(
        "scan", help="scan one file or recursively scan a directory"
    )
    scan.add_argument("path", type=Path, help="input file or directory")
    scan.add_argument(
        "--output", type=Path,
        help="new private report directory, outside the input tree",
    )
    scan.add_argument(
        "--detectors", default="email,phone,taj,dob,person",
        help="comma-separated: email,phone,taj,dob,person (default: all five detectors)",
    )
    scan.add_argument("--exclude-detectors", default="", metavar="NAMES",
                      help="comma-separated detectors to disable, e.g. person,dob")
    scan.add_argument(
        "--patterns", type=Path, metavar="FILE",
        help="add trusted custom regex detectors from a TOML file",
    )
    scan.add_argument(
        "--model", default="hu_core_news_lg", help="installed spaCy model or local model directory for person NER"
    )
    scan.add_argument(
        "--no-ocr", dest="ocr", action="store_false",
        help="disable image and scanned-PDF OCR (enabled by default)",
    )
    scan.set_defaults(ocr=True)
    scan.add_argument(
        "--ocr-languages", default="hun", help="Tesseract codes (default: hun; e.g. eng,hun,deu,fra,spa,ita)"
    )
    scan.add_argument(
        "--ocr-pages", type=int, default=1,
        help="initial PDF pages to OCR (default: 1; any positive integer)",
    )
    scan.add_argument(
        "--sample-chars", type=int, default=10000,
        help="text characters per file (default: 10000; 0=no text-character cap, subject to reader safety limits)",
    )
    scan.add_argument("--workers", type=int, default=2,
                      help="parallel processes (default: 2; not a file limit)")
    scan.add_argument("--batch-files", type=int, default=16,
                      help="files per batch (default: 16; not a file limit)")
    scan.add_argument("--file-timeout", type=int, default=180)
    scan.add_argument(
        "--max-files", type=int, default=0, help="0 means unlimited"
    )
    scan.add_argument(
        "--phone-region", default="HU", help="phone-number region (HU, US, GB, DE, FR, IT, ES, AT, PL, CA, AU, ...)"
    )
    scan.add_argument(
        "--exclude-dir", action="append", default=[], metavar="NAME",
        help="exclude a directory by its name; can be repeated",
    )
    scan.add_argument(
        "--show-values", action="store_true",
        help="DANGER: store unmasked identifiers in findings.csv",
    )
    return p


def _check_ocr(languages):
    for binary in ("tesseract", "pdfinfo", "pdftoppm"):
        if shutil.which(binary) is None:
            raise ValueError(f"OCR prerequisite unavailable: {binary}")
    try:
        from PIL import Image  # noqa: F401; verify optional OCR extra
    except ImportError as exc:
        raise ValueError("OCR requires Pillow; install the SDD Python dependencies") from exc
    try:
        proc = subprocess.run(
            ["tesseract", "--list-langs"], capture_output=True,
            text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Cannot query Tesseract language packs") from exc
    available = {line.strip() for line in (proc.stdout + "\n" + proc.stderr).splitlines()}
    missing = set(languages) - available
    if missing:
        raise ValueError("Missing Tesseract languages: " + ", ".join(sorted(missing)))


def _check_model(model):
    try:
        import spacy
        nlp = spacy.load(model)
    except (ImportError, OSError) as exc:
        raise ValueError(
            f"Cannot load spaCy NER model: {model}. Install that model or "
            "use --exclude-detectors person."
        ) from exc
    try:
        if "ner" not in nlp.pipe_names:
            raise ValueError("The selected spaCy model has no NER component")
    finally:
        del nlp


def run(args):
    from . import engine  # Keep the optional/heavy dependencies out of --help.
    from .patterns import load_custom

    source = args.path.expanduser().absolute()
    if not source.exists() or source.is_symlink() or not (source.is_file() or source.is_dir()):
        raise ValueError("Input must be an existing regular file or directory, not a symlink")

    detectors = {item.strip().lower() for item in args.detectors.split(",") if item.strip()}
    excluded_detectors = {
        item.strip().lower() for item in args.exclude_detectors.split(",") if item.strip()
    }
    unknown = (detectors | excluded_detectors) - DETECTORS
    if unknown:
        raise ValueError("Unknown detector(s): " + ", ".join(sorted(unknown)))
    detectors.difference_update(excluded_detectors)
    if not detectors:
        raise ValueError("At least one detector must remain enabled")
    if "person" in detectors and not args.model:
        raise ValueError("PERSON detection requires --model")
    if min(args.workers, args.batch_files, args.file_timeout, args.ocr_pages) <= 0:
        raise ValueError("Workers, batch size, timeout and OCR pages must be positive")
    if args.sample_chars < 0 or args.max_files < 0:
        raise ValueError("--sample-chars and --max-files cannot be negative")
    if not args.phone_region.isalpha() or len(args.phone_region) != 2:
        raise ValueError("--phone-region must be a two-letter region code")

    languages = tuple(item.strip().lower() for item in args.ocr_languages.split(",") if item.strip())
    if not languages or any(not item.isalpha() for item in languages):
        raise ValueError("Use comma-separated Tesseract language codes")
    if args.ocr:
        _check_ocr(languages)
    if "person" in detectors:
        _check_model(args.model)
    # Validate custom rules before creating any report directory.
    load_custom(args.patterns)

    output = (
        args.output.expanduser().absolute() if args.output else
        Path.cwd() / "scan-results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    resolved_source = source.resolve()
    resolved_output = output.resolve(strict=False)
    if source.is_dir() and resolved_output.is_relative_to(resolved_source):
        raise ValueError("Output directory must be outside the input tree")
    if source.is_file() and resolved_output == resolved_source:
        raise ValueError("Output directory cannot be the input file")

    if args.show_values:
        print(
            "WARNING: --show-values stores unmasked identifiers; protect reports.",
            file=sys.stderr,
        )

    old_umask = os.umask(0o077)
    try:
        output.mkdir(parents=True, mode=0o700, exist_ok=False)
        os.chmod(output, 0o700)
        spool_dir = output / ".spool"
        spool_dir.mkdir(mode=0o700)
    finally:
        os.umask(old_umask)

    counts, excluded, infrastructure_errors = Counter(), Counter(), []
    entities = Counter()
    submitted_count = 0
    max_files_reached = False
    pending, batch = set(), []
    finding_count = 0
    issue_count = 0
    findings_path = output / "findings.csv"
    errors_path = output / "errors.csv"

    try:
        with engine.open_report(findings_path)[0] as findings_fp, \
             engine.open_report(errors_path)[0] as errors_fp:
            findings_writer = csv.DictWriter(findings_fp, fieldnames=engine.REPORT_FIELDS)
            errors_writer = csv.DictWriter(errors_fp, fieldnames=engine.REPORT_FIELDS)

            def collect(future):
                nonlocal finding_count, issue_count
                try:
                    records, spool = future.result()
                except Exception as exc:
                    infrastructure_errors.append(("WORKER_BATCH", type(exc).__name__))
                    return
                try:
                    with open(spool, newline="", encoding="utf-8") as fp:
                        for row in csv.DictReader(fp):
                            if row["type"]:
                                findings_writer.writerow(row)
                                finding_count += 1
                            else:
                                errors_writer.writerow(row)
                                issue_count += 1
                    for _group, path, status, found in records:
                        counts[status] += 1
                        entities.update(found)
                        # engine.py already writes ERROR and unsupported-reader
                        # records. Report warning-only statuses separately.
                        if status in WARNING_STATUSES:
                            errors_writer.writerow({
                                "path": path,
                                "status": status,
                                "notes": "Partial extraction, reader fallback or OCR warning; review coverage",
                            })
                            issue_count += 1
                except Exception as exc:
                    infrastructure_errors.append(("COLLECT", type(exc).__name__))
                finally:
                    try:
                        os.unlink(spool)
                    except OSError:
                        pass

            def submit(executor):
                nonlocal batch
                if batch:
                    pending.add(executor.submit(
                        engine.worker_batch,
                        (batch, 0, 20, args.batch_files, str(spool_dir)),
                    ))
                    batch = []

            try:
                with ProcessPoolExecutor(
                    max_workers=args.workers,
                    mp_context=get_context("spawn"),
                    initializer=engine.init_worker,
                    initargs=(
                        "all" if "person" in detectors else "off",
                        args.file_timeout, args.ocr,
                        args.model if "person" in detectors else None,
                        tuple(sorted(detectors)), args.show_values,
                        args.sample_chars, languages, args.ocr_pages,
                        args.phone_region.upper(),
                        str(args.patterns.expanduser().resolve()) if args.patterns else None,
                    ),
                ) as executor:
                    for path in engine.enumerate_files(
                        source, True, args.exclude_dir,
                        excluded, infrastructure_errors, args.ocr,
                    ):
                        if args.max_files and submitted_count >= args.max_files:
                            max_files_reached = True
                            break
                        submitted_count += 1
                        batch.append((str(path), "scan"))
                        if len(batch) >= args.batch_files:
                            submit(executor)
                        if len(pending) >= args.workers * 2:
                            done, pending = wait(pending, return_when=FIRST_COMPLETED)
                            for future in done:
                                collect(future)
                    submit(executor)
                    while pending:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            collect(future)
            except Exception as exc:
                infrastructure_errors.append(("MAIN", type(exc).__name__))

            for stage, message in infrastructure_errors:
                errors_writer.writerow({
                    "status": "INFRASTRUCTURE_ERROR",
                    "notes": f"{stage}: {message}",
                })
                issue_count += 1
    finally:
        # Temporary spools may include raw detected values. Remove them even
        # after a worker/collection failure; only two CSV reports remain.
        shutil.rmtree(spool_dir, ignore_errors=True)

    gaps = (
        max_files_reached or bool(infrastructure_errors)
        or any(counts[status] for status in PROBLEMS)
        or bool(excluded)
    )
    print(json.dumps({
        "files_considered": submitted_count,
        "files_processed": sum(counts.values()),
        "findings": finding_count,
        "error_or_warning_rows": issue_count,
        "detections_by_type": dict(entities),
        "statuses": dict(counts),
        "excluded": dict(excluded),
        "infrastructure_errors": len(infrastructure_errors),
        "coverage_gaps": gaps,
        "reports": {
            "findings": str(findings_path),
            "errors": str(errors_path),
        },
    }, indent=2))
    if infrastructure_errors:
        return 3
    if gaps:
        return 2
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args) if args.command == "scan" else 1
    except (ValueError, ImportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
