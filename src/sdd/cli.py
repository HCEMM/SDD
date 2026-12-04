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

import phonenumbers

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
        "--language", default=None, metavar="IDS",
        help="comma-separated language IDs (e.g. en,hu); default: all installed registered models",
    )
    scan.add_argument(
        "--model", default=None,
        help="override spaCy model for a single explicitly selected language",
    )
    scan.add_argument(
        "--no-ocr", dest="ocr", action="store_false",
        help="disable image and scanned-PDF OCR (enabled by default)",
    )
    scan.set_defaults(ocr=True)
    scan.add_argument(
        "--ocr-languages", default=None, help="override language OCR codes, e.g. eng,hun (advanced)"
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
        "--phone-country", default=None, metavar="REGION",
        help="restrict PHONE results to a region (e.g. GB, HU); default: any",
    )
    scan.add_argument(
        "--exclude-dir", action="append", default=[], metavar="NAME",
        help="exclude a directory by its name; can be repeated",
    )
    scan.add_argument(
        "--show-values", action="store_true",
        help="DANGER: store unmasked identifiers in findings.csv",
    )
    models = commands.add_parser("model", help="list, check and install language models")
    model_commands = models.add_subparsers(dest="models_command")
    model_commands.add_parser("list", help="list registered language models")
    check = model_commands.add_parser("check", help="check installed models and OCR tools")
    check.add_argument("--language", default="en")
    install = model_commands.add_parser("install", help="install models with explicit consent")
    install.add_argument("--language", default=None, help="registered language; omit for a new --source")
    install.add_argument("--id", help="unique ID for a newly registered language")
    install.add_argument("--name", help="display name for a newly registered language")
    install.add_argument("--ocr", help="Tesseract language code for custom entry")
    install.add_argument("--spacy", help="expected spaCy package name for custom wheel")
    install.add_argument("--type", choices=("all", "spacy", "ocr"), default="all")
    install.add_argument("--source", help="trusted HTTPS URL or local .whl/.traineddata")
    install.add_argument("--sha256", help="expected SHA256 for a custom .whl or .traineddata file")
    install.add_argument("--yes", action="store_true", help="explicit non-interactive installation consent")
    return p


def _check_ocr(languages):
    for binary in ("tesseract", "pdfinfo", "pdftoppm"):
        if shutil.which(binary) is None:
            raise ValueError(f"OCR prerequisite unavailable: {binary}")
    try:
        from PIL import Image  # noqa: F401; verify optional OCR extra
    except ImportError as exc:
        raise ValueError("OCR requires Pillow; install the SDD Python dependencies") from exc
    from .models import ocr_languages_installed
    available = ocr_languages_installed()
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
    from . import models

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
    # Auto mode: only installed components, without prompting or downloading.
    # Explicit mode: all requested enabled components are required.
    auto_language = args.language is None
    registry = models.load_registry()
    if auto_language:
        selected = tuple(registry[0].values())
    else:
        tokens = [part.strip() for part in args.language.split(",")]
        if not tokens or any(not part for part in tokens):
            raise ValueError("--language requires comma-separated nonempty IDs")
        selected = tuple(models.resolve_language(name, registry) for name in tokens)
        if len({lang.id for lang in selected}) != len(selected):
            raise ValueError("Duplicate language in --language")

    if args.model is not None and not args.model:
        raise ValueError("PERSON detection requires --model to be nonempty")
    if args.model is not None and (auto_language or len(selected) != 1):
        raise ValueError("--model requires exactly one explicit --language; multiple model overrides are not yet supported")

    installed_ocr = models.ocr_languages_installed() if args.ocr else set()
    active_ocr = []
    active_ner = []
    skipped = []
    for lang in selected:
        if args.ocr and lang.ocr:
            if auto_language:
                if lang.ocr in installed_ocr and lang.ocr not in active_ocr:
                    active_ocr.append(lang.ocr)
                elif lang.ocr not in installed_ocr:
                    skipped.append(f"{lang.id}: OCR {lang.ocr} not installed")
            elif lang.ocr not in active_ocr:
                active_ocr.append(lang.ocr)
        elif args.ocr:
            skipped.append(f"{lang.id}: no OCR model registered")
        if "person" in detectors:
            named_model = (args.model if args.model is not None else lang.spacy)
            if not named_model:
                if auto_language:
                    skipped.append(f"{lang.id}: no spaCy NER registered")
                else:
                    raise ValueError(f"No spaCy NER configured for language {lang.id}; use --model or disable person")
            elif auto_language and not models.model_loadable(named_model):
                skipped.append(f"{lang.id}: spaCy NER {named_model} unavailable")
            elif named_model not in active_ner:
                active_ner.append(named_model)

    # An explicit OCR override replaces only the OCR selection.
    if args.ocr_languages is not None:
        active_ocr = [x.strip().lower() for x in args.ocr_languages.split(",")]
        if not active_ocr or any(not x or not x.isalpha() for x in active_ocr):
            raise ValueError("--ocr-languages requires comma-separated Tesseract codes")
        active_ocr = list(dict.fromkeys(active_ocr))

    if auto_language:
        if args.ocr and not active_ocr:
            skipped.append("No installed OCR language from the registry")
        if "person" in detectors and not active_ner:
            raise ValueError("No installed spaCy NER models from the registry; use --language to install or disable person")
    else:
        # Explicit requests retain the interactive install prompt for missing models.
        for lang in selected:
            needed_ocr = args.ocr and args.ocr_languages is None and bool(lang.ocr)
            needed_ner = "person" in detectors and bool(lang.spacy or args.model)
            if args.ocr and not lang.ocr and args.ocr_languages is None:
                raise ValueError(f"No OCR language configured for {lang.id}; use --no-ocr")
            model_override = args.model if args.model is not None else lang.spacy
            missing = models.missing_for_scan(lang, needed_ocr, needed_ner,
                                               model_override=model_override)
            if missing:
                if args.model is not None or args.ocr_languages is not None:
                    raise ValueError(f"Missing model/dependency for explicit override: {missing}; install explicitly with 'sdd model install'")
                models.prompt_install_missing(lang, missing)
    if min(args.workers, args.batch_files, args.file_timeout, args.ocr_pages) <= 0:
        raise ValueError("Workers, batch size, timeout and OCR pages must be positive")
    if args.sample_chars < 0 or args.max_files < 0:
        raise ValueError("--sample-chars and --max-files cannot be negative")
    if not args.phone_region.isalpha() or len(args.phone_region) != 2:
        raise ValueError("--phone-region must be a two-letter region code")
    if args.phone_region.upper() not in phonenumbers.SUPPORTED_REGIONS:
        raise ValueError(f"Unsupported phone region: {args.phone_region}")
    if args.phone_country is not None and args.phone_country.upper() not in phonenumbers.SUPPORTED_REGIONS:
        raise ValueError(f"Unsupported phone country: {args.phone_country}")

    languages = tuple(active_ocr) if args.ocr else ()
    model_names = tuple(active_ner) if "person" in detectors else ()
    ocr_tools = ("tesseract", "pdfinfo", "pdftoppm")
    unavailable_tools = [name for name in ocr_tools if not shutil.which(name)] if args.ocr else []
    if auto_language and unavailable_tools:
        skipped.append("OCR tools unavailable: " + ", ".join(unavailable_tools))
    # The auto mode does not request installations; OCR is active only if all
    # prerequisites exist. Explicit mode errors via _check_ocr.
    ocr_enabled = args.ocr and bool(languages) and not unavailable_tools
    if args.ocr and languages and (not auto_language or args.ocr_languages is not None):
        _check_ocr(languages)
    if "person" in detectors:
        for selected_model in model_names:
            _check_model(selected_model)
    if not auto_language and args.ocr and not ocr_enabled:
        raise ValueError("No ready OCR language/engine for the explicitly selected languages")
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
                        args.file_timeout, ocr_enabled,
                        model_names,
                        tuple(sorted(detectors)), args.show_values,
                        args.sample_chars, languages, args.ocr_pages,
                        args.phone_region.upper(),
                        args.phone_country.upper() if args.phone_country else None,
                        str(args.patterns.expanduser().resolve()) if args.patterns else None,
                    ),
                ) as executor:
                    for path in engine.enumerate_files(
                        source, True, args.exclude_dir,
                        excluded, infrastructure_errors, ocr_enabled,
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
        # after a worker/collection failure; only the permanent reports remain.
        shutil.rmtree(spool_dir, ignore_errors=True)

    gaps = (
        max_files_reached or bool(infrastructure_errors)
        or any(counts[status] for status in PROBLEMS)
        or bool(excluded)
    )
    summary_path = output / "summary.json"
    summary = {
        "input": str(source),
        "language": {"id": ",".join(lang.id for lang in selected if
                                              (lang.ocr in languages if ocr_enabled else False)
                                              or (lang.spacy in model_names)),
                     "name": ", ".join(lang.name for lang in selected if
                                              (lang.ocr in languages if ocr_enabled else False)
                                              or (lang.spacy in model_names)) or "None"},
        "language_mode": "auto" if auto_language else "explicit",
        "ocr": {
            "enabled": ocr_enabled,
            "languages": list(languages) if ocr_enabled else [],
            "description": "Enabled (" + ", ".join(languages) + ")" if ocr_enabled else "Disabled",
        },
        "person_detection": {
            "enabled": "person" in detectors,
            "model": model_names[0] if len(model_names) == 1 else None,
            "models": list(model_names),
            "description": "Enabled (" + ", ".join(model_names) + ")" if model_names else "Disabled",
        },
        "scan_limits": {
            "sample_chars": args.sample_chars,
            "ocr_pages": args.ocr_pages if ocr_enabled else None,
        },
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
            "summary": str(summary_path),
        },
    }
    _write_summary_json(summary_path, summary)
    _print_scan_summary(summary)
    if infrastructure_errors:
        return 3
    if gaps:
        return 2
    return 0


def _write_summary_json(path, summary):
    """Write private, exclusive JSON output; never overwrite another run."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _print_scan_summary(summary):
    """Human-readable terminal report; machine-readable data stays in JSON."""
    print("SDD - Scan Summary")
    print("-" * 56)
    print(f"Input:             {summary['input']}")
    print(f"Language:          {summary['language']['name']} ({summary['language']['id']})")
    print(f"OCR:               {summary['ocr']['description']}")
    print(f"Person detector:   {summary['person_detection']['description']}")
    if summary.get("language_mode") is not None:
        print(f"Selection:         {summary['language_mode']}")
    print()
    print(f"Files considered:  {summary['files_considered']}")
    print(f"Files processed:   {summary['files_processed']}")
    print(f"Findings:          {summary['findings']}")
    print(f"Warnings/errors:   {summary['error_or_warning_rows']}")
    if summary['detections_by_type']:
        print("\nDetections:")
        for name, count in sorted(summary['detections_by_type'].items()):
            print(f"  {name:<20} {count:>8}")
    limits = summary.get("scan_limits", {})
    if limits:
        print("\nScan limits:")

        sample_chars = limits.get("sample_chars")

        if sample_chars is not None:
            sample_label = (
                f"{sample_chars:,} per file"
                if sample_chars > 0
                else "No text-character cap"
            )
            print(f"  Sample chars:    {sample_label}")

        ocr_pages = limits.get("ocr_pages")

        if ocr_pages is not None:
            print(f"  OCR pages:       {ocr_pages} per PDF")
        else:
            print("  OCR:             Disabled")
    print(f"\nCoverage issues:   {'YES' if summary['coverage_gaps'] else 'No reported gaps'}")
    print("\nReports:")
    for name in ("findings", "errors", "summary"):
        print(f"  {name + ('.json' if name == 'summary' else '.csv'):<14} {summary['reports'][name]}")
    print("-" * 56)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "model":
            from .models import command_models
            return command_models(args)
        return run(args) if args.command == "scan" else 1
    except (ValueError, ImportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
