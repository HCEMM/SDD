"""Synthetic-only core tests; never use real identifiers or research records."""

import csv
import json
import subprocess
import sys

import pytest

from sdd import engine
from sdd.cli import parser, run


SYNTHETIC_EMAIL = "alice@synthetic-research.org"


def test_taj_checksum_and_context(monkeypatch):
    # Checksum-valid synthetic digits are not necessarily an assigned TAJ.
    raw = "12345678"
    checksum = sum(int(ch) * (3 if i % 2 == 0 else 7)
                   for i, ch in enumerate(raw)) % 10
    candidate = raw + str(checksum)

    monkeypatch.setattr(engine, "ENABLED_DETECTORS", frozenset({"taj"}))

    assert engine.taj_valid(candidate)
    labelled = engine.find_structured("TAJ: " + candidate)
    assert len(labelled) == 1
    assert labelled[0][0] == "POSSIBLE_TAJ"
    assert labelled[0][1] == candidate
    assert engine.find_structured(candidate) == []


def test_email_synthetic(monkeypatch):
    monkeypatch.setattr(engine, "ENABLED_DETECTORS", frozenset({"email"}))

    hits = engine.find_structured("Contact: " + SYNTHETIC_EMAIL)

    assert len(hits) == 1
    assert hits[0][0] == "EMAIL"
    assert hits[0][1] == SYNTHETIC_EMAIL


def test_masking_is_default(monkeypatch):
    monkeypatch.setattr(engine, "SHOW_VALUES", False)

    assert engine.masked(SYNTHETIC_EMAIL, "EMAIL") != SYNTHETIC_EMAIL
    assert engine.masked("123456789", "POSSIBLE_TAJ") != "123456789"
    assert engine.masked("LAB-2026-001234", "LAB_ID") == "[REDACTED]"


def test_cli_defaults():
    args = parser().parse_args(["scan", "/tmp/sdd-synthetic-input"])

    assert args.detectors == "email,phone,taj,dob,person"
    assert args.exclude_detectors == ""
    assert args.model is None
    assert args.language is None
    assert args.ocr is True
    assert args.ocr_languages is None
    assert args.ocr_pages == 1
    assert args.sample_chars == 10000
    assert args.max_files == 0
    assert args.workers == 2
    assert args.batch_files == 16
    assert args.show_values is False
    assert args.patterns is None


def test_cli_rejects_empty_person_model(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("Synthetic text", encoding="utf-8")

    args = parser().parse_args([
        "scan", str(source), "--detectors", "person",
        "--model", "", "--no-ocr",
    ])

    with pytest.raises(ValueError, match="requires --model"):
        run(args)


def test_cli_only_two_reports(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    (source / "sample.txt").write_text(
        f"Contact: {SYNTHETIC_EMAIL}\n", encoding="utf-8"
    )
    (source / "empty.txt").write_text(
        "Nothing sensitive here\n", encoding="utf-8"
    )
    output = tmp_path / "output"

    # Explicitly disable the default-on OCR and PERSON detector, so this
    # smoke test requires neither Tesseract nor a spaCy language model.
    proc = subprocess.run(
        [
            sys.executable, "-m", "sdd", "scan", str(source),
            "--output", str(output),
            "--detectors", "email",
            "--no-ocr", "--workers", "1",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert proc.returncode == 0, (
        f"SDD failed (exit={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert {path.name for path in output.iterdir()} == {
        "findings.csv", "errors.csv", "summary.json"
    }

    with (output / "findings.csv").open(encoding="utf-8", newline="") as f:
        findings = list(csv.DictReader(f))
    with (output / "errors.csv").open(encoding="utf-8", newline="") as f:
        errors = list(csv.DictReader(f))

    assert len(findings) == 1
    assert findings[0]["type"] == "EMAIL"
    assert findings[0]["detected_value"] == "a***@***.org"
    assert SYNTHETIC_EMAIL not in (output / "findings.csv").read_text(encoding="utf-8")
    assert errors == []

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["files_processed"] == 2
    assert summary["findings"] == 1
    assert summary["coverage_gaps"] is False
