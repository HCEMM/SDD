"""Synthetic-only tests for human-readable and private machine-readable summaries."""
import json
from pathlib import Path
from sdd.cli import _write_summary_json, _print_scan_summary
import pytest


def _sample_summary(path):
    return {
        "input": "/tmp/synthetic-input", "language": {"id": "en", "name": "English"},
        "ocr": {"enabled": False, "languages": [], "description": "Disabled"},
        "person_detection": {"enabled": False, "model": None, "description": "Disabled"},
        "files_considered": 1, "files_processed": 1, "findings": 1,
        "error_or_warning_rows": 0, "detections_by_type": {"LAB_ID": 1},
        "statuses": {"SCANNED_PARTIAL": 1}, "excluded": {},
        "infrastructure_errors": 0, "coverage_gaps": False,
        "reports": {"findings": str(path / "findings.csv"),
                    "errors": str(path / "errors.csv"),
                    "summary": str(path / "summary.json")},
    }


def test_private_summary_json_and_no_overwrite(tmp_path):
    result = tmp_path / "summary.json"
    data = _sample_summary(tmp_path)
    _write_summary_json(result, data)
    assert json.loads(result.read_text(encoding="utf-8")) == data
    assert result.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        _write_summary_json(result, data)


def test_human_summary(capsys, tmp_path):
    _print_scan_summary(_sample_summary(tmp_path))
    output = capsys.readouterr().out
    assert "SDD - Scan Summary" in output
    assert "LAB_ID" in output
    assert "summary.json" in output
    assert not output.lstrip().startswith("{")
