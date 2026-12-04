"""Synthetic tests for user-level and explicit custom pattern composition."""
import pytest
from sdd.patterns import load_custom


def _rules(path, ident):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'[[rules]]\nid="{ident}"\npattern="SYNTHETIC-[0-9]+"\n', encoding='utf-8')


def test_default_user_patterns_loaded(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    _rules(tmp_path / "sdd" / "patterns.toml", "user_id")
    assert [r.id for r in load_custom()] == ["user_id"]


def test_user_plus_explicit_file(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    _rules(tmp_path / "config" / "sdd" / "patterns.toml", "user_id")
    explicit = tmp_path / "project" / "patterns.toml"
    _rules(explicit, "project_id")
    assert [r.id for r in load_custom(explicit)] == ["user_id", "project_id"]


def test_duplicate_user_and_project_id_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    _rules(tmp_path / "config" / "sdd" / "patterns.toml", "repeat_id")
    explicit = tmp_path / "project" / "patterns.toml"
    _rules(explicit, "repeat_id")
    with pytest.raises(ValueError, match="duplicate"):
        load_custom(explicit)


def test_missing_user_file_is_optional(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert load_custom() == ()
    with pytest.raises(ValueError, match="not found"):
        load_custom(tmp_path / "missing.toml")
