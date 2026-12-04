"""Offline synthetic tests for installation and registration; no network/pip calls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import zipfile
import pytest
from sdd import models
from sdd.cli import parser


def _wheel(path, name="my_ner"):
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(f"{name}-1.0.dist-info/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    return path


def test_model_singular_command():
    assert parser().parse_args(["model", "install", "--source", "/tmp/model.whl", "--id", "my_en", "--name", "My English"]).command == "model"
    with pytest.raises(SystemExit):
        parser().parse_args(["models", "list"])


def test_register_local_wheel_and_read_registry(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    wheel = _wheel(tmp_path / "my_ner-1.0-py3-none-any.whl")
    monkeypatch.setattr(models, "model_installed", lambda _: False)
    monkeypatch.setattr(models, "model_loadable", lambda _: True)
    calls=[]
    monkeypatch.setattr(models.subprocess, "run", lambda *a, **k: calls.append(a))
    language = models.install_and_register(str(wheel), "my_en", "My English", ocr="eng")
    assert language.spacy == "my_ner"
    assert language.ocr == "eng"
    assert len(calls) == 1
    assert models.resolve_language("my_en").spacy == "my_ner"
    assert models.user_registry_path().stat().st_mode & 0o777 == 0o600


def test_duplicate_id_prevents_any_install(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    wheel = _wheel(tmp_path / "my_ner-1.0-py3-none-any.whl")
    monkeypatch.setattr(models.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("pip invoked")))
    with pytest.raises(ValueError, match="duplicate"):
        models.install_and_register(str(wheel), "hu", "Duplicate Hungarian")


def test_failed_model_validation_does_not_register(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    wheel = _wheel(tmp_path / "my_ner-1.0-py3-none-any.whl")
    monkeypatch.setattr(models, "model_installed", lambda _: False)
    monkeypatch.setattr(models, "model_loadable", lambda _: False)
    monkeypatch.setattr(models.subprocess, "run", lambda *a, **k: None)
    with pytest.raises(ValueError, match="no loadable"):
        models.install_and_register(str(wheel), "my_en", "My English")
    assert not models.user_registry_path().exists()


def test_wrong_spacy_wheel_name_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    wheel = _wheel(tmp_path / "my_ner-1.0-py3-none-any.whl")
    with pytest.raises(ValueError, match="mismatch"):
        models.install_and_register(str(wheel), "my_en", "My English", spacy="wrong_name")
    assert not models.user_registry_path().exists()


def test_ocr_source_registered_after_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ocr = tmp_path / "newlang.traineddata"
    ocr.write_bytes(b"synthetic-not-real")
    monkeypatch.setattr(models, "ocr_languages_installed", lambda: {"newlang"})
    monkeypatch.setattr(models, "_install_ocr", lambda code, source: Path(source))
    # This represents the post-install state only; no real Tesseract binaries invoked.
    with pytest.raises(ValueError, match="already installed"):
        models.install_and_register(str(ocr), "my_ocr", "My OCR")
    assert not models.user_registry_path().exists()


def test_source_type_mismatch_rejected():
    with pytest.raises(ValueError, match="disagrees"):
        models._source_kind("/tmp/something.whl", "ocr")
    with pytest.raises(ValueError, match="Only HTTPS"):
        models._source_kind("http://example.org/a.whl")


def test_ocr_source_registered_after_successful_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    source = tmp_path / "newlang.traineddata"
    source.write_bytes(b"synthetic-model")
    installed = set()
    monkeypatch.setattr(models, "ocr_languages_installed", lambda: installed.copy())
    monkeypatch.setattr(models, "_validate_ocr_runtime", lambda code: None)
    def fake_install(code, source):
        installed.add(code)
        return Path(source)
    monkeypatch.setattr(models, "_install_ocr", fake_install)
    lang = models.install_and_register(str(source), "my_ocr", "My OCR")
    assert lang.ocr == "newlang"
    assert lang.spacy == ""
    assert models.resolve_language("my_ocr").ocr == "newlang"


def test_invalid_ocr_install_is_not_registered(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    source = tmp_path / "newlang.traineddata"
    source.write_bytes(b"synthetic-model")
    installed = set()
    monkeypatch.setattr(models, "ocr_languages_installed", lambda: installed.copy())
    def fake_install(code, source):
        installed.add(code)
        target = tmp_path / "installed.traineddata"
        target.write_bytes(b"synthetic")
        return target
    monkeypatch.setattr(models, "_install_ocr", fake_install)
    monkeypatch.setattr(models, "_validate_ocr_runtime", lambda _: (_ for _ in ()).throw(ValueError("invalid OCR")))
    with pytest.raises(ValueError, match="invalid OCR"):
        models.install_and_register(str(source), "my_ocr", "My OCR")
    assert not models.user_registry_path().exists()
    assert not (tmp_path / "installed.traineddata").exists()
