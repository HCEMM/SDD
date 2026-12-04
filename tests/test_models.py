"""Synthetic offline tests for language registry and model management."""

from pathlib import Path
from types import SimpleNamespace
import pytest
from sdd import models
from sdd.cli import parser


def test_english_defaults_select_both_components():
    parsed = parser().parse_args(["scan", "/tmp/synthetic"])
    lang = models.resolve_language("en")
    assert parsed.language is None
    assert parsed.model is None
    assert parsed.ocr_languages is None
    assert (lang.ocr, lang.spacy) == ("eng", "en_core_web_sm")


def test_hungarian_language_and_alias():
    assert models.resolve_language("hu").ocr == "hun"
    assert models.resolve_language("hungarian").spacy == "hu_core_news_lg"


def test_spacy_override_does_not_change_ocr():
    parsed = parser().parse_args(["scan", "/tmp/synthetic", "--language", "hu",
                                  "--model", "/tmp/synthetic-model"])
    lang = models.resolve_language(parsed.language)
    assert parsed.model == "/tmp/synthetic-model"
    assert lang.ocr == "hun"


def test_custom_registry_addition(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = models.user_registry_path()
    cfg.parent.mkdir()
    cfg.write_text('''
[languages.zz]
name = "Synthetic"
aliases = ["synthetic"]
ocr = "eng"
spacy = "en_core_web_sm"
installer = "spacy"
''', encoding="utf-8")
    assert models.resolve_language("synthetic").id == "zz"


def test_duplicate_builtin_id_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = models.user_registry_path()
    cfg.parent.mkdir()
    cfg.write_text('''
[languages.en]
name = "Duplicate English"
ocr = "eng"
spacy = "en_core_web_sm"
''', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        models.load_registry()


def test_duplicate_alias_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = models.user_registry_path()
    cfg.parent.mkdir()
    cfg.write_text('''
[languages.zz]
name = "Synthetic"
aliases = ["hungarian"]
ocr = "eng"
''', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        models.load_registry()


def test_missing_models_no_network(monkeypatch):
    monkeypatch.setattr(models, "model_loadable", lambda name: False)
    monkeypatch.setattr(models, "ocr_languages_installed", lambda: set())
    monkeypatch.setattr(models.shutil, "which", lambda binary: "/fake/bin/" + binary)
    hu = models.resolve_language("hu")
    assert ("spacy", "hu_core_news_lg") in models.missing_for_scan(hu, True, True)
    assert ("ocr", "hun") in models.missing_for_scan(hu, True, True)


def test_missing_requirements_noninteractive_never_install(monkeypatch):
    monkeypatch.setattr(models.sys.stdin, "isatty", lambda: False)
    def must_not_install(*a, **k):
        raise AssertionError("network/install must not be called")
    monkeypatch.setattr(models, "install_models", must_not_install)
    with pytest.raises(ValueError, match="sdd model install"):
        models.prompt_install_missing(models.resolve_language("hu"), [("spacy", "hu_core_news_lg")])


def test_models_install_not_implicit_on_list(monkeypatch):
    monkeypatch.setattr(models, "install_models", lambda *a, **k: (_ for _ in ()).throw(AssertionError("installer called")))
    assert models.command_models(SimpleNamespace(models_command="list")) == 0


def test_url_type_inference_requires_known_extension():
    hu = models.resolve_language("hu")
    with pytest.raises(ValueError, match="infer"):
        models.install_models(hu, source="https://example.org/opaque")


def test_private_tessdata_path(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert models.ocr_environment().get("TESSDATA_PREFIX") != str(tmp_path / "sdd" / "tessdata")
    path = models.user_tessdata_dir()
    path.mkdir(parents=True)
    assert models.ocr_environment()["TESSDATA_PREFIX"] == str(path)
