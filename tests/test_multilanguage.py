"""Offline multi-language behavior; no model downloads or real identities."""

from types import SimpleNamespace

import pytest
from sdd import engine
from sdd.cli import parser


def test_language_none_means_auto():
    args = parser().parse_args(["scan", "/tmp/synthetic"])
    assert args.language is None


def test_explicit_multilanguage_parser():
    args = parser().parse_args(["scan", "/tmp/synthetic", "--language", "en,hu"])
    assert args.language == "en,hu"


class FakePipeline:
    def __init__(self, names):
        self.names = names

    def __call__(self, text):
        entities = []
        for start, end in self.names:
            entities.append(SimpleNamespace(
                label_="PERSON", text=text[start:end],
                start_char=start, end_char=end,
            ))
        return SimpleNamespace(ents=entities)


def test_same_person_span_is_deduplicated_with_provenance(monkeypatch):
    monkeypatch.setattr(engine, "ENABLED_DETECTORS", frozenset({"person"}))
    text = "Kovács Anna and Alice Smith"
    positions = [(0, 11)]
    pipelines = [("hu_core_news_lg", FakePipeline(positions)),
                 ("en_core_web_sm", FakePipeline(positions))]
    found = engine.find_names(text, pipelines, [])
    assert len(found) == 1
    assert found[0][0] == "PERSON"
    assert "en_core_web_sm" in found[0][4]
    assert "hu_core_news_lg" in found[0][4]


def test_distinct_person_spans_stay_distinct(monkeypatch):
    monkeypatch.setattr(engine, "ENABLED_DETECTORS", frozenset({"person"}))
    text = "Kovács Anna and Alice Smith"
    hu = (0, 11)
    en = (16, 27)
    found = engine.find_names(text, [("hu", FakePipeline([hu])),
                                     ("en", FakePipeline([en]))], [])
    assert len(found) == 2
