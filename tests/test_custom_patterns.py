"""Synthetic-only tests for built-in patterns and user-defined detection rules."""

import re

import pytest

from sdd.patterns import (
    MAX_CUSTOM_MATCHES_PER_RULE,
    custom_matches,
    load_builtin,
    load_custom,
)


def write_rules(tmp_path, contents):
    """Write a synthetic TOML configuration using literal backslashes."""
    config = tmp_path / "custom.toml"
    config.write_text(contents, encoding="utf-8")
    return config


def test_builtin_table_loads():
    patterns, formats = load_builtin()
    assert patterns["email"].search("a@example.org")
    assert patterns["email"].flags & re.ASCII
    assert patterns["taj"].search("123 456 789")
    assert "%Y-%m-%d" in formats


def test_no_custom_rules():
    assert load_custom(None) == ()


def test_custom_rule_matches(tmp_path):
    config = write_rules(tmp_path, r'''
[[rules]]
id = "lab_id"
description = "Synthetic laboratory identifier"
pattern = '\bLAB-[0-9]{4}-[0-9]{6}\b'
''')
    rules = load_custom(config)
    results = list(custom_matches("sample LAB-2026-001234 here", rules))
    assert len(results) == 1
    assert results[0] == (
        "LAB_ID", "LAB-2026-001234", 7, 22,
        "CUSTOM_REGEX:lab_id", "PATTERN_MATCH",
    )


def test_duplicate_rule_ids_fail(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "lab_id"
pattern = 'LAB-[0-9]+'
[[rules]]
id = "lab_id"
pattern = 'SAMPLE-[0-9]+'
''')
    with pytest.raises(ValueError, match="duplicate"):
        load_custom(config)


def test_disabled_rule_is_not_executed(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "lab_id"
pattern = 'LAB-[0-9]+'
enabled = false
''')
    assert load_custom(config) == ()


def test_invalid_regex_rejected(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "lab_id"
pattern = '('
''')
    with pytest.raises(ValueError, match="invalid regex"):
        load_custom(config)


def test_zero_width_regex_rejected_at_load(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "bad"
pattern = '.*'
''')
    with pytest.raises(ValueError, match="zero-length"):
        load_custom(config)


def test_position_specific_zero_width_match_rejected_at_runtime(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "lookahead"
pattern = '(?=ABC)'
''')
    rules = load_custom(config)
    with pytest.raises(RuntimeError, match="CUSTOM_REGEX_ZERO_LENGTH_MATCH:lookahead"):
        list(custom_matches("text ABC here", rules))


def test_reserved_rule_id_rejected(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "email"
pattern = 'SAMPLE-[0-9]+'
''')
    with pytest.raises(ValueError, match="reserved"):
        load_custom(config)


def test_unknown_key_rejected(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "lab_id"
pattern = 'LAB-[0-9]+'
python_callback = "anything"
''')
    with pytest.raises(ValueError, match="unsupported keys"):
        load_custom(config)


def test_non_boolean_enabled_rejected(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "lab_id"
pattern = 'LAB-[0-9]+'
enabled = "false"
''')
    with pytest.raises(ValueError, match="enabled must be true or false"):
        load_custom(config)


def test_invalid_toml_rejected(tmp_path):
    config = write_rules(tmp_path, '[[rules]\n')
    with pytest.raises(ValueError, match="Invalid custom patterns TOML"):
        load_custom(config)


def test_match_limit_is_enforced(tmp_path):
    config = write_rules(tmp_path, '''
[[rules]]
id = "marker"
pattern = 'X'
''')
    rules = load_custom(config)
    text = "X" * (MAX_CUSTOM_MATCHES_PER_RULE + 1)
    with pytest.raises(RuntimeError, match="CUSTOM_REGEX_MATCH_LIMIT:marker"):
        list(custom_matches(text, rules))
