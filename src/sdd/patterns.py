"""Load SDD's packaged patterns and optional trusted user regex rules.

Custom rules are declarative only. No Python execution, plugin imports or
arbitrary validation callbacks are accepted. Custom regex matching uses the
third-party ``regex`` package's per-search timeout to limit ReDoS exposure.
"""

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
import os
import re

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


MAX_CUSTOM_RULES = 32
MAX_PATTERN_LENGTH = 512
MAX_CUSTOM_MATCHES_PER_RULE = 1000  # per text segment, to bound report amplification
CUSTOM_REGEX_TIMEOUT = 0.1  # seconds for one finditer traversal
RULE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
RESERVED_TYPES = frozenset({
    "email", "phone", "taj", "dob", "person", "possible_taj", "date_of_birth",
})


@dataclass(frozen=True)
class CustomRule:
    id: str
    description: str
    pattern: object  # Compiled regex; loaded separately in each worker.


def load_builtin():
    """Return validated compiled regular expressions and date formats."""
    with resources.files("sdd").joinpath("patterns.toml").open("rb") as file:
        raw = tomllib.load(file)
    patterns = raw.get("patterns")
    dates = raw.get("dates")
    if not isinstance(patterns, dict) or not patterns or not all(
        isinstance(name, str) and isinstance(source, str)
        for name, source in patterns.items()
    ):
        raise ValueError("Invalid packaged detection patterns")
    if not isinstance(dates, dict):
        raise ValueError("Invalid packaged date configuration")
    formats = dates.get("formats")
    if not isinstance(formats, list) or not formats or not all(
        isinstance(fmt, str) and fmt for fmt in formats
    ):
        raise ValueError("Invalid packaged date formats")
    try:
        compiled = {
            name: re.compile(source, re.ASCII if name == "email" else 0)
            for name, source in patterns.items()
        }
    except re.error as exc:
        raise ValueError(f"Invalid packaged detection regex: {exc}") from exc
    return compiled, tuple(formats)


def _load_custom_one(path):
    """Validate file and return enabled custom rules for one worker process.

    ``path=None`` means no additional rules. Invalid configuration aborts a
    scan before output files are opened (CLI validates before dispatch).
    """
    if path is None:
        return ()
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"Custom patterns file not found: {path}")
    if path.stat().st_size > 64 * 1024:
        raise ValueError("Custom patterns TOML exceeds 64 KiB")
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Invalid custom patterns TOML: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"rules"} or not isinstance(data["rules"], list):
        raise ValueError("Custom patterns TOML must contain only [[rules]] entries")
    if len(data["rules"]) > MAX_CUSTOM_RULES:
        raise ValueError(f"At most {MAX_CUSTOM_RULES} custom rules are supported")

    try:
        import regex
    except ImportError as exc:
        raise ValueError("Custom rules require the 'regex' Python package") from exc

    rules = []
    seen = set()
    for number, item in enumerate(data["rules"], 1):
        if not isinstance(item, dict) or set(item) - {"id", "description", "pattern", "enabled"}:
            raise ValueError(f"Rule #{number} contains unsupported keys")
        rid = item.get("id")
        source = item.get("pattern")
        description = item.get("description", "")
        enabled = item.get("enabled", True)
        if not isinstance(rid, str) or not RULE_ID_RE.fullmatch(rid):
            raise ValueError(f"Rule #{number}: invalid id (use lowercase letters, digits, underscore)")
        if rid in seen or rid in RESERVED_TYPES:
            raise ValueError(f"Rule #{number}: duplicate or reserved id {rid!r}")
        seen.add(rid)
        if not isinstance(source, str) or not source or len(source) > MAX_PATTERN_LENGTH:
            raise ValueError(f"Rule {rid}: pattern must be 1..{MAX_PATTERN_LENGTH} characters")
        if not isinstance(description, str) or len(description) > 160:
            raise ValueError(f"Rule {rid}: description must be at most 160 characters")
        if type(enabled) is not bool:
            raise ValueError(f"Rule {rid}: enabled must be true or false")
        try:
            compiled = regex.compile(source)
            # Catch the common zero-width case early. Position-specific zero-width
            # matches (e.g. lookaheads) are also checked during matching.
            empty_match = compiled.search("", timeout=CUSTOM_REGEX_TIMEOUT)
            if empty_match is not None and empty_match.start() == empty_match.end():
                raise ValueError(f"Rule {rid}: zero-length matches are not allowed")
        except regex.error as exc:
            raise ValueError(f"Rule {rid}: invalid regex: {exc}") from exc
        except TimeoutError as exc:
            raise ValueError(f"Rule {rid}: regex validation timed out") from exc
        if enabled:
            rules.append(CustomRule(rid, description, compiled))
    return tuple(rules)


def custom_matches(text, rules):
    """Yield normal SDD finding tuples; limit runtime and report amplification.

    A faulty rule raises RuntimeError so the caller reports an incomplete scan,
    rather than silently marking the file clean.
    """
    for rule in rules:
        try:
            count = 0
            for match in rule.pattern.finditer(text, timeout=CUSTOM_REGEX_TIMEOUT):
                if match.start() == match.end():
                    raise RuntimeError(f"CUSTOM_REGEX_ZERO_LENGTH_MATCH:{rule.id}")
                count += 1
                if count > MAX_CUSTOM_MATCHES_PER_RULE:
                    raise RuntimeError(f"CUSTOM_REGEX_MATCH_LIMIT:{rule.id}")
                yield (
                    rule.id.upper(), match.group(), match.start(), match.end(),
                    "CUSTOM_REGEX:" + rule.id, "PATTERN_MATCH",
                )
        except TimeoutError as exc:
            raise RuntimeError(f"CUSTOM_REGEX_TIMEOUT:{rule.id}") from exc


def user_patterns_path():
    """Return the optional user-level pattern file, respecting XDG_CONFIG_HOME."""
    return (Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
            / "sdd" / "patterns.toml")


def load_custom(path=None):
    """Merge user-level and explicit custom patterns, rejecting duplicate rule IDs.

    Packaged rules are handled separately by load_builtin(). Missing user-level
    config is allowed; an explicitly requested missing file is an error.
    """
    default_path = user_patterns_path()
    sources = []
    if default_path.exists() or default_path.is_symlink():
        sources.append(default_path)
    if path is not None:
        requested = Path(path).expanduser()
        if not any(requested.absolute() == src.absolute() for src in sources):
            sources.append(requested)

    combined = []
    seen_ids = set()
    for source in sources:
        rules = _load_custom_one(source)
        for rule in rules:
            if rule.id in seen_ids:
                raise ValueError(f"duplicate custom pattern ID across files: {rule.id}")
            seen_ids.add(rule.id)
        combined.extend(rules)

    if len(combined) > MAX_CUSTOM_RULES:
        raise ValueError(
            f"At most {MAX_CUSTOM_RULES} custom rules are supported across all files"
        )
    return tuple(combined)
