"""Validated editable language registry, dependency checks and explicit model installs.

No network work occurs when importing or listing models. Scans may offer
installation only on an interactive terminal after informed confirmation.
"""

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import contextlib
import fcntl
import zipfile
from urllib.parse import urlparse
from urllib.request import urlopen

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

LANG_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
MODEL_RE = re.compile(r"^[a-z][a-z0-9_]{2,99}$")
OCR_RE = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
MAX_REGISTRY_BYTES = 128 * 1024
MAX_MODEL_DOWNLOAD = 1024 * 1024 * 1024  # 1 GiB, still require trusted source
MAX_OCR_DOWNLOAD = 50 * 1024 * 1024
TESSDATA_BASE_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/"


@dataclass(frozen=True)
class Language:
    id: str
    name: str
    aliases: tuple
    ocr: str
    spacy: str
    installer: str


def user_registry_path():
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "sdd" / "models.toml"


def user_tessdata_dir():
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "sdd" / "tessdata"


def _read_registry(handle, label):
    data = tomllib.load(handle)
    if set(data) != {"languages"} or not isinstance(data["languages"], dict):
        raise ValueError(f"{label}: expected only [languages.<id>] tables")
    return data["languages"]


def _validate_language(key, data, label):
    if not LANG_ID_RE.fullmatch(key):
        raise ValueError(f"{label}: invalid language ID {key!r}")
    allowed = {"name", "aliases", "ocr", "spacy", "installer"}
    if not isinstance(data, dict) or set(data) - allowed:
        raise ValueError(f"{label}: invalid keys in language {key!r}")
    name = data.get("name")
    aliases = data.get("aliases", [])
    ocr = data.get("ocr", "")
    spacy = data.get("spacy", "")
    installer = data.get("installer", "spacy" if spacy else "none")
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ValueError(f"{label}: invalid display name for {key}")
    if not isinstance(aliases, list) or not all(isinstance(a, str) and LANG_ID_RE.fullmatch(a) for a in aliases):
        raise ValueError(f"{label}: invalid aliases for {key}")
    if len(aliases) > 12:
        raise ValueError(f"{label}: too many aliases for {key}")
    if not isinstance(ocr, str) or (ocr and not OCR_RE.fullmatch(ocr)):
        raise ValueError(f"{label}: invalid OCR code for {key}")
    if not isinstance(spacy, str) or (spacy and not MODEL_RE.fullmatch(spacy)):
        raise ValueError(f"{label}: invalid spaCy package name for {key}")
    if installer not in ("spacy", "huspacy", "none"):
        raise ValueError(f"{label}: unknown installer for {key}")
    if installer == "huspacy" and not spacy.startswith("hu_"):
        raise ValueError(f"{label}: HuSpaCy installer requires hu_* model")
    if installer != "none" and not spacy:
        raise ValueError(f"{label}: installer selected without spaCy model")
    return Language(key, name.strip(), tuple(aliases), ocr, spacy, installer)


def load_registry(user_path=None):
    """Merge built-in and user-added languages; reject ALL ID/alias collisions."""
    with resources.files("sdd").joinpath("models.toml").open("rb") as handle:
        builtin = _read_registry(handle, "bundled registry")
    result = {}
    aliases = {}

    def insert(key, data, label):
        lang = _validate_language(key, data, label)
        for alias in (lang.id, *lang.aliases):
            if alias in aliases:
                raise ValueError(f"{label}: duplicate language ID/alias {alias!r} (already in {aliases[alias]})")
        result[lang.id] = lang
        for alias in (lang.id, *lang.aliases):
            aliases[alias] = lang.id

    for key, data in builtin.items():
        insert(key, data, "bundled registry")
    path = Path(user_path) if user_path is not None else user_registry_path()
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_REGISTRY_BYTES:
            raise ValueError(f"Invalid or oversized user registry: {path}")
        try:
            with path.open("rb") as handle:
                custom = _read_registry(handle, str(path))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"Cannot parse user model registry {path}: {exc}") from exc
        for key, data in custom.items():
            insert(key, data, str(path))
    return result, aliases


def resolve_language(name, registry=None):
    if registry is None:
        registry = load_registry()
    languages, aliases = registry
    key = name.casefold().strip()
    if key not in aliases:
        raise ValueError(f"Unknown language {name!r}. Run 'sdd models list'.")
    return languages[aliases[key]]


def ocr_environment():
    """Use SDD's user tessdata only if it exists, otherwise system defaults."""
    directory = user_tessdata_dir()
    env = os.environ.copy()
    if directory.is_dir():
        env["TESSDATA_PREFIX"] = str(directory)
    return env


def ocr_languages_installed():
    if not shutil.which("tesseract"):
        return set()
    try:
        proc = subprocess.run(["tesseract", "--list-langs"], env=ocr_environment(),
                              capture_output=True, text=True, timeout=15, check=True)
    except (OSError, subprocess.SubprocessError):
        return set()
    return {v.strip() for v in (proc.stdout + "\n" + proc.stderr).splitlines()
            if OCR_RE.fullmatch(v.strip())}


def model_installed(model):
    """Lightweight installed-package check; NER readiness requires model_loadable."""
    if not model:
        return False
    try:
        if Path(model).is_dir():
            return (Path(model) / "config.cfg").is_file()
        import spacy.util
        return spacy.util.is_package(model)
    except (ImportError, OSError, ValueError):
        return False


def model_loadable(model):
    """Definitive check used before a scan; loading model may be memory intensive."""
    if not model:
        return False
    try:
        import spacy
        nlp = spacy.load(model)
        return "ner" in nlp.pipe_names
    except (ImportError, OSError, ValueError):
        return False


def missing_for_scan(lang, require_ocr, require_person, model_override=None, ocr_override=None):
    """Return missing requirements without side effects."""
    missing = []
    if require_ocr:
        for binary in ("tesseract", "pdfinfo", "pdftoppm"):
            if shutil.which(binary) is None:
                missing.append(("binary", binary))
        codes = ocr_override or ((lang.ocr,) if lang.ocr else ())
        if not codes:
            missing.append(("ocr", "NOT_CONFIGURED"))
        else:
            installed = ocr_languages_installed()
            missing.extend(("ocr", code) for code in codes if code not in installed)
    if require_person:
        model = model_override if model_override is not None else lang.spacy
        if not model:
            missing.append(("spacy", "NOT_CONFIGURED"))
        elif not model_loadable(model):
            missing.append(("spacy", model))
    return missing


def _include_system_tessdata(dest_dir):
    """Expose existing system language packs beside SDD's private packs.

    TESSDATA_PREFIX replaces the default search directory, so previously
    installed system language packs need read-only symlinks in user tessdata.
    """
    if not shutil.which("tesseract"):
        return
    try:
        proc = subprocess.run(["tesseract", "--list-langs"], capture_output=True,
                              text=True, timeout=15, check=True, env=os.environ.copy())
    except (OSError, subprocess.SubprocessError):
        return
    first_line = (proc.stdout + "\n" + proc.stderr).splitlines()[0:1]
    if not first_line:
        return
    match = re.search(r"List of available languages in (.+?) \(\d+\):", first_line[0])
    if not match:
        return
    base = Path(match.group(1).strip().strip(chr(34)).rstrip("/"))
    if not base.is_dir() or base.resolve() == dest_dir.resolve():
        return
    for source in base.glob("*.traineddata"):
        if not OCR_RE.fullmatch(source.stem) or not source.is_file():
            continue
        link = dest_dir / source.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(source.resolve())


def _install_ocr(code, source=None, sha256=None):
    """Copy/download language pack into private user directory; atomic replacement."""
    if not OCR_RE.fullmatch(code):
        raise ValueError(f"Invalid OCR language code: {code}")
    if not shutil.which("tesseract"):
        raise ValueError("Tesseract engine is not installed; install system tesseract first")
    dest_dir = user_tessdata_dir()
    dest_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(dest_dir, 0o700)
    _include_system_tessdata(dest_dir)
    target = dest_dir / f"{code}.traineddata"
    if target.exists() or target.is_symlink():
        raise ValueError(f"OCR model already exists: {target}; remove explicitly before replacing")
    source = source or (TESSDATA_BASE_URL + f"{code}.traineddata")
    fd, tempname = tempfile.mkstemp(prefix=".sdd-ocr-", dir=dest_dir)
    os.fchmod(fd, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            h = hashlib.sha256()
            total = 0
            if source.startswith("https://"):
                with urlopen(source, timeout=30) as stream:
                    if not stream.geturl().startswith("https://"):
                        raise ValueError("HTTPS download redirected to an insecure URL")
                    while True:
                        chunk = stream.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_OCR_DOWNLOAD:
                            raise ValueError("OCR model exceeds maximum download size")
                        h.update(chunk)
                        out.write(chunk)
            else:
                path = Path(source).expanduser().resolve()
                if path.suffix != ".traineddata" or not path.is_file():
                    raise ValueError("OCR source must be a local .traineddata or HTTPS URL")
                with path.open("rb") as inp:
                    while True:
                        chunk = inp.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_OCR_DOWNLOAD:
                            raise ValueError("OCR model exceeds maximum file size")
                        h.update(chunk)
                        out.write(chunk)
        if not total:
            raise ValueError("Empty OCR model")
        if sha256 and h.hexdigest().lower() != sha256.lower():
            raise ValueError("OCR SHA256 mismatch")
        os.replace(tempname, target)
    finally:
        if Path(tempname).exists():
            Path(tempname).unlink()
    return target


def install_models(lang, kind="all", source=None, sha256=None):
    """Perform a previously authorized install. Never called by imports/list/check."""
    if kind not in ("all", "spacy", "ocr"):
        raise ValueError("--type must be all, spacy or ocr")
    if sha256 and (len(sha256) != 64 or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256)):
        raise ValueError("--sha256 must be 64 hexadecimal characters")
    # Infer the model type from a URL or local filename.
    if source and kind == "all":
        source_path = urlparse(source).path.lower()
        if source_path.endswith(".traineddata"):
            kind = "ocr"
        elif source_path.endswith(".whl"):
            kind = "spacy"
        else:
            raise ValueError(
                "Cannot infer model type from source; "
                "specify --type spacy or --type ocr"
            )

    # An explicit OCR source must never be silently skipped.
    # Do not replace an existing language pack without a separate, explicit workflow.
    if source and kind == "ocr":
        if not lang.ocr:
            raise ValueError(
                f"No OCR model configured for language '{lang.id}'"
            )
        if lang.ocr in ocr_languages_installed():
            raise ValueError(
                f"OCR model '{lang.ocr}' is already installed. "
                "The supplied --source was NOT downloaded or installed. "
                "Automatic replacement is not supported."
            )
    if kind in ("all", "ocr") and lang.ocr and not shutil.which("tesseract"):
        raise ValueError("Tesseract system binary missing; install tesseract before OCR language packs")
    if kind in ("all", "spacy") and (source or not model_loadable(lang.spacy)):
        if not lang.spacy and not source:
            if kind == "spacy":
                raise ValueError(f"No spaCy model configured for language {lang.id}")
        else:
            if source:
                if sha256:
                    if source.startswith("https://"):
                        if "#" in source:
                            raise ValueError("Source URL with fragment cannot combine with --sha256")
                        source = source + "#sha256=" + sha256.lower()
                    else:
                        local = Path(source).expanduser().resolve()
                        h = hashlib.sha256()
                        with local.open("rb") as handle:
                            for block in iter(lambda: handle.read(1024 * 1024), b""):
                                h.update(block)
                        if h.hexdigest() != sha256.lower():
                            raise ValueError("spaCy wheel SHA256 mismatch")
                if not (source.startswith("https://") or Path(source).expanduser().is_file()):
                    raise ValueError("spaCy source must be HTTPS URL or local wheel")
                if not urlparse(source).path.lower().endswith(".whl"):
                    raise ValueError("spaCy source must be a .whl")
                cmd = [sys.executable, "-m", "pip", "install", source]
            elif lang.installer == "huspacy":
                subprocess.run([sys.executable, "-m", "pip", "install", "huspacy"], check=True)
                cmd = [sys.executable, "-c", "import huspacy; huspacy.download(" + repr(lang.spacy) + ")"]
            elif lang.installer == "spacy":
                cmd = [sys.executable, "-m", "spacy", "download", lang.spacy]
            else:
                raise ValueError("No managed installer available for this language; use --source")
            subprocess.run(cmd, check=True)
    if kind in ("all", "ocr") and lang.ocr:
        if lang.ocr not in ocr_languages_installed():
            return _install_ocr(lang.ocr, source=source if kind == "ocr" else None,
                                sha256=sha256)
    elif kind == "ocr":
        raise ValueError(f"No OCR code configured for {lang.id}")
    return None


def _source_kind(source, kind="all"):
    """Classify a local/HTTPS artifact by its filename, without executing it."""
    if kind not in ("all", "spacy", "ocr"):
        raise ValueError("--type must be all, spacy or ocr")
    parsed = urlparse(source)
    if parsed.scheme and (parsed.scheme != "https" or not parsed.netloc):
        raise ValueError("Only HTTPS model URLs or local files are supported")
    extension = Path(parsed.path).suffix.lower()
    inferred = "ocr" if extension == ".traineddata" else "spacy" if extension == ".whl" else None
    if not inferred:
        raise ValueError("Cannot infer model type from source: use .traineddata or a valid .whl")
    if kind != "all" and kind != inferred:
        raise ValueError(f"--type {kind} disagrees with source file type {inferred}")
    return inferred


def _spacy_wheel_name(path):
    """Read wheel distribution metadata safely, without importing or installing it."""
    try:
        with zipfile.ZipFile(path) as wheel:
            entries = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA") and n.count("/") == 1]
            if len(entries) != 1:
                raise ValueError("Wheel must contain exactly one .dist-info/METADATA")
            info = wheel.getinfo(entries[0])
            if info.file_size > 256 * 1024:
                raise ValueError("Wheel metadata is too large")
            metadata = wheel.read(info).decode("utf-8", errors="replace")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError("Invalid spaCy wheel file") from exc
    names = [ln[5:].strip() for ln in metadata.splitlines() if ln.startswith("Name:")]
    if len(names) != 1:
        raise ValueError("Wheel is missing unambiguous distribution Name metadata")
    package = names[0].lower().replace("-", "_").replace(".", "_")
    if not MODEL_RE.fullmatch(package):
        raise ValueError("Unsupported spaCy model package name in wheel metadata")
    return package


@contextlib.contextmanager
def _registry_lock():
    """Serialize concurrent registration on Linux; never write into packaged TOML."""
    config_dir = user_registry_path().parent
    config_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    if config_dir.is_symlink() or not config_dir.is_dir():
        raise ValueError("Refusing symlinked SDD configuration directory")
    lock_path = config_dir / ".models.lock"
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(lock_path, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _validate_new_language(language_id, language_name, ocr, spacy, aliases=()):
    candidate = _validate_language(language_id, {
        "name": language_name, "aliases": list(aliases), "ocr": ocr,
        "spacy": spacy, "installer": "none",
    }, "new model")
    _languages, existing_aliases = load_registry()
    for value in (candidate.id, *candidate.aliases):
        if value in existing_aliases:
            raise ValueError(f"duplicate language ID/alias {value!r}")
    if len(set((candidate.id, *candidate.aliases))) != 1 + len(candidate.aliases):
        raise ValueError("duplicate language ID/alias inside new entry")
    return candidate


def _append_user_language(language):
    """Preserve existing user TOML exactly and append one validated language atomically."""
    path = user_registry_path()
    if path.is_symlink():
        raise ValueError("Refusing symlinked user model registry")
    previous = path.read_bytes() if path.exists() else b""
    if len(previous) > MAX_REGISTRY_BYTES:
        raise ValueError("User registry too large")
    # Escape arbitrary user labels with JSON, which is valid TOML string syntax.
    import json
    snippet = (
        "\n[languages." + language.id + "]\n"
        + "name = " + json.dumps(language.name, ensure_ascii=False) + "\n"
        + "aliases = [" + ", ".join(json.dumps(a) for a in language.aliases) + "]\n"
        + "ocr = " + json.dumps(language.ocr) + "\n"
        + "spacy = " + json.dumps(language.spacy) + "\n"
        + 'installer = "none"\n'
    ).encode("utf-8")
    new_contents = previous + (b"\n" if previous and not previous.endswith(b"\n") else b"") + snippet
    if len(new_contents) > MAX_REGISTRY_BYTES:
        raise ValueError("User registry would exceed 128 KiB")
    tomllib.loads(new_contents.decode("utf-8"))
    fd, temporary = tempfile.mkstemp(prefix=".models-", suffix=".toml", dir=path.parent)
    os.fchmod(fd, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(new_contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def _obtain_source(source, kind, staging_dir, sha256=None):
    """Stage a bounded artifact. Never execute it while reading metadata."""
    parsed = urlparse(source)
    ext = ".whl" if kind == "spacy" else ".traineddata"
    target = staging_dir / (Path(parsed.path).name or ("artifact" + ext))
    limit = MAX_MODEL_DOWNLOAD if kind == "spacy" else MAX_OCR_DOWNLOAD
    digest = hashlib.sha256()
    total = 0
    if parsed.scheme == "https":
        stream = urlopen(source, timeout=30)
        if urlparse(stream.geturl()).scheme != "https":
            stream.close()
            raise ValueError("Model URL redirected outside HTTPS")
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ext:
            raise ValueError("Custom model source must be a local regular file")
        stream = path.open("rb")
    with stream, target.open("wb") as output:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError("Model artifact exceeds size limit")
            digest.update(chunk)
            output.write(chunk)
    if not total:
        raise ValueError("Empty model artifact")
    if sha256 and digest.hexdigest().lower() != sha256.lower():
        raise ValueError("Model SHA256 mismatch")
    return target


def _validate_ocr_runtime(code):
    """Actually load the OCR language in Tesseract, not just list its filename."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ValueError("Pillow is required to validate custom OCR models") from exc
    with tempfile.TemporaryDirectory(prefix="sdd-ocr-check-") as temp_dir:
        sample = Path(temp_dir) / "validation.png"
        image = Image.new("RGB", (320, 80), "white")
        ImageDraw.Draw(image).text((12, 24), "TEST 123", fill="black")
        image.save(sample)
        try:
            subprocess.run(
                ["tesseract", str(sample), "stdout", "-l", code],
                env=ocr_environment(), capture_output=True, timeout=30, check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Tesseract failed to load OCR model {code!r}") from exc


def install_and_register(source, language_id, language_name, ocr="", spacy="", kind="all", sha256=None, aliases=()):
    """Explicitly install custom artifact; register only after successful validation.

    This is a trusted-input operation: installing a spaCy wheel can run its code.
    It must be invoked only after the CLI has obtained user consent.
    """
    kind = _source_kind(source, kind)
    if sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ValueError("--sha256 must be 64 hexadecimal characters")
    with _registry_lock():
        # Reject duplicates BEFORE any model installation or network access.
        candidate = _validate_new_language(language_id, language_name, ocr, spacy, aliases)
        with tempfile.TemporaryDirectory(prefix="sdd-model-") as temp_dir:
            artifact = _obtain_source(source, kind, Path(temp_dir), sha256)
            if kind == "spacy":
                actual = _spacy_wheel_name(artifact)
                if candidate.spacy and candidate.spacy != actual:
                    raise ValueError(f"spaCy package mismatch: wheel={actual}, requested={candidate.spacy}")
                candidate = _validate_new_language(candidate.id, candidate.name, candidate.ocr, actual, candidate.aliases)
                if model_installed(actual):
                    raise ValueError(f"spaCy model {actual!r} is already installed; no changes made")
                # pip installation is explicitly requested and potentially executes
                # third-party code. Never use a URL at scan time.
                subprocess.run([sys.executable, "-m", "pip", "install", str(artifact)], check=True)
                if not model_loadable(actual):
                    raise ValueError("Installed wheel has no loadable spaCy NER pipeline; registry not updated")
            else:
                code = candidate.ocr or artifact.stem
                if not OCR_RE.fullmatch(code):
                    raise ValueError("Invalid Tesseract OCR language code")
                candidate = _validate_new_language(candidate.id, candidate.name, code, candidate.spacy, candidate.aliases)
                if code in ocr_languages_installed():
                    raise ValueError(f"OCR model {code!r} is already installed; no changes made")
                installed_file = _install_ocr(code, source=str(artifact))
                try:
                    if code not in ocr_languages_installed():
                        raise ValueError("Tesseract does not recognize installed language; registry not updated")
                    _validate_ocr_runtime(code)
                except Exception:
                    # Remove only the new file from this install attempt.
                    Path(installed_file).unlink(missing_ok=True)
                    raise
            _append_user_language(candidate)
    return candidate


def command_models(args):
    registry = load_registry()
    languages = registry[0]
    if args.models_command in (None, "list"):
        print(f"User model registry: {user_registry_path()}")
        print(f"{'ID':<7} {'Language':<16} {'OCR':<7} {'spaCy':<22} {'OCR installed':<14} {'spaCy installed'}")
        installed = ocr_languages_installed()
        for item in languages.values():
            ner = "yes" if model_installed(item.spacy) else "no"
            print(f"{item.id:<7} {item.name:<16} {(item.ocr or '-'):<7} {(item.spacy or '-'):<22} "
                  f"{('yes' if item.ocr in installed else 'no'):<14} {ner}")
        return 0
    if args.models_command == "check":
        item = resolve_language(args.language, registry)
        missing = missing_for_scan(item, bool(item.ocr), bool(item.spacy))
        print(f"Language: {item.name} ({item.id})")
        print(f"OCR: {item.ocr or '-'} | spaCy: {item.spacy or '-'}")
        for kind, name in missing:
            print(f"MISSING {kind}: {name}")
        if not missing:
            print("READY (configured components)")
        return 2 if missing else 0
    if args.models_command == "install":
        if args.source and args.language:
            raise ValueError("Custom --source cannot be combined with --language; use --id and --name for a new entry")
        if not args.source and (args.id or args.name or args.ocr or args.spacy):
            raise ValueError("--id, --name, --ocr and --spacy require --source")
        if args.source and args.id:
            if not args.name:
                if not sys.stdin.isatty():
                    raise ValueError("Custom installation requires --name in non-interactive mode")
                args.name = input("Language display name: ").strip()
            kind = _source_kind(args.source, args.type)
            if not args.yes:
                if not sys.stdin.isatty():
                    raise ValueError("Non-interactive custom installation requires --yes")
                print(f"Custom {kind} model from: {args.source}")
                print(f"New ID: {args.id}; name: {args.name}; OCR: {args.ocr or '-'}; spaCy: {args.spacy or '(wheel metadata)'}")
                print("WARNING: Installing a spaCy wheel may execute third-party code. Only use trusted files.")
                if input("Install and register this model? [y/N]: ").strip().lower() not in ("y", "yes"):
                    print("Cancelled")
                    return 1
            try:
                item = install_and_register(args.source, args.id, args.name, args.ocr or "", args.spacy or "", kind, args.sha256)
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"Model installation failed (exit code {exc.returncode}); no registration") from exc
            print(f"Installed and registered {item.name} ({item.id}) in {user_registry_path()}")
            return 0
        if args.source and not args.id:
            if args.language:
                raise ValueError(
                    "--source is for registering a new model; provide a unique --id and --name. "
                    "For registered languages, omit --source."
                )
            if not sys.stdin.isatty():
                raise ValueError("Custom model requires --id and --name for non-interactive installation")
            language_id = input("New language ID: ").strip()
            language_name = input("Language display name: ").strip()
            ocr_code = input("Tesseract language code (optional; blank for none): ").strip()
            spacy_name = input("spaCy model name (optional; blank to read wheel metadata): ").strip()
            from types import SimpleNamespace
            custom_args = SimpleNamespace(**vars(args))
            custom_args.id, custom_args.name = language_id, language_name
            custom_args.ocr, custom_args.spacy = ocr_code, spacy_name
            return command_models(custom_args)
        item = resolve_language(args.language or "en", registry)
        kind = args.type
        source = args.source
        if source and kind == "all":
            suffix = urlparse(source).path.lower()
            kind = "ocr" if suffix.endswith(".traineddata") else "spacy" if suffix.endswith(".whl") else "all"
        components = [kind]
        print(f"Install for {item.name} ({item.id}): {', '.join(components)}")
        print(f"Source: {source or 'registered model provider (latest compatible where possible)'}")
        print("WARNING: spaCy model installation may run third-party code. Use trusted sources only.")
        if not args.yes:
            if not sys.stdin.isatty():
                raise ValueError("Non-interactive installation requires explicit --yes")
            if input("Install models now? [y/N]: ").strip().lower() not in ("y", "yes"):
                print("Cancelled")
                return 1
        try:
            result = install_models(item, kind, source, args.sha256)
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"Model installation failed (exit code {exc.returncode})") from exc
        print("Installation finished" + (f": {result}" if result else ""))
        return 0
    raise ValueError("Unknown models command")


def prompt_install_missing(lang, missing):
    """Offer managed installation ONLY on a real terminal and only for registry entries."""
    if not missing:
        return
    message = [f"SDD — Language: {lang.name} ({lang.id})", "", "Required models:"]
    for kind, value in missing:
        message.append(f"  {kind:>6}: {value:<24} NOT INSTALLED")
    message.append("")
    print("\n".join(message), file=sys.stderr)
    if not sys.stdin.isatty():
        raise ValueError("Missing requirements. Run: sdd model install --language " + lang.id)
    if any(kind == "binary" for kind, _ in missing):
        raise ValueError("Missing system binaries; install Tesseract/Poppler first. "
                         "Language packs alone do not install the OCR engine.")
    if any(value == "NOT_CONFIGURED" for _, value in missing):
        raise ValueError("Language has no model configured; edit user registry or disable PERSON/OCR")
    if input("Install missing models now? [y/N]: ").strip().lower() not in ("y", "yes"):
        raise ValueError("Model installation declined")
    kinds = {kind for kind, _ in missing}
    try:
        install_models(lang, "all" if kinds == {"ocr", "spacy"} else next(iter(kinds)))
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Model installation failed (exit code {exc.returncode})") from exc
