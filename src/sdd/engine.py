#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only personal identifier discovery across supported file formats.

Scanning is sample-based by default. Full-text mode is subject to reader-specific
safety limits and never establishes the absence of personal information.
"""
import io
import gzip
import tarfile
import zipfile
import subprocess
import shutil
import xml.etree.ElementTree as ET
import csv
import os
import tempfile
import signal
import logging
from contextlib import contextmanager, nullcontext
import re
from collections import Counter
from datetime import date, datetime
import sys
from pathlib import Path

# Prevent each worker from spawning many BLAS/OpenMP threads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import phonenumbers
from email_validator import validate_email, EmailNotValidError
from .patterns import load_builtin, load_custom, custom_matches

ROOT = Path(__file__).resolve().parent
SUPPORTED = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.csv', '.tsv', '.tab', '.txt', '.xlsx', '.xls', '.docx', '.pptx', '.pdf', '.doc', '.odt', '.zip', '.tar', '.gz'}
TABULAR = {'.csv', '.tsv', '.tab', '.xlsx', '.xls'}
FREE_TEXT = {'.txt'}

# Load validated built-in definitions from the packaged TOML table.
_BUILTIN, DATE_FORMATS = load_builtin()
EMAIL_RE = _BUILTIN['email']
TAJ_RE = _BUILTIN['taj']
DATE_RE = _BUILTIN['date']
DOB_RE = _BUILTIN['dob_context']
TAJ_CONTEXT_RE = _BUILTIN['taj_context']
DOB_HEADER_RE = _BUILTIN['dob_header']
TAJ_HEADER_RE = _BUILTIN['taj_header']

REPORT_FIELDS = ['path', 'status', 'file_format', 'record', 'field', 'type', 'detected_value', 'start', 'end', 'line', 'column', 'detector', 'evidence_level', 'review', 'notes', 'read_mode']

def taj_valid(v):
    d = re.sub(r'[ -]', '', v)
    return len(d) == 9 and d.isascii() and d.isdigit() and sum(int(d[i]) * (3 if i % 2 == 0 else 7) for i in range(8)) % 10 == int(d[8])

def date_valid(v):
    for fmt in DATE_FORMATS:
        try:
            result = datetime.strptime(v.rstrip('.'), fmt).date()
            if date(1900, 1, 1) <= result <= date.today():
                return True
        except ValueError:
            pass
    return False

SHOW_VALUES = False  # Raw values require explicit --show-values option.
ENABLED_DETECTORS = frozenset({'email','phone','taj','dob','person'})
PHONE_REGION = 'HU'
PHONE_COUNTRY = None
OCR_LANGUAGES = ('eng',)
OCR_MAX_PAGES = 1
_CUSTOM_RULES = ()

def masked(v, kind):
    if SHOW_VALUES:
        return v
    if kind == 'EMAIL':
        a, b = v.split('@', 1)
        return a[:1] + '***@***.' + b.rsplit('.', 1)[-1]
    if kind == 'PERSON':
        return ' '.join(x[:2] + '***' for x in v.split())
    if kind == 'DATE_OF_BIRTH':
        return '****-**-**'
    if kind not in {'PHONE', 'POSSIBLE_TAJ'}:
        return '[REDACTED]'
    return v[:2] + '***'

def line_col(text, pos):
    return (text.count('\n', 0, pos) + 1, pos - text.rfind('\n', 0, pos))

def near_label(text, start, end, pattern, distance=100):
    """Require label before the match on the same line (avoid neighbouring records)."""
    left = max(text.rfind('\n', 0, start) + 1, start - distance)
    return bool(pattern.search(text[left:start]))

# A libphonenumber validity check alone can mistake scientific measurements
# for phone numbers. Keep numeric measurements out of PHONE findings.
NUMERIC_MEASUREMENT_RE = _BUILTIN['phone_numeric_measurement']
PHONE_FIELD_RE = _BUILTIN['phone_field']
PHONE_LABEL_RE = _BUILTIN['phone_label']


def valid_phone_context(raw, full_text, start, header=''):
    """Reject floating-point/scientific measurements before accepting PHONE.

    Plain digit strings without an international/Hungarian dialing prefix are
    ambiguous; accept them only in phone-labelled fields or labelled prose.
    Explicitly dialled international numbers (+...) and Hungarian 06... are
    preserved when libphonenumber has validated them.
    """
    value = raw.strip()
    # libphonenumber may retain an opening array bracket, e.g. '[3.692205559'.
    unwrapped = value.lstrip('([{').strip()
    if NUMERIC_MEASUREMENT_RE.fullmatch(unwrapped):
        return False
    # Decimal strings extracted as part of a larger number/array are invalid.
    if re.search(r"[0-9]\.[0-9]", value) or re.search(r"[0-9][eE][+-]?[0-9]", value):
        return False
    # Don't accept a phone match that starts inside a decimal / scientific token.
    if start > 0 and full_text[start - 1] in '.0123456789eE':
        return False
    if value.startswith('+') or unwrapped.startswith('06'):
        return True
    if PHONE_FIELD_RE.search(header):
        return True
    left = max(full_text.rfind('\n', 0, start) + 1, start - 40)
    return bool(PHONE_LABEL_RE.search(full_text[left:start]))


def find_structured(text, header=''):
    """Return local character spans. Header context applies only to its own column."""
    results = []
    def add(kind, m, detector, evidence):
        results.append((kind, m.group(), m.start(), m.end(), detector, evidence))
    for m in EMAIL_RE.finditer(text) if 'email' in ENABLED_DETECTORS and '@' in text else ():
        email = m.group()
        local, domain = email.lower().rsplit('@', 1)
        if domain in ('example.com', 'example.org', 'example.net'):
            continue
        try:
            validate_email(email, check_deliverability=False)
        except EmailNotValidError:
            continue
        add('EMAIL', m, 'email-validator', 'SYNTAX_VALIDATED')
    for m in TAJ_RE.finditer(text) if 'taj' in ENABLED_DETECTORS and sum(ch.isdigit() for ch in text) >= 9 else ():
        if taj_valid(m.group()):
            context = bool(TAJ_HEADER_RE.fullmatch(header.strip())) or near_label(text, m.start(), m.end(), TAJ_CONTEXT_RE, 80)
            if context:
                add('POSSIBLE_TAJ', m, 'TAJ checksum + context', 'CHECKSUM_AND_CONTEXT')
    for m in DATE_RE.finditer(text) if "dob" in ENABLED_DETECTORS and any(c in text for c in ("-", "/", ".")) else ():
        if date_valid(m.group()) and (DOB_HEADER_RE.fullmatch(header.strip()) or near_label(text, m.start(), m.end(), DOB_RE, 80)):
            add('DATE_OF_BIRTH', m, 'Date pattern + birth label', 'DATE_AND_CONTEXT')
    phone_candidate = "phone" in ENABLED_DETECTORS and any(c.isdigit() for c in text) and (
        '+' in text or '06' in text or PHONE_FIELD_RE.search(header) or PHONE_LABEL_RE.search(text))
    for m in phonenumbers.PhoneNumberMatcher(text, PHONE_REGION) if phone_candidate else ():
        if not valid_phone_context(m.raw_string, text, m.start, header):
            continue
        if not phonenumbers.is_valid_number(m.number):
            continue
        if PHONE_COUNTRY and not phonenumbers.is_valid_number_for_region(m.number, PHONE_COUNTRY):
            continue
        results.append(('PHONE', m.raw_string, m.start, m.end, 'libphonenumber', 'FORMAT_AND_CONTEXT_VALIDATED'))
    # Deduplicate exact spans; priority for structured identifiers.
    return list({(x[0], x[2], x[3]): x for x in results}.values())

# Prune software installation and runtime environments, not research projects.
# Check path components, never substrings: e.g. project "conda_analysis" is retained.
IGNORED_DIR_NAMES = frozenset({
    '.venv', 'venv', 'env', 'envs', '.env', 'site-packages', 'dist-packages',
    '__pycache__', '.conda', 'conda-bld', 'pkgs', '.mamba', '.micromamba',
    '.apptainer', '.singularity', 'apptainer-cache', 'singularity-cache',
    '.cache', 'node_modules', '.tox', '.nox', '.pytest_cache',
    '.git', '.nextflow', '.snakemake', 'work',
    'conda', 'miniconda3', 'anaconda3', 'mambaforge', 'miniforge3',
    'micromamba', 'apptainer', 'singularity',
})
# A dedicated installation tree can be omitted by specifying --exclude-dir.

# Conservative precision filter for general-purpose Hungarian PERSON NER.
# A two-word Hungarian name such as "Kov\xe1cs Anna" is retained. Single-token
# entities are only accepted in an explicitly person-labelled table column.
PERSON_COLUMN_RE = _BUILTIN['person_column']
BOILERPLATE_WORDS = frozenset({
    'includes', 'constitutes', 'recipient', 'recipients', 'therefore',
    'except', 'without', 'limitation', 'each', 'strict', 'liability',
    'even', 'if', 'however', 'everyone', 'express', 'or', 'python',
    'recipe', 'software', 'ltda', 'inc', 'ltd', 'llc', 'gmbh', 'corp',
    'corporation', 'copyright', 'license', 'licence', 'agreement',
})
PERSON_WORD_RE = re.compile(r"^[^\W\d_]+(?:[-'][^\W\d_]+)*$", re.UNICODE)


def plausible_person(value, field=''):
    words = value.strip().split()
    if not words or len(words) > 5:
        return False
    if any(not PERSON_WORD_RE.fullmatch(word) for word in words):
        return False
    if any(word.casefold() in BOILERPLATE_WORDS for word in words):
        return False
    # Entirely capitalized legal headings / configuration text are not names.
    if value.isupper():
        return False
    if len(words) == 1:
        # Accept short single-token candidates only in explicitly named columns.
        # Other single-token NER predictions may be valid names but often create
        # false positives in scientific text; document this precision tradeoff.
        uncased = not any(ch.islower() or ch.isupper() for ch in words[0])
        return bool(PERSON_COLUMN_RE.fullmatch(field.strip())) or (uncased and len(words[0]) >= 2)
    # Restrict single tokens to explicit person fields; allow common name particles.
    particles = {'van', 'von', 'de', 'der', 'den', 'da', 'di', 'del', 'la'}
    # Trust the configured model for scripts without letter case; keep a conservative
    # capitalization check for cased scripts to avoid technical prose false positives.
    uncased = not any(ch.islower() or ch.isupper() for ch in value)
    return uncased or (words[0][0].isupper() and all(w[0].isupper() or w.casefold() in particles for w in words[1:]))


def is_ignored_directory(name, additional=()):
    return name.casefold() in IGNORED_DIR_NAMES or name.casefold() in additional


def path_is_in_ignored_tree(path, additional=()):
    return any(is_ignored_directory(part, additional) for part in path.parts[:-1])

def find_names(text, nlp, structural, doc=None, field=""):
    """Union PERSON detections across models; keep one hit per exact span.

    For overlapping but nonidentical spans, preserve separate candidates rather
    than incorrectly merging identities. OCR deduplication remains page scoped.
    """
    if not text.strip() or 'person' not in ENABLED_DETECTORS:
        return []
    pipelines = nlp if isinstance(nlp, (list, tuple)) else ((nlp,) if nlp is not None else ())
    merged = {}
    for pipeline in pipelines:
        model_name, component = pipeline if isinstance(pipeline, tuple) and len(pipeline) == 2 else (getattr(pipeline, 'meta', {}).get('name', 'unknown'), pipeline)
        if component is None:
            continue
        current_doc = doc if doc is not None and len(pipelines) == 1 else component(text)
        for ent in current_doc.ents:
            if ent.label_ not in ('PER', 'PERSON'):
                continue
            value = ent.text
            if '@' in value or any(c in value for c in '\n\r\t') or any(c.isdigit() for c in value):
                continue
            if not plausible_person(value, field):
                continue
            if any(ent.start_char < x[3] and x[2] < ent.end_char for x in structural):
                continue
            key = (ent.start_char, ent.end_char, value)
            merged.setdefault(key, set()).add(model_name)
    return [
        ('PERSON', value, start, end, 'spaCy NER:' + ','.join(sorted(names)), 'NER_PREDICTION')
        for (start, end, value), names in merged.items()
    ]

def scan_text(text, nlp, allow_ner, header='', record='', field='', offset_type='TEXT', doc=None, mask_output=True):
    structured = find_structured(text, header)
    custom = list(custom_matches(text, _CUSTOM_RULES))
    found = structured + custom + (find_names(text, nlp, structured + custom, doc=doc, field=field) if allow_ner else [])
    rows = []
    for kind, value, start, end, detector, evidence in found:
        line, col = line_col(text, start)
        rows.append(dict(type=kind, detected_value=(masked(value, kind) if mask_output else value), start=start, end=end,
                         line=line if offset_type == 'TEXT' else '', column=col if offset_type == 'TEXT' else '',
                         record=record, field=field, detector=detector, evidence_level=evidence,
                         review='Yes', notes=('Offsets relative to extracted HTML text' if offset_type == 'HTML' else 'Offsets relative to cell' if offset_type == 'CELL' else '')))
    return rows

def ner_eligibility(cell):
    """Return (should_run_ner, reason). Never uses a header as a gate.

    Only skip obvious non-linguistic values; an arbitrary or unknown column
    name must not suppress NER on natural-language data.
    """
    value = cell.strip()
    if not value:
        return False, 'EMPTY'
    if not any(ch.isalpha() for ch in value):
        return False, 'NON_TEXT'
    # Explicit protein/nucleotide sequence: long continuous uppercase IUPAC
    # letters. This is a conservative format heuristic, NOT biological proof.
    if len(value) >= 50 and re.fullmatch(r'[ACGTUNRYKMSWBDHV]+', value):
        return False, 'NUCLEOTIDE_SEQUENCE'
    if len(value) >= 50 and re.fullmatch(r'[ACDEFGHIKLMNPQRSTVWYBXZJUO]+', value):
        return False, 'PROTEIN_SEQUENCE'
    return True, 'TEXT'

# Sampling default is bounded; 0 requests full extracted text where supported.
# Full mode can be memory-intensive and does not override archive safety limits.

MAX_SAMPLE_CHARS = 10000  # configurable bounded extraction limit
MAX_INPUT_BYTES = 256 * 1024  # safety limit on source XML/text consumed
MAX_ARCHIVE_MEMBERS = 12
MAX_MEMBER_BYTES = 2 * 1024 * 1024  # cap in-memory nested Office/PDF objects
MAX_ARCHIVE_DEPTH = 2
MAX_XML_EXPANDED_BYTES = 64 * 1024 * 1024  # decompression-bomb safeguard
_WORKER_NLP = None
_WORKER_MODE = 'off'
_WORKER_TIMEOUT = 60
_WORKER_OCR = True

class FileProcessingTimeout(Exception):
    pass

def _raise_file_timeout(signum, frame):
    raise FileProcessingTimeout('FILE_TIMEOUT')

@contextmanager
def bounded_file_processing(seconds):
    """Unix worker main-thread wall-clock limit; cannot guarantee interruption of uninterruptible kernel I/O."""
    if seconds <= 0 or not hasattr(signal, 'setitimer'):
        yield
        return
    previous = signal.signal(signal.SIGALRM, _raise_file_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

class PdfMessageCollector(logging.Handler):
    """Classify pypdf warnings per file without flooding stderr."""
    def __init__(self):
        super().__init__(logging.WARNING)
        self.counts = Counter()

    def emit(self, record):
        msg = record.getMessage()
        if 'fontTools is required' in msg:
            self.counts['FONT_ENCODING'] += 1
        elif 'Exceeded 5000 form XObject' in msg:
            self.counts['XOBJECT_LIMIT'] += 1
        elif 'invalid pdf header' in msg or 'EOF marker not found' in msg:
            self.counts['INVALID_PDF_STRUCTURE'] += 1
        else:
            self.counts['OTHER_PDF_WARNING'] += 1

@contextmanager
def collect_pdf_messages():
    logger = logging.getLogger('pypdf')
    handler = PdfMessageCollector()
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    try:
        yield handler.counts
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate

class UnsupportedReader(Exception):
    pass

class UnsupportedBinaryContent(UnsupportedReader):
    """Decompressed data is binary; do not classify as a text scan."""
    pass

def init_worker(ner_mode, file_timeout, ocr=True, model=None, detectors=None,
                show_values=False, chars=10000, ocr_languages=("eng",), ocr_pages=1,
                phone_region="HU", custom_patterns=None, phone_country=None):
    global SHOW_VALUES, ENABLED_DETECTORS, MAX_SAMPLE_CHARS, OCR_LANGUAGES
    global OCR_MAX_PAGES, PHONE_REGION, PHONE_COUNTRY, _CUSTOM_RULES
    global _WORKER_NLP, _WORKER_MODE, _WORKER_TIMEOUT, _WORKER_OCR
    SHOW_VALUES = show_values
    ENABLED_DETECTORS = frozenset(detectors or ())
    MAX_SAMPLE_CHARS = chars
    OCR_LANGUAGES = tuple(ocr_languages)
    OCR_MAX_PAGES = ocr_pages
    PHONE_REGION = phone_region
    PHONE_COUNTRY = phone_country
    _CUSTOM_RULES = load_custom(custom_patterns)
    _WORKER_OCR = ocr
    _WORKER_MODE = ner_mode
    _WORKER_TIMEOUT = file_timeout
    _WORKER_NLP = []
    if ner_mode != 'off':
        import spacy
        names = (model,) if isinstance(model, str) else tuple(model or ())
        if not names:
            raise RuntimeError('PERSON detection requires at least one spaCy model')
        for name in names:
            nlp = spacy.load(name)
            if 'ner' not in nlp.pipe_names:
                raise RuntimeError(f'Selected spaCy model {name!r} has no NER component')
            _WORKER_NLP.append((name, nlp))

def limited_text_lines(stream):
    """Read a bounded prefix, not a line of unbounded length."""
    read_bytes = -1 if MAX_SAMPLE_CHARS == 0 else min(MAX_INPUT_BYTES, max(4096, MAX_SAMPLE_CHARS * 4))
    raw = stream.read(read_bytes)
    if isinstance(raw, bytes):
        if b'\x00' in raw[:512]:
            raise UnsupportedBinaryContent('DECOMPRESSED_OR_TEXT_BINARY_CONTENT')
        raw = raw.decode('utf-8-sig', errors='replace')
    return [raw if MAX_SAMPLE_CHARS == 0 else raw[:MAX_SAMPLE_CHARS]]

def xml_text(zf, member, want_tags):
    """Parse only a bounded XML prefix; tolerate stopping before XML end."""
    parser = ET.XMLPullParser(events=('end',))
    parts, used = [], 0
    with zf.open(member) as stream:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            used += len(chunk)
            if used > MAX_XML_EXPANDED_BYTES:
                raise UnsupportedReader('XML_EXPANSION_SAFETY_LIMIT')
            try:
                parser.feed(chunk)
                for _, elem in parser.read_events():
                    tag = elem.tag.rsplit('}', 1)[-1]
                    if tag in want_tags and elem.text:
                        part = elem.text.strip()
                        if part:
                            parts.append(part)
                    elem.clear()
            except ET.ParseError:
                break
            if MAX_SAMPLE_CHARS and (sum(map(len, parts)) >= MAX_SAMPLE_CHARS or used >= MAX_INPUT_BYTES):
                break
    result = '\n'.join(parts)
    return result if MAX_SAMPLE_CHARS == 0 else result[:MAX_SAMPLE_CHARS]

def docx_extract(obj):
    with zipfile.ZipFile(obj) as zf:
        return xml_text(zf, 'word/document.xml', {'t'})

def pptx_extract(obj):
    with zipfile.ZipFile(obj) as zf:
        slides = sorted((x for x in zf.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', x)),
                        key=lambda x: int(re.search(r'slide(\d+)', x).group(1)))
        text, remaining = '', MAX_SAMPLE_CHARS
        for slide in (slides if MAX_SAMPLE_CHARS == 0 else slides[:MAX_ARCHIVE_MEMBERS]):
            if MAX_SAMPLE_CHARS and remaining <= 0:
                break
            piece = xml_text(zf, slide, {'t'})
            if MAX_SAMPLE_CHARS:
                piece = piece[:remaining]
            text += piece + '\n'
            if MAX_SAMPLE_CHARS:
                remaining = MAX_SAMPLE_CHARS - len(text)
        return text if MAX_SAMPLE_CHARS == 0 else text[:MAX_SAMPLE_CHARS]

def odt_extract(obj):
    with zipfile.ZipFile(obj) as zf:
        return xml_text(zf, 'content.xml', {'p', 'span', 'h'})

def xlsx_extract(obj):
    """Read the initial rows only; openpyxl read_only avoids loading cells in bulk.

    Shared-string tables and workbook metadata may still require parsing beyond
    the content sample (inherent in XLSX container layout).
    """
    try:
        from openpyxl import load_workbook
    except ImportError as ex:
        raise UnsupportedReader('DEPENDENCY_MISSING: openpyxl') from ex
    wb = load_workbook(obj, read_only=True, data_only=True, keep_links=False)
    try:
        if not wb.worksheets:
            return []
        worksheets = wb.worksheets if MAX_SAMPLE_CHARS == 0 else wb.worksheets[:1]
        lines = []
        char_count = 0
        for ws in worksheets:
            for row in ws.iter_rows(values_only=True):
                if MAX_SAMPLE_CHARS and char_count >= MAX_SAMPLE_CHARS:
                    break
                line = '\t'.join('' if x is None else str(x) for x in row)
                if MAX_SAMPLE_CHARS:
                    line = line[:MAX_SAMPLE_CHARS-char_count]
                lines.append(line)
                char_count += len(line) + 1
            if MAX_SAMPLE_CHARS and char_count >= MAX_SAMPLE_CHARS:
                break
        return lines
    finally:
        wb.close()

def xls_extract(obj):
    """BIFF Excel first, or a conservatively classified text file misnamed .xls.

    Probe at most 4096 bytes for fallback; never decode unknown binary as text.
    """
    xls_extract.last_fallback = False
    with (open(obj, 'rb') if isinstance(obj, (str, Path)) else nullcontext(obj)) as fh:
        prefix = fh.read(4096)
        fh.seek(0)
        ole_signature = bytes.fromhex('D0CF11E0A1B11AE1')
        zip_signature = b'PK\x03\x04'
        # Only text-like .xls files get this fallback. Binary XLS/XLSX must
        # continue through the real reader or report an explicit reader error.
        if not prefix.startswith((ole_signature, zip_signature)) and prefix:
            if b'\x00' not in prefix:
                try:
                    decoded = prefix.decode('utf-8-sig', errors='strict')
                except UnicodeDecodeError:
                    decoded = ''
                if decoded and (sum(ch.isprintable() or ch in '\r\n\t' for ch in decoded) / len(decoded)) >= 0.98:
                    xls_extract.last_fallback = True
                    # The 4096-byte probe only classifies the file. In full-text mode,
                    # continue reading instead of silently scanning that prefix only.
                    fh.seek(0)
                    raw = fh.read() if MAX_SAMPLE_CHARS == 0 else fh.read(min(MAX_INPUT_BYTES, max(4096, MAX_SAMPLE_CHARS * 4)))
                    complete = raw.decode('utf-8-sig', errors='replace')
                    return [complete if MAX_SAMPLE_CHARS == 0 else complete[:MAX_SAMPLE_CHARS]]
        try:
            import xlrd
        except ImportError as ex:
            raise UnsupportedReader('DEPENDENCY_MISSING: xlrd for .xls') from ex
        # Keep original Excel reader behavior for actual BIFF; .xls is a
        # container format, so parsing its metadata can still be expensive.
        wb = xlrd.open_workbook(file_contents=fh.read(), on_demand=True)
    try:
        if wb.nsheets == 0:
            return []
        lines, remaining = [], MAX_SAMPLE_CHARS
        sheet_indexes = range(wb.nsheets) if MAX_SAMPLE_CHARS == 0 else range(1)
        for sheet_idx in sheet_indexes:
            sheet = wb.sheet_by_index(sheet_idx)
            for r in range(sheet.nrows):
                if MAX_SAMPLE_CHARS and remaining <= 0:
                    break
                values = [str(sheet.cell_value(r, c)) for c in range(sheet.ncols)]
                line = '\t'.join(values)
                if MAX_SAMPLE_CHARS:
                    line = line[:remaining]
                lines.append(line)
                if MAX_SAMPLE_CHARS:
                    remaining -= len(line) + 1
        return lines
    finally:
        wb.release_resources()

xls_extract.last_fallback = False

def pdf_extract(obj):
    try:
        from pypdf import PdfReader
    except ImportError as ex:
        raise UnsupportedReader('DEPENDENCY_MISSING: pypdf') from ex
    # Avoid parsing gzip/binary content accidentally bearing a .pdf extension.
    with open(obj, 'rb') if isinstance(obj, (str, Path)) else nullcontext(obj) as header_stream:
        head = header_stream.read(1024)
        if not head.lstrip().startswith(b'%PDF-'):
            raise UnsupportedReader('PDF_INVALID_SIGNATURE')
        header_stream.seek(0)
        with collect_pdf_messages() as warnings:
            reader = PdfReader(header_stream, strict=False)
            pdf_extract.last_total_pages = len(reader.pages)
            pieces = []
            remaining = MAX_SAMPLE_CHARS
            page_limit = min(OCR_MAX_PAGES, len(reader.pages))
            for idx in range(page_limit):
                if MAX_SAMPLE_CHARS and remaining <= 0:
                    break
                part = reader.pages[idx].extract_text() or ''
                if MAX_SAMPLE_CHARS:
                    part = part[:remaining]
                pieces.append(part)
                if MAX_SAMPLE_CHARS:
                    remaining -= len(part) + 1
        # A PDF text layer on some pages does not imply other pages contain one.
        # OCR fallback below is document-level; mixed PDFs may remain partially covered.
        # Warned extraction is not evidence of full or accurate text recovery.
        # Preserve category in the file-level summary; do not emit raw PDF objects.
        pdf_extract.last_warnings = dict(warnings)
        result = '\n'.join(pieces)
        return result if MAX_SAMPLE_CHARS == 0 else result[:MAX_SAMPLE_CHARS]

pdf_extract.last_warnings = {}
pdf_extract.last_total_pages = 0

def doc_extract(path):
    cmd = shutil.which('antiword')
    if not cmd:
        raise UnsupportedReader('DEPENDENCY_MISSING: antiword for .doc')
    try:
        proc = subprocess.Popen([cmd, '-w', '0', str(path)], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
        try:
            raw = proc.stdout.read() if MAX_SAMPLE_CHARS == 0 else proc.stdout.read(min(MAX_INPUT_BYTES, MAX_SAMPLE_CHARS * 4))
        finally:
            proc.kill()
            proc.communicate(timeout=3)
        text = raw.decode('utf-8', errors='replace')
        return text if MAX_SAMPLE_CHARS == 0 else text[:MAX_SAMPLE_CHARS]
    except (OSError, subprocess.TimeoutExpired) as ex:
        raise UnsupportedReader('DOC_READ_ERROR: '+str(ex)[:80]) from ex

def archive_extract(obj, ext, depth=0):
    """Inspect a small bounded sample of members. Never unpack to the filesystem."""
    if depth >= MAX_ARCHIVE_DEPTH:
        return ''
    snippets, remaining = [], MAX_SAMPLE_CHARS
    if ext == '.gz':
        archive_name = str(getattr(obj, 'name', obj)).lower()
        if archive_name.endswith(('.tar.gz', '.tgz')):
            return archive_extract(obj, '.tar', depth)
        with gzip.open(obj, 'rb') as fh:
            if MAX_SAMPLE_CHARS == 0:
                raw = fh.read(MAX_XML_EXPANDED_BYTES + 1)
                if len(raw) > MAX_XML_EXPANDED_BYTES:
                    raise UnsupportedReader('GZIP_EXPANSION_SAFETY_LIMIT')
                text = raw.decode('utf-8-sig', errors='replace')
            else:
                text = ''.join(limited_text_lines(fh))
            return text if MAX_SAMPLE_CHARS == 0 else text[:MAX_SAMPLE_CHARS]
    if ext == '.zip':
        with zipfile.ZipFile(obj) as zf:
            for info in zf.infolist()[:MAX_ARCHIVE_MEMBERS]:
                if info.is_dir() or any(part.startswith('.') or part.casefold() in IGNORED_DIR_NAMES for part in Path(info.filename).parts):
                    continue
                suffix = Path(info.filename).suffix.lower()
                if suffix not in SUPPORTED:
                    continue
                if suffix == '.zip' and depth + 1 >= MAX_ARCHIVE_DEPTH:
                    continue
                if MAX_SAMPLE_CHARS and remaining <= 0:
                    break
                try:
                    with zf.open(info) as fh:
                        if suffix in {'.txt', '.csv', '.tsv', '.tab'}:
                            part = ''.join(limited_text_lines(fh))
                        else:
                            data = fh.read(MAX_MEMBER_BYTES + 1)
                            if len(data) > MAX_MEMBER_BYTES:
                                continue
                            part = extract_text(io.BytesIO(data), suffix, depth+1)
                except (OSError, ValueError, zipfile.BadZipFile, RuntimeError, UnsupportedReader):
                    continue
                snippets.append(part if MAX_SAMPLE_CHARS == 0 else part[:remaining])
                if MAX_SAMPLE_CHARS:
                    remaining -= len(part) + 1
    elif ext == '.tar':
        with tarfile.open(fileobj=obj if hasattr(obj, 'read') else None,
                          name=None if hasattr(obj, 'read') else str(obj), mode='r:*') as tf:
            for i, member in enumerate(tf):
                if i >= MAX_ARCHIVE_MEMBERS or (MAX_SAMPLE_CHARS and remaining <= 0):
                    break
                if not member.isfile() or any(part.startswith('.') or part.casefold() in IGNORED_DIR_NAMES for part in Path(member.name).parts):
                    continue
                suffix = Path(member.name).suffix.lower()
                if suffix not in SUPPORTED:
                    continue
                with tf.extractfile(member) as fh:
                    if suffix in {'.txt', '.csv', '.tsv', '.tab'}:
                        part = ''.join(limited_text_lines(fh))
                    else:
                        data = fh.read(MAX_MEMBER_BYTES + 1)
                        if len(data) > MAX_MEMBER_BYTES:
                            continue
                        part = extract_text(io.BytesIO(data), suffix, depth+1)
                snippets.append(part if MAX_SAMPLE_CHARS == 0 else part[:remaining])
                if MAX_SAMPLE_CHARS:
                    remaining -= len(part) + 1
    text = '\n'.join(snippets)
    return text if MAX_SAMPLE_CHARS == 0 else text[:MAX_SAMPLE_CHARS]

def extract_text(obj, ext, depth=0):
    if ext == '.docx':
        return docx_extract(obj)
    if ext == '.pptx':
        return pptx_extract(obj)
    if ext == '.odt':
        return odt_extract(obj)
    if ext == '.pdf':
        return pdf_extract(obj)
    if ext == '.xlsx':
        return '\n'.join(xlsx_extract(obj))
    if ext == '.xls':
        return '\n'.join(xls_extract(obj))
    if ext == '.doc':
        if not isinstance(obj, (str, Path)):
            raise UnsupportedReader('Nested .doc requires a filesystem path')
        return doc_extract(obj)
    if ext in {'.zip', '.tar', '.gz'}:
        return archive_extract(obj, ext, depth)
    if ext in {'.txt', '.csv', '.tsv', '.tab'}:
        if isinstance(obj, (str, Path)):
            with open(obj, 'rb') as fh:
                return ''.join(limited_text_lines(fh))
        return ''.join(limited_text_lines(obj))
    raise UnsupportedReader('Unsupported extension '+ext)

def _ocr_normalized_key(hit):
    """Best-effort duplicate grouping, scoped to one page and identifier type."""
    import unicodedata
    value = hit['detected_value'].strip()
    kind = hit['type']
    if kind == 'PERSON':
        value = unicodedata.normalize('NFKD', value)
        return ' '.join(''.join(c for c in value if not unicodedata.combining(c)).casefold().split())
    if kind == 'PHONE':
        try:
            parsed = phonenumbers.parse(value, PHONE_REGION)
            if phonenumbers.is_valid_number(parsed):
                return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
        except phonenumbers.NumberParseException:
            pass
    if kind == 'POSSIBLE_TAJ':
        return re.sub(r'\D', '', value)
    return ' '.join(value.casefold().split())


def scan_ocr_file(path, writer, ext, ner_mode, max_ner_cells, fallback_note=''):
    """Bounded OCR with deduplication across engines on the same page.

    Keep distinct pages separate. Same-value occurrences on one page may still
    be separate people; future work needs image coordinates for precise dedup.
    """
    from .ocr import extract_ocr, OCRError
    found = Counter()
    try:
        samples, warnings = extract_ocr(path, max_pages=OCR_MAX_PAGES, timeout=_WORKER_TIMEOUT, languages=OCR_LANGUAGES, max_chars=MAX_SAMPLE_CHARS)
        selected = {}
        sources = {}
        ner_evaluated = 0
        for page, lang, text in samples:
            if not text.strip():
                continue
            do_ner = ner_mode != 'off' and (max_ner_cells <= 0 or ner_evaluated < max_ner_cells) and ner_eligibility(text)[0]
            if do_ner:
                ner_evaluated += 1
            hits = scan_text(text, _WORKER_NLP, do_ner, record=f'PAGE_{page}',
                             field=f'OCR_{lang}', offset_type='OCR', mask_output=False)
            for hit in hits:
                key = (page, hit['type'], _ocr_normalized_key(hit))
                existing = selected.get(key)
                sources.setdefault(key, set()).add(lang)
                # Prefer Hungarian accents for names; English punctuation in emails and phones.
                preferred = OCR_LANGUAGES[0]
                if existing is None or (lang == preferred and existing['field'] != f'OCR_{preferred}'):
                    selected[key] = hit
        status = 'SCANNED_PARTIAL_OCR_WITH_WARNINGS' if warnings or fallback_note == 'PDF_TEXT_EXTRACTION_FAILED' else 'SCANNED_PARTIAL_OCR'
        ocr_read_mode = 'OCR_FULL_TEXT_REQUESTED' if MAX_SAMPLE_CHARS == 0 else 'OCR_BOUNDED_SAMPLE'
        for key, hit in selected.items():
            hit.update(path=str(path), status=status, file_format=ext, read_mode=ocr_read_mode)
            hit['notes'] = ('OCR_PAGE=' + hit['record'] + '; OCR_ENGINE=' + hit['field'] +
                            '; OCR_LANGUAGES=' + ','.join(sorted(sources[key])) +
                            '; OCR_OFFSETS_ARE_TEXT_NOT_IMAGE_COORDINATES')
            hit['detected_value'] = masked(hit['detected_value'], hit['type'])
            writer.writerow(hit)
            found[hit['type']] += 1
        notes = (f'OCR_CPU_ONLY; OCR_LANGUAGES={",".join(OCR_LANGUAGES)}; '
                 f'OCR_MAX_PAGES={OCR_MAX_PAGES}; OCR_MAX_CHARS_PER_LANGUAGE={MAX_SAMPLE_CHARS}; '
                 'OCR_NO_IMAGE_COORDINATES; OCR_DUPLICATES_GROUPED_BY_PAGE_TYPE_VALUE')
        if warnings:
            notes += '; ' + ','.join(warnings)
        if fallback_note:
            notes += '; ' + fallback_note
        if not selected:
            notes += '; NO_IDENTIFIERS_FOUND_IN_OCR_SAMPLE'
        return status, found, notes, ext, 0, ocr_read_mode
    except OCRError as ex:
        return 'ERROR', found, str(ex), ext, 0, 'OCR_FAILED'
    except (OSError, ValueError) as ex:
        return 'ERROR', found, 'OCR_INPUT_OR_IO_ERROR:' + type(ex).__name__, ext, 0, 'OCR_FAILED'


def scan_file_stream(path, writer, ner_mode, max_ner_cells, batch_size, max_bytes):
    """Scan a configurable bounded sample, with optional OCR."""
    found = Counter()
    ner_evaluated = 0
    ext = path.suffix.lower()
    read_mode = 'FULL_TEXT_REQUESTED' if MAX_SAMPLE_CHARS == 0 else 'BOUNDED_SAMPLE'
    if path.is_symlink():
        return 'SKIPPED_SYMLINK', found, 'Symlink not followed', ext, 0, ''
    if ext not in SUPPORTED:
        return 'UNSUPPORTED_FORMAT', found, 'Unsupported extension', ext, 0, ''
    if ext in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}:
        if not _WORKER_OCR:
            return 'OCR_DISABLED', found, 'Image found; OCR not enabled', ext, 0, ''
        return scan_ocr_file(path, writer, ext, ner_mode, max_ner_cells)
    try:
        if ext == '.pdf':
            pdf_extract.last_warnings = {}
            pdf_extract.last_total_pages = 0
        if ext == '.xls':
            xls_extract.last_fallback = False
        with bounded_file_processing(_WORKER_TIMEOUT):
            extracted = extract_text(path, ext)
        pdf_warnings = dict(pdf_extract.last_warnings) if ext == '.pdf' else {}
        # pypdf warnings can indicate unreliable extraction. Preserve the
        # per-file status and a count per category in the report, without
        # including raw PDF objects or excessive repeated messages.
        xls_fallback = ext == '.xls' and xls_extract.last_fallback
        pdf_pages_limited = ext == '.pdf' and pdf_extract.last_total_pages > OCR_MAX_PAGES
        if pdf_pages_limited:
            pdf_warnings['PDF_PAGES_SAMPLED'] = 1
        scan_status = ('SCANNED_PARTIAL_WITH_WARNINGS' if (pdf_warnings or ext in {'.zip', '.tar', '.gz'}) else
                       'SCANNED_PARTIAL_WITH_FALLBACK' if xls_fallback else 'SCANNED_PARTIAL')
        warning_note = ('; PDF_WARNINGS=' + ','.join(
            f'{name}:{count}' for name, count in sorted(pdf_warnings.items()))
            if pdf_warnings else '')
        fallback_note = '; READER=TEXT_FALLBACK_FOR_XLS_EXTENSION' if xls_fallback else ''
        coverage_note = ('; ARCHIVE_MEMBER_COUNT_LIMIT=' + str(MAX_ARCHIVE_MEMBERS)
                         if ext in {'.zip', '.tar', '.gz'} else '')
        if ext == '.pdf':
            coverage_note += (f'; PDF_PAGES_REQUESTED={OCR_MAX_PAGES}'
                              f'; PDF_TOTAL_PAGES={pdf_extract.last_total_pages}')
        if ext == '.pdf' and _WORKER_OCR and not extracted.strip():
            return scan_ocr_file(path, writer, ext, ner_mode, max_ner_cells,
                                 fallback_note='PDF_TEXT_LAYER_EMPTY')
        sample = extracted if MAX_SAMPLE_CHARS == 0 else extracted[:MAX_SAMPLE_CHARS]
        if not sample.strip():
            return scan_status, found, 'EMPTY_EXTRACTED_SAMPLE' + warning_note + fallback_note + coverage_note, ext, 0, read_mode
        lines = sample.splitlines(keepends=True)
        if ext in {'.csv', '.tsv', '.tab', '.xlsx', '.xls'}:
            # XLSX and XLS are serialized as TAB-delimited rows by the extractors.
            delim = ',' if ext == '.csv' else '\t'
            try:
                rows = list(csv.reader(lines, delimiter=delim, strict=False))
            except csv.Error:
                rows = []
            if rows:
                header = rows[0]
                for rowno, row in enumerate(rows[1:], 2):
                    for idx, cell in enumerate(row):
                        if not cell.strip():
                            continue
                        field = header[idx].strip() if idx < len(header) else f'FIELD_{idx+1}'
                        do_ner = ner_mode != 'off' and (max_ner_cells <= 0 or ner_evaluated < max_ner_cells) and ner_eligibility(cell)[0]
                        if do_ner:
                            ner_evaluated += 1
                        matched = scan_text(cell, _WORKER_NLP, do_ner,
                                            header=field, record=rowno, field=field, offset_type='CELL')
                        for hit in matched:
                            found[hit['type']] += 1
                            hit.update(path=str(path), status=scan_status, file_format=ext,
                                       read_mode=read_mode)
                            writer.writerow(hit)
            else:
                lines = [sample]
        if ext not in {'.csv', '.tsv', '.tab', '.xlsx', '.xls'} or not rows:
            for lineno, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                do_ner = ner_mode != 'off' and (max_ner_cells <= 0 or ner_evaluated < max_ner_cells) and ner_eligibility(line)[0]
                if do_ner:
                    ner_evaluated += 1
                matched = scan_text(line, _WORKER_NLP, do_ner,
                                    header='', record=lineno, field='LINE', offset_type='TEXT')
                for hit in matched:
                    found[hit['type']] += 1
                    hit.update(path=str(path), status=scan_status, file_format=ext,
                               read_mode=read_mode)
                    writer.writerow(hit)
        return (scan_status, found,
                f'SAMPLE_MAX_CHARS={MAX_SAMPLE_CHARS};'
                f' SAMPLE_CHARS={len(sample)}; ARCHIVE_MAX_MEMBERS={MAX_ARCHIVE_MEMBERS}; NER_EVALUATED={ner_evaluated}' + warning_note + fallback_note + coverage_note,
                ext, 0, read_mode)
    except FileProcessingTimeout:
        return 'ERROR', found, f'FILE_TIMEOUT_AFTER_{_WORKER_TIMEOUT}s', ext, 0, ''
    except UnsupportedBinaryContent as ex:
        return 'UNSUPPORTED_BINARY_CONTENT', found, str(ex), ext, 0, ''
    except UnsupportedReader as ex:
        return 'UNSUPPORTED_READER', found, str(ex), ext, 0, ''
    except Exception as ex:
        if ext == '.pdf' and _WORKER_OCR and type(ex).__name__ in (
                'LimitReachedError', 'PdfReadError', 'PdfStreamError'):
            return scan_ocr_file(path, writer, ext, ner_mode, max_ner_cells,
                                 fallback_note='PDF_TEXT_EXTRACTION_FAILED')
        return 'ERROR', found, f'{type(ex).__name__}: {str(ex)[:150]}', ext, 0, ''

def enumerate_files(source, recursive, exclusions, inventory, errors, ocr_enabled=False):
    """Prune all hidden directories/files and explicit software trees before submission."""
    exclusions = frozenset(x.casefold() for x in exclusions)
    def allowed(p):
        if p.is_symlink():
            inventory['EXCLUDED_SYMLINK'] += 1
            return False
        if p.name.startswith('.'):
            inventory['EXCLUDED_HIDDEN_FILES'] += 1
            return False
        if p.suffix.lower() not in SUPPORTED or (
                not ocr_enabled and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}):
            inventory['EXCLUDED_EXTENSION'] += 1
            return False
        return True
    if source.is_file() or source.is_symlink():
        if allowed(source) and not any(part.startswith('.') or is_ignored_directory(part, exclusions)
                                        for part in source.parts[:-1] if part not in ('.', '..')):
            yield source
    elif recursive:
        def walk_error(exc):
            errors.append((getattr(exc, 'filename', ''), str(exc)))
            print('WALK_ERROR:', exc, file=sys.stderr, flush=True)
        for directory, dirs, files in os.walk(source, followlinks=False, onerror=walk_error):
            kept = []
            for d in dirs:
                if (d.startswith('.') or is_ignored_directory(d, exclusions) or
                        (Path(directory) / d).is_symlink()):
                    inventory['EXCLUDED_DIRECTORIES'] += 1
                else:
                    kept.append(d)
            dirs[:] = kept
            for fname in files:
                p = Path(directory) / fname
                if allowed(p):
                    yield p
    else:
        try:
            for p in source.iterdir():
                if (p.is_file() or p.is_symlink()) and allowed(p):
                    yield p
        except OSError as ex:
            errors.append((str(source), str(ex)))

def worker_batch(task):
    """One spool for many files, not one spool per file."""
    batch, max_bytes, ner_cells, batch_size, spool_dir = task
    ner_cells = 0  # Run NER for all eligible sampled text, not just first 20 cells.
    fd, spool = tempfile.mkstemp(prefix='batch_', suffix='.csv', dir=spool_dir)
    os.fchmod(fd, 0o600)
    statuses = []
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            for path_str, group in batch:
                path = Path(path_str)
                try:
                    status, entities, note, fmt, size, mode = scan_file_stream(
                        path, writer, _WORKER_MODE, ner_cells, batch_size, max_bytes)
                except Exception as exc:
                    status, entities, note, fmt, size, mode = (
                        'ERROR', Counter(), f'WORKER_EXCEPTION: {type(exc).__name__}: {str(exc)[:140]}',
                        path.suffix.lower(), 0, '')
                # Detailed CSV is for actionable findings and exceptions only.
                # Clean files are counted in CLI stdout; no summary.csv is created.
                if status in ('ERROR', 'UNSUPPORTED_READER', 'UNSUPPORTED_BINARY_CONTENT'):
                    writer.writerow(dict(path=path_str, status=status, file_format=fmt,
                                         read_mode=mode,
                                         notes='FILE_SUMMARY; '+note))
                statuses.append((group, path_str, status, dict(entities)))
        return statuses, spool
    except BaseException:
        # Preserve temporary partial findings on unexpected worker failure.
        raise

def open_report(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    f = os.fdopen(fd, 'w', encoding='utf-8', newline='')
    writer = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
    writer.writeheader()
    return f, writer

def write_private_csv(path, fieldnames, rows):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
