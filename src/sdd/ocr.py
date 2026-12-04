"""Local, CPU-only OCR for images and image-only PDFs.

OCR is best-effort discovery, not proof of absence of identifiers. Processing
is local and bounded by a wall-clock timeout and image resource safeguards.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from PIL import Image, ImageOps, UnidentifiedImageError

from .models import ocr_environment

IMAGE_EXTENSIONS = frozenset({'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'})
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 12_000_000
MAX_SIDE = 1800
DEFAULT_PAGES = 1
DEFAULT_TEXT_CHARS = 10000

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class OCRError(Exception):
    """An OCR input or dependency could not be processed safely."""


def _run(argv, timeout):
    try:
        return subprocess.run(
            argv,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors='replace',
            timeout=timeout,
            env=ocr_environment(),
        ).stdout
    except subprocess.TimeoutExpired as ex:
        raise OCRError('OCR_COMMAND_TIMEOUT') from ex
    except FileNotFoundError as ex:
        raise OCRError('OCR_DEPENDENCY_MISSING') from ex
    except subprocess.CalledProcessError as ex:
        raise OCRError('OCR_COMMAND_FAILED') from ex


def _prepare_image(src, dest):
    """Normalize one image for OCR; return True if additional frames exist."""
    try:
        with Image.open(src) as im:
            if im.width * im.height > MAX_PIXELS:
                raise OCRError('OCR_IMAGE_PIXEL_LIMIT')
            multi_frame = getattr(im, 'n_frames', 1) > 1
            im = ImageOps.exif_transpose(im)
            im.thumbnail((MAX_SIDE, MAX_SIDE))
            im.convert('RGB').save(dest, format='PNG')
            return multi_frame
    except (UnidentifiedImageError, ValueError, OSError, Image.DecompressionBombError) as ex:
        raise OCRError('OCR_INVALID_OR_UNREADABLE_IMAGE') from ex


def extract_ocr(
    path,
    max_pages=DEFAULT_PAGES,
    timeout=60,
    languages=('eng',),
    max_chars=DEFAULT_TEXT_CHARS,
):
    """Return ([(page_number, language, text), ...], warning_codes).

    max_pages is a positive requested page count, with no arbitrary hard cap.
    max_chars is a per-language character budget across all processed pages;
    0 requests the full OCR output, subject to resource/time constraints.

    This routine scans the first page/image frame by default. It scans PDF
    pages individually to avoid retaining all page images simultaneously.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if max_pages < 1:
        raise OCRError('OCR_PAGE_LIMIT_INVALID')
    if max_chars < 0:
        raise OCRError('OCR_CHAR_LIMIT_INVALID')
    if timeout <= 0:
        raise OCRError('OCR_TIMEOUT_INVALID')
    if not languages or any(not isinstance(lang, str) or not lang.isalpha() for lang in languages):
        raise OCRError('OCR_LANGUAGES_INVALID')
    if suffix not in IMAGE_EXTENSIONS | {'.pdf'}:
        raise OCRError('OCR_UNSUPPORTED_FORMAT')

    size_limit = MAX_PDF_BYTES if suffix == '.pdf' else MAX_IMAGE_BYTES
    try:
        if path.stat().st_size > size_limit:
            raise OCRError('OCR_INPUT_SIZE_LIMIT')
    except OSError as ex:
        raise OCRError('OCR_INPUT_STAT_FAILED') from ex

    if not shutil.which('tesseract'):
        raise OCRError('OCR_TESSERACT_MISSING')
    if suffix == '.pdf' and (not shutil.which('pdftoppm') or not shutil.which('pdfinfo')):
        raise OCRError('OCR_POPPLER_MISSING')

    deadline = time.monotonic() + timeout

    def bounded_run(argv, cap=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise OCRError('OCR_TOTAL_TIMEOUT')
        return _run(argv, timeout=min(remaining, cap) if cap else remaining)

    warnings = []
    samples = []
    budgets = {lang: max_chars for lang in languages}

    with tempfile.TemporaryDirectory(prefix='sdd-ocr-') as tmp:
        temp_dir = Path(tmp)
        if suffix == '.pdf':
            info = bounded_run(['pdfinfo', str(path)], cap=10)
            page_line = next((line for line in info.splitlines() if line.startswith('Pages:')), '')
            try:
                total_pages = int(page_line.split(':', 1)[1].strip())
                if total_pages < 1:
                    raise ValueError('Nonpositive PDF page count')
            except (IndexError, ValueError) as ex:
                raise OCRError('OCR_PDF_PAGE_COUNT_UNKNOWN') from ex

            page_count = min(total_pages, max_pages)
            if total_pages > page_count:
                warnings.append('OCR_PAGES_SAMPLED')
            page_numbers = range(1, page_count + 1)
        else:
            page_numbers = (1,)

        for page_number in page_numbers:
            if max_chars and all(budget <= 0 for budget in budgets.values()):
                warnings.append('OCR_TEXT_BUDGET_EXHAUSTED')
                break

            if suffix == '.pdf':
                # Render one PDF page at a time to keep temporary disk usage bounded.
                page_prefix = temp_dir / 'page'
                bounded_run([
                    'pdftoppm', '-f', str(page_number), '-l', str(page_number),
                    '-singlefile', '-scale-to', str(MAX_SIDE), '-png',
                    str(path), str(page_prefix),
                ])
                image = page_prefix.with_suffix('.png')
                if not image.is_file():
                    raise OCRError('OCR_NO_RENDERED_PAGES')
            else:
                image = path

            normalized = temp_dir / 'ocr_input.png'
            try:
                multi_frame = _prepare_image(image, normalized)
                if multi_frame:
                    warnings.append('OCR_FIRST_IMAGE_FRAME_ONLY')

                for language in languages:
                    if max_chars and budgets[language] <= 0:
                        warnings.append('OCR_TEXT_BUDGET_EXHAUSTED')
                        continue

                    content = bounded_run([
                        'tesseract', str(normalized), 'stdout',
                        '-l', language, '--psm', '3',
                    ])
                    if max_chars:
                        available = budgets[language]
                        if len(content) > available:
                            warnings.append('OCR_TEXT_TRUNCATED')
                        content = content[:available]
                        budgets[language] -= len(content)
                    samples.append((page_number, language, content))
            finally:
                normalized.unlink(missing_ok=True)
                if suffix == '.pdf':
                    image.unlink(missing_ok=True)

    if not any(value.strip() for _, _, value in samples):
        warnings.append('OCR_EMPTY_TEXT')
    return samples, sorted(set(warnings))
