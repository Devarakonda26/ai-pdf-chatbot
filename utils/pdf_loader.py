"""PDF validation and text extraction (PyMuPDF), page by page."""

import hashlib
import os
import re

import pymupdf

from . import config
from .errors import PDFValidationError
from .logger import get_logger

log = get_logger("pdf")

_PDF_MAGIC = b"%PDF-"


def sanitize_filename(name: str) -> str:
    """Return a safe display name: no folders, no control characters."""
    name = os.path.basename((name or "").replace("\\", "/")).strip()
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    return name[:200] or "document.pdf"


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(data: bytes, filename: str) -> None:
    """Cheap checks on the raw upload (before anything is saved)."""
    if not filename.lower().endswith(".pdf"):
        raise PDFValidationError(f"“{filename}” is not a PDF. Only .pdf files are supported.")
    if not data:
        raise PDFValidationError(f"“{filename}” is empty.")
    if len(data) > config.max_upload_bytes():
        raise PDFValidationError(
            f"“{filename}” is larger than the {config.MAX_UPLOAD_MB} MB limit."
        )
    # Real PDFs start with %PDF- (some have a few junk bytes before it).
    if _PDF_MAGIC not in data[:1024]:
        raise PDFValidationError(f"“{filename}” does not look like a valid PDF file.")


def extract_pages(pdf_path) -> tuple[list[tuple[int, str]], int]:
    """Extract text per page.

    Returns `(pages, total_pages)` where `pages` only contains pages that have
    text, as `(page_number, text)` with 1-based page numbers.
    """
    try:
        document = pymupdf.open(str(pdf_path))
    except Exception as error:
        log.warning("Could not open PDF: %s", type(error).__name__)
        raise PDFValidationError(
            "This PDF could not be opened. It may be corrupted.",
            detail=str(error),
        ) from error

    try:
        if document.needs_pass or document.is_encrypted:
            raise PDFValidationError("This PDF is password-protected. Remove the password and try again.")

        total_pages = document.page_count
        if total_pages == 0:
            raise PDFValidationError("This PDF has no pages.")
        if total_pages > config.MAX_PAGES:
            raise PDFValidationError(
                f"This PDF has {total_pages} pages. The limit is {config.MAX_PAGES} pages."
            )

        pages: list[tuple[int, str]] = []
        for index in range(total_pages):
            try:
                text = document[index].get_text().strip()
            except Exception as error:  # one bad page should not sink the file
                log.warning("Skipping unreadable page %s: %s", index + 1, type(error).__name__)
                continue
            if text:
                pages.append((index + 1, text))
        return pages, total_pages
    except PDFValidationError:
        raise
    except Exception as error:
        raise PDFValidationError(
            "This PDF could not be read. It may be corrupted.", detail=str(error)
        ) from error
    finally:
        document.close()


def extract_text_from_pdf(pdf_path) -> str:
    """Backward-compatible helper from the original project.

    Returns the whole text with `--- Page N ---` markers, or "" on failure.
    """
    try:
        pages, _ = extract_pages(pdf_path)
    except PDFValidationError:
        return ""
    return "".join(f"\n--- Page {number} ---\n{text}\n" for number, text in pages)


# --- Scanned (image-only) pages -------------------------------------------------------
def find_image_only_pages(pdf_path, text_pages) -> list[int]:
    """1-based numbers of pages that have no text but do contain pictures (likely scans)."""
    has_text = {number for number, _ in text_pages}
    found = []
    try:
        document = pymupdf.open(str(pdf_path))
    except Exception:  # noqa: BLE001
        return []
    try:
        for index in range(document.page_count):
            number = index + 1
            if number in has_text:
                continue
            try:
                if document[index].get_images(full=True):
                    found.append(number)
            except Exception:  # noqa: BLE001
                continue
    finally:
        document.close()
    return found


def render_page_png(pdf_path, page_number: int, dpi: int | None = None) -> bytes:
    """Render one page to PNG bytes (for OCR)."""
    document = pymupdf.open(str(pdf_path))
    try:
        pixmap = document[page_number - 1].get_pixmap(dpi=dpi or config.OCR_DPI)
        return pixmap.tobytes("png")
    finally:
        document.close()
