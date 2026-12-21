"""Document lifecycle: ingest, retry and delete.

This is the single place that knows how the pieces fit together:
validate -> save -> extract text -> chunk -> embed -> index in ChromaDB.
"""

import threading
from dataclasses import dataclass

from . import config, database as db
from .chatbot import delete_document_chunks, store_document_chunks
from .embeddings import chunk_pages, generate_embeddings
from .errors import AppError, DocumentError, PDFValidationError
from .logger import get_logger
from .ocr import ocr_pages
from .pdf_loader import (
    extract_pages,
    file_sha256,
    find_image_only_pages,
    sanitize_filename,
    validate_pdf_bytes,
)

log = get_logger("documents")


# Documents being processed right now (by any browser session of this server).
_active_ids: set[str] = set()
_active_lock = threading.Lock()


def mark_active(doc_id: str) -> None:
    with _active_lock:
        _active_ids.add(doc_id)


STUCK_AFTER_MINUTES = 15


def recover_stale_documents() -> None:
    """Mark documents whose processing was cut off (restart, crash) or has hung as failed."""
    with _active_lock:
        active = list(_active_ids)
    db.mark_interrupted_documents_failed(exclude_ids=active)
    for doc in db.list_documents(all_owners=True):  # something "running" for far too long is hung: let the person retry it
        if doc["status"] in db.IN_PROGRESS_STATUSES and db.age_minutes(doc["updated_at"]) > STUCK_AFTER_MINUTES:
            log.warning("Document %s has been %s for over %d minutes; marking it failed", doc["id"], doc["status"], STUCK_AFTER_MINUTES)
            db.update_document(
                doc["id"],
                status=db.STATUS_FAILED,
                error="Processing took too long and was stopped. Wait a minute, then use Retry.",
            )


@dataclass
class IngestResult:
    document: dict
    outcome: str  # "new", "duplicate" or "retried"


def _noop(stage: str, fraction: float, message: str) -> None:
    pass


def _pdf_path(document: dict):
    """Path of the stored PDF - always inside the upload folder."""
    upload_dir = config.UPLOAD_DIR.resolve()
    path = (upload_dir / document["stored_name"]).resolve()
    if path.parent != upload_dir:
        raise DocumentError("Invalid document path.")
    return path


def prepare_pdf(data: bytes, filename: str, progress=_noop) -> tuple[dict, str, bool]:
    """Validate and store an upload. Returns `(document, outcome, needs_processing)`.

    This part is quick; the slow part (reading, embedding, indexing) is `_process`.
    """
    filename = sanitize_filename(filename)
    validate_pdf_bytes(data, filename)  # raises PDFValidationError
    file_hash = file_sha256(data)

    existing = db.get_document_by_hash(file_hash)
    if existing:
        if existing["status"] == db.STATUS_COMPLETED:
            return existing, "duplicate", False
        if existing["status"] == db.STATUS_FAILED:
            progress(db.STATUS_UPLOADING, 0.02, "Re-uploading…")
            _pdf_path(existing).write_bytes(data)
            db.update_document(existing["id"], status=db.STATUS_UPLOADING, error=None)
            return db.get_document(existing["id"]), "retried", True
        raise DocumentError(f"“{filename}” is already being processed.")

    progress(db.STATUS_UPLOADING, 0.02, "Saving file…")
    document = db.create_document(
        filename=filename,
        stored_name="pending",
        file_hash=file_hash,
        size_bytes=len(data),
    )
    stored_name = f"{document['id']}.pdf"  # never trust the uploaded name for disk paths
    db.update_document(document["id"], stored_name=stored_name)
    document["stored_name"] = stored_name

    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _pdf_path(document).write_bytes(data)
    return document, "new", True


def ingest_pdf(data: bytes, filename: str, progress=_noop) -> IngestResult:
    """Validate, store and index one uploaded PDF, waiting until it is done.

    `progress(stage, fraction, message)` is called as work advances. Raises
    `AppError` (with a friendly message) when the file cannot be used.
    """
    document, outcome, needs_processing = prepare_pdf(data, filename, progress)
    if needs_processing:
        document = _process(document, progress)
    return IngestResult(document, outcome)


def queue_pdf(data: bytes, filename: str) -> IngestResult:
    """Validate and store an upload, then index it in the background.

    Returns quickly. The document shows up as "processing" and `jobs.progress_of`
    reports how far along it is. Raises `AppError` for unusable files.
    """
    from . import jobs  # imported here: jobs imports this module

    document, outcome, needs_processing = prepare_pdf(data, filename)
    if needs_processing:
        jobs.submit(document["id"], lambda progress: _process(document, progress))
    return IngestResult(document, outcome)


def queue_retry(doc_id: str) -> dict:
    """Process a failed document again in the background."""
    from . import jobs

    document = db.get_document(doc_id)
    if not document:
        raise DocumentError("This document no longer exists.")
    if not _pdf_path(document).exists():
        raise DocumentError("The stored file is missing. Please upload the PDF again.")
    db.update_document(doc_id, status=db.STATUS_UPLOADING, error=None)
    jobs.submit(doc_id, lambda progress: _process(document, progress))
    return db.get_document(doc_id)


def retry_document(doc_id: str, progress=_noop) -> dict:
    """Process a failed document again from the stored file."""
    document = db.get_document(doc_id)
    if not document:
        raise DocumentError("This document no longer exists.")
    if not _pdf_path(document).exists():
        raise DocumentError("The stored file is missing. Please upload the PDF again.")
    return _process(document, progress)


def _set_stage(doc_id: str, status: str, progress, fraction: float, message: str) -> None:
    db.update_document(doc_id, status=status, error=None)
    progress(status, fraction, message)


def _process(document: dict, progress) -> dict:
    doc_id = document["id"]
    with _active_lock:
        _active_ids.add(doc_id)
    try:
        return _process_inner(document, progress)
    finally:
        with _active_lock:
            _active_ids.discard(doc_id)


def _process_inner(document: dict, progress) -> dict:
    doc_id = document["id"]
    try:
        _set_stage(doc_id, db.STATUS_EXTRACTING, progress, 0.10, "Extracting text…")
        pages, total_pages = extract_pages(_pdf_path(document))
        db.update_document(doc_id, page_count=total_pages)

        if config.OCR_ENABLED:  # scanned pages have pictures but no text: read them with Gemini vision
            scanned = find_image_only_pages(_pdf_path(document), pages)
            if scanned:
                total_scans = min(len(scanned), config.OCR_MAX_PAGES)

                def on_page(done: int, total: int) -> None:
                    progress(
                        db.STATUS_EXTRACTING,
                        0.10 + 0.15 * done / total,
                        f"Reading scanned pages ({done}/{total})…",
                    )

                progress(db.STATUS_EXTRACTING, 0.10, f"Reading scanned pages (0/{total_scans})…")
                pages = sorted(pages + ocr_pages(_pdf_path(document), scanned, on_page))

        if not pages:
            raise PDFValidationError(
                "No readable text was found in this PDF."
                + (" Scanned-page reading is turned off." if not config.OCR_ENABLED else "")
            )

        chunks = chunk_pages(pages)

        _set_stage(
            doc_id, db.STATUS_EMBEDDING, progress, 0.25, f"Generating embeddings (0/{len(chunks)})…"
        )

        def on_batch(done: int, total: int) -> None:
            progress(
                db.STATUS_EMBEDDING,
                0.25 + 0.60 * done / total,
                f"Generating embeddings ({done}/{total})…",
            )

        embeddings = generate_embeddings([c["text"] for c in chunks], progress=on_batch)

        _set_stage(doc_id, db.STATUS_INDEXING, progress, 0.90, "Indexing document…")
        stored = store_document_chunks(doc_id, document["filename"], chunks, embeddings)

        db.update_document(doc_id, status=db.STATUS_COMPLETED, chunk_count=stored, error=None)
        progress(db.STATUS_COMPLETED, 1.0, "Completed")
        log.info("Indexed document %s: %s pages, %s chunks", doc_id, total_pages, stored)
    except Exception as error:
        message = (
            error.user_message
            if isinstance(error, AppError)
            else "Something went wrong while processing this document."
        )
        if not isinstance(error, AppError):
            log.error("Unexpected failure processing %s", doc_id, exc_info=error)
        try:
            delete_document_chunks(doc_id)  # never leave a half-indexed document behind
        except Exception:
            log.warning("Could not clean partial chunks for %s", doc_id)
        db.update_document(doc_id, status=db.STATUS_FAILED, error=message)
        progress(db.STATUS_FAILED, 1.0, message)
        raise (error if isinstance(error, AppError) else DocumentError(message)) from error

    return db.get_document(doc_id)


def delete_document(doc_id: str) -> None:
    """Delete one document: its chunks, its stored file and its record."""
    document = db.get_document(doc_id)
    if not document:
        return
    delete_document_chunks(doc_id)
    try:
        path = _pdf_path(document)
        if path.exists():
            path.unlink()
    except DocumentError:
        log.warning("Skipped file removal for %s (unsafe path)", doc_id)
    db.delete_document_row(doc_id)
