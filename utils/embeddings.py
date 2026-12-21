"""Chunking and Gemini embeddings."""

from functools import lru_cache

import time

from . import config
from .errors import AIServiceError
from .gemini import call_with_retry, get_client
from .logger import get_logger

log = get_logger("embeddings")


def split_text_into_chunks(text, chunk_size=100, overlap=10):
    """Split text into word-based chunks with overlap (unchanged behaviour)."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if chunk_words:
            chunks.append(" ".join(chunk_words))

    return chunks


def chunk_pages(pages, chunk_size=None, overlap=None):
    """Chunk page by page so every chunk knows its page number.

    `pages` is a list of `(page_number, text)`. Returns a list of
    `{"text": ..., "page": ...}` dictionaries.
    """
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap

    chunks = []
    for page_number, text in pages:
        for piece in split_text_into_chunks(text, chunk_size=chunk_size, overlap=overlap):
            chunks.append({"text": piece, "page": page_number})
    return chunks


def generate_embeddings(text_chunks, progress=None):
    """Generate embeddings with Gemini, in batches.

    `progress(done, total)` is called after each batch so the UI can show a
    progress bar for large documents.
    """
    text_chunks = list(text_chunks)
    if not text_chunks:
        return []

    client = get_client()
    batch_size = max(1, config.EMBED_BATCH_SIZE)
    embeddings = []

    for start in range(0, len(text_chunks), batch_size):
        batch = text_chunks[start : start + batch_size]
        began = time.monotonic()
        log.info("Embedding %d chunk(s), %d of %d done so far…", len(batch), start, len(text_chunks))
        result = call_with_retry(
            lambda batch=batch: client.models.embed_content(
                model=config.EMBEDDING_MODEL, contents=batch
            )
        )
        log.info("Embedded %d chunk(s) in %.1fs", len(batch), time.monotonic() - began)
        embeddings.extend(list(item.values) for item in result.embeddings)
        if progress:
            progress(min(start + len(batch), len(text_chunks)), len(text_chunks))

    if len(embeddings) != len(text_chunks):
        raise AIServiceError(
            "Gemini returned an unexpected number of embeddings. Please try again.",
            detail=f"expected {len(text_chunks)}, got {len(embeddings)}",
        )
    return embeddings


@lru_cache(maxsize=256)
def _embed_query_cached(question: str) -> tuple:
    # Cached so asking the same question twice costs no extra API call.
    return tuple(generate_embeddings([question])[0])


def embed_query(question: str) -> list[float]:
    return list(_embed_query_cached(question.strip()))
