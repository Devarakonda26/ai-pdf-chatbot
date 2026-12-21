"""Read text from scanned (image-only) PDF pages with Gemini's vision."""

from google.genai import types

from . import config
from .gemini import call_with_retry, get_client
from .logger import get_logger
from .pdf_loader import render_page_png

log = get_logger("ocr")

OCR_PROMPT = (
    "Transcribe all text on this page exactly as written, keeping the reading order. "
    "Keep the original language. Write tables row by row. "
    "Return only the transcribed text, with no commentary. "
    "If the page has no readable text, return an empty string."
)


def ocr_page(png_bytes: bytes) -> str:
    client = get_client()
    response = call_with_retry(
        lambda: client.models.generate_content(
            model=config.GENERATION_MODEL,
            contents=[OCR_PROMPT, types.Part.from_bytes(data=png_bytes, mime_type="image/png")],
            config=types.GenerateContentConfig(temperature=0),
        )
    )
    try:
        return (response.text or "").strip()
    except Exception:  # noqa: BLE001 - blocked or empty response
        return ""


def ocr_pages(pdf_path, page_numbers, progress=None) -> list[tuple[int, str]]:
    """OCR the given pages. Returns `(page_number, text)` for pages where text was found.

    `progress(done, total)` is called after each page. Only the first
    `OCR_MAX_PAGES` pages are read, to keep API usage predictable.
    """
    page_numbers = list(page_numbers)[: config.OCR_MAX_PAGES]
    results = []
    for done, number in enumerate(page_numbers, start=1):
        text = ocr_page(render_page_png(pdf_path, number))
        if len(text) >= 3:
            results.append((number, text))
        if progress:
            progress(done, len(page_numbers))
    log.info("OCR read text on %d of %d scanned page(s)", len(results), len(page_numbers))
    return results
