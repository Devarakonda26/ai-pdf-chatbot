import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.fakes import FakeClient  # noqa: E402
from utils import chatbot, config, database, embeddings, gemini, ocr, rag, voice  # noqa: E402
from utils.errors import AIServiceError  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_app(tmp_path, monkeypatch):
    """Every test gets its own empty data folder and a fake Gemini client."""
    data = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(rag, "_search_paused_until", 0.0)  # each test starts with Gemini search available
    monkeypatch.setattr(config, "BACKGROUND_JOBS", False)  # tests run uploads inline; test_jobs covers threads
    monkeypatch.setattr(config, "UPLOAD_DIR", data / "uploaded_pdfs")
    monkeypatch.setattr(config, "CHROMA_DIR", data / "chroma_db")
    monkeypatch.setattr(config, "DB_PATH", data / "app.db")
    monkeypatch.setattr(config, "LOG_DIR", data / "logs")
    monkeypatch.setenv("REQUIRE_LOGIN", "false")  # most tests run as the single local user
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFAKEKEYFORTESTS0000000000000000")

    client = FakeClient()
    monkeypatch.setattr(embeddings, "get_client", lambda: client)
    monkeypatch.setattr(chatbot, "get_client", lambda: client)
    monkeypatch.setattr(voice, "get_client", lambda: client)
    monkeypatch.setattr(ocr, "get_client", lambda: client)

    def _no_network(query, max_results=5):  # tests never touch the real internet
        raise AIServiceError("Web search could not be reached right now.")

    monkeypatch.setattr(rag, "search_web", _no_network)
    monkeypatch.setattr(rag, "add_page_text", lambda results, pages=None: results)
    monkeypatch.setattr(gemini, "time", SimpleNamespace(sleep=lambda seconds: None))  # skip retry waits
    embeddings._embed_query_cached.cache_clear()

    # The logger is configured once per process; point it at this test's folder.
    import logging

    from utils import logger as app_logger

    app_root = logging.getLogger("pdfchat")
    for handler in list(app_root.handlers):
        handler.close()
        app_root.removeHandler(handler)
    monkeypatch.setattr(app_logger, "_configured", False)

    database.init_db()
    return client


@pytest.fixture
def fake_ai(isolated_app):
    return isolated_app


def make_pdf(pages: list[str]) -> bytes:
    """Build a small real PDF; each string becomes one page of text."""
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        y = 72
        for line in text.split("\n"):
            page.insert_text((72, y), line, fontsize=11)
            y += 16
    data = document.tobytes()
    document.close()
    return data


@pytest.fixture
def pdf_factory():
    return make_pdf


def make_scanned_pdf(pages: int = 1, text_pages: tuple[int, ...] = ()) -> bytes:
    """A PDF whose pages are only pictures (like a scan). Pages in `text_pages` get real text too."""
    document = pymupdf.open()
    for number in range(1, pages + 1):
        page = document.new_page()
        picture = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False)
        picture.set_rect(picture.irect, (230, 230, 230))
        page.insert_image(pymupdf.Rect(72, 72, 272, 172), pixmap=picture)
        if number in text_pages:
            page.insert_text((72, 300), "Typed text on this page.", fontsize=11)
    data = document.tobytes()
    document.close()
    return data


@pytest.fixture(autouse=True)
def no_real_duckduckgo_page(monkeypatch):
    """Tests never touch the network: the direct DuckDuckGo page request is stubbed out."""
    from utils import websearch

    def refuse(*args, **kwargs):
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(websearch, "_duckduckgo_html", refuse)


@pytest.fixture(autouse=True)
def no_tavily_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
