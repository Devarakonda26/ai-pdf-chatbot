"""Central configuration.

Everything that might reasonably be tuned lives here and can be overridden with
environment variables (or the `.env` file). Modules read these values through
the `config` module at call time (e.g. `config.CHROMA_DIR`) so tests can point
the app at a temporary folder.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Reads GEMINI_API_KEY and friends from .env (never hardcode keys).
load_dotenv(BASE_DIR / ".env")


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


APP_NAME = os.getenv("APP_NAME", "DocuMind")

# --- Storage locations -------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploaded_pdfs"
CHROMA_DIR = DATA_DIR / "chroma_db"
DB_PATH = DATA_DIR / "app.db"
LOG_DIR = DATA_DIR / "logs"

# --- Models (same defaults as the original project) ---------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
DEFAULT_GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite")  # from .env
GENERATION_MODEL = DEFAULT_GENERATION_MODEL  # may be replaced by the choice saved in Settings

# --- Upload limits -----------------------------------------------------------
# Keep MAX_UPLOAD_MB in sync with `maxUploadSize` in .streamlit/config.toml.
MAX_UPLOAD_MB = _int_env("MAX_UPLOAD_MB", 25)
MAX_PAGES = _int_env("MAX_PAGES", 500)

# --- Retrieval ---------------------------------------------------------------
COLLECTION_NAME = "document_chunks"
CHUNK_SIZE = _int_env("CHUNK_SIZE", 500)  # words per chunk (as before)
CHUNK_OVERLAP = _int_env("CHUNK_OVERLAP", 50)
EMBED_BATCH_SIZE = _int_env("EMBED_BATCH_SIZE", 50)
DEFAULT_TOP_K = _int_env("TOP_K", 5)
# Chunks that are much less similar than the best match are dropped so we
# never send irrelevant context to Gemini (cosine distance units).
RELEVANCE_MARGIN = _float_env("RELEVANCE_MARGIN", 0.25)
# How many previous chat messages are sent along for follow-up questions.
HISTORY_MESSAGES = _int_env("HISTORY_MESSAGES", 6)


def get_api_key() -> str | None:
    """Return the Gemini API key from the environment (never log this)."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:  # hosted on Streamlit Community Cloud: the key lives in the app's Secrets settings
        try:
            import streamlit as st

            key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:  # noqa: BLE001 - no secrets file / not running inside Streamlit
            key = ""
    return key or None


def max_upload_bytes() -> int:
    return MAX_UPLOAD_MB * 1024 * 1024

WEB_SEARCH_TIMEOUT = int(os.getenv("WEB_SEARCH_TIMEOUT", "10"))  # seconds, free web search
WEB_FETCH_PAGES = int(os.getenv("WEB_FETCH_PAGES", "3"))        # how many top results to open (0 = snippets only)
WEB_PAGE_CHARS = int(os.getenv("WEB_PAGE_CHARS", "6000"))        # text kept per page
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "60"))
GEMINI_SEARCH_PAUSE_MINUTES = int(os.getenv("GEMINI_SEARCH_PAUSE_MINUTES", "30"))  # skip Gemini's Google Search this long after it fails
BACKGROUND_JOBS = os.getenv("BACKGROUND_JOBS", "true").lower() not in ("0", "false", "no")  # process uploads in the background
BACKGROUND_WORKERS = max(1, int(os.getenv("BACKGROUND_WORKERS", "2")))
OCR_ENABLED = os.getenv("OCR_ENABLED", "true").lower() not in ("0", "false", "no")
OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "30"))   # scanned pages read per document
OCR_DPI = int(os.getenv("OCR_DPI", "150"))

WEB_SEARCH_REGION = os.getenv("WEB_SEARCH_REGION", "in-en")  # e.g. us-en, uk-en, wt-wt (no region); hosted servers are often in the US


def get_tavily_key() -> str | None:
    """Optional key for the Tavily search service (env / .env, or Streamlit Secrets when hosted). Never log it."""
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        try:
            import streamlit as st

            key = str(st.secrets.get("TAVILY_API_KEY", "")).strip()
        except Exception:  # noqa: BLE001 - no secrets file / not running inside Streamlit
            key = ""
    return key or None


def login_required() -> bool:
    """Accounts are on by default so each person only sees their own documents.

    Set REQUIRE_LOGIN=false for a private, single-user install on your own computer.
    """
    return os.getenv("REQUIRE_LOGIN", "true").strip().lower() not in ("0", "false", "no")


def guests_enabled() -> bool:
    """Let visitors try the app without an account (a temporary private workspace)."""
    return os.getenv("ALLOW_GUESTS", "true").strip().lower() not in ("0", "false", "no")


GUEST_HOURS = max(1, _int_env("GUEST_HOURS", 24))  # guest workspaces are deleted after this long
