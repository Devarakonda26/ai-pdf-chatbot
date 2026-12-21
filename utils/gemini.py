"""Gemini client with friendly error messages and retries."""

import time
from functools import lru_cache

import httpx
from google import genai
from google.genai import types
from google.genai import errors as genai_errors

from . import config
from .errors import AIServiceError, ConfigError
from .logger import get_logger

log = get_logger("gemini")


@lru_cache(maxsize=2)
def _build_client(api_key: str):
    # a request that hangs must fail after a minute instead of leaving the page spinning
    options = types.HttpOptions(
        timeout=config.GEMINI_TIMEOUT_SECONDS * 1000,
        # the SDK's own retries can wait for minutes with no feedback; ours (call_with_retry) are short and logged
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=api_key, http_options=options)


def get_client():
    """Return a cached Gemini client, reading the key from .env."""
    api_key = config.get_api_key()
    if not api_key:
        raise ConfigError(
            "The Gemini API key is missing. Add GEMINI_API_KEY=your_key to the .env file "
            "and restart the app."
        )
    return _build_client(api_key)


def _status_code(error: Exception) -> int | None:
    code = getattr(error, "code", None)
    return code if isinstance(code, int) else None


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, genai_errors.APIError):
        code = _status_code(error)
        return code == 429 or (code is not None and code >= 500)
    return isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError))


def translate_error(error: Exception) -> AIServiceError:
    """Turn any Gemini/network failure into a message a beginner can act on."""
    if isinstance(error, AIServiceError):
        return error
    detail = f"{type(error).__name__}: {error}"

    if isinstance(error, genai_errors.APIError):
        code = _status_code(error)
        text = (getattr(error, "message", "") or str(error)).lower()
        if code in (401, 403) or "api key" in text or "api_key" in text:
            message = (
                "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file "
                "and make sure the key is active."
            )
        elif code == 429:
            message = (
                "Gemini is busy: the free plan allows only a few requests per minute. "
                "Wait about 30 seconds and try again. If it keeps happening, pick a different model "
                "in Settings or enable billing on your Google AI Studio project."
            )
        elif code == 404:
            message = (
                "Gemini could not find the configured model. Check EMBEDDING_MODEL / "
                "GENERATION_MODEL in your .env file."
            )
        elif code is not None and code >= 500:
            message = "Gemini is temporarily unavailable. Please try again in a moment."
        else:
            message = "Gemini could not process this request. Please try again or rephrase."
        return AIServiceError(message, detail=detail)

    if isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError)):
        return AIServiceError(
            "Could not reach Gemini. Check your internet connection and try again.",
            detail=detail,
        )

    return AIServiceError("Something went wrong while contacting Gemini.", detail=detail)


def call_with_retry(func, *, attempts: int = 3, base_delay: float = 1.5):
    """Run `func()`; retry rate limits / outages / network blips with backoff."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as error:  # noqa: BLE001 - translated below
            last_error = error
            if attempt < attempts and _is_retryable(error):
                delay = base_delay * (2 ** (attempt - 1))
                if _status_code(error) == 429:  # per-minute limits need a real pause to clear
                    delay = max(delay, 10.0 * attempt)
                log.warning(
                    "Gemini call failed (%s), retrying in %.1fs", type(error).__name__, delay
                )
                time.sleep(delay)
                continue
            break

    translated = translate_error(last_error)
    log.error("Gemini call failed: %s | %s", translated.user_message, translated.detail, exc_info=last_error)
    raise translated from last_error
