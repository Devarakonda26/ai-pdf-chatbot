"""Voice input: turn a recorded voice message into text using Gemini."""

from google.genai import types

from . import config
from .errors import AppError
from .gemini import call_with_retry, get_client
from .logger import get_logger

log = get_logger("voice")

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # ~ several minutes of speech

PROMPT = (
    "Transcribe this voice message exactly as spoken. Keep the original language. "
    "Return only the transcript text, with no quotes, labels or commentary. "
    "If there is no clear speech, return an empty string."
)


def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    """Return the words spoken in `audio_bytes` (empty string if nothing was said)."""
    if not audio_bytes:
        raise AppError("The recording was empty. Please try again.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise AppError("That voice message is too long. Please keep it under a few minutes.")

    client = get_client()
    response = call_with_retry(
        lambda: client.models.generate_content(
            model=config.GENERATION_MODEL,
            contents=[PROMPT, types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)],
        )
    )
    text = (getattr(response, "text", "") or "").strip().strip('"').strip()
    log.info("Transcribed a voice message (%d bytes, %d characters)", len(audio_bytes), len(text))
    return text
