import pytest

from components.speech import _plain_text, speak_button  # noqa: F401
from utils import voice
from utils.errors import AppError


def test_transcribe_returns_clean_text(fake_ai):
    fake_ai.models.transcript = '  "What is the hotel limit?"  '
    assert voice.transcribe_audio(b"RIFFfakewav", "audio/wav") == "What is the hotel limit?"
    assert fake_ai.models.audio_calls == 1


def test_transcribe_rejects_empty_and_huge_audio(fake_ai):
    with pytest.raises(AppError):
        voice.transcribe_audio(b"")
    with pytest.raises(AppError):
        voice.transcribe_audio(b"x" * (voice.MAX_AUDIO_BYTES + 1))
    assert getattr(fake_ai.models, "audio_calls", 0) == 0  # nothing was sent to Gemini


def test_speech_text_has_no_markdown_symbols():
    spoken = _plain_text("## Summary\n- **Hotel** limit is `5000` [1]\n- See [the policy](http://x.y) [2]")
    assert "#" not in spoken and "*" not in spoken and "`" not in spoken and "[1]" not in spoken
    assert "Hotel limit is 5000" in spoken and "the policy" in spoken and "http" not in spoken
