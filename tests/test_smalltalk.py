import pytest

from utils import rag, smalltalk


@pytest.mark.parametrize("text", ["hi", "Hi!", "hiii", "HELLO", "hey there", "Heyyyy", "namaste", "good morning", "thanks", "thank you!", "bye", "who are you", "what can you do", "how are you?", "ok"])
def test_small_talk_is_recognised(text):
    assert smalltalk.reply_for(text, "web") is not None


@pytest.mark.parametrize("text", [
    "hi what is the refund policy", "tell me about india", "weather today", "what skills does Praveen have",
    "how does photosynthesis work", "thanks for the summary, now explain section 2", "help me summarize chapter 3",
    "who is the president of india", "what is hi in chemistry",
])
def test_real_questions_are_not_small_talk(text):
    assert smalltalk.reply_for(text, "docs", True) is None


def test_reply_matches_the_greeting_and_mode():
    assert smalltalk.reply_for("good evening").startswith("Good evening")
    assert "search the web" in smalltalk.reply_for("hi", "web")
    assert "Upload a PDF" in smalltalk.reply_for("hi", "docs", has_documents=False)
    assert "selected documents" in smalltalk.reply_for("hello", "docs", has_documents=True)


@pytest.mark.parametrize("mode", ["docs", "web", "both"])
def test_greeting_skips_search_and_sources(mode, fake_ai, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a greeting must not trigger a search or an AI call")

    monkeypatch.setattr(rag, "search_web", boom)
    monkeypatch.setattr(rag, "stream_generate", boom)
    monkeypatch.setattr(rag, "embed_query", boom)
    events = list(rag.stream_answer("hi", ["some-doc"], mode=mode))
    assert events[-1]["type"] == "done" and events[-1]["sources"] == []
    assert "How can I help" in events[-1]["answer"]
