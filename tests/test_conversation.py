"""The assistant understands the conversation, not only the latest message."""

import pytest

from utils import rag
from utils.errors import AIServiceError

HISTORY = [
    {"role": "user", "content": "what is the weather in Bangalore"},
    {"role": "assistant", "content": "From the web: it is sunny in Bangalore, 27 degrees."},
]


@pytest.mark.parametrize("text", [
    "explain that again", "summarize our conversation", "what did I ask you before", "make it shorter",
    "explain that in simple words", "translate that to hindi", "what do you mean", "continue", "tell me more",
    "can you rephrase your last answer", "what was my first question",
])
def test_messages_about_the_chat_are_recognised(text):
    assert rag._about_the_conversation(text, HISTORY)


@pytest.mark.parametrize("text", ["weather in Mumbai", "tell me about india", "what is the refund policy", "who won the match"])
def test_new_questions_are_not_about_the_chat(text):
    assert not rag._about_the_conversation(text, HISTORY)


def test_nothing_to_refer_to_without_history():
    assert not rag._about_the_conversation("explain that again", [])


def test_chat_questions_use_no_search_and_no_documents(fake_ai, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not search")

    monkeypatch.setattr(rag, "search_web", boom)
    monkeypatch.setattr(rag, "embed_query", boom)
    for mode in ("docs", "web", "both"):
        events = list(rag.stream_answer("explain that again", ["doc"], HISTORY, mode=mode))
        assert events[-1]["answer"].startswith("From our conversation") and events[-1]["sources"] == []
    assert "Bangalore" in fake_ai.models.prompts[-1]          # the model was given the conversation


def test_follow_up_is_rewritten_before_searching(fake_ai, monkeypatch):
    fake_ai.models.rewrite_text = "weather in Bangalore tomorrow"
    searched = []

    def fake_search(query, max_results=5):
        searched.append(query)
        return [{"title": "Weather", "url": "https://example.com/w", "snippet": "tomorrow is sunny", "text": "tomorrow is sunny"}]

    monkeypatch.setattr(rag, "search_web", fake_search)
    monkeypatch.setattr(rag, "_search_paused_until", float("inf"))   # go straight to the free search
    list(rag.stream_answer("and tomorrow?", [], HISTORY, mode="web"))
    assert searched == ["weather in Bangalore tomorrow"]
    assert fake_ai.models.rewrite_calls == 1


def test_complete_questions_are_not_rewritten(fake_ai, monkeypatch):
    monkeypatch.setattr(rag, "search_web", lambda q, max_results=5: [{"title": "T", "url": "https://e.com", "snippet": "s", "text": "s"}])
    monkeypatch.setattr(rag, "_search_paused_until", float("inf"))
    long_question = "what are the main exports of the country called india at present"
    list(rag.stream_answer(long_question, [], HISTORY, mode="web"))
    assert getattr(fake_ai.models, "rewrite_calls", 0) == 0


def test_rewrite_failure_falls_back_to_the_simple_rule(fake_ai):
    fake_ai.models.fail_rewrite = RuntimeError("boom")
    assert "bangalore" in rag._resolve_query("and tomorrow?", HISTORY).lower()


def test_odd_rewrites_are_ignored(fake_ai):
    fake_ai.models.rewrite_text = "line one\nline two"
    assert "bangalore" in rag._resolve_query("and tomorrow?", HISTORY).lower()   # fell back
