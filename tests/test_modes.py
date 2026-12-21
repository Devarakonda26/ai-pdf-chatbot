import pytest

from tests.conftest import make_pdf
from utils import documents, rag
from utils.errors import AIServiceError


def _doc():
    return documents.ingest_pdf(make_pdf(["Hotel limit is 5000 rupees per night."]), "policy.pdf").document


def events(question, ids, mode, **kw):
    return list(rag.stream_answer(question, ids, mode=mode, **kw))


def test_answers_arrive_in_several_pieces_then_one_done_event(fake_ai):
    doc = _doc()
    evts = events("hotel limit per night", [doc["id"]], "docs")
    texts = [e["text"] for e in evts if e["type"] == "text"]
    assert len(texts) > 1                                   # streamed, not one block
    assert evts[-1]["type"] == "done" and sum(e["type"] == "done" for e in evts) == 1
    assert "".join(texts).strip() == evts[-1]["answer"]
    assert evts[-1]["sources"][0]["filename"] == "policy.pdf"


def test_docs_mode_never_searches_the_web(fake_ai):
    doc = _doc()
    events("hotel limit", [doc["id"]], "docs")
    assert getattr(fake_ai.models, "web_calls", 0) == 0


def test_docs_mode_with_nothing_selected_says_not_found_without_calling_gemini(fake_ai):
    evts = events("anything", [], "docs")
    assert evts[-1]["answer"] == "I couldn't find this information in the selected documents."
    assert evts[-1]["sources"] == []
    assert fake_ai.models.generate_calls == 0


def test_web_mode_ignores_documents_and_skips_embedding(fake_ai):
    doc = _doc()
    embeds = fake_ai.models.embed_calls
    evts = events("weather today", [doc["id"]], "web")
    assert fake_ai.models.embed_calls == embeds             # documents were not searched
    assert fake_ai.models.web_calls == 1
    prompt = fake_ai.models.prompts[-1]
    assert "Document excerpts" not in prompt and "Hotel limit" not in prompt
    assert evts[-1]["sources"] == [{"type": "web", "title": "example.com", "url": "https://example.com/news"}]


def test_both_mode_has_document_and_web_sources(fake_ai):
    doc = _doc()
    done = events("hotel limit and weather", [doc["id"]], "both")[-1]
    kinds = {"web" if s.get("type") == "web" else "doc" for s in done["sources"]}
    assert kinds == {"web", "doc"}
    assert "Hotel limit" in fake_ai.models.prompts[-1]       # excerpts were given to Gemini too


def test_both_mode_without_documents_acts_as_web_only(fake_ai):
    done = events("weather", [], "both")[-1]
    assert [s["type"] for s in done["sources"]] == ["web"]


def test_unknown_mode_falls_back_to_documents_only(fake_ai):
    doc = _doc()
    events("hotel limit", [doc["id"]], "nonsense")
    assert getattr(fake_ai.models, "web_calls", 0) == 0


def test_web_mode_uses_free_search_when_gemini_search_fails(fake_ai, monkeypatch):
    fake_ai.models.fail_web = AIServiceError("rate limited", detail="429")
    monkeypatch.setattr(
        rag, "search_web", lambda q, max_results=5: [{"title": "T", "url": "https://t.example", "snippet": "Sunny."}]
    )
    done = events("weather today", [], "web")[-1]
    assert done["answer"].startswith("From the web")
    assert done["sources"] == [{"type": "web", "title": "T", "url": "https://t.example"}]
    assert "Document excerpts" not in fake_ai.models.prompts[-1]


def test_web_mode_error_is_raised_when_nothing_works(fake_ai):
    fake_ai.models.fail_web = AIServiceError("rate limited", detail="429")
    with pytest.raises(AIServiceError):
        events("weather", [], "web")


def test_both_mode_falls_back_to_documents_with_a_note_streamed_first(fake_ai):
    doc = _doc()
    fake_ai.models.fail_web = AIServiceError("rate limited", detail="429")
    evts = events("hotel limit", [doc["id"]], "both")
    assert evts[0]["text"].startswith("_Web search is unavailable")
    assert evts[-1]["sources"][0]["filename"] == "policy.pdf"


def test_connection_drop_midway_becomes_a_friendly_error(fake_ai):
    doc = _doc()
    original = fake_ai.models.generate_content_stream

    def breaking(model, contents, config=None):
        first = next(original(model, contents, config))

        def gen():
            yield first
            raise ConnectionError("dropped")

        return gen()

    fake_ai.models.generate_content_stream = breaking
    with pytest.raises(AIServiceError) as info:
        events("hotel limit", [doc["id"]], "docs")
    assert "internet connection" in info.value.user_message


def test_rate_limit_before_first_piece_is_retried(fake_ai):
    from google.genai import errors

    doc = _doc()
    original = fake_ai.models.generate_content_stream
    calls = {"n": 0}

    def flaky(model, contents, config=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise errors.APIError(429, {"error": {"message": "quota"}})
        return original(model, contents, config)

    fake_ai.models.generate_content_stream = flaky
    done = events("hotel limit", [doc["id"]], "docs")[-1]
    assert calls["n"] == 2 and done["sources"]


def test_after_gemini_search_fails_it_is_skipped_for_a_while(fake_ai, monkeypatch):
    monkeypatch.setattr(
        rag, "search_web", lambda q, max_results=5: [{"title": "T", "url": "https://t.example", "snippet": "Sunny."}]
    )
    models = fake_ai.models
    models.fail_web = AIServiceError("rate limited", detail="429")
    events("weather today", [], "web")                         # Gemini search fails, the free search answers
    calls = models.web_calls
    models.fail_web = None
    done = events("weather again", [], "web")[-1]              # paused: goes straight to the free search
    assert models.web_calls == calls
    assert done["sources"][0]["url"] == "https://t.example"
    rag._search_paused_until = 0.0                             # pause over: Gemini search is tried again
    events("weather once more", [], "web")
    assert models.web_calls > calls
