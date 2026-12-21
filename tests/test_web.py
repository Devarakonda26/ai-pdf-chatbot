from tests.conftest import make_pdf
from utils import documents, rag


def _doc(name="policy.pdf"):
    return documents.ingest_pdf(make_pdf(["Hotel limit is 5000 rupees per night."]), name).document


def test_documents_only_by_default_never_uses_web(fake_ai):
    doc = _doc()
    result = rag.answer_question("What is the hotel limit?", [doc["id"]])
    assert getattr(fake_ai.models, "web_calls", 0) == 0
    assert all(s.get("type") != "web" for s in result["sources"])


def test_web_mode_adds_clean_web_sources(fake_ai):
    doc = _doc()
    result = rag.answer_question("hotel limit and today's weather", [doc["id"]], use_web=True)
    assert fake_ai.models.web_calls == 1
    web = [s for s in result["sources"] if s.get("type") == "web"]
    assert web == [{"type": "web", "title": "example.com", "url": "https://example.com/news"}]  # deduped, unsafe link dropped
    assert any(s.get("filename") == "policy.pdf" for s in result["sources"])  # document sources kept


def test_web_mode_works_without_documents(fake_ai):
    result = rag.answer_question("weather today", [], use_web=True)
    assert result["answer"].startswith("From the web")
    assert fake_ai.models.embed_calls == 0  # nothing to embed or search


def test_web_failure_falls_back_to_documents(fake_ai):
    from utils.errors import AIServiceError

    doc = _doc()
    fake_ai.models.fail_web = AIServiceError("Gemini is rate-limiting requests.", detail="429")
    result = rag.answer_question("What is the hotel limit?", [doc["id"]], use_web=True)
    assert result["answer"].startswith("_Web search is unavailable")
    assert "Hotel limit" in result["answer"] or "5000" in result["answer"]
    assert all(s.get("type") != "web" for s in result["sources"])


def test_web_failure_without_documents_still_reports_error(fake_ai):
    import pytest

    from utils.errors import AIServiceError

    fake_ai.models.fail_web = AIServiceError("Gemini is rate-limiting requests.", detail="429")
    with pytest.raises(AIServiceError):
        rag.answer_question("weather today", [], use_web=True)


def test_free_search_used_when_gemini_search_is_blocked(fake_ai, monkeypatch):
    from utils.errors import AIServiceError

    doc = _doc()
    fake_ai.models.fail_web = AIServiceError("Gemini is rate-limiting requests.", detail="429")
    asked = []

    def fake_search(query, max_results=5):
        asked.append(query)
        return [
            {"title": "Weather today", "url": "https://example.org/weather", "snippet": "Sunny, 30C."},
            {"title": "Other", "url": "https://example.org/other", "snippet": "More."},
        ]

    monkeypatch.setattr(rag, "search_web", fake_search)
    result = rag.answer_question("hotel limit and weather today", [doc["id"]], use_web=True)

    assert asked == ["hotel limit and weather today"]
    assert result["answer"].startswith("From the web")
    assert fake_ai.models.results_calls == 1
    assert "Sunny, 30C." in fake_ai.models.prompts[-1]            # snippets reach the model
    web = [s for s in result["sources"] if s.get("type") == "web"]
    assert [w["url"] for w in web] == ["https://example.org/weather", "https://example.org/other"]
    assert any(s.get("filename") == "policy.pdf" for s in result["sources"])


def test_search_web_cleans_results_and_wraps_errors(monkeypatch):
    import sys
    import types

    import pytest

    from utils import websearch
    from utils.errors import AIServiceError

    class FakeDDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, query, max_results=5, backend="auto", region="wt-wt"):
            return [
                {"title": "A", "href": "https://a.example", "body": "  hello   world   space "},
                {"title": "dup", "href": "https://a.example", "body": "x"},
                {"title": "bad", "href": "javascript:alert(1)", "body": "x"},
            ]

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    assert websearch.search_web("  hello   world ") == [
        {"title": "A", "url": "https://a.example", "snippet": "hello world space"}
    ]
    assert websearch.search_web("   ") == []

    class BrokenDDGS(FakeDDGS):
        def text(self, query, max_results=5, backend="auto", region="wt-wt"):
            raise RuntimeError("blocked")

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=BrokenDDGS))
    with pytest.raises(AIServiceError) as info:
        websearch.search_web("hello")
    assert "could not be reached" in info.value.user_message


def test_off_topic_results_are_dropped_and_next_engine_tried(monkeypatch):
    import sys
    import types

    from utils import websearch

    calls = []

    class FakeDDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, query, max_results=5, backend="auto", region="wt-wt"):
            calls.append(backend)
            if backend == "duckduckgo":  # an engine returning unrelated pages
                return [{"title": "Israel news", "href": "https://news.example/il", "body": "headlines"}]
            return [{"title": "India - overview", "href": "https://example.org/india", "body": "India is a country"}]

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    results = websearch.search_web("tell me about india")
    assert [r["url"] for r in results] == ["https://example.org/india"]
    assert calls[0] == "duckduckgo" and "bing" in calls


def test_short_complete_question_is_not_mixed_with_previous_one():
    from utils import rag

    history = [{"role": "user", "content": "what is the weather in bangalore"}]
    assert rag._search_query("tell me about india", history) == "tell me about india"
    assert "bangalore" in rag._search_query("and tomorrow?", history)
    assert "bangalore" in rag._search_query("what about his food?", history)


def test_duckduckgo_html_page_is_parsed(monkeypatch):
    from types import SimpleNamespace

    from utils import websearch

    page = (
        '<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Findia&amp;rut=x">India <b>facts</b></a>'
        '<a class="result__snippet" href="x">India is a <b>country</b> in Asia</a>'
    )
    monkeypatch.undo()
    monkeypatch.setattr(
        websearch.httpx, "post", lambda *a, **k: SimpleNamespace(text=page, raise_for_status=lambda: None)
    )
    assert websearch._duckduckgo_html("india", 5) == [
        {"title": "India facts", "href": "https://example.org/india", "body": "India is a country in Asia"}
    ]


def test_tavily_is_used_first_when_a_key_is_set(monkeypatch):
    from types import SimpleNamespace

    from utils import websearch

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, auth=headers["Authorization"], query=json["query"])
        payload = {"results": [{"title": "Bangalore weather", "url": "https://example.org/w", "content": "Bangalore is 24 C"}]}
        return SimpleNamespace(json=lambda: payload, raise_for_status=lambda: None)

    monkeypatch.setattr(websearch.httpx, "post", fake_post)
    results = websearch.search_web("weather in bangalore")
    assert results[0]["url"] == "https://example.org/w"
    assert seen["auth"] == "Bearer tvly-test" and "api.tavily.com" in seen["url"]


def test_tavily_is_skipped_without_a_key(monkeypatch):
    from utils import websearch

    assert websearch.config.get_tavily_key() is None
