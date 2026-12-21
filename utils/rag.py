"""Question answering in three modes, streamed piece by piece.

- "docs": only the selected documents (the original behaviour).
- "web":  only the web (Gemini's Google Search, or a free DuckDuckGo search as backup).
- "both": the documents first, plus the web for anything they don't cover.
"""

import re
import time

from . import config
from .chatbot import (
    NOT_FOUND_MESSAGE,
    build_chat_prompt,
    build_prompt,
    build_results_prompt,
    build_web_prompt,
    rewrite_question,
    search_chunks,
    stream_generate,
)
from .embeddings import embed_query
from .errors import AIServiceError
from .smalltalk import reply_for
from .logger import get_logger
from .websearch import add_page_text, search_web

log = get_logger("rag")

MODES = ("docs", "web", "both")
MODE_LABELS = {"docs": "Documents", "web": "Web", "both": "Documents + Web"}

_SNIPPET_CHARS = 240
WEB_UNAVAILABLE_NOTE = (
    "_Web search is unavailable right now (Gemini's search limit was reached and the free search "
    "could not be reached), so this answer uses only your documents._"
)


_FOLLOW_UP_WORDS = frozenset("it its he she they them their his her him this that these those there then also more".split())


def _search_query(question: str, history) -> str:
    """Short follow-ups ("and his education?") lack context to search with, so borrow the
    previous user question. A short but complete question ("tell me about india") is left alone."""
    words = [w.strip("?.,!").lower() for w in question.split()]
    follows_on = bool(words) and (words[0] in ("and", "also", "what", "how", "why") and len(words) < 4 or any(w in _FOLLOW_UP_WORDS for w in words))
    if history and len(words) < 5 and follows_on:
        previous = [m["content"] for m in history if m["role"] == "user"]
        if previous:
            return f"{previous[-1]} {question}"
    return question


_ABOUT_THE_CHAT = re.compile(
    r"\b(summari[sz]e|recap|sum up)\b.*\b(chat|conversation|discussion|so far|above|everything)\b"
    r"|\bwhat (did|have) (i|we) (ask|asked|say|said|talk|talked|discuss|discussed|cover|covered)\b"
    r"|\bwhat (was|were) (my|your) (last|previous|first|earlier) (question|message|answer|reply)\b"
    r"|\b(repeat|say|tell me|explain|show) (that|it|this|your (last )?(answer|reply))( again| once more)\b"
    r"|\b(repeat|reword|rephrase|simplify|shorten|expand|elaborate on|clarify|translate) (that|it|this|your (last )?(answer|reply))\b"
    r"|\b(make|keep) (that|it|this|your answer) (shorter|longer|simpler|clearer|briefer|more detailed)\b"
    r"|\bexplain (that|it|this) (more )?(simply|simpler|briefly|better|in (simple|short|detail))\b"
    r"|\bwhat do you mean\b|\bwhat did you mean\b|\bwhy did you say\b|\b(tell me|say) more( about (that|it|this))?$"
    r"|^(go on|continue|carry on|keep going|elaborate|more)$",
    re.IGNORECASE,
)


def _about_the_conversation(question: str, history) -> bool:
    """True for messages that are about the chat itself ("explain that again"): answered from the
    conversation, with no document search and no web search."""
    if not history:
        return False
    text = " ".join(question.lower().replace("’", "'").strip(" ?!.").split())
    return len(text.split()) <= 14 and bool(_ABOUT_THE_CHAT.search(text))


def _needs_context(question: str, history) -> bool:
    words = [w.strip("?.,!").lower() for w in question.split()]
    return bool(history) and bool(words) and (len(words) <= 7 or any(w in _FOLLOW_UP_WORDS for w in words))


def _resolve_query(question: str, history) -> str:
    """The question to search with. Follow-ups ("and tomorrow?", "what about his food?") are
    rewritten by the model into a complete question using the conversation; if that is not
    possible the simple rule in `_search_query` is used instead."""
    fallback = _search_query(question, history)
    if not _needs_context(question, history):
        return question
    try:
        rewritten = rewrite_question(question, history)
    except AIServiceError as error:
        log.info("Could not rewrite the follow-up question (%s); using the simple rule", error.detail or error)
        return fallback
    if not rewritten or "\n" in rewritten or len(rewritten) > 300:
        return fallback
    log.info("Follow-up question rewritten (%d -> %d characters)", len(question), len(rewritten))
    return rewritten


def _with_meaning(question: str, search_text: str) -> str:
    if search_text and search_text != question:
        return f"{question}\n(In full: {search_text})"
    return question


def _build_sources(passages) -> list[dict]:
    """One entry per (document, page) with a short preview, best match first."""
    sources, seen = [], set()
    for passage in passages:
        key = (passage["document_id"], passage["page"])
        if key in seen:
            continue
        seen.add(key)
        snippet = " ".join(passage["text"].split())
        if len(snippet) > _SNIPPET_CHARS:
            snippet = snippet[:_SNIPPET_CHARS].rstrip() + "…"
        sources.append(
            {
                "document_id": passage["document_id"],
                "filename": passage["filename"],
                "page": passage["page"],
                "snippet": snippet,
            }
        )
    return sources


_search_paused_until = 0.0  # time.monotonic() value; Gemini's own Google Search is skipped until then


def _pause_gemini_search() -> None:
    """Gemini's Google Search is often unavailable on the free tier and each try wastes time and quota."""
    global _search_paused_until
    _search_paused_until = time.monotonic() + config.GEMINI_SEARCH_PAUSE_MINUTES * 60


def _free_web_results(search_text: str) -> list[dict] | None:
    """Free search (Tavily / DuckDuckGo) plus the text of the top pages. None if it could not be done."""
    try:
        results = search_web(search_text)
    except AIServiceError as error:
        log.warning("Free web search unavailable: %s", error.detail or error)
        return None
    return add_page_text(results) if results else None


def _dedupe(sources: list[dict]) -> list[dict]:
    seen, unique = set(), []
    for source in sources:
        key = source.get("url") or (source.get("document_id"), source.get("page"))
        if key not in seen:
            seen.add(key)
            unique.append(source)
    return unique


def _collect(pieces, started: list):
    """Pass text through while remembering that something was already shown."""
    for piece in pieces:
        started.append(True)
        yield piece


def stream_answer(question: str, document_ids, history=None, top_k=None, mode: str = "docs"):
    """Yield `{"type": "text", "text": str}` pieces, then one `{"type": "done", "answer", "sources"}`."""
    question = question.strip()
    mode = mode if mode in MODES else "docs"
    document_ids = list(document_ids or [])

    friendly = reply_for(question, mode, bool(document_ids))
    if friendly:  # a greeting or thanks: answer it directly, no search and no sources
        log.info("Small talk answered directly")
        yield {"type": "text", "text": friendly}
        yield {"type": "done", "answer": friendly, "sources": []}
        return

    parts: list[str] = []

    def emit(piece: str):
        parts.append(piece)
        return {"type": "text", "text": piece}

    def done(sources):
        return {"type": "done", "answer": "".join(parts).strip(), "sources": sources}

    if _about_the_conversation(question, history):  # "explain that again": answer from the chat itself
        log.info("Answered from the conversation")
        for piece in stream_generate(build_chat_prompt(question, history)):
            yield emit(piece)
        yield done([])
        return

    search_text = _resolve_query(question, history)  # a follow-up becomes a complete question

    passages = []
    if mode != "web" and document_ids:
        query_embedding = embed_query(search_text)
        passages = search_chunks(
            query_embedding, document_ids, top_k or config.DEFAULT_TOP_K, query_text=search_text
        )
    log.info("Mode %s: retrieved %s passages from %s document(s)", mode, len(passages), len(document_ids))

    # ---- documents only ------------------------------------------------------
    if mode == "docs":
        if not passages:
            yield emit(NOT_FOUND_MESSAGE)
            yield done([])
            return
        for piece in stream_generate(build_prompt(question, passages, history)):
            yield emit(piece)
        answer = "".join(parts).strip()
        found = answer.strip('"') != NOT_FOUND_MESSAGE
        yield done(_build_sources(passages) if found else [])
        return

    # ---- web or documents + web -----------------------------------------------
    doc_context = passages if (mode == "both" and document_ids) else None  # None = no documents at all
    doc_sources = _build_sources(passages) if doc_context is not None else []
    web_sources: list[dict] = []
    started: list = []
    failure: AIServiceError | None = None
    try:
        if time.monotonic() < _search_paused_until:  # it failed recently (often a free-tier limit): go straight to the free search
            raise AIServiceError("Gemini web search is paused after a recent failure.")
        pieces = stream_generate(build_web_prompt(_with_meaning(question, search_text), doc_context, history), use_search=True, web_sources=web_sources)
        for piece in _collect(pieces, started):
            yield emit(piece)
        log.info("Gemini web search used: %s page(s) cited", len(web_sources))
        yield done(doc_sources + _dedupe(web_sources))
        return
    except AIServiceError as error:
        if started:  # part of the answer is already on screen; it cannot be swapped silently
            raise
        log.warning("Gemini web search failed, trying free web search: %s", error.detail or error)
        _pause_gemini_search()
        failure = error

    results = _free_web_results(search_text)
    if results:
        for piece in stream_generate(build_results_prompt(_with_meaning(question, search_text), doc_context, results, history)):
            yield emit(piece)
        web = [{"type": "web", "title": r["title"], "url": r["url"]} for r in results]
        yield done(doc_sources + web)
        return

    if passages:  # the documents are still worth answering from
        yield emit(WEB_UNAVAILABLE_NOTE + "\n\n")
        for piece in stream_generate(build_prompt(question, passages, history)):
            yield emit(piece)
        yield done(doc_sources)
        return
    raise AIServiceError(
        "I couldn't get web results right now. Gemini's own search is limited on your key and the free search found nothing. "
        "Try again in a minute, rephrase the question, or switch to Documents mode.",
        detail=failure.detail if failure else None,
    )


def answer_question(question: str, document_ids, history=None, top_k=None, use_web=False, mode=None) -> dict:
    """The whole answer at once: `{"answer": str, "sources": [...]}` (used by tests and the command-line tools)."""
    mode = mode or ("both" if use_web else "docs")
    result = {"answer": "", "sources": []}
    for event in stream_answer(question, document_ids, history, top_k, mode):
        if event["type"] == "done":
            result = {"answer": event["answer"], "sources": event["sources"]}
    return result
