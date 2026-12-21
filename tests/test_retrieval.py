from tests.conftest import make_pdf
from tests.fakes import fake_vector
from utils import chatbot, documents, keyword


def _entries(texts):
    out = []
    for text in texts:
        tf, length = keyword.term_counts(text)
        out.append({"text": text, "tf": tf, "length": length})
    return out


def test_bm25_puts_the_exact_match_first_and_ignores_filler_words():
    entries = _entries(
        [
            "General travel rules and hotel booking guidance for staff.",
            "Reference code INV-88231 was paid on Monday.",
            "Meeting notes about the quarterly budget.",
        ]
    )
    ranked = keyword.bm25_rank("What is the status of INV-88231?", entries, limit=3)
    assert ranked[0][0]["text"].startswith("Reference code INV-88231")
    assert keyword.query_terms("What is the status of INV-88231?") == ["status", "inv", "88231"]


def test_bm25_returns_nothing_for_unmatched_or_stopword_only_queries():
    entries = _entries(["Alpha beta gamma.", "Delta epsilon."])
    assert keyword.bm25_rank("zebra", entries, limit=3) == []
    assert keyword.bm25_rank("what is the", entries, limit=3) == []
    assert keyword.bm25_rank("", entries, limit=3) == []


def test_keyword_search_rescues_an_exact_match_the_vector_search_misses(fake_ai):
    fillers = [f"Filler paragraph number {i} about gardening, soil, water and sunshine." for i in range(8)]
    needle = "Customer reference ZX-4417-QT was approved by Meera."
    doc = documents.ingest_pdf(make_pdf(["\n".join(fillers[:4]), needle, "\n".join(fillers[4:])]), "log.pdf").document

    unrelated_embedding = fake_vector("gardening soil water sunshine filler paragraph")  # the meaning search points at filler
    plain = chatbot.search_chunks(unrelated_embedding, [doc["id"]], top_k=1, margin=0.0)
    hybrid = chatbot.search_chunks(unrelated_embedding, [doc["id"]], top_k=2, margin=0.0, query_text="Who approved ZX-4417-QT?")
    assert not any("ZX-4417-QT" in h["text"] for h in plain)
    assert any("ZX-4417-QT" in h["text"] for h in hybrid)
    assert any(h["distance"] is None for h in hybrid)               # found by keywords only


def test_hybrid_search_stays_inside_the_selected_documents(fake_ai):
    a = documents.ingest_pdf(make_pdf(["Secret code ALPHA-77 belongs to document A."]), "a.pdf").document
    b = documents.ingest_pdf(make_pdf(["Secret code BETA-99 belongs to document B."]), "b.pdf").document
    hits = chatbot.search_chunks(fake_vector("code"), [a["id"]], query_text="secret code BETA-99")
    assert hits and all(h["document_id"] == a["id"] for h in hits)
    assert not any("BETA-99" in h["text"] for h in hits)


def test_keyword_cache_is_dropped_when_a_document_is_deleted(fake_ai):
    doc = documents.ingest_pdf(make_pdf(["Unique token QWERTY-123 lives here."]), "k.pdf").document
    assert chatbot.search_chunks(fake_vector("x"), [doc["id"]], query_text="QWERTY-123")
    documents.delete_document(doc["id"])
    assert doc["id"] not in chatbot._chunk_cache
