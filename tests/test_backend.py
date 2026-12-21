"""End-to-end tests of the backend using the offline fake Gemini client."""

import httpx
import pytest
from google.genai import errors as genai_errors

from utils import chatbot, config, database as db, documents, gemini, rag
from utils.embeddings import chunk_pages, split_text_into_chunks
from utils.errors import AIServiceError, ConfigError, PDFValidationError
from utils.pdf_loader import extract_pages, sanitize_filename

RESUME = ["Praveen is a UI developer.\nSkills: React, JavaScript, Figma and CSS."]
RECIPE = ["Pancake recipe.\nMix flour, milk and eggs. Fry on a hot pan.", "Serve with maple syrup."]


# --- chunking ---------------------------------------------------------------
def test_chunking_keeps_original_behaviour():
    chunks = split_text_into_chunks("one two three four five six", chunk_size=4, overlap=1)
    assert chunks == ["one two three four", "four five six"]
    with pytest.raises(ValueError):
        split_text_into_chunks("x", chunk_size=5, overlap=5)


def test_chunks_remember_page_numbers():
    chunks = chunk_pages([(1, "alpha beta"), (3, "gamma delta")], chunk_size=50, overlap=5)
    assert [(c["page"], c["text"]) for c in chunks] == [(1, "alpha beta"), (3, "gamma delta")]


# --- upload validation --------------------------------------------------------
def test_rejects_non_pdf_and_fake_pdf(pdf_factory):
    with pytest.raises(PDFValidationError):
        documents.ingest_pdf(b"hello", "notes.txt")
    with pytest.raises(PDFValidationError):
        documents.ingest_pdf(b"this is not a pdf at all", "fake.pdf")
    with pytest.raises(PDFValidationError):
        documents.ingest_pdf(b"", "empty.pdf")
    assert db.list_documents() == []  # nothing saved for rejected files


def test_rejects_oversized_upload(pdf_factory, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    with pytest.raises(PDFValidationError, match="limit"):
        documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf")


def test_corrupted_pdf_is_marked_failed_with_friendly_message():
    broken = b"%PDF-1.4\n garbage that is not a real pdf structure"
    with pytest.raises(PDFValidationError):
        documents.ingest_pdf(broken, "broken.pdf")
    [doc] = db.list_documents()
    assert doc["status"] == db.STATUS_FAILED
    assert "corrupted" in doc["error"].lower() or "opened" in doc["error"].lower()
    assert chatbot.count_document_chunks(doc["id"]) == 0


def test_image_only_pdf_reports_no_text():
    import pymupdf

    blank = pymupdf.open()
    blank.new_page()
    data = blank.tobytes()
    with pytest.raises(PDFValidationError, match="No readable text"):
        documents.ingest_pdf(data, "scan.pdf")
    assert db.list_documents()[0]["status"] == db.STATUS_FAILED


def test_password_protected_pdf(pdf_factory, tmp_path):
    import pymupdf

    source = pymupdf.open(stream=pdf_factory(RESUME), filetype="pdf")
    protected = source.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="secret")
    with pytest.raises(PDFValidationError, match="password"):
        documents.ingest_pdf(protected, "locked.pdf")


def test_unsafe_filename_is_neutralised():
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename("C:\\Users\\me\\x.pdf") == "x.pdf"


# --- ingest pipeline ----------------------------------------------------------
def test_ingest_reports_every_stage_and_completes(pdf_factory):
    stages = []
    result = documents.ingest_pdf(
        pdf_factory(RECIPE), "recipe.pdf", progress=lambda s, f, m: stages.append(s)
    )
    assert result.outcome == "new"
    doc = result.document
    assert doc["status"] == db.STATUS_COMPLETED
    assert doc["page_count"] == 2 and doc["chunk_count"] == 2
    for expected in ("uploading", "extracting", "embedding", "indexing", "completed"):
        assert expected in stages
    assert (config.UPLOAD_DIR / f"{doc['id']}.pdf").exists()  # stored by id, not by user filename


def test_same_pdf_is_not_indexed_twice(pdf_factory, fake_ai):
    data = pdf_factory(RESUME)
    first = documents.ingest_pdf(data, "resume.pdf")
    calls_after_first = fake_ai.models.embed_calls
    second = documents.ingest_pdf(data, "renamed copy.pdf")
    assert second.outcome == "duplicate"
    assert second.document["id"] == first.document["id"]
    assert fake_ai.models.embed_calls == calls_after_first  # no new Gemini calls
    assert len(db.list_documents()) == 1
    assert chatbot.count_document_chunks(first.document["id"]) == first.document["chunk_count"]


def test_large_document_is_embedded_in_batches(pdf_factory, fake_ai, monkeypatch):
    monkeypatch.setattr(config, "EMBED_BATCH_SIZE", 3)
    monkeypatch.setattr(config, "CHUNK_SIZE", 20)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 2)
    # 4 pages x 60 words, 6 words per line so nothing runs off the page
    pages = [
        "\n".join(" ".join(f"w{p}x{i + j}" for j in range(6)) for i in range(0, 60, 6))
        for p in range(4)
    ]
    doc = documents.ingest_pdf(pdf_factory(pages), "big.pdf").document
    assert doc["chunk_count"] >= 9
    assert fake_ai.models.embed_calls >= doc["chunk_count"] // 3


# --- retrieval & isolation ------------------------------------------------------
def _ask(question, doc_ids):
    return rag.answer_question(question, doc_ids)


def test_search_only_returns_selected_documents(pdf_factory):
    resume = documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf").document
    recipe = documents.ingest_pdf(pdf_factory(RECIPE), "recipe.pdf").document

    only_resume = _ask("What skills does the developer have in React and Figma?", [resume["id"]])
    assert {s["document_id"] for s in only_resume["sources"]} == {resume["id"]}

    # Even a question that matches the recipe cannot see it when it is not selected.
    cross = _ask("How do I mix flour milk and eggs for pancakes?", [resume["id"]])
    assert all(s["document_id"] == resume["id"] for s in cross["sources"])

    only_recipe = _ask("How do I mix flour milk and eggs for pancakes?", [recipe["id"]])
    assert {s["filename"] for s in only_recipe["sources"]} == {"recipe.pdf"}

    both = _ask("flour milk eggs React Figma", [resume["id"], recipe["id"]])
    assert {s["document_id"] for s in both["sources"]} == {resume["id"], recipe["id"]}


def test_sources_include_page_numbers(pdf_factory):
    recipe = documents.ingest_pdf(pdf_factory(RECIPE), "recipe.pdf").document
    result = _ask("Serve with maple syrup", [recipe["id"]])
    assert result["sources"][0]["page"] == 2
    assert result["sources"][0]["filename"] == "recipe.pdf"


def test_no_selected_documents_means_no_answer_and_no_api_call(fake_ai):
    result = _ask("anything?", [])
    assert result["answer"] == chatbot.NOT_FOUND_MESSAGE
    assert result["sources"] == []
    assert fake_ai.models.generate_calls == 0


def test_irrelevant_chunks_are_filtered_out(pdf_factory, monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 8)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 1)
    text = "react figma css developer skills portfolio. " + "banana mango papaya fruit salad recipe " * 5
    doc = documents.ingest_pdf(pdf_factory([text]), "mixed.pdf").document
    emb = rag.embed_query("react figma css developer skills")
    strict = chatbot.search_chunks(emb, [doc["id"]], top_k=10, margin=0.05)
    loose = chatbot.search_chunks(emb, [doc["id"]], top_k=10, margin=5)
    assert 1 <= len(strict) < len(loose)


def test_prompt_demands_context_only_answers(pdf_factory, fake_ai):
    doc = documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf").document
    _ask("What are the skills?", [doc["id"]])
    prompt = fake_ai.models.prompts[-1]
    assert "ONLY the numbered excerpts" in prompt
    assert chatbot.NOT_FOUND_MESSAGE in prompt
    assert "resume.pdf" in prompt and "page 1" in prompt


def test_repeat_question_reuses_cached_embedding(pdf_factory, fake_ai):
    doc = documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf").document
    before = fake_ai.models.embed_calls
    _ask("What are the skills?", [doc["id"]])
    _ask("What are the skills?", [doc["id"]])
    assert fake_ai.models.embed_calls == before + 1


def test_short_follow_up_borrows_previous_question(pdf_factory):
    history = [{"role": "user", "content": "Tell me about the React skills"}, {"role": "assistant", "content": "x"}]
    assert "React" in rag._search_query("and Figma?", history)
    assert rag._search_query("What are all the skills mentioned in the document?", history).startswith("What are")


# --- deleting -----------------------------------------------------------------
def test_delete_removes_only_that_document(pdf_factory):
    a = documents.ingest_pdf(pdf_factory(RESUME), "a.pdf").document
    b = documents.ingest_pdf(pdf_factory(RECIPE), "b.pdf").document
    documents.delete_document(a["id"])
    assert db.get_document(a["id"]) is None
    assert not (config.UPLOAD_DIR / f"{a['id']}.pdf").exists()
    assert chatbot.count_document_chunks(a["id"]) == 0
    # The other document is untouched.
    assert db.get_document(b["id"])["status"] == db.STATUS_COMPLETED
    assert (config.UPLOAD_DIR / f"{b['id']}.pdf").exists()
    assert chatbot.count_document_chunks(b["id"]) == b["chunk_count"]


def test_delete_never_touches_files_outside_upload_folder(pdf_factory, tmp_path):
    outside = tmp_path / "precious.txt"
    outside.write_text("keep me")
    doc = documents.ingest_pdf(pdf_factory(RESUME), "a.pdf").document
    db.update_document(doc["id"], stored_name="../precious.txt")
    documents.delete_document(doc["id"])
    assert outside.exists()


def test_deleted_pdf_can_be_uploaded_again(pdf_factory):
    data = pdf_factory(RESUME)
    first = documents.ingest_pdf(data, "a.pdf").document
    documents.delete_document(first["id"])
    again = documents.ingest_pdf(data, "a.pdf")
    assert again.outcome == "new" and again.document["status"] == db.STATUS_COMPLETED


# --- failures & retry -------------------------------------------------------------
def test_api_failure_marks_document_failed_then_retry_works(pdf_factory, fake_ai):
    fake_ai.models.fail_embed_times = 99
    fake_ai.models.fail_with = genai_errors.ClientError(
        401, {"error": {"message": "API key not valid", "status": "UNAUTHENTICATED"}}
    )
    with pytest.raises(AIServiceError, match="API key"):
        documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf")
    [doc] = db.list_documents()
    assert doc["status"] == db.STATUS_FAILED and "API key" in doc["error"]
    assert chatbot.count_document_chunks(doc["id"]) == 0

    fake_ai.models.fail_embed_times = 0
    fixed = documents.retry_document(doc["id"])
    assert fixed["status"] == db.STATUS_COMPLETED and fixed["chunk_count"] >= 1


def test_same_failed_pdf_reuploaded_is_retried_not_duplicated(pdf_factory, fake_ai):
    data = pdf_factory(RESUME)
    fake_ai.models.fail_embed_times = 99
    fake_ai.models.fail_with = httpx.ConnectError("offline")
    with pytest.raises(AIServiceError, match="internet"):
        documents.ingest_pdf(data, "resume.pdf")
    fake_ai.models.fail_embed_times = 0
    result = documents.ingest_pdf(data, "resume.pdf")
    assert result.outcome == "retried" and len(db.list_documents()) == 1


def test_interrupted_processing_is_marked_failed_on_startup(pdf_factory):
    doc = db.create_document(filename="x.pdf", stored_name="x.pdf", file_hash="h", size_bytes=1)
    db.update_document(doc["id"], status=db.STATUS_EMBEDDING)
    db.init_db()
    assert db.get_document(doc["id"])["status"] == db.STATUS_FAILED


def test_stale_processing_is_recovered_but_active_work_is_not():
    stale = db.create_document(filename="a.pdf", stored_name="a.pdf", file_hash="h1", size_bytes=1)
    busy = db.create_document(filename="b.pdf", stored_name="b.pdf", file_hash="h2", size_bytes=1)
    for doc in (stale, busy):
        db.update_document(doc["id"], status=db.STATUS_EMBEDDING)
    documents._active_ids.add(busy["id"])
    try:
        documents.recover_stale_documents()
    finally:
        documents._active_ids.discard(busy["id"])
    assert db.get_document(stale["id"])["status"] == db.STATUS_FAILED
    assert db.get_document(busy["id"])["status"] == db.STATUS_EMBEDDING


def test_rate_limit_is_retried_then_succeeds(pdf_factory, fake_ai):
    fake_ai.models.fail_embed_times = 2
    fake_ai.models.fail_with = genai_errors.ClientError(
        429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}}
    )
    doc = documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf").document
    assert doc["status"] == db.STATUS_COMPLETED


@pytest.mark.parametrize(
    "error,expected",
    [
        (genai_errors.ClientError(429, {"error": {"message": "x", "status": "RESOURCE_EXHAUSTED"}}), "Wait about 30 seconds"),
        (genai_errors.ClientError(403, {"error": {"message": "x", "status": "PERMISSION_DENIED"}}), "API key"),
        (genai_errors.ClientError(404, {"error": {"message": "x", "status": "NOT_FOUND"}}), "model"),
        (genai_errors.ServerError(503, {"error": {"message": "x", "status": "UNAVAILABLE"}}), "temporarily"),
        (httpx.ConnectError("boom"), "internet"),
    ],
)
def test_error_translation_is_friendly(error, expected):
    message = gemini.translate_error(error).user_message
    assert expected in message
    assert "Traceback" not in message


def test_missing_api_key_is_a_friendly_config_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        gemini.get_client()


def test_api_key_never_appears_in_logs(pdf_factory, fake_ai, monkeypatch):
    from utils.logger import get_logger

    key = "AIzaFAKEKEYFORTESTS0000000000000000"
    get_logger("test").error("request failed for key %s", key)
    get_logger("test").error("again", exc_info=RuntimeError(f"bad key {key}"))
    log_text = (config.LOG_DIR / "app.log").read_text()
    assert key not in log_text
    assert "request failed" in log_text


# --- conversations ----------------------------------------------------------------
def test_conversation_history_roundtrip():
    conv = db.create_conversation("Skills question", ["doc1", "doc2"])
    db.add_message(conv["id"], "user", "What skills?")
    db.add_message(conv["id"], "assistant", "React", [{"filename": "a.pdf", "page": 1}])
    messages = db.list_messages(conv["id"])
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["sources"][0]["filename"] == "a.pdf"
    assert db.get_conversation(conv["id"])["document_ids"] == ["doc1", "doc2"]

    other = db.create_conversation("Another", [])
    assert db.list_messages(other["id"]) == []  # conversations never share messages

    db.clear_messages(conv["id"])
    assert db.list_messages(conv["id"]) == []
    assert db.get_conversation(conv["id"]) is not None

    db.delete_conversation(conv["id"])
    assert db.get_conversation(conv["id"]) is None
    assert db.get_conversation(other["id"]) is not None


def test_conversations_list_most_recent_first():
    first = db.create_conversation("first", [])
    second = db.create_conversation("second", [])
    db.add_message(first["id"], "user", "bump")
    titles = [c["title"] for c in db.list_conversations()]
    assert titles[0] == "first"


def test_settings_roundtrip():
    assert db.get_setting("display_name", "") == ""
    db.set_setting("display_name", "Praveen")
    db.set_setting("display_name", "Praveen D")
    assert db.get_setting("display_name") == "Praveen D"


def test_extract_pages_skips_blank_pages(pdf_factory, tmp_path):
    path = tmp_path / "x.pdf"
    path.write_bytes(pdf_factory(["first page text", "", "third page text"]))
    pages, total = extract_pages(path)
    assert total == 3 and [p for p, _ in pages] == [1, 3]
