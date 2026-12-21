import threading

from tests.conftest import make_pdf
from utils import config, database as db, documents, jobs


def test_queue_pdf_returns_before_indexing_and_finishes_in_the_background(monkeypatch, fake_ai):
    monkeypatch.setattr(config, "BACKGROUND_JOBS", True)
    gate = threading.Event()
    real_process = documents._process

    def slow_process(document, progress):
        gate.wait(5)                                   # hold the worker so we can look at the in-between state
        return real_process(document, progress)

    monkeypatch.setattr(documents, "_process", slow_process)
    result = documents.queue_pdf(make_pdf(["Background indexing works."]), "bg.pdf")

    assert result.outcome == "new"
    stored = db.get_document(result.document["id"])
    assert stored["status"] != db.STATUS_COMPLETED      # not finished yet
    assert result.document["id"] in jobs.active_ids()
    assert jobs.progress_of(result.document["id"]) is not None
    documents.recover_stale_documents()                 # a page refresh must not kill a queued document
    assert db.get_document(result.document["id"])["status"] != db.STATUS_FAILED

    gate.set()
    assert jobs.wait_all(10)
    done = db.get_document(result.document["id"])
    assert done["status"] == db.STATUS_COMPLETED and done["chunk_count"] >= 1
    assert jobs.active_ids() == []


def test_failed_background_job_is_saved_as_failed_and_can_be_retried(monkeypatch, fake_ai):
    monkeypatch.setattr(config, "BACKGROUND_JOBS", True)
    from google.genai import errors as genai_errors

    fake_ai.models.fail_embed_times = 99
    fake_ai.models.fail_with = genai_errors.ClientError(
        401, {"error": {"message": "API key not valid", "status": "UNAUTHENTICATED"}}
    )
    doc = documents.queue_pdf(make_pdf(["Needs embeddings."]), "f.pdf").document
    assert jobs.wait_all(10)
    failed = db.get_document(doc["id"])
    assert failed["status"] == db.STATUS_FAILED and failed["error"]

    fake_ai.models.fail_embed_times = 0
    documents.queue_retry(doc["id"])
    assert jobs.wait_all(10)
    assert db.get_document(doc["id"])["status"] == db.STATUS_COMPLETED


def test_queue_pdf_rejects_bad_files_immediately(fake_ai):
    import pytest
    from utils.errors import AppError

    with pytest.raises(AppError):
        documents.queue_pdf(b"not a pdf", "x.pdf")
    assert db.list_documents() == []


def test_uploading_the_same_pdf_twice_is_a_duplicate_and_does_no_new_work(fake_ai):
    data = make_pdf(["Same file."])
    first = documents.queue_pdf(data, "a.pdf")
    second = documents.queue_pdf(data, "b.pdf")
    assert first.outcome == "new" and second.outcome == "duplicate"
    assert len(db.list_documents()) == 1


def test_a_document_stuck_for_a_long_time_is_marked_failed_so_it_can_be_retried(monkeypatch, fake_ai):
    db.init_db()
    doc = db.create_document(filename="stuck.pdf", stored_name="s.pdf", file_hash="h2", size_bytes=1)
    db.update_document(doc["id"], status=db.STATUS_EMBEDDING)
    documents.mark_active(doc["id"])                       # a (hung) worker still owns it
    documents.recover_stale_documents()
    assert db.get_document(doc["id"])["status"] == db.STATUS_EMBEDDING   # recent: left alone

    monkeypatch.setattr(db, "age_minutes", lambda ts: 30.0)
    documents.recover_stale_documents()
    stuck = db.get_document(doc["id"])
    assert stuck["status"] == db.STATUS_FAILED and "Retry" in stuck["error"]
    documents._active_ids.discard(doc["id"])
