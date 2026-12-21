import pytest

from tests.conftest import make_scanned_pdf
from utils import config, database as db, documents, rag
from utils.errors import PDFValidationError


def test_scanned_pdf_is_read_with_vision_and_becomes_searchable(fake_ai):
    fake_ai.models.ocr_text = "Invoice number 4471 total 9000 rupees"
    doc = documents.ingest_pdf(make_scanned_pdf(2), "scan.pdf").document
    assert doc["status"] == db.STATUS_COMPLETED and doc["chunk_count"] >= 1
    assert fake_ai.models.ocr_calls == 2                       # one vision call per scanned page
    result = rag.answer_question("invoice number 4471 total", [doc["id"]])
    assert result["sources"] and result["sources"][0]["filename"] == "scan.pdf"


def test_only_scanned_pages_are_sent_to_vision(fake_ai):
    doc = documents.ingest_pdf(make_scanned_pdf(3, text_pages=(2,)), "mixed.pdf").document
    assert doc["status"] == db.STATUS_COMPLETED
    assert fake_ai.models.ocr_calls == 2                       # page 2 already had text


def test_ocr_page_limit_keeps_api_use_predictable(fake_ai, monkeypatch):
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 2)
    documents.ingest_pdf(make_scanned_pdf(5), "long-scan.pdf")
    assert fake_ai.models.ocr_calls == 2


def test_ocr_can_be_turned_off(fake_ai, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", False)
    with pytest.raises(PDFValidationError) as info:
        documents.ingest_pdf(make_scanned_pdf(1), "scan.pdf")
    assert "turned off" in info.value.user_message
    assert getattr(fake_ai.models, "ocr_calls", 0) == 0


def test_unreadable_scan_gives_a_clear_message(fake_ai):
    fake_ai.models.ocr_text = ""                                # nothing legible on the page
    with pytest.raises(PDFValidationError) as info:
        documents.ingest_pdf(make_scanned_pdf(1), "blank-scan.pdf")
    assert "No readable text" in info.value.user_message
