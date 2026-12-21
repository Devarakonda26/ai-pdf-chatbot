import fitz
from streamlit.testing.v1 import AppTest

from tests.conftest import make_pdf
from utils import config, database as db, documents, export

MESSAGES = [
    {"role": "user", "content": "What is <b>this</b>?"},
    {"role": "assistant", "content": "It is a test.\n\nSecond paragraph.", "sources": [
        {"filename": "a.pdf", "page": 2}, {"type": "web", "title": "Site", "url": "https://example.com"}]},
]


def test_markdown_export_has_speakers_and_sources():
    md = export.conversation_markdown("My chat", MESSAGES, "DocuMind")
    assert md.startswith("# My chat") and "## You" in md and "## Assistant" in md
    assert "- a.pdf, page 2" in md and "https://example.com" in md


def test_pdf_export_is_a_real_pdf_and_escapes_html():
    data = export.conversation_pdf("Éxport", MESSAGES * 40, "DocuMind")
    doc = fitz.open(stream=data, filetype="pdf")
    assert len(doc) >= 2
    text = doc[0].get_text()
    assert "Éxport" in text and "<b>this</b>" in text          # shown literally, not interpreted


def test_export_filename_is_safe():
    assert export.export_filename("My chat: #1/../x!", "pdf") == "My-chat-1x.pdf"
    assert export.export_filename("", "md") == "conversation.md"


def test_model_name_validation_and_applying_the_saved_model(monkeypatch):
    assert db.is_valid_model_name("gemini-2.5-flash")
    assert not db.is_valid_model_name("bad name; rm -rf")
    db.init_db()
    monkeypatch.setattr(config, "GENERATION_MODEL", config.DEFAULT_GENERATION_MODEL)
    db.set_setting("generation_model", "gemini-2.5-pro")
    db.apply_saved_settings()
    assert config.GENERATION_MODEL == "gemini-2.5-pro"
    db.set_setting("generation_model", "evil name!")
    db.apply_saved_settings()
    assert config.GENERATION_MODEL == config.DEFAULT_GENERATION_MODEL


def test_feature_switches_default_on_and_can_be_turned_off():
    db.init_db()
    assert all(db.feature_enabled(n) for n in db.FEATURES)
    db.set_feature("web", False)
    assert not db.feature_enabled("web") and db.feature_enabled("voice")
