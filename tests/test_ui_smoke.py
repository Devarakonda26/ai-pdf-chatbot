"""Headless UI tests using Streamlit's AppTest (no browser needed)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from utils import chatbot, database as db, documents

APP = str(Path(__file__).resolve().parent.parent / "app.py")
RESUME = ["Praveen is a UI developer.\nSkills: React, JavaScript, Figma and CSS."]
RECIPE = ["Pancake recipe.\nMix flour, milk and eggs. Fry on a hot pan."]


def new_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def click(at, key):
    next(b for b in at.button if b.key == key).click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_every_page_renders_empty(isolated_app):
    at = new_app()
    for key in ("nav_upload", "nav_documents", "nav_settings", "new_chat", "nav_dashboard"):
        click(at, key)
    assert any("Your documents. Your answers." in m.value for m in at.markdown)


def test_chat_flow_with_history_and_isolation(isolated_app, pdf_factory):
    resume = documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf").document
    recipe = documents.ingest_pdf(pdf_factory(RECIPE), "recipe.pdf").document

    at = new_app()
    click(at, "new_chat")
    assert at.session_state.page == "chat"
    # Newest document (recipe) is preselected, resume is not.
    assert at.multiselect[0].value == [recipe["id"]]

    at.chat_input[0].set_value("How do I mix flour milk and eggs?").run()
    assert not at.exception, [e.value for e in at.exception]
    conv_id = at.session_state.conversation_id
    messages = db.list_messages(conv_id)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert {s["filename"] for s in messages[1]["sources"]} == {"recipe.pdf"}  # isolation

    # History is still shown after another rerun, and switching away and back keeps it.
    at.chat_input[0].set_value("What about frying?").run()
    assert len(db.list_messages(conv_id)) == 4
    click(at, "nav_dashboard")
    click(at, f"conv_{conv_id}")
    shown = [m for m in at.chat_message]
    assert len(shown) == 4

    # A second, separate conversation does not inherit messages.
    click(at, "new_chat")
    assert at.session_state.conversation_id is None
    assert not at.chat_message


def test_delete_document_requires_confirmation(isolated_app, pdf_factory):
    doc = documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf").document
    at = new_app()
    click(at, "nav_documents")
    click(at, f"del_{doc['id']}")
    assert db.get_document(doc["id"]) is not None  # still there until confirmed
    click(at, "confirm_delete_doc")
    assert db.get_document(doc["id"]) is None
    assert chatbot.count_document_chunks(doc["id"]) == 0


def test_chat_api_error_shows_friendly_message(isolated_app, pdf_factory):
    from google.genai import errors as genai_errors

    documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf")
    at = new_app()
    click(at, "new_chat")
    isolated_app.models.fail_embed_times = 99
    isolated_app.models.fail_with = genai_errors.ClientError(
        429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}}
    )
    at.chat_input[0].set_value("What skills are listed?").run()
    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("Wait about 30 seconds" in e for e in errors)
    assert not any("Traceback" in e for e in errors)


def test_chat_with_selected_documents(isolated_app, pdf_factory):
    resume = documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf").document
    recipe = documents.ingest_pdf(pdf_factory(RECIPE), "recipe.pdf").document
    at = new_app()
    click(at, "nav_documents")
    chat_selected = next(b for b in at.button if b.key == "chat_selected")
    assert chat_selected.disabled  # nothing ticked yet

    for doc in (resume, recipe):  # tick both boxes
        next(c for c in at.checkbox if c.key == f"sel_{doc['id']}").check().run()
    chat_selected = next(b for b in at.button if b.key == "chat_selected")
    assert not chat_selected.disabled, "button must enable as soon as a box is ticked"
    assert "(2)" in chat_selected.label

    chat_selected.click().run()
    assert at.session_state.page == "chat"
    assert set(at.multiselect[0].value) == {resume["id"], recipe["id"]}

    # asking now can use both documents
    at.chat_input[0].set_value("flour milk eggs React Figma").run()
    sources = db.list_messages(at.session_state.conversation_id)[-1]["sources"]
    assert {s["document_id"] for s in sources} == {resume["id"], recipe["id"]}


def test_chat_modes_documents_web_and_both(isolated_app, pdf_factory):
    doc = documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf").document
    at = new_app()
    click(at, "new_chat")
    assert at.segmented_control[0].value == "docs"      # documents-only is the default

    def ask(text):
        at.chat_input[0].set_value(text).run()
        assert not at.exception, [e.value for e in at.exception]
        return db.list_messages(at.session_state.conversation_id)[-1]

    # documents only: no web link
    last = ask("what skills does Praveen have React Figma")
    assert last["sources"] and all(s.get("type") != "web" for s in last["sources"])

    # web only: the document picker disappears and only web sources come back
    click(at, "new_chat")
    at.segmented_control[0].set_value("web").run()
    assert not at.multiselect                            # no document picker in web mode
    last = ask("weather today")
    assert [s["type"] for s in last["sources"]] == ["web"]

    # both: document and web sources together
    click(at, "new_chat")
    at.segmented_control[0].set_value("both").run()
    assert at.multiselect                                # picker is back
    last = ask("what skills does Praveen have React Figma and weather today")
    assert {("web" if s.get("type") == "web" else "doc") for s in last["sources"]} == {"web", "doc"}


def test_web_mode_works_before_any_document_is_uploaded(isolated_app):
    at = new_app()
    click(at, "new_chat")
    assert at.chat_input and not at.chat_input[0].disabled
    at.chat_input[0].set_value("weather today").run()
    assert not at.exception, [e.value for e in at.exception]
    last = db.list_messages(at.session_state.conversation_id)[-1]
    assert last["role"] == "assistant" and last["sources"][0]["type"] == "web"


def test_settings_switches_hide_web_mode_and_save_the_model(isolated_app, pdf_factory):
    documents.ingest_pdf(pdf_factory(RESUME), "resume.pdf")
    at = new_app()
    click(at, "nav_settings")
    web = next(t for t in at.toggle if t.key == "feature_web")
    web.set_value(False).run()
    assert not db.feature_enabled("web")

    click(at, "new_chat")
    assert not at.segmented_control                      # only documents are searched now

    click(at, "nav_settings")
    next(t for t in at.toggle if t.key == "feature_web").set_value(True).run()
    at.selectbox(key="model_choice").set_value("gemini-2.5-pro").run()
    click(at, "save_model")
    assert db.get_setting("generation_model") == "gemini-2.5-pro"


def test_documents_page_shows_progress_for_a_processing_document(isolated_app):
    from utils import jobs

    db.init_db()
    doc = db.create_document(filename="big.pdf", stored_name="x.pdf", file_hash="h", size_bytes=10)
    db.update_document(doc["id"], status=db.STATUS_EMBEDDING)
    documents.mark_active(doc["id"])  # as a real running job would be
    jobs._progress[doc["id"]] = (db.STATUS_EMBEDDING, 0.5, "Generating embeddings (3/6)…")
    try:
        at = new_app()
        click(at, "nav_documents")
        html = " ".join(m.value for m in at.markdown)
        assert "Processing in the background" in html
        assert "Generating embeddings (3/6)" in html and "big.pdf" in html
    finally:
        jobs._progress.pop(doc["id"], None)
        documents._active_ids.discard(doc["id"])
