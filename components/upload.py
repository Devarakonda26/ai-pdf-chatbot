"""Upload widget with live processing feedback."""

import streamlit as st

from components.state import flash
from components.ui import esc
from utils import config, database as db, documents, jobs
from utils.errors import AppError
from utils.logger import get_logger

log = get_logger("ui.upload")


def render_uploader(location: str) -> None:
    """Drag-and-drop PDF uploader. Files are processed as soon as they are dropped."""
    nonce = st.session_state.uploader_nonce
    files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{location}_{nonce}",
        label_visibility="collapsed",
        help=f"PDF files up to {config.MAX_UPLOAD_MB} MB and {config.MAX_PAGES} pages each.",
    )
    st.markdown(
        f'<p class="upload-hint">PDF only · up to {config.MAX_UPLOAD_MB} MB and {config.MAX_PAGES} pages '
        f"per file · you can add several files at once</p>",
        unsafe_allow_html=True,
    )
    if not files:
        return

    queued = 0
    for uploaded in files:
        try:
            result = documents.queue_pdf(uploaded.getvalue(), uploaded.name)
        except AppError as error:
            message = error.user_message
            flash("error", message if uploaded.name in message else f"{uploaded.name}: {message}")
            continue
        except Exception:  # noqa: BLE001 - never show raw tracebacks to users
            log.exception("Unexpected error while saving an upload")
            flash("error", f"{uploaded.name}: something unexpected went wrong. Details were saved to the log file.")
            continue
        if result.outcome == "duplicate":
            flash("info", f"“{result.document['filename']}” is already in your library - nothing to re-index.")
        else:
            queued += 1
    if queued:
        flash(
            "info",
            f"{queued} file{'s' if queued != 1 else ''} added. Processing continues in the background - "
            "you can keep using the app.",
        )

    st.session_state.uploader_nonce += 1  # clears the widget so files aren't re-processed
    st.rerun()


def _render_progress_rows() -> list[str]:
    """Draw one progress row per document being processed; returns their ids."""
    active = []
    for doc in db.list_documents():
        if doc["status"] not in db.IN_PROGRESS_STATUSES:
            continue
        active.append(doc["id"])
        stage, fraction, message = jobs.progress_of(doc["id"]) or (doc["status"], 0.05, "Working…")
        st.markdown(
            f'<div class="job-row"><b>{esc(doc["filename"])}</b>'
            f'<span>{esc(message)}</span></div>',
            unsafe_allow_html=True,
        )
        st.progress(max(0.0, min(float(fraction), 1.0)))
    return active


@st.fragment(run_every=2)
def _live_progress(known_active: tuple[str, ...]) -> None:
    active = _render_progress_rows()
    if set(active) != set(known_active):  # something finished (or started): refresh the whole page
        for doc_id in set(known_active) - set(active):
            doc = db.get_document(doc_id)
            if doc and doc["status"] == db.STATUS_COMPLETED:
                flash("success", f"“{doc['filename']}” is ready to chat with.")
            elif doc and doc["status"] == db.STATUS_FAILED:
                flash("error", f"“{doc['filename']}”: {doc.get('error') or 'processing failed.'}")
        st.rerun()


def render_processing_panel() -> None:
    """Live progress for documents that are being processed in the background.

    Shows nothing when there is no work. While there is, it refreshes itself every
    couple of seconds without touching the rest of the page.
    """
    active = [d["id"] for d in db.list_documents() if d["status"] in db.IN_PROGRESS_STATUSES]
    if not active:
        return
    with st.container(border=True):
        st.markdown('<div class="section-title" style="margin-top:0">Processing in the background</div>', unsafe_allow_html=True)
        _live_progress(tuple(active))
