"""Document cards (full list rows and compact dashboard tiles)."""

import streamlit as st

from components.state import chat_with_documents, flash, go
from components.ui import esc, format_date, format_size, icon_svg, status_chip
from utils import database as db, documents
from utils.errors import AppError


def _meta_line(doc: dict) -> str:
    parts = [format_size(doc["size_bytes"])]
    if doc["status"] == db.STATUS_COMPLETED:
        parts.append(f"{doc['page_count']} page{'s' if doc['page_count'] != 1 else ''}")
        parts.append(f"{doc['chunk_count']} chunk{'s' if doc['chunk_count'] != 1 else ''}")
    parts.append(format_date(doc["created_at"]))
    return " · ".join(p for p in parts if p)


def _title_block(doc: dict, *, show_error: bool = True) -> str:
    error = (
        f'<div class="doc-error">{esc(doc["error"])}</div>'
        if show_error and doc["status"] == db.STATUS_FAILED and doc.get("error")
        else ""
    )
    return f"""<div class="doc-row">
        <div class="doc-icon">{icon_svg("file", 20)}</div>
        <div class="doc-text">
          <div class="doc-name" title="{esc(doc['filename'])}">{esc(doc['filename'])}</div>
          <div class="doc-meta">{esc(_meta_line(doc))}</div>{error}
        </div></div>"""


@st.dialog("Delete document?")
def confirm_delete_document(doc_id: str) -> None:
    doc = db.get_document(doc_id)
    if not doc:
        st.rerun()
    st.markdown(
        f"**{esc(doc['filename'])}** and its search index will be permanently removed. "
        "Your saved conversations are kept, but they can no longer search this file."
    )
    cancel_col, delete_col = st.columns(2)
    if cancel_col.button("Cancel", use_container_width=True):
        st.rerun()
    if delete_col.button("Delete", type="primary", use_container_width=True, key="confirm_delete_doc"):
        documents.delete_document(doc_id)
        st.session_state.selected_doc_ids = [
            i for i in st.session_state.selected_doc_ids if i != doc_id
        ]
        flash("success", f"Deleted “{doc['filename']}”.")
        st.rerun()


def _toggle_selection(doc_id: str) -> None:
    """Checkbox callback. Runs *before* the page is drawn, so buttons that depend
    on the selection (like "Chat with selected") are always up to date."""
    ids = st.session_state.selected_doc_ids
    if st.session_state.get(f"sel_{doc_id}"):
        if doc_id not in ids:
            ids.append(doc_id)
    elif doc_id in ids:
        ids.remove(doc_id)


def _retry(doc: dict) -> None:
    try:
        documents.queue_retry(doc["id"])
        flash("info", f"Retrying “{doc['filename']}” in the background.")
    except AppError as error:
        flash("error", error.user_message)
    st.rerun()


def render_document_card(doc: dict, *, selectable: bool = True) -> None:
    """Full-width row: select box, name + details, status, actions."""
    completed = doc["status"] == db.STATUS_COMPLETED
    with st.container(border=True):
        check_col, info_col, status_col, action_col = st.columns([0.45, 4.6, 1.9, 3.1], vertical_alignment="center")

        with check_col:
            if selectable:
                key = f"sel_{doc['id']}"
                if key not in st.session_state:  # first time on this page: mirror the saved selection
                    st.session_state[key] = doc["id"] in st.session_state.selected_doc_ids
                st.checkbox(
                    f"Select {doc['filename']}",
                    key=key,
                    disabled=not completed,
                    label_visibility="collapsed",
                    help="Include this document in your next chat",
                    on_change=_toggle_selection,
                    args=(doc["id"],),
                )

        info_col.markdown(_title_block(doc), unsafe_allow_html=True)
        status_col.markdown(status_chip(doc["status"]), unsafe_allow_html=True)

        with action_col:
            chat_btn, delete_btn = st.columns([2.4, 1])
            if completed:
                chat_btn.button(
                    "Chat",
                    key=f"chat_{doc['id']}",
                    icon=":material/chat_bubble:",
                    on_click=chat_with_documents,
                    args=([doc["id"]],),
                    use_container_width=True,
                )
            elif doc["status"] == db.STATUS_FAILED:
                if chat_btn.button("Retry", key=f"retry_{doc['id']}", icon=":material/refresh:", use_container_width=True):
                    _retry(doc)
            if delete_btn.button(
                "", key=f"del_{doc['id']}", icon=":material/delete:", help="Delete document",
                use_container_width=True,
            ):
                confirm_delete_document(doc["id"])


def render_compact_card(doc: dict) -> None:
    """Small tile used for 'Recently uploaded' on the dashboard."""
    with st.container(border=True):
        st.markdown(_title_block(doc, show_error=False), unsafe_allow_html=True)
        left, right = st.columns([1.3, 1], vertical_alignment="center")
        left.markdown(status_chip(doc["status"]), unsafe_allow_html=True)
        if doc["status"] == db.STATUS_FAILED:
            right.button(
                "Details",
                key=f"recent_details_{doc['id']}",
                on_click=go,
                args=("documents",),
                use_container_width=True,
                help=doc.get("error") or "Open My documents to retry or delete",
            )
        elif doc["status"] == db.STATUS_COMPLETED:
            right.button(
                "Chat",
                key=f"recent_chat_{doc['id']}",
                icon=":material/chat_bubble:",
                on_click=chat_with_documents,
                args=([doc["id"]],),
                use_container_width=True,
            )
