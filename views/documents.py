"""My documents: list, select, retry and delete."""

import streamlit as st

from components.document_card import render_document_card
from components.state import chat_with_documents
from components.ui import empty_state, page_header
from components.upload import render_processing_panel, render_uploader
from utils import database as db


def render() -> None:
    page_header("My documents", "Manage your PDFs and choose which ones to chat with.")

    documents = db.list_documents()

    render_processing_panel()

    with st.expander("Upload new documents", icon=":material/upload_file:", expanded=not documents):
        render_uploader("documents")

    if not documents:
        empty_state("file", "Your library is empty", "Upload a PDF to get started. Processed documents will be listed here.")
        return

    search_col, chat_col = st.columns([3, 1.6], vertical_alignment="center")
    query = search_col.text_input(
        "Search documents",
        placeholder="Search by file name",
        label_visibility="collapsed",
        key="doc_search",
        icon=":material/search:",
    ).strip().lower()

    visible = [d for d in documents if query in d["filename"].lower()] if query else documents

    ready_ids = {d["id"] for d in documents if d["status"] == db.STATUS_COMPLETED}
    selected = [i for i in st.session_state.selected_doc_ids if i in ready_ids]
    chat_col.button(
        f"Chat with selected ({len(selected)})",
        key="chat_selected",
        type="primary",
        icon=":material/chat_bubble:",
        disabled=not selected,
        on_click=chat_with_documents,
        args=(selected,),
        use_container_width=True,
    )

    st.caption(f"{len(documents)} document{'s' if len(documents) != 1 else ''} · tick the boxes to chat with several at once")

    if not visible:
        empty_state("file", "No matches", "No document name matches your search.")
        return
    for doc in visible:
        render_document_card(doc)
