"""Session state and navigation.

Streamlit re-runs the whole script on every click. Anything that must survive a
re-run lives in `st.session_state`; anything that must survive a browser
refresh lives in the SQLite database.
"""

import streamlit as st

from utils import database as db

PAGES = ("dashboard", "upload", "documents", "chat", "settings")


def init_state() -> None:
    defaults = {
        "page": "dashboard",
        "conversation_id": None,  # None = a new, not yet saved conversation
        "selected_doc_ids": [],  # documents chosen for the next / current chat
        "chat_nonce": 0,  # makes the document picker start fresh for each new chat
        "uploader_nonce": 0,  # changing this resets the file uploader widgets
        "pending_question": None,  # a suggested question waiting to be sent
        "flash": [],  # (kind, message) notifications shown once
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = list(value) if isinstance(value, list) else value


def _close_sidebar_on_phone() -> None:
    st.session_state.close_sidebar = True


def go(page: str) -> None:
    st.session_state.page = page
    _close_sidebar_on_phone()


def new_chat(doc_ids: list[str] | None = None) -> None:
    st.session_state.chat_nonce += 1
    st.session_state.conversation_id = None
    st.session_state.selected_doc_ids = list(doc_ids or [])
    st.session_state.pending_question = None
    st.session_state.page = "chat"
    _close_sidebar_on_phone()


def open_conversation(conversation_id: str) -> None:
    conversation = db.get_conversation(conversation_id)
    if not conversation:
        new_chat()
        return
    st.session_state.conversation_id = conversation_id
    st.session_state.selected_doc_ids = list(conversation["document_ids"])
    st.session_state.page = "chat"
    _close_sidebar_on_phone()


def chat_with_documents(doc_ids: list[str]) -> None:
    new_chat(doc_ids)


def ask_suggested(question: str, doc_ids: list[str] | None = None) -> None:
    new_chat(doc_ids)
    st.session_state.pending_question = question


def flash(kind: str, message: str) -> None:
    """Queue a notification (success / error / info) shown on the next render."""
    st.session_state.flash.append((kind, message))


def show_flashes() -> None:
    queued, st.session_state.flash = st.session_state.flash, []
    for kind, message in queued:
        if kind == "success":
            st.toast(message, icon=":material/check_circle:")
        elif kind == "error":
            st.error(message, icon=":material/error:")
        else:
            st.toast(message, icon=":material/info:")
