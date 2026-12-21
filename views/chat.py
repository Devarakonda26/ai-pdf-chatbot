"""Chat with one or more selected documents."""

import streamlit as st

from components.chat_interface import (
    AVATARS,
    SUGGESTED_QUESTIONS,
    TYPING_HTML,
    render_message,
    render_sources,
)
from components.state import flash, go, new_chat
from components.ui import empty_state, esc, truncate
from utils import config, database as db, export, rag, voice
from utils.rag import MODE_LABELS
from utils.errors import AppError
from utils.logger import get_logger

log = get_logger("ui.chat")

TOP_K_SETTING = "top_k"


@st.dialog("Clear this conversation?")
def _confirm_clear(conversation_id: str) -> None:
    st.markdown("All messages in this conversation will be removed. The conversation itself and its documents stay.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", use_container_width=True):
        st.rerun()
    if confirm.button("Clear", type="primary", use_container_width=True, key="confirm_clear"):
        db.clear_messages(conversation_id)
        flash("success", "Conversation cleared.")
        st.rerun()


@st.dialog("Delete this conversation?")
def _confirm_delete(conversation_id: str) -> None:
    st.markdown("This conversation and all of its messages will be permanently deleted. Your documents are not affected.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", use_container_width=True):
        st.rerun()
    if confirm.button("Delete", type="primary", use_container_width=True, key="confirm_delete_conv"):
        db.delete_conversation(conversation_id)
        new_chat()
        flash("success", "Conversation deleted.")
        st.rerun()


def _select_all(key: str, ids: list[str]) -> None:
    st.session_state[key] = list(ids)


def _top_k() -> int:
    try:
        return max(1, min(10, int(db.get_setting(TOP_K_SETTING, str(config.DEFAULT_TOP_K)))))
    except ValueError:
        return config.DEFAULT_TOP_K


def _send(question: str, selected: list[str], conversation: dict | None, mode: str = "docs") -> None:
    """Save the question, stream the answer as it is written, save it."""
    if conversation is None:
        conversation = db.create_conversation(truncate(question, 60), selected)
        st.session_state.conversation_id = conversation["id"]
    conversation_id = conversation["id"]

    history = db.list_messages(conversation_id)  # earlier turns, for follow-up questions
    db.add_message(conversation_id, "user", question)
    render_message("user", question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        slot = st.empty()
        slot.markdown(TYPING_HTML, unsafe_allow_html=True)
        text, done = "", None
        try:
            for event in rag.stream_answer(question, selected, history, top_k=_top_k(), mode=mode):
                if event["type"] == "text":
                    text += event["text"]
                    slot.markdown(text + " ▌")  # the cursor shows that more is coming
                else:
                    done = event
        except AppError as error:
            log.warning("Answer failed (mode %s): %s | %s", mode, error.user_message, getattr(error, "detail", ""))
            slot.markdown(text) if text else slot.empty()
            st.error(error.user_message, icon=":material/error:")
            return
        except Exception:  # noqa: BLE001 - never show a traceback to the user
            log.exception("Unexpected error while answering")
            slot.markdown(text) if text else slot.empty()
            st.error(
                "Something unexpected went wrong while answering. Please try again. "
                "Technical details were saved to the log file.",
                icon=":material/error:",
            )
            return
        slot.markdown(done["answer"])
        render_sources(done["sources"])

    db.add_message(conversation_id, "assistant", done["answer"], done["sources"])
    st.rerun()  # refresh the sidebar's conversation list


def _voice_input(container, *, disabled: bool) -> str | None:
    """Mic recorder in a popover. Returns the transcript once, right after a recording."""
    nonce = st.session_state.get("voice_nonce", 0)
    with container.popover("Voice", icon=":material/mic:", use_container_width=True, disabled=disabled):
        st.caption("Record your question, then stop. It will be sent automatically.")
        audio = st.audio_input("Voice message", key=f"voice_{nonce}", label_visibility="collapsed")
    if audio is None:
        return None

    st.session_state.voice_nonce = nonce + 1  # fresh recorder for next time
    try:
        with st.spinner("Listening…"):
            text = voice.transcribe_audio(audio.getvalue(), audio.type or "audio/wav")
    except AppError as error:
        log.warning("Voice transcription failed: %s | %s", error.user_message, getattr(error, "detail", ""))
        st.error(error.user_message, icon=":material/error:")
        return None
    except Exception:  # noqa: BLE001
        log.exception("Unexpected error while transcribing")
        st.error("Could not understand the voice message. Please try again.", icon=":material/error:")
        return None
    if not text:
        st.warning("I couldn't hear any speech. Please try again, a little closer to the microphone.", icon=":material/mic_off:")
        return None
    return text


def _export_buttons(conversation: dict) -> None:
    """Download the conversation as Markdown, or as a PDF (built when asked, since it takes a moment)."""
    messages = db.list_messages(conversation["id"])
    if not messages:
        st.caption("Nothing to export yet.")
        return
    title = conversation["title"]
    st.download_button(
        "Download as Markdown",
        data=export.conversation_markdown(title, messages, config.APP_NAME),
        file_name=export.export_filename(title, "md"),
        mime="text/markdown",
        icon=":material/download:",
        key="export_md",
        use_container_width=True,
    )
    pdf_key = f"pdf_ready_{conversation['id']}_{len(messages)}"
    if st.session_state.get(pdf_key):
        st.download_button(
            "Download PDF",
            data=export.conversation_pdf(title, messages, config.APP_NAME),
            file_name=export.export_filename(title, "pdf"),
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            key="export_pdf",
            use_container_width=True,
        )
    else:
        st.button(
            "Prepare PDF",
            key="export_pdf_prepare",
            icon=":material/picture_as_pdf:",
            use_container_width=True,
            on_click=lambda: st.session_state.__setitem__(pdf_key, True),
        )


def render() -> None:
    ready_docs = db.list_documents(status=db.STATUS_COMPLETED)
    options = {d["id"]: d["filename"] for d in ready_docs}

    conversation_id = st.session_state.conversation_id
    conversation = db.get_conversation(conversation_id) if conversation_id else None
    if conversation_id and not conversation:  # deleted elsewhere
        new_chat()
        conversation_id = None

    # --- header ---------------------------------------------------------------
    title = conversation["title"] if conversation else "New chat"
    title_col, menu_col = st.columns([8, 1], vertical_alignment="center")
    title_col.markdown(f'<h1 class="page-title chat-title">{esc(truncate(title, 70))}</h1>', unsafe_allow_html=True)
    if conversation:
        with menu_col.popover("", icon=":material/more_horiz:", use_container_width=True):
            _export_buttons(conversation)
            if st.button("Clear conversation", key="menu_clear", icon=":material/mop:", use_container_width=True):
                _confirm_clear(conversation["id"])
            if st.button("Delete conversation", key="menu_delete", icon=":material/delete:", use_container_width=True):
                _confirm_delete(conversation["id"])

    # --- answer source: documents, web, or both --------------------------------------
    mode_col, voice_col = st.columns([5, 1.3], vertical_alignment="bottom")
    web_allowed = db.feature_enabled("web")
    if ready_docs and web_allowed:
        choice = mode_col.segmented_control(
            "Answer from",
            options=list(MODE_LABELS),
            format_func=MODE_LABELS.get,
            default="docs",
            key="answer_mode",
            help="Documents: only your selected PDFs. Web: search the internet. "
            "Documents + Web: your PDFs first, plus the web for everything else.",
        )
        mode = choice or "docs"
    elif ready_docs:
        mode = "docs"  # web search is switched off in Settings
    else:
        mode = "web"  # nothing to search yet: the web still works
        mode_col.info("No documents yet, so answers come from the web. Upload a PDF to chat with it too.", icon=":material/language:")

    # --- document picker (not needed for web-only questions) ---------------------------
    selected: list[str] = []
    if mode != "web" and ready_docs:
        picker_key = f"docsel_{conversation_id or 'new'}_{st.session_state.chat_nonce}"
        default = [i for i in st.session_state.selected_doc_ids if i in options]
        if not default and conversation is None and picker_key not in st.session_state:
            default = [ready_docs[0]["id"]]  # newest document

        pick_col, all_col = st.columns([6, 1.3], vertical_alignment="bottom")
        selected = pick_col.multiselect(
            "Documents to search",
            options=list(options),
            default=None if picker_key in st.session_state else default,
            key=picker_key,
            format_func=lambda doc_id: options.get(doc_id, "Deleted document"),
            placeholder="Choose the documents to chat with",
            help="Answers draw on the documents selected here.",
        )
        all_col.button(
            "Select all",
            key="select_all_docs",
            on_click=_select_all,
            args=(picker_key, list(options)),
            use_container_width=True,
        )

    can_ask = mode != "docs" or bool(selected)
    voice_text = _voice_input(voice_col, disabled=not can_ask) if db.feature_enabled("voice") else None

    if mode != "web":
        st.session_state.selected_doc_ids = list(selected)
    if conversation and mode != "web" and set(selected) != set(conversation["document_ids"]):
        db.set_conversation_documents(conversation["id"], selected)

    # --- messages -------------------------------------------------------------------
    messages = db.list_messages(conversation["id"]) if conversation else []
    for message in messages:
        render_message(message["role"], message["content"], message["sources"])

    if not messages:
        sub = (
            "Ask anything and I'll search the web."
            if mode == "web"
            else "Ask a question about the selected documents, or try one of these."
        )
        st.markdown(
            f"""<div class="chat-welcome">
                 <div class="chat-welcome-title">What would you like to know?</div>
                 <div class="chat-welcome-sub">{sub}</div>
               </div>""",
            unsafe_allow_html=True,
        )
        columns = st.columns(2)
        for index, question in enumerate(SUGGESTED_QUESTIONS if mode != "web" else []):
            columns[index % 2].button(
                question,
                key=f"suggest_{index}",
                on_click=lambda q=question: st.session_state.update(pending_question=q),
                use_container_width=True,
                disabled=not can_ask,
            )

    # --- input ------------------------------------------------------------------------
    placeholders = {
        "docs": "Ask a question about your documents…",
        "web": "Ask anything — I'll search the web…",
        "both": "Ask about your documents and the web…",
    }
    typed = st.chat_input(
        placeholders[mode] if can_ask else "Select at least one document first",
        disabled=not can_ask,
    )
    question = typed or voice_text or st.session_state.pop("pending_question", None)
    if question and can_ask:
        _send(question.strip(), list(selected), conversation, mode)
