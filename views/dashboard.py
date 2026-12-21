"""Home: welcome, upload, recent documents and suggested questions."""

import streamlit as st

from components.chat_interface import SUGGESTED_QUESTIONS
from components.document_card import render_compact_card
from components.state import ask_suggested, go
from components.ui import empty_state, esc
from components.upload import render_uploader
from utils import database as db


def render() -> None:
    name = db.get_setting("display_name").strip()
    greeting = f"Welcome back, {esc(name)}" if name else "Welcome"
    st.markdown(
        f"""<div class="hero">
              <div class="hero-eyebrow">{greeting}</div>
              <h1 class="hero-title">Your documents. Your answers. Powered by AI.</h1>
              <p class="hero-sub">Upload your documents and get instant, intelligent answers from their content.</p>
            </div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Upload a PDF</div>', unsafe_allow_html=True)
    render_uploader("home")

    documents = db.list_documents()
    ready = [d for d in documents if d["status"] == db.STATUS_COMPLETED]

    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
    head_left, head_right = st.columns([5, 1.4], vertical_alignment="center")
    head_left.markdown('<div class="section-title row-title">Recently uploaded</div>', unsafe_allow_html=True)
    if documents:
        head_right.button("View all", key="dash_view_all", on_click=go, args=("documents",), use_container_width=True)

    if not documents:
        empty_state("file", "No documents yet", "Drop a PDF above and it will appear here, ready to chat with.")
    else:
        recent = documents[:4]
        for row_start in range(0, len(recent), 2):
            columns = st.columns(2)
            for column, doc in zip(columns, recent[row_start : row_start + 2]):
                with column:
                    render_compact_card(doc)

    st.markdown('<div class="section-title">Try asking</div>', unsafe_allow_html=True)
    if ready:
        latest = ready[0]
        st.caption(f"Starts a chat with “{latest['filename']}”")
        columns = st.columns(2)
        for index, question in enumerate(SUGGESTED_QUESTIONS):
            columns[index % 2].button(
                question,
                key=f"dash_q_{index}",
                on_click=ask_suggested,
                args=(question, [latest["id"]]),
                use_container_width=True,
            )
    else:
        st.caption("Upload a document to try these.")
        chips = "".join(f'<span class="ghost-chip">{esc(q)}</span>' for q in SUGGESTED_QUESTIONS)
        st.markdown(f'<div class="ghost-chips">{chips}</div>', unsafe_allow_html=True)
