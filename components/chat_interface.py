"""Chat bubbles, typing indicator and source cards."""

import streamlit as st

from components.speech import speak_button
from components.ui import esc
from utils import database as db

AVATARS = {"user": ":material/person:", "assistant": ":material/auto_awesome:"}

TYPING_HTML = (
    '<div class="typing" aria-label="The assistant is thinking">'
    "<span></span><span></span><span></span></div>"
)

SUGGESTED_QUESTIONS = [
    "Summarize this document in a few bullet points",
    "What are the key points I should know?",
    "List any important names, dates or numbers",
    "Explain the main topic in simple terms",
]


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    label = f"Sources ({len(sources)})"
    with st.expander(label, icon=":material/description:"):
        for source in sources:
            if source.get("type") == "web":
                url = source.get("url", "")
                if url.startswith(("http://", "https://")):
                    st.markdown(
                        f"""<div class="source">
                              <div class="source-title">Web<span> · <a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(source.get('title') or url)}</a></span></div>
                            </div>""",
                        unsafe_allow_html=True,
                    )
                continue
            page = f" · Page {source['page']}" if source.get("page") else ""
            st.markdown(
                f"""<div class="source">
                      <div class="source-title">{esc(source['filename'])}<span>{page}</span></div>
                      <div class="source-snippet">{esc(source.get('snippet', ''))}</div>
                    </div>""",
                unsafe_allow_html=True,
            )


def render_message(role: str, content: str, sources: list[dict] | None = None) -> None:
    with st.chat_message(role, avatar=AVATARS[role]):
        st.markdown(content)
        if role == "assistant":
            if db.feature_enabled("listen"):
                speak_button(content)
            render_sources(sources or [])
