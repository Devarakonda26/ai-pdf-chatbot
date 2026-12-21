"""Upload documents."""

import streamlit as st

from components.state import go
from components.ui import page_header
from components.upload import render_processing_panel, render_uploader
from utils import database as db


def render() -> None:
    page_header("Upload documents", "Add PDFs to your library. Each one is processed and indexed so you can chat with it.")
    render_uploader("upload")
    render_processing_panel()

    st.markdown('<div class="section-title">What happens next</div>', unsafe_allow_html=True)
    st.markdown(
        """<ol class="steps">
             <li><b>Extract text</b><span>We read every page of your PDF.</span></li>
             <li><b>Generate embeddings</b><span>Each passage is turned into a searchable meaning.</span></li>
             <li><b>Index document</b><span>It is stored in its own private index, separate from your other files.</span></li>
           </ol>""",
        unsafe_allow_html=True,
    )
    if db.list_documents():
        st.button("Go to My documents", key="upload_to_docs", on_click=go, args=("documents",))
