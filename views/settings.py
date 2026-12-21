"""Settings: profile, retrieval, AI configuration, storage and danger zone."""

import streamlit as st

from components.state import flash, new_chat
from components.ui import format_size, page_header
from utils import config, database as db, documents


def _folder_size(path) -> int:
    try:
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    except OSError:
        return 0


@st.dialog("Delete all conversations?")
def _confirm_delete_conversations() -> None:
    st.markdown("Every conversation and message will be permanently deleted. Your documents are not affected.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", use_container_width=True):
        st.rerun()
    if confirm.button("Delete all", type="primary", use_container_width=True, key="confirm_del_convs"):
        db.delete_all_conversations()
        new_chat()
        st.session_state.page = "settings"
        flash("success", "All conversations deleted.")
        st.rerun()


@st.dialog("Delete all documents?")
def _confirm_delete_documents() -> None:
    st.markdown("Every uploaded PDF and its search index will be permanently deleted. Conversations are kept.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", use_container_width=True):
        st.rerun()
    if confirm.button("Delete all", type="primary", use_container_width=True, key="confirm_del_docs"):
        for doc in db.list_documents():
            documents.delete_document(doc["id"])
        st.session_state.selected_doc_ids = []
        flash("success", "All documents deleted.")
        st.rerun()


MODEL_CHOICES = ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"]
CUSTOM = "Custom…"


def _model_picker() -> None:
    """Choose which Gemini model writes answers (also used for voice and scanned-page reading)."""
    default = config.DEFAULT_GENERATION_MODEL
    options = list(dict.fromkeys([default, *MODEL_CHOICES])) + [CUSTOM]
    saved = db.get_setting("generation_model").strip() or default
    index = options.index(saved) if saved in options else len(options) - 1
    choice = st.selectbox(
        "Answer model",
        options,
        index=index,
        key="model_choice",
        help=f"Larger models answer better but are slower and use more quota. Default from .env: {default}",
    )
    model = choice
    if choice == CUSTOM:
        model = st.text_input("Model name", value="" if saved in options else saved, key="model_custom", placeholder="e.g. gemini-2.5-flash").strip()
    if st.button("Save model", key="save_model"):
        if not db.is_valid_model_name(model):
            st.error("Enter a model name made of letters, numbers, dots, dashes or underscores.", icon=":material/error:")
            return
        db.set_setting("generation_model", model)
        db.apply_saved_settings()
        flash("success", f"Answers now use {model}.")
        st.rerun()


def render() -> None:
    page_header("Settings", "Personalise your workspace and check how it is configured.")

    with st.container(border=True):
        st.markdown('<div class="card-title">Profile</div>', unsafe_allow_html=True)
        name = st.text_input("Display name", value=db.get_setting("display_name"), max_chars=40, placeholder="Your name")
        if st.button("Save profile", key="save_profile"):
            db.set_setting("display_name", name.strip())
            flash("success", "Profile saved.")
            st.rerun()

    with st.container(border=True):
        st.markdown('<div class="card-title">Answers</div>', unsafe_allow_html=True)
        current = int(db.get_setting("top_k", str(config.DEFAULT_TOP_K)) or config.DEFAULT_TOP_K)
        top_k = st.slider(
            "Passages used per question",
            min_value=1,
            max_value=10,
            value=max(1, min(10, current)),
            help="More passages give broader answers but send more text to Gemini.",
        )
        if st.button("Save", key="save_topk"):
            db.set_setting("top_k", str(top_k))
            flash("success", "Answer settings saved.")
            st.rerun()

    with st.container(border=True):
        st.markdown('<div class="card-title">Features</div>', unsafe_allow_html=True)
        st.caption("Turn off what you don't use. Changes apply to the whole app.")
        for name, label in db.FEATURES.items():
            enabled = st.toggle(label, value=db.feature_enabled(name), key=f"feature_{name}")
            if enabled != db.feature_enabled(name):
                db.set_feature(name, enabled)
                st.rerun()
        if not db.feature_enabled("web"):
            st.caption("Web search is off: answers come from your documents only.")

    with st.container(border=True):
        st.markdown('<div class="card-title">AI configuration</div>', unsafe_allow_html=True)
        key_ok = bool(config.get_api_key())
        st.markdown(
            f"""<div class="kv"><span>Gemini API key</span><b class="{'ok' if key_ok else 'bad'}">{'Configured' if key_ok else 'Missing - add GEMINI_API_KEY to .env'}</b></div>
                <div class="kv"><span>Embedding model</span><b>{config.EMBEDDING_MODEL}</b></div>
                <div class="kv"><span>Answer model</span><b>{config.GENERATION_MODEL}</b></div>""",
            unsafe_allow_html=True,
        )
        _model_picker()
        st.caption("The key is read from your private .env file and is never shown here.")

    with st.container(border=True):
        st.markdown('<div class="card-title">Storage</div>', unsafe_allow_html=True)
        docs = db.list_documents()
        st.markdown(
            f"""<div class="kv"><span>Documents</span><b>{len(docs)}</b></div>
                <div class="kv"><span>Conversations</span><b>{len(db.list_conversations())}</b></div>
                <div class="kv"><span>Space used</span><b>{format_size(_folder_size(config.DATA_DIR))}</b></div>
                <div class="kv"><span>Upload limit</span><b>{config.MAX_UPLOAD_MB} MB · {config.MAX_PAGES} pages</b></div>""",
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown('<div class="card-title danger">Danger zone</div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        if left.button("Delete all conversations", key="del_all_convs", icon=":material/delete:", use_container_width=True):
            _confirm_delete_conversations()
        if right.button("Delete all documents", key="del_all_docs", icon=":material/delete:", use_container_width=True):
            _confirm_delete_documents()
