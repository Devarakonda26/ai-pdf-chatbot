"""DocuMind - chat with your PDFs.

Run with:  streamlit run app.py
"""

import streamlit as st

from utils import config
from utils.logger import setup_logging

st.set_page_config(
    page_title=f"{config.APP_NAME} · AI PDF Assistant",
    page_icon=":material/auto_awesome:",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, collapsed on phones,
)

from components.auth import render_auth  # noqa: E402
from components.sidebar import render_sidebar  # noqa: E402
from components.state import init_state, show_flashes  # noqa: E402
from components.ui import load_css  # noqa: E402
from utils import auth, database as db, documents as doc_service  # noqa: E402
from views import chat, dashboard, documents, settings, upload  # noqa: E402

VIEWS = {
    "dashboard": dashboard.render,
    "upload": upload.render,
    "documents": documents.render,
    "chat": chat.render,
    "settings": settings.render,
}


@st.cache_resource
def _startup(schema_version: int) -> bool:
    """Runs once per server start (and again when the database layout changes)."""
    setup_logging()
    db.init_db()
    return True


def main() -> None:
    _startup(db.SCHEMA_VERSION)
    db.set_owner(None)
    auth.purge_expired_guests()
    load_css()
    if config.login_required():
        user = st.session_state.get("user")
        if not user or not db.get_user(user["id"]):
            st.session_state.pop("user", None)
            render_auth()
            return
        db.set_owner(user["id"])  # from here on, every query only sees this person's data
    db.apply_saved_settings()
    doc_service.recover_stale_documents()  # e.g. a page refresh during processing
    init_state()
    render_sidebar()

    if not config.get_api_key():
        st.warning(
            "No Gemini API key found. Create a `.env` file next to `app.py` containing "
            "`GEMINI_API_KEY=your_key`, then restart the app. You can still browse, but "
            "uploading and chatting need the key.",
            icon=":material/key:",
        )

    show_flashes()
    VIEWS.get(st.session_state.page, dashboard.render)()


main()
