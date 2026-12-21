"""Navigation sidebar."""

import streamlit as st

from components.state import go, new_chat, open_conversation
from components.ui import esc, icon_svg, script_frame, truncate
from utils import auth, config, database as db

NAV_ITEMS = [
    ("dashboard", "Home", ":material/home:"),
    ("upload", "Upload documents", ":material/upload_file:"),
    ("documents", "My documents", ":material/folder_open:"),
]

RECENT_LIMIT = 8


def log_out() -> None:
    """Forget this browser session completely, so the next person starts clean."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]


_CLOSE_SIDEBAR_JS = """
<script>
  // On phones the sidebar is an overlay: close it after the user picks something.
  const doc = window.parent.document;
  if (window.parent.innerWidth <= 768) {
    const btn = doc.querySelector('[data-testid="stSidebarCollapseButton"] button')
             || doc.querySelector('[data-testid="stSidebar"] button[kind="header"]');
    if (btn) btn.click();
  }
</script>
"""


def render_sidebar() -> None:
    page = st.session_state.page
    if st.session_state.pop("close_sidebar", False):
        script_frame(_CLOSE_SIDEBAR_JS, 0)
    with st.sidebar:
        st.markdown(
            f"""<div class="brand">
                  <div class="brand-logo">{icon_svg("sparkles", 18)}</div>
                  <div class="brand-name">{esc(config.APP_NAME)}</div>
                </div>""",
            unsafe_allow_html=True,
        )

        st.button(
            "New chat",
            key="new_chat",
            icon=":material/add:",
            on_click=new_chat,
            use_container_width=True,
        )

        st.markdown('<div class="nav-label">Menu</div>', unsafe_allow_html=True)
        for key, label, icon in NAV_ITEMS:
            st.button(
                label,
                key=f"nav_{key}",
                icon=icon,
                type="primary" if page == key else "secondary",
                on_click=go,
                args=(key,),
                use_container_width=True,
            )

        st.markdown('<div class="nav-label">Recent conversations</div>', unsafe_allow_html=True)
        conversations = db.list_conversations(limit=RECENT_LIMIT)
        if not conversations:
            st.markdown('<div class="nav-empty">No conversations yet</div>', unsafe_allow_html=True)
        for conversation in conversations:
            active = page == "chat" and st.session_state.conversation_id == conversation["id"]
            st.button(
                truncate(conversation["title"], 34),
                key=f"conv_{conversation['id']}",
                icon=":material/chat_bubble_outline:",
                type="primary" if active else "secondary",
                on_click=open_conversation,
                args=(conversation["id"],),
                use_container_width=True,
            )

        st.button(
            "Settings",
            key="nav_settings",
            icon=":material/settings:",
            type="primary" if page == "settings" else "secondary",
            on_click=go,
            args=("settings",),
            use_container_width=True,
        )

        user = st.session_state.get("user")
        name = db.get_setting("display_name").strip()
        guest = bool(user) and auth.is_guest(user["username"])
        shown = name or ("Guest" if guest else user["username"] if user else "Your workspace")
        sub = (f"Temporary · deleted after {config.GUEST_HOURS} h" if guest
               else f"@{user['username']}" if user else "Local workspace")
        initial = (name[:1] or "U").upper()
        st.markdown(
            f"""<div class="profile">
                  <div class="avatar">{esc(initial)}</div>
                  <div class="profile-text">
                    <div class="profile-name">{esc(truncate(shown, 22))}</div>
                    <div class="profile-sub">{esc(sub)}</div>
                  </div>
                </div>""",
            unsafe_allow_html=True,
        )
        if user:
            st.button("End guest session" if guest else "Log out", key="logout", icon=":material/logout:", on_click=log_out, use_container_width=True)
