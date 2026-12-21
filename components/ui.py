"""Small shared UI helpers."""

import html
from datetime import datetime
from pathlib import Path

import streamlit as st

from utils import database as db

_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"


def load_css() -> None:
    st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text or ""))


def format_size(size_bytes: int) -> str:
    size = float(size_bytes or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def format_date(iso_text: str) -> str:
    try:
        moment = datetime.fromisoformat(iso_text).astimezone()
    except (TypeError, ValueError):
        return ""
    return f"{moment.day} {moment:%b %Y}"


def truncate(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def status_chip(status: str) -> str:
    label = db.STATUS_LABELS.get(status, status)
    if status == db.STATUS_COMPLETED:
        tone = "ok"
    elif status == db.STATUS_FAILED:
        tone = "bad"
    else:
        tone = "busy"
    return f'<span class="chip chip-{tone}"><span class="chip-dot"></span>{esc(label)}</span>'


def page_header(title: str, subtitle: str = "") -> None:
    sub = f'<p class="page-sub">{esc(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="page-header"><h1 class="page-title">{esc(title)}</h1>{sub}</div>',
        unsafe_allow_html=True,
    )


_ICONS = {
    "file": '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><line x1="10" y1="9" x2="8" y2="9"/>',
    "upload": '<path d="M4 14.9A7 7 0 1 1 15.7 8h1.8a4.5 4.5 0 0 1 2.5 8.2"/><path d="M12 12v9"/><path d="m16 16-4-4-4 4"/>',
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "sparkles": '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3z"/>',
}


def icon_svg(name: str, size: int = 20) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{_ICONS[name]}</svg>'
    )


def empty_state(icon: str, title: str, text: str) -> None:
    st.markdown(
        f"""<div class="empty-state">
              <div class="empty-icon">{icon_svg(icon, 26)}</div>
              <div class="empty-title">{esc(title)}</div>
              <div class="empty-text">{esc(text)}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def script_frame(html: str, height: int) -> None:
    """Embed a small HTML/JS snippet. Uses st.iframe on new Streamlit, falls back on older ones."""
    if hasattr(st, "iframe"):
        st.iframe(html.strip(), height=max(1, height))
    else:  # Streamlit < 1.6x
        import streamlit.components.v1 as components

        components.html(html, height=height)
