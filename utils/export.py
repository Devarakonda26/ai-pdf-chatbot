"""Export a conversation as Markdown or PDF."""

import html
import re
from datetime import datetime

import fitz  # PyMuPDF


def export_filename(title: str, extension: str) -> str:
    base = re.sub(r"[^\w\- ]+", "", title or "conversation", flags=re.UNICODE).strip().replace(" ", "-")
    return f"{(base or 'conversation')[:60]}.{extension}"


def _source_line(source: dict) -> str:
    if source.get("type") == "web":
        return f"Web: {source.get('title') or source.get('url', '')} ({source.get('url', '')})"
    page = f", page {source['page']}" if source.get("page") else ""
    return f"{source.get('filename', 'document')}{page}"


def conversation_markdown(title: str, messages: list[dict], app_name: str = "DocuMind") -> str:
    lines = [f"# {title or 'Conversation'}", "", f"_Exported from {app_name} on {datetime.now():%d %b %Y, %H:%M}_", ""]
    for message in messages:
        speaker = "You" if message["role"] == "user" else "Assistant"
        lines += [f"## {speaker}", "", message["content"].strip(), ""]
        if message.get("sources"):
            lines.append("**Sources**")
            lines += [f"- {_source_line(s)}" for s in message["sources"]]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


_CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.4; color: #1f2937; }
h1 { font-size: 20pt; margin-bottom: 2pt; color: #0f172a; }
.meta { color: #6b7280; font-size: 9pt; margin-bottom: 14pt; }
.who { font-weight: bold; font-size: 9pt; text-transform: uppercase; margin: 12pt 0 2pt 0; color: #4f46e5; }
.who.user { color: #0f766e; }
p { margin: 0 0 5pt 0; }
.src { color: #6b7280; font-size: 8.5pt; margin: 0; }
"""


def _paragraphs(text: str) -> str:
    blocks = [b for b in re.split(r"\n{2,}", text.strip()) if b.strip()]
    return "".join(f"<p>{html.escape(b).replace(chr(10), '<br>')}</p>" for b in blocks)


def conversation_pdf(title: str, messages: list[dict], app_name: str = "DocuMind") -> bytes:
    parts = [
        f"<h1>{html.escape(title or 'Conversation')}</h1>",
        f'<div class="meta">Exported from {html.escape(app_name)} on {datetime.now():%d %b %Y, %H:%M}</div>',
    ]
    for message in messages:
        is_user = message["role"] == "user"
        parts.append(f'<div class="who {"user" if is_user else ""}">{"You" if is_user else "Assistant"}</div>')
        parts.append(_paragraphs(message["content"]))
        for source in message.get("sources") or []:
            parts.append(f'<p class="src">Source: {html.escape(_source_line(source))}</p>')

    story = fitz.Story("".join(parts), user_css=_CSS)
    return _write_story(story)


def _write_story(story) -> bytes:
    import io

    stream = io.BytesIO()
    writer = fitz.DocumentWriter(stream)
    media = fitz.paper_rect("a4")
    where = media + (54, 54, -54, -54)
    more = True
    while more:
        device = writer.begin_page(media)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()
    return stream.getvalue()
