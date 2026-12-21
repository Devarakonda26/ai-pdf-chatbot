"""Read-aloud button. Uses the browser's built-in speech, so it is free and needs no API."""

import json
import re

from components.ui import script_frame


def _plain_text(markdown: str) -> str:
    """Remove markdown symbols so the voice doesn't read out '**' or '#'."""
    text = re.sub(r"```.*?```", " ", markdown, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[(\d+)\]", "", text)                      # citation markers like [1]
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)      # links
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)   # headings
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)        # bullets
    text = re.sub(r"[*_~>]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


_TEMPLATE = """
<style>
  html, body { margin: 0; background: transparent; font-family: Inter, -apple-system, 'Segoe UI', sans-serif; }
  button { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; font: 500 13px/1 inherit;
           color: #475569; background: #fff; border: 1px solid #E2E8F0; border-radius: 8px; padding: 7px 12px; }
  button:hover { background: #F1F5F9; color: #0F172A; }
  button.on { color: #4F46E5; border-color: #C7D2FE; background: #EEF2FF; }
  svg { width: 16px; height: 16px; fill: currentColor; }
  .hint { font-size: 12px; color: #94A3B8; }
</style>
<button id="b" type="button" aria-label="Listen to this answer">
  <svg id="i" viewBox="0 0 24 24"><path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3A4.5 4.5 0 0 0 14 8v8a4.5 4.5 0 0 0 2.5-4zM14 3.2v2.1a7 7 0 0 1 0 13.4v2.1a9 9 0 0 0 0-17.6z"/></svg>
  <span id="t">Listen</span>
</button>
<script>
  const text = __TEXT__;
  const b = document.getElementById('b'), t = document.getElementById('t'), i = document.getElementById('i');
  const PLAY = i.innerHTML;
  const STOP = '<path d="M6 6h12v12H6z"/>';
  const synth = window.speechSynthesis;
  if (!synth) { b.disabled = true; t.textContent = 'Voice not supported in this browser'; }
  function reset() { b.classList.remove('on'); t.textContent = 'Listen'; i.innerHTML = PLAY; }
  b.onclick = () => {
    if (synth.speaking) { synth.cancel(); reset(); return; }
    const u = new SpeechSynthesisUtterance(text);
    // pick a voice that matches the text's language when possible (default: the browser's voice)
    const hasIndic = /[\\u0900-\\u0DFF]/.test(text);
    if (hasIndic) { u.lang = 'hi-IN'; }
    u.rate = 1.0;
    u.onend = u.onerror = reset;
    b.classList.add('on'); t.textContent = 'Stop'; i.innerHTML = STOP;
    synth.cancel(); synth.speak(u);
  };
  window.addEventListener('pagehide', () => synth && synth.cancel());
</script>
"""


def speak_button(text: str) -> None:
    """Show a 'Listen' button that reads `text` aloud."""
    plain = _plain_text(text)
    if not plain:
        return
    # json.dumps makes the text safe to embed inside the script; "</" is escaped so it can't close the tag
    payload = json.dumps(plain).replace("</", "<\\/")
    script_frame(_TEMPLATE.replace("__TEXT__", payload), 40)
