"""Developer-only launcher: runs the real app with an OFFLINE fake Gemini.

    DATA_DIR=/tmp/demo streamlit run tests/visual_demo.py

Used for screenshots and UI checks without spending API calls. The normal app
(`streamlit run app.py`) always talks to the real Gemini API.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GEMINI_API_KEY", "AIzaDEMOKEYNOTREAL00000000000000000")

from tests.fakes import FakeClient  # noqa: E402
from utils import chatbot, embeddings  # noqa: E402

if not getattr(sys.modules[__name__], "_patched", False) and not hasattr(embeddings, "_demo_patched"):
    client = FakeClient()
    embeddings.get_client = lambda: client
    chatbot.get_client = lambda: client
    embeddings._demo_patched = True

    delay = float(os.getenv("DEMO_DELAY", "0"))  # slow the fake model to watch the typing indicator
    if delay:
        import time

        original = client.models.generate_content

        def slow_generate(*args, **kwargs):
            time.sleep(delay)
            return original(*args, **kwargs)

        client.models.generate_content = slow_generate

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
