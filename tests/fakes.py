"""A tiny offline stand-in for the Gemini client, used only by tests.

Embeddings are hashed bags of words, so texts that share words end up close
together. That is enough to check retrieval, filtering and isolation without
calling the real API.
"""

import hashlib
import math
import re
from types import SimpleNamespace

DIMENSIONS = 128


def fake_vector(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
        vector[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class FakeModels:
    def __init__(self):
        self.embed_calls = 0
        self.generate_calls = 0
        self.prompts: list[str] = []
        self.fail_embed_times = 0
        self.fail_with: Exception | None = None

    def embed_content(self, model, contents):
        self.embed_calls += 1
        if self.fail_embed_times > 0:
            self.fail_embed_times -= 1
            raise self.fail_with
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=fake_vector(text)) for text in contents]
        )

    def generate_content(self, model, contents, config=None):
        self.generate_calls += 1
        tools = getattr(config, "tools", None)
        if tools:  # web search requested
            self.web_calls = getattr(self, "web_calls", 0) + 1
            if getattr(self, "fail_web", None):
                raise self.fail_web
            self.prompts.append(contents)
            chunk = SimpleNamespace(web=SimpleNamespace(uri="https://example.com/news", title="example.com"))
            bad = SimpleNamespace(web=SimpleNamespace(uri="javascript:alert(1)", title="evil"))
            meta = SimpleNamespace(grounding_chunks=[chunk, chunk, bad])
            return SimpleNamespace(
                text="From the web: it is sunny. Also [1] from your document.",
                candidates=[SimpleNamespace(grounding_metadata=meta)],
            )
        if isinstance(contents, list) and "Transcribe all text on this page" in str(contents[0]):
            self.ocr_calls = getattr(self, "ocr_calls", 0) + 1
            return SimpleNamespace(text=getattr(self, "ocr_text", "Scanned invoice number 4471 total 9000 rupees"))
        if isinstance(contents, list):  # a voice message: [instruction, audio part]
            self.audio_calls = getattr(self, "audio_calls", 0) + 1
            return SimpleNamespace(text=getattr(self, "transcript", "what is the hotel limit"))
        self.prompts.append(contents)
        if "Rewrite the user's latest message:" in contents:
            self.rewrite_calls = getattr(self, "rewrite_calls", 0) + 1
            if getattr(self, "fail_rewrite", None):
                raise self.fail_rewrite
            return SimpleNamespace(text=getattr(self, "rewrite_text", "rewritten standalone question"))
        if "Answer from the conversation only:" in contents:
            self.chat_calls = getattr(self, "chat_calls", 0) + 1
            return SimpleNamespace(text="From our conversation: here is that again, simpler.")
        if "Web search results:" in contents:  # answer built from results fetched by us
            self.results_calls = getattr(self, "results_calls", 0) + 1
            return SimpleNamespace(text="From the web: [W1] says it is sunny.")
        # Echo the first excerpt so tests can see which document was used.
        excerpt = contents.split("Excerpts:")[1].split("Question:")[0].strip()
        return SimpleNamespace(text=f"Based on the documents [1]: {excerpt[:120]}")


    def generate_content_stream(self, model, contents, config=None):
        """Same answers as generate_content, delivered in a few pieces (the last carries web metadata)."""
        response = self.generate_content(model, contents, config)
        words = (response.text or "").split(" ")
        size = max(1, len(words) // 3)
        groups = [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
        chunks = []
        for index, group in enumerate(groups):
            text = group if index == 0 else " " + group
            last = index == len(groups) - 1
            chunks.append(SimpleNamespace(text=text, candidates=getattr(response, "candidates", None) if last else None))
        if not groups:
            chunks.append(SimpleNamespace(text="", candidates=getattr(response, "candidates", None)))
        return iter(chunks)


class FakeClient:
    def __init__(self):
        self.models = FakeModels()
