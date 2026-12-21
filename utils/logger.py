"""Logging that never leaks secrets or document text.

Technical details (including tracebacks) are written to `data/logs/app.log`.
Only metadata such as ids, counts and timings should be logged - never the
contents of a PDF, a question, or an answer.
"""

import logging
import re
from logging.handlers import RotatingFileHandler

from . import config

_configured = False

# Anything that looks like a Google API key, plus the configured key itself.
_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


class RedactSecretsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        key = config.get_api_key()
        if key and key in message:
            message = message.replace(key, "[redacted]")
        message = _KEY_PATTERN.sub("[redacted]", message)
        record.msg, record.args = message, ()
        if record.exc_info:
            # Render the traceback now so it can be redacted as well.
            formatter = logging.Formatter()
            text = formatter.formatException(record.exc_info)
            if key:
                text = text.replace(key, "[redacted]")
            record.exc_text = _KEY_PATTERN.sub("[redacted]", text)
            record.exc_info = None
        return True


def setup_logging() -> None:
    """Configure logging once per process."""
    global _configured
    if _configured:
        return
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger("pdfchat")
    root.setLevel(logging.INFO)
    root.propagate = False

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    redact = RedactSecretsFilter()

    file_handler = RotatingFileHandler(
        config.LOG_DIR / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redact)
    root.addHandler(file_handler)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(redact)
    root.addHandler(console)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(f"pdfchat.{name}")
