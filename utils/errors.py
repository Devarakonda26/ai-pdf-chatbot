"""Application errors.

Every error carries a `user_message` that is safe to show in the interface
(no tracebacks, no secrets). Technical details go to the log file instead.
"""


class AppError(Exception):
    """Base class for errors that have a friendly message for the user."""

    def __init__(self, user_message: str, *, detail: str | None = None):
        super().__init__(user_message)  # str(error) is always the friendly text
        self.user_message = user_message
        self.detail = detail  # technical info for the log file only


class ConfigError(AppError):
    """Missing or invalid configuration (for example no API key)."""


class PDFValidationError(AppError):
    """The uploaded file is not a usable PDF."""


class AIServiceError(AppError):
    """Gemini could not complete the request."""


class DocumentError(AppError):
    """A document could not be processed or managed."""
