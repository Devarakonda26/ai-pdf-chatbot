"""Background processing of uploaded documents.

Reading, embedding and indexing a big PDF can take a minute. Instead of making the
person wait on the upload page, the work runs on a small pool of worker threads and the
app shows progress while they keep using it.
"""

import threading
from concurrent.futures import Future, ThreadPoolExecutor

from . import config, database as db
from .logger import get_logger

log = get_logger("jobs")

_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_progress: dict[str, tuple[str, float, str]] = {}   # document_id -> (stage, fraction, message)
_futures: dict[str, Future] = {}


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=config.BACKGROUND_WORKERS, thread_name_prefix="indexer")
        return _executor


def submit(doc_id: str, work) -> None:
    """Run `work(progress_callback)` for a document, in the background (or inline when disabled)."""
    from . import documents  # imported here: documents imports this module lazily too

    documents.mark_active(doc_id)  # so a refresh doesn't mark a queued document as interrupted
    with _lock:
        _progress[doc_id] = (db.STATUS_UPLOADING, 0.02, "Waiting to start…")

    def on_progress(stage: str, fraction: float, message: str) -> None:
        with _lock:
            _progress[doc_id] = (stage, fraction, message)

    def run() -> None:
        try:
            work(on_progress)
        except Exception:  # noqa: BLE001 - _process already saved the failure on the document
            log.info("Background processing of %s ended with an error", doc_id)
        finally:
            with _lock:
                _progress.pop(doc_id, None)
                _futures.pop(doc_id, None)

    if not config.BACKGROUND_JOBS:
        run()
        return
    future = _get_executor().submit(run)
    with _lock:
        _futures[doc_id] = future


def progress_of(doc_id: str) -> tuple[str, float, str] | None:
    with _lock:
        return _progress.get(doc_id)


def active_ids() -> list[str]:
    with _lock:
        return list(_progress)


def wait_all(timeout: float = 30.0) -> bool:
    """Block until all background work is finished (used by tests). True if everything finished."""
    with _lock:
        futures = list(_futures.values())
    done = True
    for future in futures:
        try:
            future.result(timeout=timeout)
        except Exception:  # noqa: BLE001
            done = done and future.done()
        except BaseException:
            done = False
    return done and not active_ids()
