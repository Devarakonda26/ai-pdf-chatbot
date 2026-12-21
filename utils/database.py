"""SQLite storage for everything that is not a vector.

ChromaDB keeps the embeddings; this small database keeps the metadata the UI
needs: the list of documents (with processing status), conversations, chat
messages and user settings. It is a single local file: `data/app.db`.
"""

import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config

# --- Document processing states ---------------------------------------------
STATUS_UPLOADING = "uploading"
STATUS_EXTRACTING = "extracting"
STATUS_EMBEDDING = "embedding"
STATUS_INDEXING = "indexing"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

STATUS_LABELS = {
    STATUS_UPLOADING: "Uploading",
    STATUS_EXTRACTING: "Extracting text",
    STATUS_EMBEDDING: "Generating embeddings",
    STATUS_INDEXING: "Indexing document",
    STATUS_COMPLETED: "Completed",
    STATUS_FAILED: "Failed",
}
IN_PROGRESS_STATUSES = (
    STATUS_UPLOADING,
    STATUS_EXTRACTING,
    STATUS_EMBEDDING,
    STATUS_INDEXING,
)

# Bump when tables change: the app re-runs set-up on a live server (Streamlit Cloud reloads code
# without restarting the process, so a once-per-start set-up would miss new tables).
SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    salt          TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    owner_id    TEXT NOT NULL DEFAULT '',
    filename    TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    file_hash   TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL DEFAULT 0,
    page_count  INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL,
    error       TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE (owner_id, file_hash)
);

CREATE TABLE IF NOT EXISTS conversations (
    id           TEXT PRIMARY KEY,
    owner_id     TEXT NOT NULL DEFAULT '',
    title        TEXT NOT NULL,
    document_ids TEXT NOT NULL DEFAULT '[]',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    sources         TEXT NOT NULL DEFAULT '[]',
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def age_minutes(timestamp: str) -> float:
    """Minutes since an ISO timestamp saved by this module."""
    from datetime import datetime, timezone

    try:
        then = datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return 0.0
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - then).total_seconds() / 60


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@contextmanager
def _connect():
    """Open a short-lived connection (safe with Streamlit's threads)."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate(conn) -> None:
    """Upgrade a database made before accounts existed (adds `owner_id`)."""
    doc_cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
    if "owner_id" not in doc_cols:
        # `file_hash` used to be unique on its own; it must be unique per owner now.
        conn.executescript(
            """
            ALTER TABLE documents RENAME TO documents_old;
            CREATE TABLE documents (
                id          TEXT PRIMARY KEY,
                owner_id    TEXT NOT NULL DEFAULT '',
                filename    TEXT NOT NULL,
                stored_name TEXT NOT NULL,
                file_hash   TEXT NOT NULL,
                size_bytes  INTEGER NOT NULL DEFAULT 0,
                page_count  INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status      TEXT NOT NULL,
                error       TEXT,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL,
                UNIQUE (owner_id, file_hash)
            );
            INSERT INTO documents (id, filename, stored_name, file_hash, size_bytes, page_count,
                                   chunk_count, status, error, created_at, updated_at)
                SELECT id, filename, stored_name, file_hash, size_bytes, page_count,
                       chunk_count, status, error, created_at, updated_at FROM documents_old;
            DROP TABLE documents_old;
            """
        )
    conv_cols = {row[1] for row in conn.execute("PRAGMA table_info(conversations)")}
    if "owner_id" not in conv_cols:
        conn.execute("ALTER TABLE conversations ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_owner ON documents(owner_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(owner_id)")


def init_db() -> None:
    """Create tables if needed and clean up after an interrupted run."""
    with _connect() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(_SCHEMA)
        _migrate(conn)
    mark_interrupted_documents_failed()


# --- Whose data is this? ------------------------------------------------------------
# Each browser session signs in as one user. The id is kept per thread (Streamlit runs
# every session on its own thread), and every query below only sees that user's rows.
# With no owner set (command-line scripts, tests, REQUIRE_LOGIN=false) nothing is filtered.
_context = threading.local()


def set_owner(owner_id: str | None) -> None:
    _context.owner = owner_id or None


def current_owner() -> str | None:
    return getattr(_context, "owner", None)


# --- Users ------------------------------------------------------------------------------
def create_user(username: str, password_hash: str, salt: str) -> dict:
    user_id = uuid.uuid4().hex
    with _connect() as conn:
        conn.execute(
            "INSERT INTO users (id, username, password_hash, salt, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, username, password_hash, salt, _now()),
        )
    return get_user(user_id)


def get_user(user_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def get_user_by_name(username: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def count_users() -> int:
    with _connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def list_users_older_than(prefix: str, hours: float) -> list[dict]:
    """Users whose name starts with `prefix` and whose account is older than `hours`."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM users WHERE username LIKE ?", (prefix + "%",)
        ).fetchall()
    return [dict(r) for r in rows if age_minutes(r["created_at"]) > hours * 60]


def delete_user_rows(user_id: str) -> None:
    """Remove the account, its chats and its settings (documents are removed by the caller first)."""
    with _connect() as conn:
        conn.execute("DELETE FROM conversations WHERE owner_id = ?", (user_id,))
        conn.execute("DELETE FROM settings WHERE key LIKE ?", (f"user:{user_id}:%",))
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


def adopt_unowned_data(owner_id: str) -> None:
    """Documents and chats made before accounts existed go to the first person who signs up."""
    with _connect() as conn:
        conn.execute("UPDATE documents SET owner_id = ? WHERE owner_id = ''", (owner_id,))
        conn.execute("UPDATE conversations SET owner_id = ? WHERE owner_id = ''", (owner_id,))


# --- Documents ----------------------------------------------------------------
def create_document(*, filename: str, stored_name: str, file_hash: str, size_bytes: int) -> dict:
    doc_id = uuid.uuid4().hex
    now = _now()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO documents
               (id, owner_id, filename, stored_name, file_hash, size_bytes, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (doc_id, current_owner() or "", filename, stored_name, file_hash, size_bytes,
             STATUS_UPLOADING, now, now),
        )
    return get_document(doc_id)


_DOC_FIELDS = {
    "filename",
    "stored_name",
    "size_bytes",
    "page_count",
    "chunk_count",
    "status",
    "error",
}


def update_document(doc_id: str, **fields) -> None:
    unknown = set(fields) - _DOC_FIELDS
    if unknown:
        raise ValueError(f"Unknown document fields: {sorted(unknown)}")
    if not fields:
        return
    assignments = ", ".join(f"{name} = ?" for name in fields)
    with _connect() as conn:
        conn.execute(
            f"UPDATE documents SET {assignments}, updated_at = ? WHERE id = ?",
            (*fields.values(), _now(), doc_id),
        )


def get_document(doc_id: str) -> dict | None:
    """The document, or None when it does not exist or belongs to someone else."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if not row:
        return None
    owner = current_owner()
    if owner and row["owner_id"] != owner:
        return None
    return dict(row)


def get_document_by_hash(file_hash: str) -> dict | None:
    """Same file, same owner (two people may upload the same PDF)."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE file_hash = ? AND owner_id = ?",
            (file_hash, current_owner() or ""),
        ).fetchone()
    return dict(row) if row else None


def list_documents(status: str | None = None, *, all_owners: bool = False) -> list[dict]:
    clauses, params = [], []
    if status:
        clauses.append("status = ?")
        params.append(status)
    owner = None if all_owners else current_owner()
    if owner:
        clauses.append("owner_id = ?")
        params.append(owner)
    query = "SELECT * FROM documents"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC, rowid DESC"
    with _connect() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def delete_document_row(doc_id: str) -> None:
    owner = current_owner()
    with _connect() as conn:
        if owner:
            conn.execute("DELETE FROM documents WHERE id = ? AND owner_id = ?", (doc_id, owner))
        else:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


def mark_interrupted_documents_failed(exclude_ids=()) -> None:
    """A browser refresh or crash mid-processing leaves a half-done document.

    `exclude_ids` are documents that are genuinely being processed right now.
    """
    placeholders = ",".join("?" for _ in IN_PROGRESS_STATUSES)
    skip = list(exclude_ids)
    skip_clause = f" AND id NOT IN ({','.join('?' for _ in skip)})" if skip else ""
    with _connect() as conn:
        conn.execute(
            f"""UPDATE documents
                SET status = ?, error = ?, updated_at = ?
                WHERE status IN ({placeholders}){skip_clause}""",
            (
                STATUS_FAILED,
                "Processing was interrupted. Use Retry to process this document again.",
                _now(),
                *IN_PROGRESS_STATUSES,
                *skip,
            ),
        )


# --- Conversations --------------------------------------------------------------
def _conversation_from_row(row) -> dict:
    data = dict(row)
    data["document_ids"] = json.loads(data["document_ids"] or "[]")
    return data


def create_conversation(title: str, document_ids: list[str]) -> dict:
    conv_id = uuid.uuid4().hex
    now = _now()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO conversations (id, owner_id, title, document_ids, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (conv_id, current_owner() or "", title, json.dumps(list(document_ids)), now, now),
        )
    return get_conversation(conv_id)


def get_conversation(conv_id: str) -> dict | None:
    """The conversation, or None when it does not exist or belongs to someone else."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    if not row:
        return None
    owner = current_owner()
    if owner and row["owner_id"] != owner:
        return None
    return _conversation_from_row(row)


def list_conversations(limit: int | None = None) -> list[dict]:
    query = "SELECT * FROM conversations"
    params: list = []
    owner = current_owner()
    if owner:
        query += " WHERE owner_id = ?"
        params.append(owner)
    query += " ORDER BY updated_at DESC, rowid DESC"
    if limit:
        query += " LIMIT ?"
        params.append(limit)
    with _connect() as conn:
        return [_conversation_from_row(row) for row in conn.execute(query, params).fetchall()]


def set_conversation_documents(conv_id: str, document_ids: list[str]) -> None:
    if not get_conversation(conv_id):  # not yours: leave it alone
        return
    with _connect() as conn:
        conn.execute(
            "UPDATE conversations SET document_ids = ? WHERE id = ?",
            (json.dumps(list(document_ids)), conv_id),
        )


def delete_conversation(conv_id: str) -> None:
    if not get_conversation(conv_id):
        return
    with _connect() as conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))


def delete_all_conversations() -> None:
    owner = current_owner()
    with _connect() as conn:
        if owner:
            conn.execute("DELETE FROM conversations WHERE owner_id = ?", (owner,))
        else:
            conn.execute("DELETE FROM conversations")


# --- Messages ---------------------------------------------------------------------
def add_message(conv_id: str, role: str, content: str, sources: list[dict] | None = None) -> None:
    if not get_conversation(conv_id):
        return
    now = _now()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO messages (conversation_id, role, content, sources, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (conv_id, role, content, json.dumps(sources or []), now),
        )
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))


def list_messages(conv_id: str) -> list[dict]:
    if not get_conversation(conv_id):
        return []
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conv_id,)
        ).fetchall()
    messages = []
    for row in rows:
        data = dict(row)
        data["sources"] = json.loads(data["sources"] or "[]")
        messages.append(data)
    return messages


def clear_messages(conv_id: str) -> None:
    if not get_conversation(conv_id):
        return
    with _connect() as conn:
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))


# --- Settings ------------------------------------------------------------------------
def _setting_key(key: str) -> str:
    owner = current_owner()
    return f"user:{owner}:{key}" if owner else key


def get_setting(key: str, default: str = "") -> str:
    with _connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (_setting_key(key),)).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    key = _setting_key(key)
    with _connect() as conn:
        conn.execute(
            """INSERT INTO settings (key, value) VALUES (?, ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            (key, str(value)),
        )


# --- Feature switches and model choice (stored in settings) ------------------------------
FEATURES = {
    "listen": "Listen button (read answers aloud)",
    "voice": "Voice messages (speak your question)",
    "web": "Web search modes",
}
_MODEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")


def feature_enabled(name: str) -> bool:
    return get_setting(f"feature_{name}", "true") != "false"


def set_feature(name: str, enabled: bool) -> None:
    set_setting(f"feature_{name}", "true" if enabled else "false")


def is_valid_model_name(name: str) -> bool:
    return bool(_MODEL_PATTERN.match(name or ""))


def apply_saved_settings() -> None:
    """Use the answer model chosen in Settings (falls back to GENERATION_MODEL from .env)."""
    saved = get_setting("generation_model").strip()
    config.GENERATION_MODEL = saved if is_valid_model_name(saved) else config.DEFAULT_GENERATION_MODEL
