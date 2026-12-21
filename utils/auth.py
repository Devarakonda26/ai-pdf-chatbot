"""Accounts: sign up, log in, password hashing.

Passwords are never stored. Only a salted PBKDF2-SHA256 hash is kept in the SQLite
database, and the check uses a constant-time comparison.
"""

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time

from . import config, database as db
from .errors import AppError
from .logger import get_logger

log = get_logger("auth")

_ITERATIONS = 240_000
USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{2,31}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128

# Slow down password guessing: this many wrong tries per name, then a short lock.
MAX_FAILURES = 5
LOCK_SECONDS = 300
_failures: dict[str, list[float]] = {}
_lock = threading.Lock()


class AuthError(AppError):
    """Sign-up or log-in did not work (the message is safe to show)."""


def normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS).hex()


def _check_password_rules(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Use a password with at least {MIN_PASSWORD_LENGTH} characters.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise AuthError(f"Use a password with at most {MAX_PASSWORD_LENGTH} characters.")


GUEST_PREFIX = "guest-"
_last_purge = 0.0


def is_guest(username: str) -> bool:
    return (username or "").startswith(GUEST_PREFIX)


def create_guest() -> dict:
    """A temporary account with a random name and a password nobody knows: a private
    workspace for someone who only wants to try the app. It is deleted after GUEST_HOURS."""
    if not config.guests_enabled():
        raise AuthError("Guest access is turned off. Please create an account.")
    purge_expired_guests()
    salt = secrets.token_bytes(16)
    for _ in range(5):
        name = GUEST_PREFIX + secrets.token_hex(4)
        try:
            return db.create_user(name, hash_password(secrets.token_urlsafe(32), salt), salt.hex())
        except sqlite3.IntegrityError:
            continue
    raise AuthError("Could not start a guest session. Please try again.")


def purge_expired_guests(*, force: bool = False) -> int:
    """Delete old guest workspaces: their PDFs, search data, chats and settings."""
    global _last_purge
    now = time.monotonic()
    with _lock:
        if not force and _last_purge and now - _last_purge < 600:  # at most every 10 minutes
            return 0
        _last_purge = now
    from . import documents  # imported here: documents does not need auth

    removed = 0
    previous = db.current_owner()
    try:
        for guest in db.list_users_older_than(GUEST_PREFIX, config.GUEST_HOURS):
            db.set_owner(guest["id"])
            for doc in db.list_documents():
                documents.delete_document(doc["id"])
            db.delete_user_rows(guest["id"])
            removed += 1
    finally:
        db.set_owner(previous)
    if removed:
        log.info("Removed %d expired guest workspace(s)", removed)
    return removed


def register(username: str, password: str) -> dict:
    """Create an account and return the user. The first account also takes over any
    documents saved before accounts existed."""
    name = normalize_username(username)
    if not USERNAME_PATTERN.match(name):
        raise AuthError(
            "Pick a username of 3 to 32 characters: lowercase letters, numbers, dot, dash or underscore."
        )
    if is_guest(name):
        raise AuthError(f"Usernames starting with “{GUEST_PREFIX}” are reserved for guests.")
    _check_password_rules(password)
    if db.get_user_by_name(name):
        raise AuthError("That username is taken. Try another one.")

    first_user = db.count_users() == 0
    salt = secrets.token_bytes(16)
    try:
        user = db.create_user(name, hash_password(password, salt), salt.hex())
    except sqlite3.IntegrityError:  # two people picked the same name at the same moment
        raise AuthError("That username is taken. Try another one.") from None
    if first_user:
        db.adopt_unowned_data(user["id"])
    log.info("New account created")
    return user


def _locked(name: str) -> bool:
    now = time.monotonic()
    with _lock:
        recent = [t for t in _failures.get(name, []) if now - t < LOCK_SECONDS]
        _failures[name] = recent
        return len(recent) >= MAX_FAILURES


def _record_failure(name: str) -> None:
    with _lock:
        _failures.setdefault(name, []).append(time.monotonic())


def login(username: str, password: str) -> dict:
    name = normalize_username(username)
    if is_guest(name):  # guest passwords are random: nobody can log in as a guest
        raise AuthError("Wrong username or password.")
    if _locked(name):
        raise AuthError("Too many wrong attempts. Wait a few minutes and try again.")
    user = db.get_user_by_name(name)
    # Hash even for unknown names so the answer takes the same time either way.
    salt = bytes.fromhex(user["salt"]) if user else b"\x00" * 16
    candidate = hash_password(password or "", salt)
    if not user or not hmac.compare_digest(candidate, user["password_hash"]):
        _record_failure(name)
        raise AuthError("Wrong username or password.")
    with _lock:
        _failures.pop(name, None)
    return user
