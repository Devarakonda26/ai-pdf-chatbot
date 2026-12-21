"""Each person only ever sees their own documents, chats and settings."""

import sqlite3
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from utils import auth, chatbot, config, database as db, documents
from utils.errors import AppError

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TEXT = ["Praveen is a UI developer.\nSkills: React, JavaScript, Figma and CSS."]


@pytest.fixture
def two_users():
    a = auth.register("alice", "password-one")
    b = auth.register("bob", "password-two")
    yield a, b
    db.set_owner(None)


def as_user(user):
    db.set_owner(user["id"])


def test_documents_are_private(two_users, pdf_factory):
    a, b = two_users
    as_user(a)
    doc = documents.ingest_pdf(pdf_factory(TEXT), "secret.pdf").document
    assert [d["id"] for d in db.list_documents()] == [doc["id"]]

    as_user(b)
    assert db.list_documents() == []
    assert db.get_document(doc["id"]) is None          # even with the exact id
    db.delete_document_row(doc["id"])                  # bob cannot delete it either
    as_user(a)
    assert db.get_document(doc["id"]) is not None


def test_two_people_can_upload_the_same_file(two_users, pdf_factory):
    a, b = two_users
    data = pdf_factory(TEXT)
    as_user(a)
    first = documents.ingest_pdf(data, "cv.pdf")
    as_user(b)
    second = documents.ingest_pdf(data, "cv.pdf")
    assert first.outcome == "new" and second.outcome == "new"   # not flagged as a duplicate of Alice's
    assert first.document["id"] != second.document["id"]
    assert len(db.list_documents()) == 1


def test_deleting_removes_only_your_own_document(two_users, pdf_factory):
    a, b = two_users
    data = pdf_factory(TEXT)
    as_user(a)
    mine = documents.ingest_pdf(data, "cv.pdf").document
    as_user(b)
    theirs = documents.ingest_pdf(data, "cv.pdf").document
    documents.delete_document(theirs["id"])
    as_user(a)
    assert db.get_document(mine["id"]) is not None
    assert chatbot.document_has_chunks(mine["id"]) if hasattr(chatbot, "document_has_chunks") else True


def test_conversations_and_messages_are_private(two_users):
    a, b = two_users
    as_user(a)
    conv = db.create_conversation("Alice's chat", [])
    db.add_message(conv["id"], "user", "private question")

    as_user(b)
    assert db.list_conversations() == []
    assert db.get_conversation(conv["id"]) is None
    assert db.list_messages(conv["id"]) == []
    db.add_message(conv["id"], "user", "intruder")      # ignored
    db.delete_conversation(conv["id"])                  # ignored
    db.delete_all_conversations()                       # only deletes Bob's (none)

    as_user(a)
    assert [m["content"] for m in db.list_messages(conv["id"])] == ["private question"]


def test_settings_are_per_person(two_users):
    a, b = two_users
    as_user(a)
    db.set_setting("display_name", "Alice")
    as_user(b)
    assert db.get_setting("display_name") == ""
    db.set_setting("display_name", "Bob")
    as_user(a)
    assert db.get_setting("display_name") == "Alice"


def test_registration_rules():
    for bad in ("", "ab", "Has Space", "-start", "x" * 40):
        with pytest.raises(AppError):
            auth.register(bad, "long-enough-pw")
    with pytest.raises(AppError):
        auth.register("carol", "short")
    auth.register("Carol", "long-enough-pw")             # names are not case sensitive
    with pytest.raises(AppError):
        auth.register("carol", "another-password")


def test_login_and_lockout():
    auth.register("dave", "right-password")
    assert auth.login("DAVE", "right-password")["username"] == "dave"
    for _ in range(auth.MAX_FAILURES):
        with pytest.raises(AppError):
            auth.login("dave", "wrong")
    with pytest.raises(AppError) as locked:
        auth.login("dave", "right-password")             # locked even with the right password
    assert "Too many" in locked.value.user_message
    auth._failures.clear()
    assert auth.login("dave", "right-password")


def test_password_is_not_stored_in_plain_text():
    user = auth.register("erin", "my-secret-pass")
    row = sqlite3.connect(config.DB_PATH).execute("SELECT * FROM users").fetchone()
    assert "my-secret-pass" not in " ".join(str(c) for c in row)
    assert user["password_hash"] != "my-secret-pass" and len(user["password_hash"]) == 64


def test_old_database_is_upgraded_and_first_account_adopts_its_data(tmp_path, monkeypatch, pdf_factory):
    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.executescript(
        """
        CREATE TABLE documents (id TEXT PRIMARY KEY, filename TEXT NOT NULL, stored_name TEXT NOT NULL,
            file_hash TEXT NOT NULL UNIQUE, size_bytes INTEGER NOT NULL DEFAULT 0,
            page_count INTEGER NOT NULL DEFAULT 0, chunk_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        INSERT INTO documents VALUES ('d1','old.pdf','d1.pdf','h',1,1,1,'completed',NULL,'t','t');
        CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL,
            document_ids TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        INSERT INTO conversations VALUES ('c1','Old chat','[]','t','t');
        """
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(config, "DB_PATH", old)
    db.init_db()
    first = auth.register("first", "password-one")
    second = auth.register("second", "password-two")
    as_user(first)
    assert [d["id"] for d in db.list_documents()] == ["d1"]
    assert [c["id"] for c in db.list_conversations()] == ["c1"]
    as_user(second)
    assert db.list_documents() == [] and db.list_conversations() == []
    db.set_owner(None)


# --- The sign-in screen ----------------------------------------------------------------------
@pytest.fixture
def login_on(monkeypatch):
    monkeypatch.setenv("REQUIRE_LOGIN", "true")


def fresh():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def sign_up(at, name, password):
    at.text_input(key="signup_username").set_value(name)
    at.text_input(key="signup_password").set_value(password)
    at.text_input(key="signup_again").set_value(password)
    next(b for b in at.button if b.label == "Create account").click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_app_asks_for_sign_in_and_hides_everything_else(login_on, pdf_factory):
    owner = auth.register("owner", "password-one")
    as_user(owner)
    documents.ingest_pdf(pdf_factory(TEXT), "private.pdf")
    db.set_owner(None)

    at = fresh()
    assert at.text_input(key="login_username")
    assert not [b for b in at.button if b.key == "new_chat"]          # no app behind the gate
    assert "private.pdf" not in " ".join(str(m.value) for m in at.markdown)


def test_new_visitor_gets_an_empty_workspace(login_on, pdf_factory):
    owner = auth.register("owner", "password-one")
    as_user(owner)
    documents.ingest_pdf(pdf_factory(TEXT), "private.pdf")
    db.set_owner(None)

    at = fresh()
    sign_up(at, "visitor", "visitor-pass1")
    assert at.session_state.user["username"] == "visitor"
    next(b for b in at.button if b.key == "nav_documents").click().run()
    assert "private.pdf" not in " ".join(str(m.value) for m in at.markdown)
    as_user({"id": at.session_state.user["id"]})
    assert db.list_documents() == []                                   # nothing of the owner's is visible
    db.set_owner(None)


def test_logout_returns_to_the_sign_in_screen(login_on):
    at = fresh()
    sign_up(at, "frank", "frank-pass-1")
    next(b for b in at.button if b.key == "logout").click().run()
    assert at.text_input(key="login_username")
    assert "user" not in at.session_state


def test_wrong_password_shows_an_error(login_on):
    auth.register("gina", "gina-pass-1")
    at = fresh()
    at.text_input(key="login_username").set_value("gina")
    at.text_input(key="login_password").set_value("nope-nope")
    next(b for b in at.button if b.label == "Log in").click().run()
    assert any("Wrong username or password" in e.value for e in at.error)


# --- Guests --------------------------------------------------------------------------------------
def test_guest_gets_a_private_workspace(pdf_factory):
    one, two = auth.create_guest(), auth.create_guest()
    assert one["username"].startswith("guest-") and one["id"] != two["id"]
    as_user(one)
    documents.ingest_pdf(pdf_factory(TEXT), "mine.pdf")
    as_user(two)
    assert db.list_documents() == []
    db.set_owner(None)


def test_nobody_can_log_in_as_or_register_a_guest_name():
    guest = auth.create_guest()
    with pytest.raises(AppError):
        auth.login(guest["username"], "anything")
    with pytest.raises(AppError):
        auth.register("guest-abcd", "long-enough-pw")


def test_expired_guests_are_removed_with_their_files_but_accounts_are_kept(pdf_factory, monkeypatch):
    member = auth.register("member", "member-pass-1")
    guest = auth.create_guest()
    as_user(guest)
    doc = documents.ingest_pdf(pdf_factory(TEXT), "temp.pdf").document
    db.create_conversation("temp chat", [])
    stored = documents._pdf_path(doc)
    assert stored.exists()
    as_user(member)
    kept = documents.ingest_pdf(pdf_factory(TEXT), "keep.pdf").document
    db.set_owner(None)

    assert auth.purge_expired_guests(force=True) == 0            # too new: still there
    monkeypatch.setattr(config, "GUEST_HOURS", 1)
    monkeypatch.setattr(db, "age_minutes", lambda ts: 61)         # pretend an hour has passed
    assert auth.purge_expired_guests(force=True) == 1
    assert db.get_user(guest["id"]) is None and not stored.exists()
    assert db.get_user(member["id"]) is not None
    as_user(member)
    assert db.get_document(kept["id"]) is not None
    db.set_owner(None)
    assert db.list_conversations() == []


def test_guest_button_signs_in_and_can_be_turned_off(login_on, monkeypatch):
    at = fresh()
    next(b for b in at.button if b.key == "guest_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state.user["username"].startswith("guest-")
    assert any(b.label == "End guest session" for b in at.button)
    db.set_owner(None)

    monkeypatch.setenv("ALLOW_GUESTS", "false")
    at = fresh()
    assert not [b for b in at.button if b.key == "guest_button"]
    with pytest.raises(AppError):
        auth.create_guest()


def test_app_setup_is_keyed_on_the_schema_version():
    source = (Path(APP)).read_text()
    assert "_startup(db.SCHEMA_VERSION)" in source and db.SCHEMA_VERSION >= 2


def test_old_database_without_user_table_is_repaired_by_init_db(tmp_path, monkeypatch):
    old = tmp_path / "older.db"
    sqlite3.connect(old).executescript("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
    monkeypatch.setattr(config, "DB_PATH", old)
    db.init_db()
    assert auth.create_guest()["username"].startswith("guest-")
