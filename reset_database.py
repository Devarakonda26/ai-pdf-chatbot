"""Start fresh: delete every document, vector index and conversation.

Usage:
    python reset_database.py

Your .env file is never touched. You will be asked to confirm first.
"""

import shutil
import sys

import chromadb

from utils import config


def main() -> int:
    print("This permanently deletes ALL uploaded documents, search indexes and conversations.")
    if input("Type 'yes' to continue: ").strip().lower() != "yes":
        print("Cancelled - nothing was deleted.")
        return 0

    # Vector indexes (the new per-document collection and the old single collection).
    if config.CHROMA_DIR.exists():
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        for name in (config.COLLECTION_NAME, "pdf_documents"):
            try:
                client.delete_collection(name=name)
                print(f"Deleted collection: {name}")
            except Exception:
                pass

    # Stored PDFs created by the app (files are named <document-id>.pdf).
    from utils import database as db

    if config.DB_PATH.exists():
        for doc in db.list_documents():
            stored = config.UPLOAD_DIR / doc["stored_name"]
            if stored.parent == config.UPLOAD_DIR and stored.is_file():
                stored.unlink()
        config.DB_PATH.unlink()
        for suffix in ("-wal", "-shm"):
            sidecar = config.DB_PATH.with_name(config.DB_PATH.name + suffix)
            if sidecar.exists():
                sidecar.unlink()
        print("Deleted the documents/conversations database.")

    shutil.rmtree(config.LOG_DIR, ignore_errors=True)
    print("Fresh start ready!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
