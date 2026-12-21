"""Process a PDF from the terminal (same pipeline the app uses).

Usage:
    python process_pdf.py "data/uploaded_pdfs/Rank Card.pdf"

The document then appears in the app under "My documents".
"""

import sys
from pathlib import Path

from utils import database as db
from utils.documents import ingest_pdf
from utils.errors import AppError


def show_progress(stage, fraction, message):
    print(f"[{fraction:>4.0%}] {db.STATUS_LABELS.get(stage, stage)}: {message}")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1

    path = Path(sys.argv[1])
    if not path.is_file():
        print(f"File not found: {path}")
        return 1

    db.init_db()
    try:
        result = ingest_pdf(path.read_bytes(), path.name, progress=show_progress)
    except AppError as error:
        print(f"\nCould not process this PDF: {error.user_message}")
        return 1

    doc = result.document
    if result.outcome == "duplicate":
        print(f"\nAlready processed earlier - nothing to do ({doc['chunk_count']} chunks).")
    else:
        print(f"\nDone! {doc['page_count']} pages, {doc['chunk_count']} chunks indexed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
