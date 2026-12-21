"""Ask a question from the terminal and see the answer with its sources.

Usage:  python test_answer.py "What are the technical skills?"
"""

import sys

from utils import database as db
from utils.rag import answer_question

question = sys.argv[1] if len(sys.argv) > 1 else "What are the technical skills mentioned in this resume?"

db.init_db()
documents = db.list_documents(status=db.STATUS_COMPLETED)
if not documents:
    sys.exit("No processed documents yet. Upload one in the app or run: python process_pdf.py <file.pdf>")

result = answer_question(question, [d["id"] for d in documents])

print("\nQuestion:", question)
print("\nAI Answer:")
print(result["answer"])
if result["sources"]:
    print("\nSources:")
    for source in result["sources"]:
        print(f"  - {source['filename']}, page {source['page']}")
