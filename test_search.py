"""Try semantic search from the terminal (across all processed documents).

Usage:  python test_search.py "What are the technical skills?"
"""

import sys

from utils import database as db
from utils.chatbot import search_chunks
from utils.embeddings import embed_query

question = sys.argv[1] if len(sys.argv) > 1 else "What are the technical skills mentioned in this resume?"

db.init_db()
documents = db.list_documents(status=db.STATUS_COMPLETED)
if not documents:
    sys.exit("No processed documents yet. Upload one in the app or run: python process_pdf.py <file.pdf>")

results = search_chunks(embed_query(question), [d["id"] for d in documents], query_text=question)

print("\nSearch Results:")
print("----------------")
for hit in results:
    how = f"distance {hit['distance']:.3f}" if hit["distance"] is not None else "keyword match"
    print(f"{hit['filename']} - page {hit['page']} ({how})")
    print(hit["text"])
    print("----------------")
