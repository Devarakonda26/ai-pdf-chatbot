"""Check that ChromaDB storing and per-document deletion work.

Uses a temporary document id, so it never touches your real documents.
"""

from utils.chatbot import (
    count_document_chunks,
    delete_document_chunks,
    get_collection,
    store_document_chunks,
)
from utils.embeddings import chunk_pages, generate_embeddings

TEST_ID = "test-chromadb-sample"

sample_text = "Artificial Intelligence is changing the world. " * 20
chunks = chunk_pages([(1, sample_text)], chunk_size=100, overlap=10)
embeddings = generate_embeddings([c["text"] for c in chunks])

stored_count = store_document_chunks(TEST_ID, "sample.txt", chunks, embeddings)

print("Chunks created:", len(chunks))
print("Embeddings generated:", len(embeddings))
print("Chunks stored in ChromaDB:", stored_count)
print("Chunks for the test document:", count_document_chunks(TEST_ID))
print("Total records in database:", get_collection().count())

delete_document_chunks(TEST_ID)
print("After cleanup, test chunks left:", count_document_chunks(TEST_ID))
