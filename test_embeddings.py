
from utils.embeddings import (
    split_text_into_chunks,
    generate_embeddings
)

sample_text = "Artificial Intelligence is changing the world. " * 20

chunks = split_text_into_chunks(sample_text)

embeddings = generate_embeddings(chunks)

print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))
print("First embedding dimensions:", len(embeddings[0]))
print("First 5 values:", embeddings[0][:5])
