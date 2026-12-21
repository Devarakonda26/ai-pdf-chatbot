from utils.embeddings import split_text_into_chunks

sample_text = "Artificial Intelligence is changing the world. " * 50

chunks = split_text_into_chunks(sample_text)

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}:")
    print(chunk)