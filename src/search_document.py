
# Semantic search over the university syllabus

import json
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = "data/document_chunks.json"
EMBEDDINGS_PATH = "data/document_embeddings.npy"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def search_document(question, top_k=5):

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load(EMBEDDINGS_PATH)

    model = SentenceTransformer(MODEL_NAME, device="cpu")

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    similarities = embeddings @ question_embedding[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]

    print("\nQuestion:", question)
    print("\nMost relevant passages:\n")

    for rank, index in enumerate(top_indices, start=1):
        chunk = chunks[index]

        print(f"\nResult {rank}")
        print(f"Page: {chunk['page']}")
        print(f"Similarity: {similarities[index]:.4f}")
        print(f"Text: {chunk['text'][:500]}")
        print("-" * 60)


if __name__ == "__main__":

    question = input("Ask something about your syllabus: ")

    search_document(question)
