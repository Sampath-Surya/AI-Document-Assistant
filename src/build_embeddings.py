
# Build embeddings for the university syllabus chunks

import json
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT_PATH = "data/document_chunks.json"
OUTPUT_PATH = "data/document_embeddings.npy"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def build_embeddings():
    print("Loading document chunks...")

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    texts = [chunk["text"] for chunk in chunks]

    print("Total chunks:", len(texts))
    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME, device="cpu")

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    np.save(OUTPUT_PATH, embeddings)

    print("\nEmbedding generation completed!")
    print("Number of embeddings:", embeddings.shape[0])
    print("Dimensions per embedding:", embeddings.shape[1])
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    build_embeddings()
