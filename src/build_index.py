import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"  # same model as try_embeddings.py (384 numbers per text)

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
EMBEDDINGS_FILE = PROJECT_DIR / "data" / "processed" / "embeddings.npy"
INFO_FILE = PROJECT_DIR / "data" / "processed" / "index_info.json"


def main():
    # 1. Read chunks.jsonl into a list of dicts
    chunks = []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    print(f"Loaded {len(chunks)} chunks")

    # Row i of the embeddings must be chunk i, or search will return the wrong chunk.
    # chunk_pages.py numbers chunks 0, 1, 2, ... in file order, so check that here.
    for i, chunk in enumerate(chunks):
        assert chunk["id"] == i, f"chunk on line {i + 1} has id {chunk['id']}, expected {i}"

    # 2. Embed each chunk's search_text (game + document + text), keeping file order
    texts = [chunk["search_text"] for chunk in chunks]
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    # 3. Sanity checks
    print(f"Embeddings shape: {embeddings.shape}")  # expect (703, 384)
    assert embeddings.shape[0] == len(chunks), "one row per chunk"
    print(f"Length of row 0: {np.linalg.norm(embeddings[0]):.4f}")  # 1.0 because normalized

    # 4. Save the numbers, plus a small file saying what produced them
    np.save(EMBEDDINGS_FILE, embeddings)
    info = {
        "model": MODEL_NAME,
        "num_chunks": len(chunks),
        "dim": int(embeddings.shape[1]),
    }
    with open(INFO_FILE, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"Saved {EMBEDDINGS_FILE.name} and {INFO_FILE.name}")


if __name__ == "__main__":
    main()