import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__). resolve().parent.parent
CHUNK_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
EMBEDDINGS_FILE = PROJECT_DIR / "data" / "processed" / "embeddings.npy"
INFO_FILE = PROJECT_DIR / "data" / "processed" / "index_info.json"

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

class DenseRetriever:
    def __init__(self):
        self.chunks = []
        with open(CHUNK_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.chunks.append(json.loads(line))

        self.embeddings = np.load(EMBEDDINGS_FILE)

        with open(INFO_FILE, encoding="utf-8") as f:
            info = json.load(f)


        counts = {
            "chunks.json1": len(self.chunks),
            "embeddings.npy": self.embeddings.shape[0],
            "index_info.json": info["num_chunks"],
        }

        if len(set(counts.values())) != 1:
            raise RuntimeError(f"Chunk counts dont match: {counts}.The chunks changed after the index was built. Run it again")

        self.model_name = info["model"]
        self.model = SentenceTransformer(self.model_name)

    def search(self, question, k=5):
        
        question_vector = self.model.encode(QUERY_PREFIX + question, normalize_embeddings=True)

        scores = self.embeddings @ question_vector 

        top = np.argsort(-scores)[:k]

        return [(float(scores[i]), self.chunks[i]) for i in top]

def print_results(results):
    for rank, (score, chunk) in enumerate(results, start=1):
        print(f"#{rank}  score {score:.3f}  |  {chunk['game']} - {chunk['document']}, page {chunk['page']}")
        preview = chunk["text"][:200]
        if len(chunk["text"]) > 200:
                preview += "..."
        print(f"   {preview}\n")


def main():
    retriever = DenseRetriever()
    print(f"Loaded {len(retriever.chunks)} chunks, model {retriever.model_name}\n")

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print_results(retriever.search(question))
        return

    while True:
        question = input("Question (blank to quit): ").strip()
        if not question:
            break
        print()
        print_results(retriever.search(question))


if __name__ == "__main__":
        main()