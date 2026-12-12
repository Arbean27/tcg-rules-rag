import argparse
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__). resolve().parent.parent
CHUNK_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
EMBEDDINGS_FILE = PROJECT_DIR / "data" / "processed" / "embeddings.npy"
INFO_FILE = PROJECT_DIR / "data" / "processed" / "index_info.json"

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60

def tokenize(text):
    """Lowercase the text and return its words: "DON!! deck" -> ["don", "deck"]."""
    return re.findall(r"[a-z0-9]+", text.lower())


def to_ranks(scores):
    """Turn scores into ranks, 1 = best: [0.2, 0.9, 0.5] -> [3, 1, 2]."""
    order = np.argsort(-scores, kind="stable")  # positions from best to worst; ties keep file order
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)  # the best position gets 1, the next 2, ...
    return ranks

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

    def all_scores(self, question):
        """Return one similarity score per chunk (an array as long as the chunk list)."""
        # Embed the question with the prefix, normalized like the chunks
        question_vector = self.model.encode(QUERY_PREFIX + question, normalize_embeddings=True)

        # One dot product per chunk = cosine similarity, since every vector has length 1
        return self.embeddings @ question_vector  # shape: (number of chunks,)

    def search(self, question, k=5):
        """Return a list of (score, chunk) for the k closest chunks, best first (fast)."""
        scores = self.all_scores(question)
        top = np.argsort(-scores)[:k]  # positions of the k highest scores, highest first
        return [(float(scores[i]), self.chunks[i]) for i in top]


class HybridRetriever:
    """Design B: combines meaning search (dense) and keyword search (BM25) with RRF."""

    def __init__(self):
        self.dense = DenseRetriever()  # reuse Design A instead of copying it
        self.chunks = self.dense.chunks
        # BM25 counts words, so it needs every chunk as a list of words
        tokenized_chunks = [tokenize(chunk["search_text"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)

    def search(self, question, k=5):
        """Return a list of (rrf_score, chunk) for the k best chunks, best first."""
        # 1-2. A meaning score and a keyword score for every chunk
        dense_scores = self.dense.all_scores(question)
        bm25_scores = self.bm25.get_scores(tokenize(question))

        # 3. The two kinds of score use different scales, so compare ranks instead
        dense_ranks = to_ranks(dense_scores)
        bm25_ranks = to_ranks(bm25_scores)

        # 4. Reciprocal Rank Fusion: a chunk near the top of either list gets a high score
        rrf = 1 / (RRF_K + dense_ranks) + 1 / (RRF_K + bm25_ranks)

        # 5. Top k by RRF score, best first
        top = np.argsort(-rrf)[:k]
        return [(float(rrf[i]), self.chunks[i]) for i in top]



def print_results(results):
    for rank, (score, chunk) in enumerate(results, start=1):
        print(f"#{rank}  score {score:.4f}  |  {chunk['game']} - {chunk['document']}, page {chunk['page']}")
        preview = chunk["text"][:200]
        if len(chunk["text"]) > 200:
                preview += "..."
        print(f"   {preview}\n")


def main():
    parser = argparse.ArgumentParser(description="Show the chunks that best match a question.")
    parser.add_argument("question", nargs="*", help="the question (leave it out to type questions one by one)")
    parser.add_argument("--design", choices=["dense", "hybrid"], default="dense")
    args = parser.parse_args()

    retriever = DenseRetriever() if args.design == "dense" else HybridRetriever()
    print(f"Loaded {len(retriever.chunks)} chunks, design {type(retriever).__name__}\n")

    if args.question:
        print_results(retriever.search(" ".join(args.question)))
        return

    while True:
        question = input("Question (blank to quit): ").strip()
        if not question:
            break
        print()
        print_results(retriever.search(question))


if __name__ == "__main__":
        main()