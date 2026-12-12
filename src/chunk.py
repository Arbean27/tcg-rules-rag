import json
from pathlib import Path
from collections import Counter

CHUNK_WORDS = 150
OVERLAP_WORDS = 30

PROJECT_DIR = Path(__file__).resolve().parent.parent
PAGES_FILE = PROJECT_DIR / "data" / "processed" / "pages.jsonl"
CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"

def split_into_chunks(words, size, overlap):
    if overlap >= size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    start = 0
    while start < len(words):
        chunk = words[start:start + size]
        chunks.append(chunk)
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def main():

    pages = []
    with open(PAGES_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pages.append(json.loads(line))


    chunks = []
    for page in pages:
        words = page["text"].split()
        for chunk_words in split_into_chunks(words, CHUNK_WORDS, OVERLAP_WORDS):
            text = " ".join(chunk_words)
            chunks.append({
                "id": len(chunks),
                "game": page ["game"],
                "document": page ["document"],
                "page": page["page"],
                "text": text,
                "search_text": f"{page['game']} {page['document']}: {text}",
            })

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    counts = Counter(chunk["game"] for chunk in chunks)
    for game, n in sorted(counts.items()):
        print(f"{game}: {n} chunks")
    print(f"Total: {len(chunks)} chunks")


if __name__ == "__main__":
    main()
