import csv
import json
import re
from pathlib import Path

from pypdf import PdfReader # library that reads PDF files

# --- Settings ----
PROJECT_DIR = Path(__file__).resolve().parent.parent
SOURCES_CSV = PROJECT_DIR / "data" / "sources.csv"
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "pages.jsonl"

MIN_WORDS_PER_PAGE = 20

# --- Helper functions -----

def parse_page_range(spec, total_pages):
    """Turn a page range like "1-4,7" into a list of page numbers: [1, 2, 3, 4, 7].

    An empty spec means "every page". This is useful when a PDF also
    contains rules in other languages or expansions you don't want.
    """
    if not spec or not spec.strip():
        return list(range(1, total_pages + 1))

    pages = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            pages.extend(range(int(start), int(end) + 1))
        else:
            pages.append(int(part))

    # Ignore page numbers that don't exist in this PDF
    return [p for p in pages if 1 <= p <= total_pages]

def clean_text(text):
    
    # Remove hyphenation at line breaks (e.g. "hyphen-\nation" -> "hyphenation")
    text = re.sub(r"-\n", " ", text)

    text = re.sub(r"\.{4,}", " ", text)   # "......" runs from tables of contents

    # Replace newlines with spaces, then collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)

    # Strip leading/trailing whitespace
    return text.strip()

def load_rulebook(pdf_path, game, document, page_range_spec):
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    pages_to_keep = parse_page_range(page_range_spec, total_pages)

    records = []
    skipped = 0

    for page_number in range(1, total_pages + 1):
        if page_number not in pages_to_keep:
            continue

        page = reader.pages[page_number - 1]
        text = clean_text(page.extract_text() or "")

        if len(text.split()) < MIN_WORDS_PER_PAGE:
            skipped += 1
            continue

        records.append({
            "game": game,
            "document": document,
            "page": page_number,
            "text": text
        })

    return records, skipped

#--- Main Program -----
def main():
    #1. Read the list of rulebooks
    with open(SOURCES_CSV, newline='', encoding='utf-8-sig') as f:
        sources = list(csv.DictReader(f))

    all_records = []
    summary = []

    #2. Load each rulebook
    for row in sources:
        game = row["game"].strip()
        document = row["document"].strip()
        name = f"{game} - {document}"
        pdf_path = RAW_DIR / row["filename"].strip()

        if not pdf_path.exists():
            print(f"Warning: PDF file not found: {pdf_path}")
            continue

        try:
            records, skipped = load_rulebook(pdf_path, game, document, row["pages"])
        except Exception as error:
            print(f"Error loading {name}: {error}")
            continue

        words = sum(len(r["text"].split()) for r in records)
        summary.append((name, len(records), skipped, words))
        all_records.extend(records)

        if not records:
            print(f"[warning] {name}: no text found. The PDF may be scanned images, so try downloading it again")

        if not row.get("version", "").strip():
            print(f"[reminder] {name}: no version specified in sources.csv")

    if not all_records:
        print("No records found in any PDFs. Exiting.")
        return

    #3. Write the records to a JSONL file
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


    #4. Print a summary. Numbers fo straight to your dataset
    print(f"\n{'Document':<46}{'Pages kept':>12}{'Skipped':>10}{'Words':>10}")
    print("-" * 78)
    for name, kept, skipped, words in summary:
        print(f"{name:<46}{kept:>12}{skipped:>10}{words:>10,}")
    print("-" * 78)
    total_pages = sum(s[1] for s in summary)
    total_words = sum(s[3] for s in summary)
    print(f"{'TOTAL':<46}{total_pages:>12}{'':>10}{total_words:>10,}")
    print(f"\nSaved {len(all_records)} pages to {OUTPUT_FILE}")
    
    # 5. Show a preview so you can check the text came out readable.
    first = all_records[0]
    print(f"\nPreview ({first['game']} - {first['document']}, page {first['page']}):")
    print(first["text"][:400] + "...")
if __name__ == "__main__":
    main()
