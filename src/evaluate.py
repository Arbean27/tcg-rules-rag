import argparse
import csv
from pathlib import Path

from answer import answer_question, ask_llm
from retrieve import HybridRetriever

PROJECT_DIR = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = PROJECT_DIR / "data" / "questions.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_FILE = RESULTS_DIR / "results.csv"

CONDITIONS = ["baseline", "baseline-no-idk", "dense", "hybrid"]


def load_questions():
    """Read questions.csv into a list of dicts, one per question"""
    with open(QUESTIONS_FILE, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_pages(text):
    """"105;32;111" -> {105, 32, 111}; "" -> empty set."""
    return{int(page) for page in text.split(";") if page.strip()}

def page_label(source):
    """{"game": "Riftbound", "page": 105, ...} -> "Riftbound p105"."""
    return f"{source['game']} p{source['page']}"

def run_one(q, condition, dense, hybrid):
     """Answer one question under one condition."""
     question = q["question"]
     if condition == "baseline":
         return answer_question(question, None, allow_idk=True)
     if condition == "baseline-no-idk":
         return answer_question(question, None, allow_idk=False)
     if condition == "dense":
         return answer_question(question, dense)
     if condition == "hybrid":
         return answer_question(question, hybrid)
     raise ValueError(f"unkown condition: {condition}")

def score(q, result):
    """Everything that can be scored without reading the answer.""" 
    sources = result["sources"]
    used_retrieval = len(sources) > 0
    answerable = q["type"] != "unanswerable"

    #skip numbers that dont exist, like [6] when there were only 5 exceprts.
    cited_sources = [sources[n-1] for n in result["cited"] if 1 <= n <= len(sources)]
    # The game matters too, because page 12 exists in all three rulebooks.
    if used_retrieval and answerable:
        pages = parse_pages(q["source_pages"])
        hit = any(s["game"] == q["game"] and int(s["page"]) in pages for s in sources)
        hit_at_5 = 1 if hit else 0
    else:
        hit_at_5 = ""

    # Mix-up measure: how many excerpts came from a different game
    if used_retrieval:
        wrong_game_chunks = sum(1 for s in sources if s["game"] != q["game"])
    else:
        wrong_game_chunks = ""

    # Lowercase, and turn a curly apostrophe (’) into a straight one (') before comparing
    answer = result["answer"].lower().replace("’", "'")
    said_idk = 1 if answer.startswith("i don't know") else 0

    return {
        "retrieved": "; ".join(page_label(s) for s in sources),
        "cited_pages": "; ".join(page_label(s) for s in cited_sources),
        "hit_at_5": hit_at_5,
        "wrong_game_chunks": wrong_game_chunks,
        "said_idk": said_idk,
    }

def save_rows(rows):
    """Write every finished row to results.csv (utf-8-sig so Excel shows ’ and !! correctly)."""
    if not rows:
        print("\nNo finished rows to save.")
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8-sig", newline="") as f:
        # Every row has the same keys in the same order, so the first row gives the column names
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {RESULTS_FILE}")


def main():
    parser = argparse.ArgumentParser(description="Run every question through every condition.")
    parser.add_argument("--limit", type=int, help="only run the first N questions (for testing)")
    args = parser.parse_args()

    questions = load_questions()
    if args.limit:
        questions = questions[:args.limit]

    # 1. Build the retrievers ONCE. HybridRetriever already contains a DenseRetriever, so reuse it.
    print("Loading retrievers...")
    hybrid = HybridRetriever()
    dense = hybrid.dense

    # hit@5 compares game names, so a spelling difference would silently score every question 0
    chunk_games = {chunk["game"] for chunk in hybrid.chunks}
    unknown_games = {q["game"] for q in questions} - chunk_games
    if unknown_games:
        raise SystemExit(f"These games in questions.csv don't match any chunk: {unknown_games}. "
                         f"The chunks use: {chunk_games}")

    # 2. Warm-up, not saved: loads the LLM (and runs one search) so loading time isn't counted
    print("Warming up...")
    ask_llm([{"role": "user", "content": "Say OK."}])
    hybrid.search("warm-up")

    # 3. Every condition x every question -> one row each
    rows = []
    failed = []
    try:
        for condition in CONDITIONS:
            for i, q in enumerate(questions, start=1):
                progress = f"[{condition} {i}/{len(questions)}] question {q['id']}"

                # One stuck or broken answer (e.g. a timeout) shouldn't stop the whole run
                try:
                    result = run_one(q, condition, dense, hybrid)
                except Exception as error:
                    print(f"{progress}: FAILED ({error})")
                    failed.append(f"{condition} / question {q['id']}")
                    continue

                scores = score(q, result)
                rows.append({
                    "id": q["id"],
                    "game": q["game"],
                    "type": q["type"],
                    "phrasing": q["phrasing"],
                    "condition": condition,
                    "question": q["question"],
                    "reference_answer": q["answer"],
                    "source_pages": q["source_pages"],
                    "ai_answer": result["answer"],
                    "retrieved": scores["retrieved"],
                    "cited_pages": scores["cited_pages"],
                    "hit_at_5": scores["hit_at_5"],
                    "wrong_game_chunks": scores["wrong_game_chunks"],
                    "said_idk": scores["said_idk"],
                    "retrieval_seconds": result["retrieval_seconds"],
                    "generation_seconds": result["generation_seconds"],
                    "total_seconds": result["total_seconds"],
                    "correctness": "",          # you fill in: 1 / 0.5 / 0
                    "evidence_supported": "",   # you fill in: yes / no
                })

                print(f"{progress}: hit@5={scores['hit_at_5']} said_idk={scores['said_idk']} "
                      f"{result['total_seconds']:.1f}s")
    finally:
        # 4. Runs even if the loop crashes or you press Ctrl+C, so finished rows are never lost
        save_rows(rows)
        if failed:
            print(f"{len(failed)} answer(s) failed and were skipped: {', '.join(failed)}")

    print(f"\nSaved {len(rows)} rows to {RESULTS_FILE}")


if __name__ == "__main__":
    main()