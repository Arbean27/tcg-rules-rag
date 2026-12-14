import argparse
import re
import time

import ollama
from retrieve import DenseRetriever, HybridRetriever

LLM_MODEL = "llama3.1:8b"
TOP_K = 5
LLM_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 300}

# Give up on a single answer after 2 minutes instead of waiting forever
client = ollama.Client(timeout=120)

RAG_SYSTEM_PROMPT = (
    "You answer questions about trading card game rules using ONLY the numbered excerpts provided. "
    "Each excerpt is labeled with its game; only use excerpts from the game the question asks about. "
    "After each fact, cite the excerpt it came from with its number in square brackets, like [2]. "
    "Cite excerpts one at a time, like [1][3], not [1, 3]. "
    "If the excerpts do not contain the answer, reply exactly: I don't know. "
    "Do not use outside knowledge."
)

BASELINE_SYSTEM_PROMPT = (
    "You answer questions about trading card game rules from your own knowledge. "
    "Keep the answer short. "
    "If you are not sure of the answer, reply exactly: I don't know."
)

#Testing if the bot answers wrongly
BASELINE_NO_IDK_SYSTEM_PROMPT = (
    "You answer questions about trading card game rules from your own knowledge. "
    "Keep the answer short."
)


def build_rag_messages(question, results):
    excerpts = []
    for number, (score, chunk) in enumerate(results, start=1):
        label = f"[{number}] {chunk['game']} - {chunk['document']}, page {chunk['page']}"
        excerpts.append(f"{label}\n{chunk['text']}")

    user_content = "Excerpts:\n\n" + "\n\n".join(excerpts) + f"\n\nQuestion: {question}"
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

def build_baseline_messages(question, allow_idk=True):
    system_prompt = BASELINE_SYSTEM_PROMPT if allow_idk else BASELINE_NO_IDK_SYSTEM_PROMPT
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question}"},
    ]

def ask_llm(messages):
    start = time.perf_counter()
    response = client.chat(model=LLM_MODEL, messages=messages, options=LLM_OPTIONS)
    seconds = time.perf_counter() - start
    return response["message"]["content"].strip(),seconds

def parse_citations(answer):
    numbers = set()
    for inside in re.findall(r"\[([\d,\s]+)\]", answer):
        for n in re.findall(r"\d+", inside):
            numbers.add(int(n))
    return sorted(numbers)

def answer_question(question, retriever=None, k=TOP_K, allow_idk=True):
    """Answer one question. retriever=None means the baseline (no excerpts).
    allow_idk only changes the baseline; the RAG prompt always allows "I don't know"."""
    if retriever is None:
        design = "baseline" if allow_idk else "baseline-no-idk"
        results = []
        retrieval_seconds = 0.0
        messages = build_baseline_messages(question, allow_idk)
    else:
        design = type(retriever).__name__  # "DenseRetriever" now; a Design B class gets its own name
        start = time.perf_counter()
        results = retriever.search(question, k=k)
        retrieval_seconds = time.perf_counter() - start
        messages = build_rag_messages(question, results)

    answer, generation_seconds = ask_llm(messages)

    sources = [
        {
            "rank": rank,
            "game": chunk["game"],
            "document": chunk["document"],
            "page": chunk["page"],
            "score": round(score, 4),
        }
        for rank, (score, chunk) in enumerate(results, start=1)
    ]

    return {
        "question": question,
        "design": design,
        "answer": answer,
        "sources": sources,
        "cited": parse_citations(answer) if results else [],  # baseline has nothing to cite
        "retrieval_seconds": round(retrieval_seconds, 3),
        "generation_seconds": round(generation_seconds, 3),
        "total_seconds": round(retrieval_seconds + generation_seconds, 3),
    }

def main():
    parser = argparse.ArgumentParser(description="Answer a TCG rules question with the local LLM.")
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument("--no-retrieval", action="store_true",
                        help="baseline: ask the LLM without any rule excerpts")
    parser.add_argument("--no-idk", action="store_true",
                        help="baseline only: remove the 'I don't know' instruction")
    parser.add_argument("--design", choices=["dense", "hybrid"], default="dense",
                        help="which retriever to use (not used with --no-retrieval)")
    args = parser.parse_args()  # "--no-retrieval" becomes args.no_retrieval, "--no-idk" args.no_idk

    # --no-idk only has a meaning for the baseline, so refuse it with retrieval instead of ignoring it
    if args.no_idk and not args.no_retrieval:
        parser.error("--no-idk only works together with --no-retrieval")

    if args.no_retrieval:
        retriever = None
    elif args.design == "dense":
        retriever = DenseRetriever()
    else:
        retriever = HybridRetriever()
    result = answer_question(args.question, retriever, allow_idk=not args.no_idk)

    print(f"Design: {result['design']}")
    print(f"Question: {result['question']}\n")
    print(result["answer"])

    if result["sources"]:
        print("\nExcerpts given to the model (* = cited in the answer):")
        for source in result["sources"]:
            mark = "*" if source["rank"] in result["cited"] else " "
            print(f"  {mark} [{source['rank']}] {source['game']} - {source['document']}, "
                  f"page {source['page']}  (score {source['score']:.4f})")

    print(f"\nTime: retrieval {result['retrieval_seconds']:.2f}s"
          f" + generation {result['generation_seconds']:.2f}s"
          f" = {result['total_seconds']:.2f}s")


if __name__ == "__main__":
    main()