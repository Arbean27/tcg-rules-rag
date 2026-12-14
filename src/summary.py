import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw straight to a file, no window pops up
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
GRADED_CSV = RESULTS_DIR / "results_graded.csv"

CONDITIONS = ["baseline", "baseline-no-idk", "dense", "hybrid"]
RAG_CONDITIONS = {"dense", "hybrid"}
GAMES = ["One Piece Card Game", "Riftbound", "Azuki TCG"]
TYPES = ["standard", "mixup"]
PHRASINGS = ["rules", "player"]

# said_idk only catches the exact phrase "I don't know."
# This also catches declines in other words ("I don't have information...", "I couldn't find any information...")
DECLINE_RE = re.compile(
    r"^(i don.t know|i don.t have (any )?information|i couldn.t find any information)",
    re.IGNORECASE,
)


def load_rows(path):
    """Return the CSV as a list of dicts (one per row)."""
    # utf-8-sig skips the BOM that Excel puts at the start of a CSV it saves
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mean(values):
    """Average of an iterable of numbers; None if it's empty.

    Works for True/False too: True counts as 1, False as 0,
    so mean(r["evidence_supported"] == "yes" for r in rows) is a rate.
    """
    values = list(values)  # a generator can only be read once, and has no len()
    if not values:
        return None
    return sum(values) / len(values)


def yes_no(row):
    """evidence_supported as "yes", "no", or something else ("", "n/a").

    Strips spaces and lowercases, so "Yes " typed in Excel still counts as "yes".
    """
    return row["evidence_supported"].strip().lower()


def declined(row):
    """True if the AI declined to answer, in any wording."""
    if row["said_idk"].strip() == "1":
        return True
    return bool(DECLINE_RE.match(row["ai_answer"].strip()))


def condition_table(rows):
    """Table 1: one dict per condition with every measure."""
    table = []
    for condition in CONDITIONS:
        mine = [r for r in rows if r["condition"] == condition]
        answerable = [r for r in mine if r["type"] != "unanswerable"]
        unanswerable = [r for r in mine if r["type"] == "unanswerable"]
        mixup = [r for r in mine if r["type"] == "mixup"]
        judged = [r for r in mine if yes_no(r) in ("yes", "no")]  # skips blanks and "n/a"
        is_rag = condition in RAG_CONDITIONS

        # `X if is_rag else None` never runs X for baselines, so thei blank
        # hit_at_5 / wrong_game_chunks / retrieval cells are never conrverted
        table.append({
            "condition": condition,
            # Remember: every CSV value is a string, so convert with float() or int()
            "correctness": mean(float(r["correctness"]) for r in answerable),
            "hit_at_5": mean(int(r["hit_at_5"]) for r in answerable) if is_rag else None,
            "evidence_supported": mean(yes_no(r) == "yes" for r in judged),
            "declined_answerable": mean(declined(r) for r in answerable),
            "unanswerable_handled": mean(float(r["correctness"]) for r in unanswerable),
            "wrong_game_per_mixup": mean(int(r["wrong_game_chunks"]) for r in mixup) if is_rag else None,
            "wrong_game_per_unanswerable": (
                mean(int(r["wrong_game_chunks"]) for r in unanswerable) if is_rag else None
            ),
            "retrieval_s": mean(float(r["retrieval_seconds"]) for r in mine) if is_rag else None,
            "generation_s": mean(float(r["generation_seconds"]) for r in mine),
            "total_s": mean(float(r["total_seconds"]) for r in mine),
        })
    return table


def correctness_by(rows, column, values):
    """Tables 2-4: mean correctness on answerable rows, split by one column.

    Example: correctness_by(rows, "game", GAMES) gives one dict per condition like
    {"condition": "dense", "One Piece Card Game": 0.55, "Riftbound": 0.65, "Azuki TCG": 0.65}
    """
    table = []
    for condition in CONDITIONS:
        row = {"condition": condition}
        for value in values:
            row[value] = mean(
                float(r["correctness"])
                for r in rows
                if r["condition"] == condition
                and r["type"] != "unanswerable"
                and r[column] == value
            )
        table.append(row)
    return table


def fmt(value):
    """How a value looks in the saved CSV and the printed table."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def save_table(table, path):
    """Write a list of dicts to CSV, formatting every value with fmt()."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow({key: fmt(value) for key, value in row.items()})


def print_table(table, title):
    """Print a table as Markdown, ready to paste into notes.md or the report."""
    print(f"\n{title}")
    headers = list(table[0].keys())
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for row in table:
        print("| " + " | ".join(fmt(row[h]) for h in headers) + " |")


def plot_correctness_by_type(type_table, rows, path):
    """Figure 1: grouped bars, standard vs mix-up, for each condition."""
    labels = ["Baseline", "Baseline\n(no IDK instruction)", "Dense RAG", "Hybrid RAG"]
    colors = {"standard": "#257de0", "mixup": "#f47230"}  # blue / orange, colorblind-safe pair
    n_questions = {t: len({r["id"] for r in rows if r["type"] == t}) for t in TYPES}
    names = {"standard": f"Standard ({n_questions['standard']} questions)",
             "mixup": f"Mix-up ({n_questions['mixup']} questions)"}

    fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=200)  # 6.5 in = page width with 1-inch margins
    width = 0.34
    for i, qtype in enumerate(TYPES):
        # Shift the two bars of each group left and right of the group's center
        xs = [c + (i - 0.5) * width for c in range(len(CONDITIONS))]
        # One height per condition, in CONDITIONS order (type_table rows are in that order)
        heights = [row[qtype] for row in type_table]
        ax.bar(xs, heights, width=width, color=colors[qtype], label=names[qtype],
               edgecolor="white", linewidth=1.5, zorder=3)

    # Styling: light gridlines behind the bars, gray axis text, no box around the plot
    ax.set_xticks(range(len(CONDITIONS)), labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean correctness", color="#666666")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#666666", length=0)
    for tick in ax.get_xticklabels():
        tick.set_color("#191919")
    # Legend above the plot in one row, so it can't cover a tall bar
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              labelcolor="#191919")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    rows = load_rows(GRADED_CSV)

    # Stop early if grading isn't finished
    ungraded = [(r["id"], r["condition"]) for r in rows if not r["correctness"].strip()]
    if len(rows) != 144 or ungraded:
        raise SystemExit(f"Expected 144 graded rows; got {len(rows)} rows, ungraded: {ungraded}")

    tables = {
        "summary_by_condition": ("Table 1. Results by condition", condition_table(rows)),
        "summary_by_game": ("Table 2. Correctness by game (answerable)", correctness_by(rows, "game", GAMES)),
        "summary_by_type": ("Table 3. Correctness by question type", correctness_by(rows, "type", TYPES)),
        "summary_by_phrasing": ("Table 4. Correctness by phrasing", correctness_by(rows, "phrasing", PHRASINGS)),
    }
    for name, (title, table) in tables.items():
        save_table(table, RESULTS_DIR / f"{name}.csv")
        print_table(table, title)

    figure = RESULTS_DIR / "correctness_by_type.png"
    plot_correctness_by_type(tables["summary_by_type"][1], rows, figure)
    print(f"\nSaved tables and {figure}")


if __name__ == "__main__":
    main()