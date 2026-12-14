Here's a notes.md covering everything so far. Paste it into a new file at the top level of your project, then commit it ("Add project notes").

markdown
# Project Notes: TCG Rules RAG (CECS 456)

## Project
- Project 5 (Retrieval-Augmented Generation), working individually
- Goal: answer rules questions for three trading card games from their official
  rules documents, citing the game, document, and page used
- Main question: does retrieval help more when the AI knows less about a game?
  (One Piece is several years old, Riftbound launched late 2025, Azuki mid-2026)
- Designs:
  - Baseline: no retrieval (the model answers from its own knowledge)
  - Design A: dense retrieval (embeddings, search by meaning)
  - Design B: hybrid retrieval (BM25 keyword search + embeddings), same chunking
- Repo: https://github.com/Arbean27/tcg-rules-rag

## Corpus
| Document | Version | Pages | Words |
|---|---|---|---|
| One Piece Card Game: Comprehensive Rules | v1.2.1 (2026-08-28) | 28 | 10,469 |
| Riftbound: Core Rules | RUP5 (last updated 2026-10-09) | 142 | 63,096 |
| Azuki TCG: Game Rules (pages 1-23) | none; downloaded 2026-12-11 | 23 | 4,901 |
| **Total** | | **193** | **78,466** |

- Riftbound is about 80% of the words, so it will have far more chunks.
  Search may lean toward Riftbound results. Watch for this on mix-up questions.
- Download links are in data/sources.csv. PDFs are not in the repo (copyright).

## Environment
- Windows, 32 GB RAM
- Anaconda environment `tcg-rag`, Python 3.12.16
- pypdf 7.3.1
- Planned: Ollama with llama3.1:8b for answers

## Step 1: Loading PDFs (src/load_pdfs.py)
Decisions:
- Extract text page by page with pypdf. Every page keeps its game, document,
  and page number so answers can cite exact sources.
- Cleaning: re-join words split across lines with a hyphen; remove runs of
  4+ dots (table-of-contents dot leaders); collapse extra spaces and newlines.
- Skip pages with fewer than 20 words (none were skipped).
- One Piece page 1: kept. It has the table of contents, but section 1 of the
  rules also starts on that page.
- Riftbound: no table of contents; all 142 pages kept.
- Azuki: kept pages 1-23 only. Pages 24-33 are "Specific Card Rulings" about
  individual cards, which is outside the project's scope. Page 23 is kept
  because it contains the Hand Size rule.
- Riftbound patch notes (5 PDFs) left out: they contain old and new versions
  of rules plus card errata, which could confuse retrieval.

Observations / limitations:
- Extraction quality is good: no mixed-up columns or merged words.
- Azuki shows some keywords as icons, which are lost as text
  (e.g. page 8: "if you play an entity with , or if..."). Avoid test
  questions on those sentences.
- Azuki's rules have no version number, so the download date is recorded.
- All three rules documents are updated often; results apply to the
  versions above.

## Step 2: Chunking (src/chunk.py)
Settings:
- 150 words per chunk, 30 words of overlap: each new chunk starts 120 words
  after the previous one, so a rule cut at a boundary still appears whole
  in at least one chunk
- Chunks never cross page boundaries, so every chunk has one exact page
  for citations
- The last chunk on a page stops at the end of the page (no tiny leftover
  chunks)
- Each chunk stores two texts:
  - text: what the AI reads when answering
  - search_text: "<game> <document>: <text>", what search compares against.
    Many rules never name their game, so adding the name helps search
    pick the right one.

Results:
| Game | Chunks |
|---|---|
| One Piece Card Game | 93 |
| Riftbound | 563 |
| Azuki TCG | 47 |
| **Total** | **703** |

- Riftbound has about 80% of all chunks (563 of 703), so search sees far
  more Riftbound candidates than anything else.

Experiment ideas for later:
- Chunk size 100 vs 250: smaller is more focused but may cut rules apart;
  larger gives more context but more unrelated text
- Game-name header in search_text on vs off: effect on mix-up questions

## Step 3a: Embeddings (src/build_index.py)
- Model: BAAI/bge-small-en-v1.5 (384 numbers per chunk), normalized to length 1
- Embedded search_text for all 703 chunks in about 20 seconds on CPU
- Saved embeddings.npy (shape 703 x 384) and index_info.json
- Note: similarity scores bunch up in a high range (an unrelated sentence
  still scored 0.60 in testing), so ranking matters, not a fixed cutoff

## Step 3b: Dense retrieval, Design A (src/retrieve.py)
How it works:
- Loads chunks.jsonl, embeddings.npy and index_info.json, and checks all three
  agree on the chunk count (catches re-chunking without rebuilding the index)
- Embeds the question with the BGE query prefix
  "Represent this sentence for searching relevant passages: "
  (chunks are embedded without it; BGE was trained this way)
- Score = dot product of question and chunk vectors (= cosine similarity);
  returns the top 5
- DenseRetriever class: loads the model once (slow), then searches many
  times (fast). answer.py and the evaluation will reuse it.
- Command line: pass one question, or run with no question for an
  interactive mode

First test (4 questions): 3 of 4 found the answer at rank #1, 1 miss
| Question | Answer location | Result |
|---|---|---|
| How many DON!! cards are in the DON!! deck? | One Piece p12 | Miss (top 5 were pages 5, 7, 8, 14, 9) |
| What is the maximum hand size in Azuki? | Azuki p23 | #1 |
| How many runes do you channel each turn in Riftbound? | Riftbound rule 431.4.a, p89 | #1 |
| How many points do you need to win? | Riftbound rule 194.3, p32 | #1 |

Observations:
- The DON!! miss: the rule says "a 10-card DON!! deck", but almost every
  One Piece chunk mentions DON!! cards, so scores were close (0.713-0.744)
  and the chunk with the number didn't stand out. Good candidate to test
  with Design B (keyword matching).
- Top scores are often close together, so the answer isn't always ranked
  first. Measure hit@5 (is the answer's page in the top 5?) separately
  from whether the AI's answer is correct. That shows whether a wrong
  answer came from search or from the AI.
- Azuki hand size is a trick question: the answer is "no maximum", but
  result #3 says IKZ cards go "up to a maximum of 10". Watch whether the
  AI wrongly answers 10.
- Riftbound runes: in some modes the second player channels an extra rune
  on their first turn. A complete answer should mention this.
- "How many points to win?" went straight to Riftbound because only
  Riftbound scores with points. It isn't a real mix-up question. Real
  mix-up questions should use ideas all three games share (winning,
  drawing from an empty deck).

## Step 4: Answering (src/answer.py)
- Llama 3.1 8B via Ollama; temperature 0, seed 42, context 4096 tokens
- RAG prompt: answer ONLY from the numbered excerpts, cite like [2], use only
  excerpts from the game asked about, otherwise reply exactly "I don't know."
- Baseline prompt: answer from own knowledge, "I don't know." if unsure.
  Both prompts allow "I don't know", so the comparison is fair.
- First call after starting Ollama took ~26 s (model loading); later calls
  under 1 s. The evaluation needs a warm-up question that isn't timed.

First test: RAG 3/4 correct with citations; baseline 0/4 (all "I don't know")
- DON!! deck: RAG said "I don't know" because search missed page 12. An
  honest failure caused by search, not the AI.
- Azuki hand size: RAG correct, not fooled by the IKZ "maximum of 10".
- Riftbound runes: RAG cited page 38 (rule 315.3.b.1), a second correct
  location besides page 89. Test questions need multiple allowed sources.
- Points: cited [1] (correct) and [3] (probably doesn't contain it).

Grading rules:
- Correctness: 1 = core answer right; 0.5 = partly right or missing an
  important condition; 0 = wrong, or "I don't know" on an answerable question
- Evidence supported = at least one cited excerpt contains the answer
- Unanswerable questions: correct if the answer is "I don't know"
- hit@5 = any of the question's source pages appears in the top 5

  ## Experiment: baseline without the "I don't know" instruction (--no-idk)
- DON!! deck: "60 cards" (wrong, real answer 10)
- Azuki hand size: said it doesn't recognize Azuki (honest)
- Riftbound runes: "2" (correct, but likely a guess: Riftbound is newer
  than Llama 3.1's training data)
- Points to win: "Typically, 20 points" (wrong, real answer 8)
Takeaway: without the instruction the model invents confident wrong
numbers; a correct answer without a source can't be trusted either.
Decision: include baseline-no-idk as a 4th condition in the evaluation.


## Step 5: Design B, hybrid search (src/retrieve.py)
How it works:
- BM25 keyword search (rank-bm25, BM25Okapi) over the same search_text as
  Design A, tokenized as lowercase letters/numbers
  ("DON!! deck" -> ["don", "deck"])
- BM25 scores a chunk by the question words it contains: rare words count
  more (IDF), repeats help with diminishing returns, long chunks get a
  small penalty. It only matches exact words ("card" and "cards" differ).
- Combined with dense search by Reciprocal Rank Fusion (RRF):
  score = 1/(60 + dense rank) + 1/(60 + BM25 rank).
  Ranks are combined instead of raw scores because the two use different
  scales (dense ~0.6-0.9, BM25 0 to 20+). A chunk ranked well by both
  methods beats one only a single method likes.
- DenseRetriever.all_scores() added so hybrid can rank every chunk;
  HybridRetriever reuses DenseRetriever instead of copying it
- Ties in ranking use a stable sort, so results are reproducible
- Both retrieve.py and answer.py take --design dense|hybrid

First test vs Design A (4 questions): same hit@5 (3 of 4), not better
| Question | Answer rank, A (dense) | Answer rank, B (hybrid) |
|---|---|---|
| DON!! deck size (p12) | not in top 5 | not in top 5 |
| Azuki hand size (p23) | #1 | #1 |
| Riftbound runes (p89, p38) | #1 | #1 |
| Points to win (p32, rule 194.3) | #1 | #4 |

Observations:
- DON!! deck: still missed. The rule says "a 10-card DON!! deck"; the
  question says "cards" (a different word to BM25) and has no "10", and
  "don"/"deck" appear in many One Piece chunks, so they carry little
  weight. Hard for both designs: the question's wording doesn't overlap
  with the rule's wording.
- Points to win: BM25 favored chunks that repeat "points"/"win"
  (page 90 Burn Out; page 113, 2v2 mode with Victory Score 11), pushing
  the answer chunk from #1 to #4.
- Even so, the hybrid RAG answer was "8 points [4]": correct, citing only
  the right chunk, and ignoring the 2v2 distractor. Design A's answer
  cited [1][3], where [3] didn't contain the answer. B ranked the answer
  lower but gave a more precise citation.
- With 5 excerpts, whether the answer is in the top 5 mattered more than
  its exact rank, which supports hit@5 as the search metric.
- Keyword search helps when a question uses the rules' exact terms
  ("Victory Score", "IKZ", "Channel Phase"), not everyday phrasing. The
  test set should mix player-style and rule-term questions so the
  comparison is fair to both designs.

Optional experiment: simple stemming in tokenize (drop a trailing "s"
from longer words, so "cards" -> "card") to see if BM25 finds page 12.

- 2026-12-12: step 5 done; hybrid search (BM25 + dense, RRF) working,
  same hit@5 as dense on the first 4 questions

- BM25 uses exact word matching without stemming, so card/cards don't
  match. Stemming was considered and skipped for time; it could improve
  keyword retrieval.


## Step 6: Evaluation (src/evaluate.py)
How it works:
- Runs every question in data/questions.csv through 4 conditions:
  baseline, baseline-no-idk, dense (Design A), hybrid (Design B)
- Builds the retrievers once (HybridRetriever reuses its DenseRetriever)
  and sends one untimed warm-up question so model loading isn't counted
- Scores automatically: hit@5 (a retrieved chunk is from the question's
  game AND one of its source pages), wrong_game_chunks (top-5 chunks from
  another game), said_idk (answer starts with "I don't know"), timings
- Leaves correctness (1 / 0.5 / 0) and evidence_supported (yes/no) empty
  for manual grading
- Saves to results/results.csv; finished rows are saved even if the run
  crashes or is stopped, and a failed answer is skipped and listed
- Answers capped at 300 tokens (num_predict) and 120 s each, after one
  answer ran away and froze the first test run

Test run (first 3 questions x 4 conditions = 12 rows), 2026-12-13:
1. The freeze was a runaway answer. Hybrid, question 3 (DON!! for costs
   and power) produced a very long answer that stopped mid-word
   ("...for each DON") at the 300-token cap, even though the prompt asks
   for 1-3 sentences. The answer itself was correct. Example of the model
   not following length instructions.
2. Even the cautious baseline invented an answer. Question 1: "You start
   with 8 Life cards" (wrong; it depends on the Leader's Life value, which
   both RAG designs answered correctly). The "I don't know" instruction
   doesn't fully stop made-up answers.
3. RAG answers can be correct but incomplete. "What does my Leader do?":
   both designs only said the Leader can attack (1 of 4 points in the
   reference answer), even though search found the right pages
   (hit@5 = 1). Search succeeded but the answer was partial, which the
   hit@5 vs correctness comparison will show.

   - 2026-12-13: test questions finalized (36) and verified; evaluation
  script working (12-row test run)