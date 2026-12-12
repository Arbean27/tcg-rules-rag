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