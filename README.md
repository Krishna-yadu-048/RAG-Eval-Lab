# RAG Eval Lab

**Learning how to build, measure and improve a Retrieval-Augmented Generation (RAG) system, from scratch.**

> 🚧 Work in progress: **Phase 1 of 7** (baseline RAG). I'm writing this README as I go, so it describes only what I've actually built and measured so far.

---

## Why I'm building this

I've used RAG frameworks before, but I couldn't confidently answer a simple question: *is this RAG system actually good, and how would I know if a change made it better?*

So in this project I'm building a small RAG pipeline **without frameworks** (so I see every step), then:
1. implementing the standard **retrieval metrics** myself (Hit@k, Precision@k, Recall@k, MRR, MAP, nDCG@k) and testing them against hand-worked examples,
2. evaluating **answer quality** (exact match, token F1, semantic similarity, LLM-as-judge for faithfulness and correctness), including checking whether the LLM judge itself can be trusted,
3. running **experiments** (chunking, embedding models, hybrid search, reranking) and keeping only the changes the numbers support,
4. wrapping it in a small **Streamlit app** to change parameters and compare runs visually.

---

## Progress

| Phase | What | Status |
|---|---|---|
| 1 | Baseline RAG from scratch: load → chunk → embed → retrieve → generate | 🟡 in progress (load ✅, chunk ✅) |
| 2 | Retrieval metrics from scratch + benchmarks (SciFact, NFCorpus) | ⬜ |
| 3 | My own labelled evaluation set | ⬜ |
| 4 | Answer evaluation + validating the LLM judge | ⬜ |
| 5 | Streamlit app + run comparison plots | ⬜ |
| 6 | Experiments to improve retrieval and answers | ⬜ |
| 7 | CI eval regression check, failure analysis, polish | ⬜ |

---

## How RAG works (my mental model)

```
           INDEXING (offline, once)                       QUERYING (per question)
┌──────────┐   ┌────────┐   ┌────────┐   ┌───────┐     ┌──────────┐   ┌──────────┐   ┌─────┐
│ documents│ → │ chunk  │ → │ embed  │ → │ index │ ←── │ question │ → │ retrieve │ → │ LLM │ → answer
└──────────┘   └────────┘   └────────┘   └───────┘     └──────────┘   │  top-k   │   └─────┘
     ✅            ✅            ⬜           ⬜                          └──────────┘      ⬜
                                                                            ⬜
```

- **Load:** every dataset gets converted into the same simple format, `{doc_id, text}` for documents and `{q_id, question, answer}` for questions. The rest of the pipeline never needs to know which dataset it's working with.
- **Chunk:** documents are split into smaller pieces (chunks). RAG retrieves chunks, not whole documents. Every chunk keeps its parent `doc_id`.
- **Embed + index** *(next)*: each chunk becomes a vector; similar meaning → nearby vectors.
- **Retrieve** *(next)*: embed the question, find the top-k most similar chunks.
- **Generate** *(next)*: give the question + retrieved chunks to an LLM and ask it to answer *only* from that context.

Evaluation sits on top: **retrieval metrics** check whether the right chunks came back, and **answer metrics** check whether the final answer is correct and grounded in those chunks.

---

## The data

I'm using [`rag-datasets/rag-mini-wikipedia`](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia): about 3.2K Wikipedia passages and 918 question–answer pairs.

What I found when exploring it (`scripts/explore_data.py`):
- Passages are **short**, about **62 words** on average, and only 0.7% are longer than 256 words.
- <!-- TODO: fill from my explore_data output --> About __% of answers are just "yes" or "no". That matters later: a model that answers *"Yes, Lincoln was the 16th president"* scores 0 on exact match even though it's right. So I'll need semantic and LLM-based answer metrics, not just string matching.
- <!-- TODO --> __ duplicate passages, which could inflate retrieval metrics if not handled.

The dataset has reference answers but **no labels saying which passage answers each question**, so it can't be used for retrieval metrics as-is. In Phase 3 I'll label relevant passages myself for a subset of questions.

---

## Part 1: Chunking

### What I built
`src/chunking.py` has two strategies:
- **Fixed-size with overlap:** windows of `chunk_size` words, where each window repeats the last `overlap` words of the previous one. The window moves forward by `step = chunk_size − overlap`, so a sentence cut at a boundary still appears whole in one of the two chunks.
- **Sentence-based:** packs whole sentences into a chunk until the next sentence would exceed the limit. It never cuts a sentence, so a very long sentence becomes one oversized chunk.

Each chunk gets an ID like `p42#c0`. Splitting on `#` always gives back the document ID. This matters because relevance labels are on **documents**: chunk IDs change whenever I change the chunk size, so they can't be what I label.

### How chunk size affects this corpus

`scripts/chunk_stats.py`, overlap = 12.5% of size for fixed chunks:

| strategy | size (words) | overlap | chunks | chunks / doc | % docs split | mean words | max words |
|---|---|---|---|---|---|---|---|
| fixed | 32 | 4 | 8405 | 2.63 | 60.4 | 26.1 | 32 |
| fixed | 64 | 8 | 5114 | 1.60 | 39.8 | 41.9 | 64 |
| fixed | 128 | 16 | 3614 | 1.13 | 11.9 | 56.8 | 128 |
| fixed | 256 | 32 | 3222 | 1.01 | 0.7 | 61.9 | 256 |
| sentence | 32 | 0 | 8391 | 2.62 | 57.9 | 23.7 | 100 |
| sentence | 64 | 0 | 5233 | 1.64 | 39.5 | 38.0 | 100 |
| sentence | 128 | 0 | 3615 | 1.13 | 11.9 | 55.0 | 128 |
| sentence | 256 | 0 | 3222 | 1.01 | 0.7 | 61.7 | 256 |

What this told me:
- **Above 128 words, chunk size barely matters here.** At 128 only 11.9% of passages get split, and at 256 almost none do. I expected chunk size to be one of the big levers, but on a corpus of short passages it mostly isn't. For later experiments the interesting range is 32–128, or I'd need longer documents.
- **Fixed vs sentence chunking makes almost no difference at 128+** (3614 vs 3615 chunks), because most passages fit in one chunk either way. The strategy only matters once chunks are small enough to cut most passages.
- **The sentence chunker's "never cut a sentence" rule has a cost:** at size 32 and 64, the largest chunk is 100 words, about 3× the limit, because one long sentence was kept whole.
- **Words aren't tokens.** Embedding models count sub-word tokens (roughly 1.3 per English word) and silently cut off anything past their limit. As far as I know, `all-MiniLM-L6-v2` stops at 256 tokens (~190 words), so 256-word chunks could lose their ends. I'll confirm this when I add embeddings.

**Baseline I'm using from here:** fixed-size, **128 words, 16 overlap.** Most passages stay whole, the largest chunk (~166 tokens) fits the embedding model, and there are only 1.13 chunks per document.

### Testing the chunker
`tests/test_chunking.py` has 17 tests. Some check outputs I worked out by hand first. Others check properties that must hold for any input, e.g. *no words are lost* and *consecutive chunks share exactly `overlap` words*.

To check the tests were doing anything, I deleted one line of the chunker on purpose (the `break` that stops the loop once a window reaches the end of the text). That created small duplicate chunks at the end of documents. The overlap tests caught it, but **the "no words lost" test still passed**, because duplicates don't lose words, they add extra ones. A test only catches the failure it was written for.

---

## Mistakes and things I learned the hard way

- **`python scripts\file.py` vs `python -m scripts.file`:** running a file directly puts *that file's folder* on Python's import path, so `from src...` failed. Running it as a module from the repo root fixed it.
- **Nested quotes in f-strings need Python 3.12+:** `f"p{row["id"]}"` worked on my machine but is a `SyntaxError` on Python 3.11, which is what this project pins. Switched to `f"p{row['id']}"`.
- **Keep names consistent across files:** I renamed my loader functions and forgot to update the scripts that import them (`ImportError`).

---

## How to run (so far)

Requires [uv](https://docs.astral.sh/uv/). Commands are for Windows PowerShell; on macOS/Linux, use `/` instead of `\`.

```powershell
git clone https://github.com/<you>/rag-eval-lab.git
cd rag-eval-lab
uv sync                                   # creates .venv and installs pinned versions from uv.lock

uv run python -m src.load_data            # load the corpus and questions, print counts
uv run python -m scripts.explore_data     # passage/answer length stats
uv run python -m scripts.chunk_stats      # chunk statistics at several sizes
uv run pytest -v                          # run tests
```

## Repo structure (so far)

```
rag-eval-lab/
├── src/
│   ├── load_data.py       # datasets → common {doc_id, text} / {q_id, question, answer} format
│   └── chunking.py        # fixed-size + sentence chunkers, chunk_documents()
├── scripts/
│   ├── peek_data.py       # first look at the raw dataset
│   ├── explore_data.py    # corpus statistics
│   └── chunk_stats.py     # chunk-size comparison table
├── tests/
│   └── test_chunking.py
├── notes/
│   └── learning_log.md    # dated notes on what I did, learned and got wrong
├── pyproject.toml
└── uv.lock
```

## Next

Embedding chunks with `sentence-transformers` and writing cosine top-k search by hand in NumPy, then generating answers with a local LLM through Ollama.