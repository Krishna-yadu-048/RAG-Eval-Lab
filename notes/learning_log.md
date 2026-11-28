# Learning log

## 2026-11-26 — Day 1: setup + data
**Did:** set up uv project on Windows, loader for rag-mini-wikipedia, explored the data.
**Learned:**
- uv init creates pyproject + .python-version + git repo; uv.lock pins exact versions
- passages are ~N words median, so chunking will/won't split most of them
- X% of answers are yes/no → exact match will be misleading; need semantic/LLM metrics
- `python -m` vs running a file changes sys.path
**Surprised by / confused about:**
- ...
## 2026-11-28 — Day 2: chunking
**Did:** fixed-size + sentence chunkers, chunk_documents, 17 pytest tests, chunk stats on rag-mini-wikipedia.

**Learned:**
- step = chunk_size - overlap; consecutive chunks share exactly `overlap` words
- removing the `break` created duplicate tail chunks (e.g. a lone "w9" chunk). It was caught by
  test_overlap_hand_computed and test_consecutive_chunks_share_exactly_overlap_words[5-2] and [7-3].
  test_no_words_lost did NOT catch it: duplicates don't lose words, they add extra ones.
  → a test only catches the failure it was written for; "no words lost" ≠ "no duplicates"
- words ≠ tokens (~1.3 tokens/word); embedding models silently truncate long inputs
  (all-MiniLM-L6-v2 ≈ 256 tokens ≈ 190 words, to confirm on Day 3)
- passages are short: at size 256, 3222 chunks ≈ 1.01 per doc and mean 61.9 words,
  so the average passage is ~62 words and only 0.7% of passages exceed 256 words
- at size 128, only 11.9% of passages are split → chunk-size experiments above 128 will show
  almost no effect on this corpus; the interesting range is 32–128
- fixed vs sentence give nearly identical numbers at 128 and 256 (3614 vs 3615 chunks), so the
  strategy only matters when chunks are small enough to cut most passages
- sentence chunker at size 32/64 has max_words = 100: at least one ~100-word sentence was kept
  whole, at 3x the limit (the "never cut a sentence" trade-off)

**Chunk stats:**
| strategy | size | overlap | n_chunks | chunks/doc | % docs split | mean words | max words |
|---|---|---|---|---|---|---|---|
| fixed | 32 | 4 | 8405 | 2.63 | 60.4 | 26.1 | 32 |
| fixed | 64 | 8 | 5114 | 1.60 | 39.8 | 41.9 | 64 |
| fixed | 128 | 16 | 3614 | 1.13 | 11.9 | 56.8 | 128 |
| fixed | 256 | 32 | 3222 | 1.01 | 0.7 | 61.9 | 256 |
| sentence | 32 | 0 | 8391 | 2.62 | 57.9 | 23.7 | 100 |
| sentence | 64 | 0 | 5233 | 1.64 | 39.5 | 38.0 | 100 |
| sentence | 128 | 0 | 3615 | 1.13 | 11.9 | 55.0 | 128 |
| sentence | 256 | 0 | 3222 | 1.01 | 0.7 | 61.7 | 256 |

**Baseline choice:** fixed, size 128, overlap 16, because:
- ~88% of passages stay whole (1 passage = 1 chunk), so most retrieved chunks have full context
- max 128 words ≈ 166 tokens, safely under MiniLM's 256-token limit (size 256 could get truncated)
- only 1.13 chunks/doc, so embedding is cheap and few chunks per document need deduplicating

**Open question for Phase 6:** chunk-size effects will be weak here because passages are short.
To make the chunking experiment meaningful, try sizes 32/64/128, or merge passages into longer
documents.

**Next:** embeddings + NumPy cosine search.