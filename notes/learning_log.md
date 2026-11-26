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
**Next:** chunking with overlap.