#How many chunks do we get at different sizes, and how many documents actually get split?

import pandas as pd

from src.chunking import chunk_documents
from src.load_data import load_wiki_data

docs = load_wiki_data()
rows = []
for strategy in ["fixed", "sentence"]:
    for size in [32, 64, 128, 256]:
        overlap = size // 8 if strategy == "fixed" else 0      # 12.5% overlap
        chunks = chunk_documents(docs, strategy, chunk_size=size, overlap=overlap)
        df = pd.DataFrame(chunks)
        words = df["text"].str.split().str.len()
        rows.append({
            "strategy": strategy,
            "size": size,
            "overlap": overlap,
            "n_chunks": len(df),
            "chunks_per_doc": round(len(df) / len(docs), 2),
            "pct_docs_split": round(100 * (df.groupby("doc_id").size() > 1).mean(), 1),
            "mean_words": round(words.mean(), 1),
            "max_words": int(words.max()),
        })

print(pd.DataFrame(rows).to_string(index=False))