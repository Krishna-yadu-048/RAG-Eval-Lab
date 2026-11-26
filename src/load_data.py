# Load datasets in a common format: {documents & questions}

from datasets import load_dataset

wiki_data = "rag-datasets/rag-mini-wikipedia"


def load_wiki_data() -> list[dict]:
    ds = load_dataset(wiki_data, "text-corpus", split = "passages")
    doc = []
    for row in ds:
        text = row["passage"].strip()
        if not text:
            continue
        doc.append({"doc_id":f"p{row["id"]}","text":text})
    return doc


def load_wiki_questions() -> list[dict]:
    ds = load_dataset(wiki_data, "question-answer", split = "test")
    return [
        {"q_id":f"q{row["id"]}","question":row["question"], "answer":row["answer"]} for row in ds
    ]


if __name__ == "__main__":
    docs = load_wiki_data()
    qs = load_wiki_questions()
    print(f"{len(docs)} documents, {len(qs)} questions")
    print(docs[0])
    print(qs[0])