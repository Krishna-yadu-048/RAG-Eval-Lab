from datasets import load_dataset

p = load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus")
q = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer")
print(p)
print(q)
print(p["passages"][0])
print(q["test"][0])