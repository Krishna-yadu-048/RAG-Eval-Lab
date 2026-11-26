# Exploring the corpus and questions in dataset, to inform chunking choices.

import pandas as pd

from src.load_data import load_wiki_data, load_wiki_questions

docs = pd.DataFrame(load_wiki_data())
questions = pd.DataFrame(load_wiki_questions())

docs["total_words"] = docs["text"].str.split().str.len()
questions["answer_words"] = questions["answer"].str.split().str.len()

print("Passage length (words):")
print(docs["total_words"].describe(percentiles=[0.5, 0.9, 0.99]).round(1))

print("\nAnswer length (words):")
print(questions["answer_words"].describe(percentiles=[0.5, 0.9]).round(1))

print("\nMost common answers:")
print(questions["answer"].str.lower().value_counts().head(10))

print("\nDuplicate passages:", docs["text"].duplicated().sum())
print("\nRandom sample of questions:")
print(questions.sample(5, random_state=0)[["question", "answer"]].to_string())