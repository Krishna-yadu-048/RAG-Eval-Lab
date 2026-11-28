import re


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")   # split on whitespace that follows . ! or ?


def chunk_fixed(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    #Split text into windows of `chunk_size` words, each sharing `overlap` words with the previous one.
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):   # this window reached the end, so stop
            break
    return chunks



def chunk_sentences(text: str, max_words: int) -> list[str]:
    #Greedily pack whole sentences into chunks of at most `max_words` words.
    if max_words <= 0:
        raise ValueError("max_words must be positive")

    sentences = [s for s in _SENTENCE_END.split(text.strip()) if s]
    chunks, current, n_words = [], [], 0
    for sentence in sentences:
        length = len(sentence.split())
        if current and n_words + length > max_words:
            chunks.append(" ".join(current))
            current, n_words = [], 0
        current.append(sentence)
        n_words += length
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(
    docs: list[dict], strategy: str = "fixed", chunk_size: int = 128, overlap: int = 0
) -> list[dict]:
    # Chunk every document. Each chunk keeps its parent doc-id.
    chunks = []
    for doc in docs:
        if strategy == "fixed":
            pieces = chunk_fixed(doc["text"], chunk_size, overlap)
        elif strategy == "sentence":
            pieces = chunk_sentences(doc["text"], chunk_size)   # overlap is ignored here
        else:
            raise ValueError(f"unknown chunking strategy: {strategy!r}")

        for i, piece in enumerate(pieces):
            chunks.append({"chunk_id": f"{doc['doc_id']}#c{i}", "doc_id": doc["doc_id"], "text": piece})
    return chunks