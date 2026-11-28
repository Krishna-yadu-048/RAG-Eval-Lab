import re


def chunk_fixed(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Split text into windows of `chunk_size` words, each sharing `overlap` words with the previous one."""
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