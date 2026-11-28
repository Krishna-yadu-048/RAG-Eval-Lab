import pytest

from src.chunking import chunk_fixed

from src.chunking import chunk_sentences, chunk_documents

TEXT = "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9"


def test_no_overlap_hand_computed():
    assert chunk_fixed(TEXT, 4, 0) == ["w0 w1 w2 w3", "w4 w5 w6 w7", "w8 w9"]


def test_overlap_hand_computed():
    assert chunk_fixed(TEXT, 4, 2) == [
        "w0 w1 w2 w3",
        "w2 w3 w4 w5",
        "w4 w5 w6 w7",
        "w6 w7 w8 w9",
    ]


def test_short_text_is_one_chunk():
    assert chunk_fixed("just three words", 10, 2) == ["just three words"]


def test_empty_text_gives_no_chunks():
    assert chunk_fixed("   ", 10) == []


@pytest.mark.parametrize("overlap", [10, 11, -1])
def test_invalid_overlap_raises(overlap):
    with pytest.raises(ValueError):
        chunk_fixed(TEXT, 10, overlap)


@pytest.mark.parametrize("size,overlap", [(3, 0), (3, 1), (5, 2), (7, 3)])
def test_no_words_lost(size, overlap):
    """Rebuilding the text from the chunks (minus overlaps) gives back the original words."""
    chunks = [c.split() for c in chunk_fixed(TEXT, size, overlap)]
    rebuilt = chunks[0] + [w for c in chunks[1:] for w in c[overlap:]]
    assert rebuilt == TEXT.split()


@pytest.mark.parametrize("size,overlap", [(3, 1), (5, 2), (7, 3)])
def test_consecutive_chunks_share_exactly_overlap_words(size, overlap):
    chunks = [c.split() for c in chunk_fixed(TEXT, size, overlap)]
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev[-overlap:] == nxt[:overlap]


def test_sentences_are_packed_up_to_limit():
    text = "One two three. Four five. Six seven eight nine."
    assert chunk_sentences(text, 5) == ["One two three. Four five.", "Six seven eight nine."]

def test_long_sentence_is_kept_whole():
    text = "This sentence has exactly seven words here. Short one."
    assert chunk_sentences(text, 3) == ["This sentence has exactly seven words here.", "Short one."]

def test_sentence_chunker_empty_text():
    assert chunk_sentences("", 10) == []


def test_chunk_documents_keeps_doc_id_and_unique_ids():
    docs = [{"doc_id": "p1", "text": TEXT}, {"doc_id": "p2", "text": "short doc"}]
    chunks = chunk_documents(docs, "fixed", chunk_size=4, overlap=2)

    assert {c["doc_id"] for c in chunks} == {"p1", "p2"}
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)          # IDs are unique
    assert all(c["chunk_id"].split("#")[0] == c["doc_id"] for c in chunks)


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        chunk_documents([{"doc_id": "p1", "text": TEXT}], strategy="magic")