"""Split documents into overlapping, sentence-aligned chunks."""

import re
from dataclasses import dataclass

SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in SENTENCE_END.split(text) if s]


def chunk_text(text: str, source: str, max_words: int = 120, overlap_sentences: int = 1) -> list[Chunk]:
    """Group sentences into chunks of at most ``max_words`` words.

    The last ``overlap_sentences`` sentences of a chunk are repeated at the start of the
    next one, so that an answer spanning a boundary is still retrievable.
    """
    sentences = split_sentences(text)
    chunks: list[Chunk] = []
    current: list[str] = []
    words = 0
    for sentence in sentences:
        n = len(sentence.split())
        if current and words + n > max_words:
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, " ".join(current)))
            current = current[-overlap_sentences:] if overlap_sentences else []
            words = sum(len(s.split()) for s in current)
        current.append(sentence)
        words += n
    if current:
        chunks.append(Chunk(f"{source}#{len(chunks)}", source, " ".join(current)))
    return chunks
