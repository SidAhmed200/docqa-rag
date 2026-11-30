"""Okapi BM25 retriever, implemented from scratch (no external search engine)."""

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from rag.chunking import Chunk

STOPWORDS = set(
    """a an and are as at be by for from has have how in is it its of on or that the to was were what when where
    which who why with does do can le la les un une des du de et en est que qui quoi pour dans sur par avec au aux
    ce ces se sa son ses il elle ils on ne pas plus comment quel quelle quels quelles""".split()
)


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t for t in re.findall(r"\w+", text) if t not in STOPWORDS and len(t) > 1]


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self._tfs: list[Counter] = []
        self._df: Counter = Counter()
        self._lengths: list[int] = []

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            tf = Counter(tokens)
            self.chunks.append(chunk)
            self._tfs.append(tf)
            self._lengths.append(len(tokens))
            self._df.update(tf.keys())

    def remove_source(self, source: str) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        removed = len(self.chunks) - len(keep)
        if removed:
            kept_chunks = [self.chunks[i] for i in keep]
            self.__init__(self.k1, self.b)
            self.add(kept_chunks)
        return removed

    def _idf(self, term: str) -> float:
        n, df = len(self.chunks), self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 4) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        terms = tokenize(query)
        avg_len = sum(self._lengths) / len(self._lengths) or 1
        results = []
        for i, tf in enumerate(self._tfs):
            score = 0.0
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self._lengths[i] / avg_len)
                    score += self._idf(term) * f * (self.k1 + 1) / norm
            if score > 0:
                results.append(ScoredChunk(self.chunks[i], score))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]
