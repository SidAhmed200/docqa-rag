"""Glue between ingestion, retrieval and generation."""

import os
from dataclasses import dataclass

from rag.chunking import chunk_text
from rag.generator import Answer, ClaudeGenerator, ExtractiveGenerator, Generator
from rag.loaders import extract_text
from rag.retriever import BM25Retriever, ScoredChunk


@dataclass
class QAResult:
    answer: Answer
    passages: list[ScoredChunk]


class RAGPipeline:
    def __init__(self, generator: Generator | None = None, top_k: int = 4, chunk_words: int = 120):
        self.retriever = BM25Retriever()
        self.generator = generator or default_generator()
        self.top_k = top_k
        self.chunk_words = chunk_words

    def ingest_text(self, source: str, text: str) -> int:
        self.retriever.remove_source(source)  # re-uploading a file replaces it
        chunks = chunk_text(text, source, max_words=self.chunk_words)
        self.retriever.add(chunks)
        return len(chunks)

    def ingest_file(self, filename: str, data: bytes) -> int:
        return self.ingest_text(filename, extract_text(filename, data))

    def sources(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chunk in self.retriever.chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return counts

    def ask(self, question: str) -> QAResult:
        passages = self.retriever.search(question, k=self.top_k)
        return QAResult(answer=self.generator.generate(question, passages), passages=passages)


def default_generator() -> Generator:
    """Use Claude when an API key is configured, otherwise the extractive fallback."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return ClaudeGenerator(model=os.getenv("CLAUDE_MODEL", "claude-opus-5-5"))
    return ExtractiveGenerator()
