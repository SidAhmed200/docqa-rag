"""Answer generation from retrieved passages.

Two interchangeable generators:
- ``ClaudeGenerator``: Claude writes the answer, using the API's native citations so each
  claim points to the passage it comes from.
- ``ExtractiveGenerator``: no LLM; returns the most relevant sentences. Used when no API
  key is configured, and in tests.
"""

from dataclasses import dataclass, field
from typing import Protocol

from rag.chunking import split_sentences
from rag.retriever import ScoredChunk, tokenize

SYSTEM_PROMPT = (
    "You answer questions using only the documents provided. "
    "If the documents do not contain the answer, say that you could not find it in the documents. "
    "Answer in the language of the question, concisely."
)


@dataclass
class Citation:
    source: str
    quote: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    generator: str = ""


class Generator(Protocol):
    def generate(self, question: str, passages: list[ScoredChunk]) -> Answer: ...


class ExtractiveGenerator:
    """Pick the sentences that share the most terms with the question."""

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, question: str, passages: list[ScoredChunk]) -> Answer:
        if not passages:
            return Answer("I could not find an answer in the documents.", generator="extractive")
        q_terms = set(tokenize(question))
        scored = []
        for rank, p in enumerate(passages):
            for sentence in split_sentences(p.chunk.text):
                overlap = len(q_terms & set(tokenize(sentence)))
                if overlap:
                    # Ties are broken by the passage's retrieval rank.
                    scored.append((overlap, -rank, sentence, p.chunk.source))
        if not scored:
            return Answer("I could not find an answer in the documents.", generator="extractive")
        scored.sort(reverse=True)
        best = scored[: self.max_sentences]
        return Answer(
            text=" ".join(s for _, _, s, _ in best),
            citations=[Citation(source=src, quote=s) for _, _, s, src in best],
            generator="extractive",
        )


class ClaudeGenerator:
    """Generate a grounded answer with Claude and the Citations feature."""

    def __init__(self, client=None, model: str = "claude-opus-5-5"):
        import anthropic

        self.client = client or anthropic.Anthropic()
        self.model = model

    def generate(self, question: str, passages: list[ScoredChunk]) -> Answer:
        if not passages:
            return Answer("I could not find an answer in the documents.", generator=self.model)

        # Each retrieved passage is sent as a plain-text document with citations enabled.
        documents = [
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": p.chunk.text},
                "title": p.chunk.source,
                "citations": {"enabled": True},
            }
            for p in passages
        ]
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            output_config={"effort": "low"},
            # If the model declines, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": [*documents, {"type": "text", "text": question}]}],
        )
        if response.stop_reason == "refusal":
            return Answer("The model declined to answer this question.", generator=self.model)

        parts, citations = [], []
        for block in response.content:
            if block.type != "text":
                continue
            parts.append(block.text)
            for c in block.citations or []:
                citations.append(
                    Citation(source=c.document_title or passages[c.document_index].chunk.source, quote=c.cited_text)
                )
        return Answer(text="".join(parts).strip(), citations=citations, generator=response.model)
