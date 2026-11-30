from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag.chunking import chunk_text
from rag.generator import ClaudeGenerator, ExtractiveGenerator
from rag.loaders import extract_text
from rag.pipeline import RAGPipeline
from rag.retriever import BM25Retriever, tokenize

# --- chunking ---------------------------------------------------------------


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_text(text, "doc.txt", max_words=25, overlap_sentences=1)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 25 for c in chunks)
    # the last sentence of a chunk starts the next one
    last_sentence = chunks[0].text.split(". ")[-1]
    assert chunks[1].text.startswith(last_sentence.rstrip("."))


def test_chunk_ids_are_unique():
    chunks = chunk_text("A. " * 300, "a.txt", max_words=20)
    assert len({c.id for c in chunks}) == len(chunks)


# --- retrieval --------------------------------------------------------------


def test_tokenize_removes_accents_and_stopwords():
    assert tokenize("Qu'est-ce que la Sécurité des APIs ?") == ["qu", "securite", "apis"]


def test_bm25_ranks_the_relevant_chunk_first():
    r = BM25Retriever()
    r.add(chunk_text("Docker images are built from a Dockerfile.", "docker.md"))
    r.add(chunk_text("JWT tokens carry an expiration claim.", "jwt.md"))
    r.add(chunk_text("Kubernetes schedules pods on nodes.", "k8s.md"))
    results = r.search("when does a JWT token expire? expiration")
    assert results[0].chunk.source == "jwt.md"


def test_bm25_returns_nothing_for_unknown_terms():
    r = BM25Retriever()
    r.add(chunk_text("Docker images.", "docker.md"))
    assert r.search("photosynthesis") == []


def test_reingesting_a_source_replaces_it():
    p = RAGPipeline(generator=ExtractiveGenerator())
    p.ingest_text("notes.txt", "Old content about cats.")
    p.ingest_text("notes.txt", "New content about dogs.")
    assert p.sources() == {"notes.txt": 1}
    assert p.ask("cats").passages == []


# --- generation -------------------------------------------------------------


def test_extractive_answer_cites_its_source():
    p = RAGPipeline(generator=ExtractiveGenerator())
    p.ingest_text("jwt.md", "The exp claim sets the expiration time of a token. Bananas are yellow.")
    result = p.ask("What sets the expiration time of a token?")
    assert "exp claim" in result.answer.text
    assert result.answer.citations[0].source == "jwt.md"


def test_no_documents_means_no_invented_answer():
    result = RAGPipeline(generator=ExtractiveGenerator()).ask("anything at all")
    assert "could not find" in result.answer.text


def _fake_client(response):
    calls = {}

    def create(**kwargs):
        calls.update(kwargs)
        return response

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create))), calls


def test_claude_generator_sends_documents_and_maps_citations():
    citation = SimpleNamespace(document_title="jwt.md", document_index=0, cited_text="Tokens expire.")
    response = SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5-5",
        content=[SimpleNamespace(type="text", text="They expire.", citations=[citation])],
    )
    client, calls = _fake_client(response)
    p = RAGPipeline(generator=ClaudeGenerator(client=client))
    p.ingest_text("jwt.md", "Tokens expire. They carry an exp claim.")
    answer = p.ask("Do tokens expire?").answer

    assert answer.text == "They expire."
    assert answer.citations[0].source == "jwt.md"
    doc = calls["messages"][0]["content"][0]
    assert doc["type"] == "document" and doc["citations"] == {"enabled": True}
    assert calls["model"] == "claude-opus-5-5"


def test_claude_generator_handles_refusal():
    client, _ = _fake_client(SimpleNamespace(stop_reason="refusal", model="claude-opus-5-5", content=[]))
    p = RAGPipeline(generator=ClaudeGenerator(client=client))
    p.ingest_text("a.md", "Some text about tokens.")
    assert "declined" in p.ask("tokens?").answer.text


# --- loaders & API ----------------------------------------------------------


def test_unsupported_file_type():
    with pytest.raises(ValueError):
        extract_text("image.png", b"...")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from rag import api

    api.pipeline = RAGPipeline(generator=ExtractiveGenerator())
    return TestClient(api.app)


def test_api_upload_and_ask(client):
    res = client.post("/documents", files={"file": ("faq.txt", b"The office opens at nine in the morning.")})
    assert res.status_code == 201
    data = client.post("/ask", json={"question": "When does the office open?"}).json()
    assert "nine" in data["answer"]
    assert data["citations"][0]["source"] == "faq.txt"


def test_api_rejects_bad_files_and_questions(client):
    assert client.post("/documents", files={"file": ("x.exe", b"MZ")}).status_code == 415
    assert client.post("/ask", json={"question": "?"}).status_code == 422
