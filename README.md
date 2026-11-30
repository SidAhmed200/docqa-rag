# DocQA – Retrieval-Augmented Generation with citations

![CI](https://github.com/SidAhmed200/docqa-rag/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688)
![Claude](https://img.shields.io/badge/LLM-Claude-D97757)

Ask questions about your own documents (PDF, Markdown, text) and get answers **grounded in the sources, with
citations**. Built from scratch to understand each piece of a RAG pipeline, without a heavy framework.

This project grew out of my work on **Hokoki**, an AI legal assistant, where I built a RAG pipeline for Algerian
legal texts.

## How it works

```
 upload ─▶ extract text ─▶ sentence-aware chunking ─▶ BM25 index
                            (overlapping chunks)        │
 question ──────────────────────────────────────────────┤ top-k passages
                                                        ▼
                         ┌───────── generator ─────────┐
                         │ Claude + native citations   │  (if ANTHROPIC_API_KEY is set)
                         │ extractive fallback         │  (offline, no API key)
                         └──────────────┬──────────────┘
                                        ▼
                       answer + quoted sources (JSON API / web UI)
```

- **Chunking**: sentence-aligned chunks with overlap, so an answer that straddles a boundary is not lost
- **Retrieval**: Okapi **BM25 implemented from scratch** (TF, IDF, length normalisation), accent- and stopword-aware tokenizer (FR/EN)
- **Generation**: retrieved passages are sent to Claude as `document` blocks with **citations enabled**, so each statement comes back with the exact quoted text and its source. The system prompt tells the model to say so when the documents do not contain the answer.
- **Offline mode**: without an API key, an extractive generator returns the most relevant sentences, so the project runs and is tested with no external dependency
- **Evaluation**: `evaluate.py` measures retrieval **hit rate@k and MRR** on a labelled question set, and runs in CI

## Quick start

```bash
pip install -r requirements.txt
uvicorn rag.api:app --reload
# open http://localhost:8000  (sample documents on Docker, JWT security and RAG are pre-indexed)

# Optional: answers written by Claude
export ANTHROPIC_API_KEY=...
```

With Docker:

```bash
docker build -t docqa-rag . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY docqa-rag
```

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/documents` | Upload a `.pdf`, `.md` or `.txt` file (max 10 MB) |
| GET | `/documents` | Indexed documents and their chunk counts |
| POST | `/ask` | `{"question": "..."}` returns an answer, citations and the retrieved passages with scores |

## Tests & evaluation

```bash
pip install -r requirements-dev.txt
pytest            # chunking, BM25 ranking, generators (Claude client mocked), API
python evaluate.py
```

On the bundled sample set (10 questions, 3 documents), retrieval reaches hit rate@3 = 1.0. It is a sanity check,
not a benchmark: add your own documents to `data/` and questions to `data/eval_questions.json` to measure your
use case.

## Possible next steps

Hybrid retrieval (BM25 + dense embeddings), re-ranking, persistent vector store, streaming answers.

Author: **Sid Ahmed Mekiri**
