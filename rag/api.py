"""FastAPI service: upload documents, ask questions, get cited answers."""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.loaders import load_directory
from rag.pipeline import RAGPipeline

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="DocQA RAG", version="1.0.0")
pipeline = RAGPipeline()

# Index the bundled sample documents so the demo works out of the box.
for name, text in load_directory(ROOT / "data" / "sample"):
    pipeline.ingest_text(name, text)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(pipeline.retriever.chunks)}


@app.get("/documents")
def documents() -> dict:
    return {"documents": pipeline.sources()}


@app.post("/documents", status_code=201)
async def upload(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 10 MB)")
    try:
        chunks = pipeline.ingest_file(file.filename or "upload.txt", data)
    except ValueError as exc:
        raise HTTPException(415, str(exc)) from exc
    return {"source": file.filename, "chunks": chunks}


@app.post("/ask")
def ask(body: Question) -> dict:
    result = pipeline.ask(body.question)
    return {
        "answer": result.answer.text,
        "generator": result.answer.generator,
        "citations": [c.__dict__ for c in result.answer.citations],
        "passages": [
            {"source": p.chunk.source, "score": round(p.score, 3), "text": p.chunk.text} for p in result.passages
        ],
    }
