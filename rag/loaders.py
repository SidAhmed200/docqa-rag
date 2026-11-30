"""Extract plain text from supported file types."""

import io
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".txt", ".md", ".pdf"}


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED))}")
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="replace")


def load_directory(path: str | Path) -> list[tuple[str, str]]:
    """Return (filename, text) for every supported file in a directory."""
    docs = []
    for file in sorted(Path(path).iterdir()):
        if file.suffix.lower() in SUPPORTED:
            docs.append((file.name, extract_text(file.name, file.read_bytes())))
    return docs
