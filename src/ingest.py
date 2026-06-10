from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb
import pdfplumber
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 1000   # characters
CHUNK_OVERLAP = 150

_embedder: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def parse_pdf(path: Path) -> list[tuple[str, dict]]:
    """Return (page_text, metadata) for each non-empty page."""
    pages = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((text, {"source": path.name, "page": i + 1}))
    return pages


def chunk_text(text: str, metadata: dict) -> list[dict]:
    """Sliding-window character chunks, breaking at word boundaries."""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + CHUNK_SIZE, n)
        if end < n:
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"text": chunk, "metadata": dict(metadata)})
        if end >= n:
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def ingest_directory(pdf_dir: Path, db_path: Path) -> int:
    """Parse, chunk, embed, and upsert all PDFs. Returns total chunk count."""
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(
        "documents",
        metadata={"hnsw:space": "cosine"},
    )
    embedder = get_embedder()

    all_chunks: list[dict] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        for text, meta in parse_pdf(pdf_path):
            all_chunks.extend(chunk_text(text, meta))

    if not all_chunks:
        return 0

    texts = [c["text"] for c in all_chunks]
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    ids = [hashlib.md5(t.encode()).hexdigest() for t in texts]
    metadatas = [c["metadata"] for c in all_chunks]

    batch_size = 500
    for i in range(0, len(texts), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            documents=texts[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size].tolist(),
            metadatas=metadatas[i : i + batch_size],
        )

    return len(all_chunks)
