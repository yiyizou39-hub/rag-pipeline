from __future__ import annotations

import chromadb
from sentence_transformers import CrossEncoder

from .ingest import get_embedder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def retrieve(
    query: str,
    db_path: str,
    top_k: int = 20,
    top_n: int = 5,
) -> list[dict]:
    """Return top_n reranked chunks most relevant to query."""
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection("documents")

    count = collection.count()
    if count == 0:
        return []

    query_vec = get_embedder().encode(query, normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(top_k, count),
        include=["documents", "metadatas"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    # Rerank with cross-encoder
    scores = get_reranker().predict([[query, doc] for doc in docs])
    ranked = sorted(zip(scores, docs, metas), key=lambda x: x[0], reverse=True)[:top_n]

    return [
        {"text": doc, "metadata": meta, "score": float(score)}
        for score, doc, meta in ranked
    ]
