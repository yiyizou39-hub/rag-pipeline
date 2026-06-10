from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .pipeline import DB_PATH, DATA_PATH, ask, ingest

app = FastAPI(title="RAG Pipeline", version="0.1.0")


class QuestionRequest(BaseModel):
    question: str


class IngestResponse(BaseModel):
    chunks_stored: int
    message: str


@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint():
    count = ingest(DATA_PATH, DB_PATH)
    return IngestResponse(chunks_stored=count, message=f"Indexed {count} chunks.")


@app.post("/ask")
def ask_endpoint(req: QuestionRequest):
    if not DB_PATH.exists():
        raise HTTPException(status_code=400, detail="No index found. POST /ingest first.")
    answer = ask(req.question)
    return {"answer": answer.text, "sources": answer.sources}


@app.get("/health")
def health():
    return {"status": "ok"}
