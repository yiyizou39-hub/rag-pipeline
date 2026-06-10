# RAG Pipeline

A local retrieval-augmented generation pipeline built from scratch — no LangChain, no LlamaIndex.

## Problem

Large language models hallucinate when asked about specific documents. RAG grounds answers in retrieved
evidence, and an evaluation harness measures how faithfully the model stays within that evidence.

## Architecture

```
PDF files
   │
   ▼
[ingest.py] ── pdfplumber → chunk (sliding window) → embed (BGE-small) → ChromaDB
                                                                              │
Query ──────────────────────────────────────────────── embed → top-20 ANN ──┘
   │                                                                         │
   └──────────────────── [retrieve.py] ── cross-encoder rerank → top-5 ─────┘
                                                                              │
                         [generate.py] ── Claude (opus-4-8, adaptive thinking) ──► Answer + citations
```

## Tech Stack

| Component     | Choice                              | Why                                          |
|---------------|-------------------------------------|----------------------------------------------|
| Embeddings    | `BAAI/bge-small-en-v1.5`            | Strong retrieval benchmark, 33M params, local |
| Reranker      | `cross-encoder/ms-marco-MiniLM-L-6` | Precision over recall; local cross-encoder   |
| Vector store  | ChromaDB (persistent)               | No infra, production-like API                |
| LLM           | Claude `claude-opus-4-8`            | Best available; adaptive thinking            |
| API           | FastAPI                             | Async-ready, auto OpenAPI docs               |

## Setup

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install deps
uv sync

# Configure API key
cp .env.example .env
# edit .env and add your ANTHROPIC_API_KEY
```

## Usage

**1. Add PDFs**
```bash
cp your-papers/*.pdf data/papers/
```

**2. Ingest**
```bash
uv run ingest
# or: uv run python -c "from src.pipeline import ingest; ingest()"
```

**3. Ask a question (CLI)**
```bash
uv run ask "What is Constitutional AI?"
```

**4. Run the API**
```bash
uv run uvicorn src.api:app --reload
# POST http://localhost:8000/ingest
# POST http://localhost:8000/ask   {"question": "..."}
# Docs: http://localhost:8000/docs
```

## Evaluation

```bash
uv run python evals/run_evals.py
```

Outputs two metrics per question:

| Metric           | Method                      | Measures                              |
|------------------|-----------------------------|---------------------------------------|
| Faithfulness     | Claude-as-judge (0–1)       | Does the answer stay within context?  |
| Answer Relevance | Cosine sim (embedding space) | Is the answer on-topic?               |

Results saved to `evals/results.json`.

## Design Decisions

- **No framework** — each component is explicit; swapping the vector store or embedding model is a one-line change
- **Cross-encoder reranking** — BiEncoder top-20 recall + cross-encoder top-5 precision outperforms either alone
- **Adaptive thinking** — Claude decides when to reason deeply based on question complexity
- **Chunk overlap** — 150-char overlap prevents context loss at chunk boundaries
