"""
Evaluation harness — two metrics:
  faithfulness:      Claude-as-judge, does the answer stay within the retrieved context?
  answer_relevance:  cosine similarity between question and answer embeddings.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

import anthropic

from src.ingest import get_embedder
from src.pipeline import DB_PATH, ask
from src.retrieve import retrieve

DATASET = Path(__file__).parent / "dataset.json"
RESULTS = Path(__file__).parent / "results.json"

_FAITHFULNESS_PROMPT = """\
You are a strict evaluator. Given a context and an answer, rate how faithful the answer is
to the context on a scale from 0.0 to 1.0.

1.0 = every claim in the answer is directly supported by the context.
0.0 = the answer contains fabricated information not present in the context.

Context:
{context}

Answer:
{answer}

Respond with ONLY a decimal number between 0.0 and 1.0."""


def score_faithfulness(answer: str, chunks: list[dict], client: anthropic.Anthropic) -> float:
    context = "\n\n".join(c["text"] for c in chunks)
    msg = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=16,
        messages=[
            {
                "role": "user",
                "content": _FAITHFULNESS_PROMPT.format(context=context, answer=answer),
            }
        ],
    )
    try:
        return float(msg.content[0].text.strip())
    except ValueError:
        return 0.0


def score_answer_relevance(question: str, answer: str) -> float:
    embedder = get_embedder()
    vecs = embedder.encode([question, answer], normalize_embeddings=True)
    return float(np.dot(vecs[0], vecs[1]))


def run() -> None:
    dataset = json.loads(DATASET.read_text())
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    results = []
    for item in dataset:
        q = item["question"]
        print(f"\nQ: {q}")

        answer = ask(q)
        chunks = retrieve(q, str(DB_PATH))

        faithfulness = score_faithfulness(answer.text, chunks, client)
        relevance = score_answer_relevance(q, answer.text)

        print(f"  Faithfulness:     {faithfulness:.2f}")
        print(f"  Answer Relevance: {relevance:.2f}")

        results.append(
            {
                "question": q,
                "answer": answer.text,
                "sources": answer.sources,
                "faithfulness": faithfulness,
                "answer_relevance": relevance,
            }
        )

    avg_f = sum(r["faithfulness"] for r in results) / len(results)
    avg_r = sum(r["answer_relevance"] for r in results) / len(results)
    print(f"\n{'='*50}")
    print(f"Avg Faithfulness:     {avg_f:.2f}")
    print(f"Avg Answer Relevance: {avg_r:.2f}")

    RESULTS.write_text(json.dumps(results, indent=2))
    print(f"Results saved → {RESULTS}")


if __name__ == "__main__":
    run()
