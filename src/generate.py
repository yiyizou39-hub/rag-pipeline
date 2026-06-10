from __future__ import annotations

import os

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

MODEL = "claude-opus-4-8"

_client: anthropic.Anthropic | None = None

_PROMPT = """\
Answer the question using ONLY the provided context. Cite sources inline as [1], [2], etc.
If the context is insufficient, say so explicitly — do not fabricate information.

Context:
{context}

Question: {query}"""


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


class Answer(BaseModel):
    text: str
    sources: list[str]


def generate(query: str, chunks: list[dict]) -> Answer:
    """Call Claude with retrieved context and return a grounded answer."""
    context = "\n\n".join(
        f"[{i + 1}] ({c['metadata']['source']}, p.{c['metadata']['page']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    sources = [
        f"{c['metadata']['source']}, page {c['metadata']['page']}" for c in chunks
    ]

    with get_client().messages.stream(
        model=MODEL,
        max_tokens=2048,
        thinking={"type": "adaptive"},
        messages=[{"role": "user", "content": _PROMPT.format(context=context, query=query)}],
    ) as stream:
        message = stream.get_final_message()

    text = next(b.text for b in message.content if b.type == "text")
    return Answer(text=text, sources=sources)
