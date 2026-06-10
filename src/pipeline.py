from __future__ import annotations

from pathlib import Path

from .generate import Answer, generate
from .ingest import ingest_directory
from .retrieve import retrieve

DB_PATH = Path(__file__).parent.parent / ".chromadb"
DATA_PATH = Path(__file__).parent.parent / "data" / "papers"


def ingest(pdf_dir: Path = DATA_PATH, db_path: Path = DB_PATH) -> int:
    db_path.mkdir(parents=True, exist_ok=True)
    count = ingest_directory(pdf_dir, db_path)
    print(f"Stored {count} chunks from {pdf_dir}")
    return count


def ask(question: str, db_path: Path = DB_PATH) -> Answer:
    chunks = retrieve(question, str(db_path))
    return generate(question, chunks)


# CLI entry points (called via pyproject.toml scripts)
def ingest_cli() -> None:
    ingest()


def ask_cli() -> None:
    import sys
    question = " ".join(sys.argv[1:]) or input("Question: ")
    answer = ask(question)
    print(answer.text)
    print("\nSources:")
    for s in answer.sources:
        print(f"  - {s}")
