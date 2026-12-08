"""Build or update the knowledge index from data/runbooks and data/incidents.

Usage (from the repo root; needs OPENAI_API_KEY, e.g. in .env):

    make ingest
    uv run python -m scripts.ingest [--data-dir data] [--index-dir chroma_db]

Defaults come from settings (DATA_DIR, CHROMA_DIR, CHROMA_COLLECTION, EMBEDDING_*). Re-running
it only embeds new or changed chunks, so it is cheap to run after editing a runbook.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from app.config import get_settings
from app.retrieval.documents import load_documents
from app.retrieval.embeddings import openai_embedder
from app.retrieval.index import build_index


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--index-dir", type=Path, default=settings.chroma_dir)
    args = parser.parse_args(argv)

    documents = load_documents(args.data_dir)
    report = build_index(
        documents,
        openai_embedder(settings),
        args.index_dir,
        collection=settings.chroma_collection,
    )
    print(f"Index written to {args.index_dir}: {report.model_dump_json()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
