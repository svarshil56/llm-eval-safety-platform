"""CLI entry point for querying the local RAG knowledge base."""

from __future__ import annotations

import argparse
import logging
import sys

from eval_platform.config import get_settings
from eval_platform.providers import ProviderError
from eval_platform.rag.documents import DocumentLoadError
from eval_platform.rag.service import RAGService


def main(argv: list[str] | None = None) -> int:
    """Answer a question using the local Markdown knowledge base and configured provider."""
    parser = argparse.ArgumentParser(description="Ask a question against the local RAG knowledge base.")
    parser.add_argument("--question", required=True, help="Question to answer using the knowledge base.")
    parser.add_argument("--kb-dir", default=None, help="Optional knowledge-base directory override.")
    parser.add_argument("--top-k", type=int, default=None, help="Maximum number of chunks to retrieve.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum relevance score in [0.0, 1.0].",
    )
    parser.add_argument(
        "--retriever",
        default=None,
        choices=["tfidf", "embedding"],
        help="Retriever backend ('tfidf' lexical or 'embedding' dense vector).",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s %(message)s",
    )

    try:
        service = RAGService.from_settings(
            settings,
            knowledge_base_dir=args.kb_dir,
            retriever_type=args.retriever,
        )
        response = service.answer(
            args.question,
            top_k=args.top_k,
            relevance_threshold=args.threshold,
        )
    except (FileNotFoundError, DocumentLoadError, ProviderError, ValueError) as exc:
        print(f"RAG query failed: {exc}", file=sys.stderr)
        return 1

    print(response.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
