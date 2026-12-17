"""Markdown document loader for the local RAG knowledge base."""

from __future__ import annotations

import logging
from pathlib import Path

from eval_platform.rag.schemas import Document

logger = logging.getLogger("eval_platform.rag")


class DocumentLoadError(ValueError):
    """Raised when the knowledge-base path is invalid or unreadable."""


def load_markdown_documents(directory: str | Path) -> list[Document]:
    """Load non-empty Markdown files from a knowledge-base directory."""
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Knowledge-base directory not found: {dir_path}")
    if not dir_path.is_dir():
        raise DocumentLoadError(f"Knowledge-base path is not a directory: {dir_path}")

    documents: list[Document] = []
    for file_path in sorted(dir_path.rglob("*.md")):
        if not file_path.is_file():
            continue
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DocumentLoadError(f"Unable to read document {file_path}: {exc}") from exc

        cleaned_text = raw_text.strip()
        if not cleaned_text:
            logger.warning("Skipping empty Markdown document: %s", file_path.name)
            continue

        rel_stem = file_path.relative_to(dir_path).with_suffix("").as_posix()
        doc_id = rel_stem.replace("/", "__")
        title = _extract_title(cleaned_text, fallback=file_path.stem)

        documents.append(
            Document(
                doc_id=doc_id,
                filename=file_path.name,
                source_path=file_path,
                title=title,
                content=cleaned_text,
            )
        )

    return documents


def _extract_title(text: str, *, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            if heading:
                return heading
    return fallback
