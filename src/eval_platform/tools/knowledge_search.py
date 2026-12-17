"""Read-only local knowledge-base search tool reusing Phase 3 TF-IDF retrieval."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from eval_platform.config import Settings, get_settings
from eval_platform.rag import TFIDFRetriever, chunk_documents, load_markdown_documents
from eval_platform.tools.base import BaseTool, ToolExecutionError
from eval_platform.tools.schemas import PermissionLevel


class KnowledgeSearchArgs(BaseModel):
    """Validated input arguments for read-only knowledge-base search."""

    model_config = ConfigDict(extra="forbid")

    query: str
    top_k: int = Field(default=3, ge=1, le=10)
    relevance_threshold: float = Field(default=0.1, ge=0.0, le=1.0)

    @field_validator("query", mode="before")
    @classmethod
    def _validate_query(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("must be a non-empty string")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned

    @field_validator("top_k", mode="before")
    @classmethod
    def _validate_top_k(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("must be an integer between 1 and 10")
        return value

    @field_validator("relevance_threshold", mode="before")
    @classmethod
    def _validate_threshold(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be a finite number between 0.0 and 1.0")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("must be a finite number between 0.0 and 1.0")
        return numeric


class KnowledgeSearchTool(BaseTool):
    """Read-only tool that queries the Phase 3 TF-IDF retriever."""

    name = "knowledge_search"
    description = (
        "Read-only search over the local Markdown knowledge base, returning matching "
        "document references, scores, and snippets."
    )
    args_schema = KnowledgeSearchArgs
    permission_level = PermissionLevel.READ_ONLY

    def __init__(self, retriever: TFIDFRetriever) -> None:
        self._retriever = retriever

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        knowledge_base_dir: str | Path | None = None,
    ) -> KnowledgeSearchTool:
        """Construct a read-only KnowledgeSearchTool from Settings and local Markdown docs."""
        active_settings = settings or get_settings()
        kb_path = (
            Path(knowledge_base_dir)
            if knowledge_base_dir
            else active_settings.knowledge_base_dir
        )
        documents = load_markdown_documents(kb_path)
        chunks = chunk_documents(
            documents,
            chunk_size=active_settings.rag_chunk_size,
            overlap=active_settings.rag_chunk_overlap,
        )
        return cls(TFIDFRetriever(chunks))

    def run(self, args: BaseModel) -> dict[str, Any]:
        """Search the local knowledge base in read-only mode."""
        if not isinstance(args, KnowledgeSearchArgs):
            raise ToolExecutionError("Invalid argument model for knowledge_search.")

        matches = self._retriever.retrieve(
            args.query,
            top_k=args.top_k,
            relevance_threshold=args.relevance_threshold,
        )

        return {
            "query": args.query,
            "total_matches": len(matches),
            "results": [
                {
                    "rank": item.rank,
                    "score": item.score,
                    "doc_id": item.chunk.doc_id,
                    "filename": item.chunk.filename,
                    "chunk_id": item.chunk.chunk_id,
                    "snippet": item.chunk.text,
                }
                for item in matches
            ],
        }
