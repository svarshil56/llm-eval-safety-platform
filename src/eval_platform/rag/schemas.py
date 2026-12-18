"""Pydantic schemas for RAG documents, chunks, retrieval results, and answers."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from eval_platform.providers.base import TokenUsage


class Document(BaseModel):
    """Structured Markdown document loaded from the local knowledge base."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    source_path: Path
    title: str
    content: str

    @field_validator("doc_id", "filename", "title", "content")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned


class Chunk(BaseModel):
    """A text chunk derived from a source Document with provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int = Field(ge=0)
    text: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @field_validator("chunk_id", "doc_id", "filename", "text")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned


class RetrievedChunk(BaseModel):
    """A ranked chunk returned by the retriever with its relevance score."""

    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    score: float = Field(ge=0.0, le=1.0)
    rank: int = Field(ge=1)


class RAGResponse(BaseModel):
    """Structured response produced by the RAG pipeline."""

    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str
    has_sufficient_context: bool
    source_doc_ids: list[str] = Field(default_factory=list)
    source_filenames: list[str] = Field(default_factory=list)
    retrieved_snippets: list[str] = Field(default_factory=list)
    retrieval_scores: list[float] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    retriever_type: str = "tfidf"
    retriever_backend: str = "tfidf_cosine"
    provider: str
    model: str
    prompt_version: str
    latency_ms: float = Field(ge=0.0)
    usage: TokenUsage | None = None
    cost_usd: float | None = Field(default=None, ge=0.0)
    generation_id: str | None = None
    sequence_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    is_mock: bool = False
