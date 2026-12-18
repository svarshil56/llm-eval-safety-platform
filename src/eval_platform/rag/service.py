"""RAG orchestration service combining retrieval, context prompting, and LLM generation."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from eval_platform.config import Settings, get_settings
from eval_platform.providers import LLMProvider, Message, create_provider
from eval_platform.rag.chunking import chunk_documents
from eval_platform.rag.documents import load_markdown_documents
from eval_platform.rag.retrieval import (
    EmbedFunction,
    RetrieverBackend,
    create_retriever,
)
from eval_platform.rag.schemas import RAGResponse, RetrievedChunk

_SYSTEM_PROMPT = (
    "You are a technical assistant. Answer the user's question using ONLY the "
    "provided Retrieved Context. Cite the source filenames supporting your answer. "
    "If the context does not contain enough information, state that clearly and "
    "do not invent facts."
)

_INSUFFICIENT_CONTEXT_ANSWER = (
    "The local knowledge base does not contain sufficient information to answer "
    "this question."
)


class RAGService:
    """Retrieval-Augmented Generation pipeline reusing the configured LLMProvider."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        retriever: RetrieverBackend,
        top_k: int = 3,
        relevance_threshold: float = 0.1,
        prompt_version: str = "v1",
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not 0.0 <= relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be between 0.0 and 1.0")

        self.provider = provider
        self.retriever = retriever
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.prompt_version = prompt_version.strip() or "v1"

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        provider: LLMProvider | None = None,
        knowledge_base_dir: str | Path | None = None,
        retriever_type: Literal["tfidf", "embedding"] | None = None,
        embedding_model: str | None = None,
        embed_fn: EmbedFunction | None = None,
    ) -> RAGService:
        """Build a RAGService from application Settings and local Markdown documents."""
        active_settings = settings or get_settings()
        kb_path = Path(knowledge_base_dir) if knowledge_base_dir else active_settings.knowledge_base_dir

        documents = load_markdown_documents(kb_path)
        chunks = chunk_documents(
            documents,
            chunk_size=active_settings.rag_chunk_size,
            overlap=active_settings.rag_chunk_overlap,
        )
        chosen_type = retriever_type or active_settings.rag_retriever
        chosen_model = embedding_model or active_settings.rag_embedding_model
        retriever = create_retriever(
            chunks,
            retriever_type=chosen_type,
            embedding_model=chosen_model,
            embed_fn=embed_fn,
        )
        active_provider = provider or create_provider(active_settings)

        return cls(
            provider=active_provider,
            retriever=retriever,
            top_k=active_settings.rag_top_k,
            relevance_threshold=active_settings.rag_relevance_threshold,
            prompt_version=active_settings.prompt_version,
        )

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        relevance_threshold: float | None = None,
    ) -> RAGResponse:
        """Retrieve relevant chunks and generate a grounded answer via LLMProvider."""
        started = time.perf_counter()
        cleaned_question = question.strip()
        effective_top_k = self.top_k if top_k is None else top_k
        effective_threshold = (
            self.relevance_threshold
            if relevance_threshold is None
            else relevance_threshold
        )

        if not cleaned_question:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return RAGResponse(
                question="",
                answer="Please provide a non-empty question.",
                has_sufficient_context=False,
                retriever_type=getattr(self.retriever, "retriever_type", "tfidf"),
                retriever_backend=getattr(self.retriever, "backend_name", "tfidf_cosine"),
                provider=self.provider.provider_name,
                model=self.provider.default_model,
                prompt_version=self.prompt_version,
                latency_ms=latency_ms,
            )

        retrieved = self.retriever.retrieve(
            cleaned_question,
            top_k=effective_top_k,
            relevance_threshold=effective_threshold,
        )

        if not retrieved:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return RAGResponse(
                question=cleaned_question,
                answer=_INSUFFICIENT_CONTEXT_ANSWER,
                has_sufficient_context=False,
                retriever_type=getattr(self.retriever, "retriever_type", "tfidf"),
                retriever_backend=getattr(self.retriever, "backend_name", "tfidf_cosine"),
                provider=self.provider.provider_name,
                model=self.provider.default_model,
                prompt_version=self.prompt_version,
                latency_ms=latency_ms,
            )

        context_block = build_context_block(retrieved)
        messages = [
            Message(role="system", content=_SYSTEM_PROMPT),
            Message(
                role="user",
                content=f"Retrieved Context:\n{context_block}\n\nQuestion: {cleaned_question}",
            ),
        ]

        llm_response = self.provider.generate(
            messages,
            prompt_version=self.prompt_version,
        )
        total_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        source_doc_ids = list(dict.fromkeys(item.chunk.doc_id for item in retrieved))
        source_filenames = list(dict.fromkeys(item.chunk.filename for item in retrieved))
        snippets = [item.chunk.text for item in retrieved]
        scores = [item.score for item in retrieved]

        return RAGResponse(
            question=cleaned_question,
            answer=llm_response.content,
            has_sufficient_context=True,
            source_doc_ids=source_doc_ids,
            source_filenames=source_filenames,
            retrieved_snippets=snippets,
            retrieval_scores=scores,
            retrieved_chunks=retrieved,
            retriever_type=getattr(self.retriever, "retriever_type", "tfidf"),
            retriever_backend=getattr(self.retriever, "backend_name", "tfidf_cosine"),
            provider=llm_response.provider,
            model=llm_response.model,
            prompt_version=llm_response.prompt_version,
            latency_ms=total_latency_ms,
            usage=llm_response.usage,
            cost_usd=llm_response.cost_usd,
            generation_id=llm_response.generation_id,
            sequence_probability=llm_response.sequence_probability,
            is_mock=llm_response.is_mock,
        )


def build_context_block(retrieved: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source citations for the LLM prompt."""
    blocks: list[str] = []
    for item in retrieved:
        header = (
            f"[Source {item.rank} | doc_id={item.chunk.doc_id} | "
            f"file={item.chunk.filename} | score={item.score:.4f}]"
        )
        blocks.append(f"{header}\n{item.chunk.text}")
    return "\n\n".join(blocks)
