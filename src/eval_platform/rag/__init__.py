"""Retrieval-Augmented Generation (RAG) module with TF-IDF and embedding retrievers plus RAG metrics."""

from eval_platform.rag.chunking import chunk_document, chunk_documents
from eval_platform.rag.documents import DocumentLoadError, load_markdown_documents
from eval_platform.rag.metrics import (
    RagCaseMetrics,
    RetrieverComparisonCase,
    RetrieverComparisonReport,
    RetrieverSummaryMetrics,
    compare_retrievers,
    compute_faithfulness,
    context_precision,
    context_recall,
    evaluate_rag_case,
    hit_rate_at_k,
)
from eval_platform.rag.retrieval import (
    EmbeddingRetriever,
    RetrieverBackend,
    TFIDFRetriever,
    create_retriever,
    tokenize,
)
from eval_platform.rag.schemas import Chunk, Document, RAGResponse, RetrievedChunk
from eval_platform.rag.service import RAGService, build_context_block

__all__ = [
    "Chunk",
    "Document",
    "DocumentLoadError",
    "EmbeddingRetriever",
    "RAGResponse",
    "RAGService",
    "RagCaseMetrics",
    "RetrievedChunk",
    "RetrieverBackend",
    "RetrieverComparisonCase",
    "RetrieverComparisonReport",
    "RetrieverSummaryMetrics",
    "TFIDFRetriever",
    "build_context_block",
    "chunk_document",
    "chunk_documents",
    "compare_retrievers",
    "compute_faithfulness",
    "context_precision",
    "context_recall",
    "create_retriever",
    "evaluate_rag_case",
    "hit_rate_at_k",
    "load_markdown_documents",
    "tokenize",
]
