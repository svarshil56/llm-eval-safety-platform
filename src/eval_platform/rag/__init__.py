"""Minimal Retrieval-Augmented Generation (RAG) module."""

from eval_platform.rag.chunking import chunk_document, chunk_documents
from eval_platform.rag.documents import DocumentLoadError, load_markdown_documents
from eval_platform.rag.retrieval import TFIDFRetriever, tokenize
from eval_platform.rag.schemas import Chunk, Document, RAGResponse, RetrievedChunk
from eval_platform.rag.service import RAGService, build_context_block

__all__ = [
    "Chunk",
    "Document",
    "DocumentLoadError",
    "RAGResponse",
    "RAGService",
    "RetrievedChunk",
    "TFIDFRetriever",
    "build_context_block",
    "chunk_document",
    "chunk_documents",
    "load_markdown_documents",
    "tokenize",
]
