"""Configurable overlapping text chunker for RAG documents."""

from __future__ import annotations

from collections.abc import Sequence

from eval_platform.rag.schemas import Chunk, Document


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    """Split a single Document into overlapping chunks while preserving provenance."""
    _validate_chunk_params(chunk_size=chunk_size, overlap=overlap)

    text = document.content.strip()
    if not text:
        return []

    length = len(text)
    if length <= chunk_size:
        return [
            Chunk(
                chunk_id=f"{document.doc_id}::chunk-0000",
                doc_id=document.doc_id,
                filename=document.filename,
                chunk_index=0,
                text=text,
                start_char=0,
                end_char=length,
            )
        ]

    chunks: list[Chunk] = []
    start = 0
    chunk_index = 0

    while start < length:
        while start < length and text[start].isspace():
            start += 1
        if start >= length:
            break

        proposed_end = min(start + chunk_size, length)
        end = proposed_end
        if end < length:
            end = _snap_to_whitespace(text, start=start, proposed_end=proposed_end)

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}::chunk-{chunk_index:04d}",
                    doc_id=document.doc_id,
                    filename=document.filename,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_index += 1

        if end >= length:
            break

        target_start = max(start + 1, end - overlap)
        next_start = _snap_start_to_whitespace(text, min_start=start + 1, target_start=target_start)
        start = next_start

    return chunks


def chunk_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    """Chunk a sequence of Documents into a flat list of uniquely identified Chunks."""
    _validate_chunk_params(chunk_size=chunk_size, overlap=overlap)
    all_chunks: list[Chunk] = []
    for document in documents:
        all_chunks.extend(
            chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        )
    return all_chunks


def _validate_chunk_params(*, chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")


def _snap_to_whitespace(text: str, *, start: int, proposed_end: int) -> int:
    midpoint = start + (proposed_end - start) // 2
    for idx in range(proposed_end, midpoint, -1):
        if idx >= 2 and text[idx - 2] in ".!?" and text[idx - 1].isspace():
            return idx
    for idx in range(proposed_end, midpoint, -1):
        if text[idx - 1].isspace():
            return idx
    return proposed_end


def _snap_start_to_whitespace(text: str, *, min_start: int, target_start: int) -> int:
    if target_start <= min_start or text[target_start - 1].isspace():
        return target_start
    for idx in range(target_start, min_start, -1):
        if text[idx - 1].isspace():
            return idx
    return target_start
