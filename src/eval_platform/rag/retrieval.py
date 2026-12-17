"""Lightweight pure-Python TF-IDF retriever for local RAG chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from eval_platform.rag.schemas import Chunk, RetrievedChunk

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "mean",
        "means",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms, removing basic stopwords."""
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [token for token in raw_tokens if token not in _STOPWORDS]
    return filtered if filtered else raw_tokens


class TFIDFRetriever:
    """In-memory TF-IDF cosine-similarity retriever over Chunk objects."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks: tuple[Chunk, ...] = tuple(chunks)
        self._idf: dict[str, float] = {}
        self._chunk_vectors: list[dict[str, float]] = []
        self._build_index()

    def _build_index(self) -> None:
        num_docs = len(self.chunks)
        if num_docs == 0:
            return

        doc_term_counts: list[Counter[str]] = []
        doc_freq: Counter[str] = Counter()

        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            doc_term_counts.append(counts)
            for term in counts:
                doc_freq[term] += 1

        self._idf = {
            term: math.log((1.0 + num_docs) / (1.0 + df)) + 1.0
            for term, df in doc_freq.items()
        }

        for counts in doc_term_counts:
            total_terms = sum(counts.values())
            if total_terms == 0:
                self._chunk_vectors.append({})
                continue
            raw_weights = {
                term: (count / total_terms) * self._idf[term]
                for term, count in counts.items()
            }
            self._chunk_vectors.append(_l2_normalize(raw_weights))

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        relevance_threshold: float = 0.1,
    ) -> list[RetrievedChunk]:
        """Return up to top_k chunks whose cosine similarity meets relevance_threshold."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not 0.0 <= relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be between 0.0 and 1.0")

        cleaned_query = query.strip()
        if not cleaned_query or not self.chunks:
            return []

        query_tokens = tokenize(cleaned_query)
        if not query_tokens:
            return []

        query_counts = Counter(query_tokens)
        total_q_terms = sum(query_counts.values())
        oov_idf = math.log(1.0 + len(self.chunks)) + 1.0

        raw_query_vec = {
            term: (count / total_q_terms) * self._idf.get(term, oov_idf)
            for term, count in query_counts.items()
        }
        query_vec = _l2_normalize(raw_query_vec)

        scored: list[tuple[float, Chunk]] = []
        for chunk, chunk_vec in zip(self.chunks, self._chunk_vectors, strict=True):
            similarity = _dot_product(query_vec, chunk_vec)
            similarity = min(1.0, max(0.0, similarity))
            if similarity > 0.0 and similarity >= relevance_threshold:
                scored.append((similarity, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        top_items = scored[:top_k]

        return [
            RetrievedChunk(chunk=chunk, score=round(score, 4), rank=rank)
            for rank, (score, chunk) in enumerate(top_items, start=1)
        ]


def _l2_normalize(vector: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(weight * weight for weight in vector.values()))
    if norm == 0.0:
        return {}
    return {term: weight / norm for term, weight in vector.items()}


def _dot_product(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(weight * vec_b.get(term, 0.0) for term, weight in vec_a.items())
