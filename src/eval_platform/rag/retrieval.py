"""Lightweight pure-Python TF-IDF retriever for local RAG chunks."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Literal, Protocol, runtime_checkable

from eval_platform.rag.schemas import Chunk, RetrievedChunk

EmbedFunction = Callable[[Sequence[str]], Sequence[Sequence[float]]]


@runtime_checkable
class RetrieverBackend(Protocol):
    """Common retrieval interface shared by TFIDFRetriever and EmbeddingRetriever."""

    retriever_type: str
    backend_name: str

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        relevance_threshold: float = 0.1,
    ) -> list[RetrievedChunk]:
        """Return up to top_k relevant chunks meeting relevance_threshold."""
        ...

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

    retriever_type = "tfidf"
    backend_name = "tfidf_cosine"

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


def _normalize_dense(vec: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
    if norm == 0.0:
        return tuple(0.0 for _ in vec)
    return tuple(float(v) / norm for v in vec)


def _dense_cosine(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(vec_a, vec_b, strict=True))


def _offline_hashed_embed(texts: Sequence[str], dim: int = 256) -> list[list[float]]:
    """Deterministic signed random-projection dense embedding over tokens + 5-char prefixes."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        tokens = tokenize(text)
        features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
        features.extend((tok[:5], 0.5) for tok in tokens if len(tok) >= 5)
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        vectors.append(list(_normalize_dense(vec)))
    return vectors


class EmbeddingRetriever:
    """Dense vector cosine retriever supporting sentence-transformers, custom embed_fn, or offline signed projection."""

    retriever_type = "embedding"

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        model_name: str = "all-MiniLM-L6-v2",
        embed_fn: EmbedFunction | None = None,
        allow_hashed_fallback: bool = True,
    ) -> None:
        self.chunks: tuple[Chunk, ...] = tuple(chunks)
        self.model_name = model_name.strip() or "all-MiniLM-L6-v2"
        self._embed_fn: EmbedFunction
        self.backend_name: str

        if embed_fn is not None:
            self._embed_fn = embed_fn
            self.backend_name = "custom_embed_fn"
        else:
            st_fn = self._try_load_sentence_transformer(self.model_name)
            if st_fn is not None:
                self._embed_fn = st_fn
                self.backend_name = f"sentence_transformers:{self.model_name}"
            elif allow_hashed_fallback:
                self._embed_fn = _offline_hashed_embed
                self.backend_name = "offline_hashed_dense_fallback"
            else:
                raise ImportError(
                    "sentence-transformers is not installed or could not load model "
                    f"'{self.model_name}'. Install optional [embeddings] dependency or enable fallback."
                )

        self._chunk_vectors: list[tuple[float, ...]] = []
        if self.chunks:
            raw_vecs = self._embed_fn([c.text for c in self.chunks])
            self._chunk_vectors = [_normalize_dense(v) for v in raw_vecs]

    @staticmethod
    def _try_load_sentence_transformer(model_name: str) -> EmbedFunction | None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            return None

        def _encode(texts: Sequence[str]) -> list[list[float]]:
            arr = model.encode(list(texts), normalize_embeddings=True)
            return [[float(x) for x in row] for row in arr]

        return _encode

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        relevance_threshold: float = 0.1,
    ) -> list[RetrievedChunk]:
        """Return up to top_k chunks whose dense cosine similarity meets relevance_threshold."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not 0.0 <= relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be between 0.0 and 1.0")

        cleaned_query = query.strip()
        if not cleaned_query or not self.chunks:
            return []

        raw_q = self._embed_fn([cleaned_query])
        if not raw_q:
            return []
        q_vec = _normalize_dense(raw_q[0])

        scored: list[tuple[float, Chunk]] = []
        for chunk, c_vec in zip(self.chunks, self._chunk_vectors, strict=True):
            sim = min(1.0, max(0.0, _dense_cosine(q_vec, c_vec)))
            if sim > 0.0 and sim >= relevance_threshold:
                scored.append((sim, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            RetrievedChunk(chunk=chunk, score=round(score, 4), rank=rank)
            for rank, (score, chunk) in enumerate(scored[:top_k], start=1)
        ]


def create_retriever(
    chunks: Sequence[Chunk],
    *,
    retriever_type: Literal["tfidf", "embedding"] = "tfidf",
    embedding_model: str = "all-MiniLM-L6-v2",
    embed_fn: EmbedFunction | None = None,
    allow_hashed_fallback: bool = True,
) -> TFIDFRetriever | EmbeddingRetriever:
    """Factory returning the configured TF-IDF or Embedding retriever over chunks."""
    if retriever_type == "tfidf":
        return TFIDFRetriever(chunks)
    if retriever_type == "embedding":
        return EmbeddingRetriever(
            chunks,
            model_name=embedding_model,
            embed_fn=embed_fn,
            allow_hashed_fallback=allow_hashed_fallback,
        )
    raise ValueError(f"Unsupported retriever_type '{retriever_type}'. Expected 'tfidf' or 'embedding'.")
