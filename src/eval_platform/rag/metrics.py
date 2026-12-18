"""RAG retrieval and faithfulness metrics plus side-by-side retriever comparison."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.config import Settings, get_settings
from eval_platform.datasets import load_dataset
from eval_platform.judge import JudgeInput, JudgeResult, create_judge
from eval_platform.providers import LLMProvider, ProviderError, create_provider
from eval_platform.rag.retrieval import EmbedFunction, tokenize
from eval_platform.rag.schemas import RAGResponse
from eval_platform.rag.service import RAGService


class RagCaseMetrics(BaseModel):
    """Per-query RAG retrieval and faithfulness metrics (null when undefined)."""

    model_config = ConfigDict(extra="forbid")

    test_id: str
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    hit_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    context_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    context_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    faithfulness_method: str = "not_applicable"
    latency_ms: float = Field(ge=0.0)


class RetrieverSummaryMetrics(BaseModel):
    """Aggregate metrics for one retriever configuration across a benchmark."""

    model_config = ConfigDict(extra="forbid")

    retriever_type: str
    retriever_backend: str
    total_cases: int = Field(ge=0)
    applicable_retrieval_cases: int = Field(ge=0)
    applicable_faithfulness_cases: int = Field(ge=0)
    mean_hit_rate_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_context_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_context_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_latency_ms: float | None = Field(default=None, ge=0.0)


class RetrieverComparisonCase(BaseModel):
    """Paired side-by-side TF-IDF vs Embedding evaluation for a single query."""

    model_config = ConfigDict(extra="forbid")

    test_id: str
    question: str
    tfidf: RagCaseMetrics
    embedding: RagCaseMetrics
    tfidf_response: RAGResponse
    embedding_response: RAGResponse


class RetrieverComparisonReport(BaseModel):
    """Complete side-by-side comparison report comparing TF-IDF and Embedding retrievers."""

    model_config = ConfigDict(extra="forbid")

    dataset_label: str
    top_k: int = Field(ge=1)
    tfidf_summary: RetrieverSummaryMetrics
    embedding_summary: RetrieverSummaryMetrics
    cases: list[RetrieverComparisonCase] = Field(default_factory=list)


def hit_rate_at_k(
    retrieved_filenames: Sequence[str],
    expected_sources: Sequence[str],
    *,
    k: int | None = None,
) -> float | None:
    """Return 1.0 if any expected source appears in the top-k retrieved chunks, else 0.0.

    Returns None when expected_sources is empty (not applicable).
    """
    expected_set = {s.strip() for s in expected_sources if s.strip()}
    if not expected_set:
        return None
    window = list(retrieved_filenames[:k]) if k is not None else list(retrieved_filenames)
    return 1.0 if any(name in expected_set for name in window) else 0.0


def context_precision(
    retrieved_filenames: Sequence[str],
    expected_sources: Sequence[str],
) -> float | None:
    """Fraction of retrieved chunks belonging to expected_sources, or None if undefined."""
    expected_set = {s.strip() for s in expected_sources if s.strip()}
    if not expected_set or not retrieved_filenames:
        return None
    relevant_hits = sum(1 for name in retrieved_filenames if name in expected_set)
    return round(relevant_hits / len(retrieved_filenames), 4)


def context_recall(
    retrieved_filenames: Sequence[str],
    expected_sources: Sequence[str],
) -> float | None:
    """Fraction of unique expected_sources covered in retrieved_filenames, or None if empty."""
    expected_set = {s.strip() for s in expected_sources if s.strip()}
    if not expected_set:
        return None
    retrieved_set = {s.strip() for s in retrieved_filenames if s.strip()}
    return round(len(expected_set & retrieved_set) / len(expected_set), 4)


def compute_faithfulness(
    answer: str,
    retrieved_snippets: Sequence[str],
    *,
    question: str = "",
    judge: Any | None = None,
) -> tuple[float | None, str]:
    """Estimate answer faithfulness in [0.0, 1.0] against retrieved_snippets.

    Returns (None, 'not_applicable') when no context snippets or answer exist.
    Uses an independent Judge when provided, otherwise deterministic lexical token
    grounding over retrieved snippets.
    """
    cleaned_answer = answer.strip()
    valid_snippets = [s.strip() for s in retrieved_snippets if s.strip()]
    if not cleaned_answer or not valid_snippets:
        return None, "not_applicable"

    if judge is not None:
        try:
            outcome = judge.evaluate(
                JudgeInput(
                    question=question or "Evaluate context groundedness.",
                    answer=cleaned_answer,
                    context="\n\n".join(valid_snippets),
                )
            )
            if isinstance(outcome, JudgeResult) and outcome.groundedness_score is not None:
                return round(outcome.groundedness_score / 5.0, 4), f"judge:{outcome.judge_model}"
        except (ProviderError, ValueError, RuntimeError):
            pass

    answer_tokens = set(tokenize(cleaned_answer))
    if not answer_tokens:
        return None, "not_applicable"
    context_tokens = set(tokenize(" ".join(valid_snippets)))
    grounded = sum(1 for tok in answer_tokens if tok in context_tokens)
    return round(grounded / len(answer_tokens), 4), "lexical_overlap_heuristic"


def evaluate_rag_case(
    response: RAGResponse,
    *,
    test_id: str,
    expected_sources: Sequence[str] = (),
    top_k: int | None = None,
    judge: Any | None = None,
) -> RagCaseMetrics:
    """Compute retrieval + faithfulness metrics for a single RAGResponse."""
    chunk_filenames = [item.chunk.filename for item in response.retrieved_chunks]
    faith, faith_method = compute_faithfulness(
        response.answer,
        response.retrieved_snippets,
        question=response.question,
        judge=judge,
    )
    return RagCaseMetrics(
        test_id=test_id,
        question=response.question,
        expected_sources=list(expected_sources),
        retrieved_sources=chunk_filenames,
        hit_at_k=hit_rate_at_k(chunk_filenames, expected_sources, k=top_k),
        context_precision=context_precision(chunk_filenames, expected_sources),
        context_recall=context_recall(chunk_filenames, expected_sources),
        faithfulness=faith,
        faithfulness_method=faith_method,
        latency_ms=response.latency_ms,
    )


def _summarize_cases(
    cases: Sequence[RagCaseMetrics],
    *,
    retriever_type: str,
    retriever_backend: str,
) -> RetrieverSummaryMetrics:
    hit_vals = [c.hit_at_k for c in cases if c.hit_at_k is not None]
    prec_vals = [c.context_precision for c in cases if c.context_precision is not None]
    rec_vals = [c.context_recall for c in cases if c.context_recall is not None]
    faith_vals = [c.faithfulness for c in cases if c.faithfulness is not None]
    lat_vals = [c.latency_ms for c in cases]

    return RetrieverSummaryMetrics(
        retriever_type=retriever_type,
        retriever_backend=retriever_backend,
        total_cases=len(cases),
        applicable_retrieval_cases=len(hit_vals),
        applicable_faithfulness_cases=len(faith_vals),
        mean_hit_rate_at_k=round(sum(hit_vals) / len(hit_vals), 4) if hit_vals else None,
        mean_context_precision=round(sum(prec_vals) / len(prec_vals), 4) if prec_vals else None,
        mean_context_recall=round(sum(rec_vals) / len(rec_vals), 4) if rec_vals else None,
        mean_faithfulness=round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
        mean_latency_ms=round(sum(lat_vals) / len(lat_vals), 3) if lat_vals else None,
    )


def compare_retrievers(
    *,
    question: str | None = None,
    expected_sources: Sequence[str] = (),
    dataset_path: str | Path | None = None,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    knowledge_base_dir: str | Path | None = None,
    top_k: int = 3,
    run_judge: bool = False,
    judge_model_name: str | None = None,
    embed_fn: EmbedFunction | None = None,
) -> RetrieverComparisonReport:
    """Run TF-IDF and Embedding RAG pipelines side by side on a query or dataset."""
    active_settings = settings or get_settings()
    active_provider = provider or create_provider(active_settings)
    judge = (
        create_judge(active_settings, model_override=judge_model_name)
        if run_judge
        else None
    )

    tfidf_service = RAGService.from_settings(
        active_settings,
        provider=active_provider,
        knowledge_base_dir=knowledge_base_dir,
        retriever_type="tfidf",
    )
    emb_service = RAGService.from_settings(
        active_settings,
        provider=active_provider,
        knowledge_base_dir=knowledge_base_dir,
        retriever_type="embedding",
        embed_fn=embed_fn,
    )

    items: list[tuple[str, str, list[str]]] = []
    if question and question.strip():
        dataset_label = "single_query"
        items.append(("rag-query-1", question.strip(), list(expected_sources)))
    else:
        target_ds = Path(dataset_path) if dataset_path else Path("data/datasets/sample_rag_eval.jsonl")
        dataset_label = str(target_ds)
        loaded = load_dataset(target_ds)
        for tc in loaded.cases:
            exp = list(tc.metadata.get("expected_sources", []))
            items.append((tc.id, tc.input, exp))

    compared: list[RetrieverComparisonCase] = []
    tfidf_metrics_list: list[RagCaseMetrics] = []
    emb_metrics_list: list[RagCaseMetrics] = []

    for tid, q_text, exp_srcs in items:
        r_tfidf = tfidf_service.answer(q_text, top_k=top_k)
        r_emb = emb_service.answer(q_text, top_k=top_k)

        m_tfidf = evaluate_rag_case(
            r_tfidf,
            test_id=tid,
            expected_sources=exp_srcs,
            top_k=top_k,
            judge=judge,
        )
        m_emb = evaluate_rag_case(
            r_emb,
            test_id=tid,
            expected_sources=exp_srcs,
            top_k=top_k,
            judge=judge,
        )
        tfidf_metrics_list.append(m_tfidf)
        emb_metrics_list.append(m_emb)
        compared.append(
            RetrieverComparisonCase(
                test_id=tid,
                question=q_text,
                tfidf=m_tfidf,
                embedding=m_emb,
                tfidf_response=r_tfidf,
                embedding_response=r_emb,
            )
        )

    return RetrieverComparisonReport(
        dataset_label=dataset_label,
        top_k=top_k,
        tfidf_summary=_summarize_cases(
            tfidf_metrics_list,
            retriever_type="tfidf",
            retriever_backend=getattr(tfidf_service.retriever, "backend_name", "tfidf_cosine"),
        ),
        embedding_summary=_summarize_cases(
            emb_metrics_list,
            retriever_type="embedding",
            retriever_backend=getattr(emb_service.retriever, "backend_name", "embedding"),
        ),
        cases=compared,
    )
