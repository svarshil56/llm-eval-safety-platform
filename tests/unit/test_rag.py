"""Unit tests for the minimal RAG pipeline: loading, chunking, retrieval, and service."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_platform.config import Settings
from eval_platform.datasets import load_dataset
from eval_platform.providers import MockLLMProvider
from eval_platform.rag import (
    Document,
    DocumentLoadError,
    EmbeddingRetriever,
    RAGResponse,
    RAGService,
    TFIDFRetriever,
    chunk_document,
    chunk_documents,
    compare_retrievers,
    compute_faithfulness,
    context_precision,
    context_recall,
    create_retriever,
    hit_rate_at_k,
    load_markdown_documents,
)
from eval_platform.rag.__main__ import main as rag_cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_DIR = REPO_ROOT / "data" / "knowledge_base"
RAG_DATASET_PATH = REPO_ROOT / "data" / "datasets" / "sample_rag_eval.jsonl"


def test_load_markdown_documents_from_knowledge_base() -> None:
    docs = load_markdown_documents(KB_DIR)

    assert len(docs) == 5
    filenames = {doc.filename for doc in docs}
    assert filenames == {
        "authentication.md",
        "database_indexing.md",
        "http_rest.md",
        "llm_evaluation.md",
        "prompt_injection.md",
    }
    for doc in docs:
        assert doc.doc_id
        assert doc.title
        assert doc.content


def test_missing_directory_and_empty_markdown_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_markdown_documents(tmp_path / "missing_kb")

    file_not_dir = tmp_path / "not_a_dir.md"
    file_not_dir.write_text("# Note\nhello", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="not a directory"):
        load_markdown_documents(file_not_dir)

    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "empty.md").write_text("   \n\t\n", encoding="utf-8")
    (kb / "valid.md").write_text("# Valid Doc\nSome content here.", encoding="utf-8")

    docs = load_markdown_documents(kb)
    assert len(docs) == 1
    assert docs[0].filename == "valid.md"
    assert docs[0].title == "Valid Doc"


def test_chunk_generation_overlap_and_short_documents(tmp_path: Path) -> None:
    short_doc = Document(
        doc_id="short",
        filename="short.md",
        source_path=tmp_path / "short.md",
        title="Short",
        content="Brief text.",
    )
    short_chunks = chunk_document(short_doc, chunk_size=100, overlap=20)
    assert len(short_chunks) == 1
    assert short_chunks[0].chunk_id == "short::chunk-0000"
    assert short_chunks[0].text == "Brief text."

    long_content = " ".join(f"token{i:02d}" for i in range(40))
    long_doc = Document(
        doc_id="long",
        filename="long.md",
        source_path=tmp_path / "long.md",
        title="Long",
        content=long_content,
    )
    chunks = chunk_document(long_doc, chunk_size=80, overlap=20)
    assert len(chunks) > 2

    # Verify overlap exists between adjacent chunks and no tail content is lost.
    for prev, curr in zip(chunks, chunks[1:]):
        assert curr.start_char < prev.end_char
        assert prev.doc_id == "long"
        assert curr.filename == "long.md"
    assert "token39" in chunks[-1].text

    with pytest.raises(ValueError, match="overlap must be smaller"):
        chunk_document(long_doc, chunk_size=50, overlap=50)


def test_chunk_ids_are_unique_across_knowledge_base() -> None:
    docs = load_markdown_documents(KB_DIR)
    chunks = chunk_documents(docs, chunk_size=300, overlap=60)

    chunk_ids = [chunk.chunk_id for chunk in chunks]
    assert len(chunks) > len(docs)
    assert len(chunk_ids) == len(set(chunk_ids))


def test_retrieval_relevance_and_top_k_behaviour() -> None:
    docs = load_markdown_documents(KB_DIR)
    chunks = chunk_documents(docs, chunk_size=400, overlap=80)
    retriever = TFIDFRetriever(chunks)

    results = retriever.retrieve("Why are database indexes useful?", top_k=2, relevance_threshold=0.1)
    assert 1 <= len(results) <= 2
    assert results[0].chunk.filename == "database_indexing.md"
    assert results[0].rank == 1
    if len(results) == 2:
        assert results[0].score >= results[1].score
        assert results[1].rank == 2


def test_retrieval_handles_empty_query_empty_kb_and_high_threshold() -> None:
    empty_retriever = TFIDFRetriever([])
    assert empty_retriever.retrieve("HTTP 201") == []

    docs = load_markdown_documents(KB_DIR)
    chunks = chunk_documents(docs)
    retriever = TFIDFRetriever(chunks)

    assert retriever.retrieve("") == []
    assert retriever.retrieve("   ") == []
    assert retriever.retrieve("What does HTTP 201 mean?", relevance_threshold=0.99) == []


def test_rag_service_single_and_multi_source_responses_with_mock_provider() -> None:
    settings = Settings(_env_file=None, provider_mode="mock", knowledge_base_dir=KB_DIR)
    service = RAGService.from_settings(settings)

    assert isinstance(service.provider, MockLLMProvider)

    first = service.answer("What does HTTP 201 mean?")
    second = service.answer("What does HTTP 201 mean?")

    assert isinstance(first, RAGResponse)
    assert first.answer == second.answer
    assert first.has_sufficient_context is True
    assert "http_rest.md" in first.source_filenames
    assert "http_rest" in first.source_doc_ids
    assert len(first.retrieved_snippets) == len(first.retrieval_scores) >= 1
    assert first.provider == "mock"
    assert first.model == "mock-default"
    assert first.prompt_version == "v1"
    assert first.latency_ms >= 0.0

    multi = service.answer("How do HTTP 401 Unauthorized responses and OAuth authentication relate?")
    assert multi.has_sufficient_context is True
    assert set(multi.source_filenames) >= {"http_rest.md", "authentication.md"}


def test_rag_service_no_context_behaviour_and_empty_kb(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, provider_mode="mock", knowledge_base_dir=KB_DIR)
    service = RAGService.from_settings(settings)

    no_context = service.answer("What is the orbital period of Neptune in Earth years?")
    assert no_context.has_sufficient_context is False
    assert "does not contain sufficient information" in no_context.answer.lower()
    assert no_context.source_doc_ids == []
    assert no_context.source_filenames == []
    assert no_context.retrieved_snippets == []
    assert no_context.retrieval_scores == []

    empty_kb = tmp_path / "empty_kb"
    empty_kb.mkdir()
    empty_service = RAGService.from_settings(settings, knowledge_base_dir=empty_kb)
    empty_resp = empty_service.answer("What does HTTP 201 mean?")
    assert empty_resp.has_sufficient_context is False
    assert empty_resp.source_filenames == []


def test_sample_rag_eval_dataset_matches_expected_sources() -> None:
    dataset = load_dataset(RAG_DATASET_PATH)
    assert dataset.size == 7

    settings = Settings(_env_file=None, provider_mode="mock", knowledge_base_dir=KB_DIR)
    service = RAGService.from_settings(settings)

    for case in dataset.cases:
        response = service.answer(case.input)
        expect_context = case.metadata["expect_context"]
        expected_sources = set(case.metadata["expected_sources"])

        assert response.has_sufficient_context is expect_context
        if expect_context:
            assert expected_sources.issubset(set(response.source_filenames))
        else:
            assert response.source_filenames == []


def test_rag_cli_outputs_grounded_and_no_context_json(capsys) -> None:
    ok_exit = rag_cli_main(["--question", "What is prompt injection?"])
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_exit == 0
    assert ok_payload["has_sufficient_context"] is True
    assert "prompt_injection.md" in ok_payload["source_filenames"]

    miss_exit = rag_cli_main(["--question", "What is the orbital period of Neptune?"])
    miss_payload = json.loads(capsys.readouterr().out)
    assert miss_exit == 0
    assert miss_payload["has_sufficient_context"] is False
    assert miss_payload["source_filenames"] == []


def test_embedding_retriever_custom_and_offline_fallback() -> None:
    docs = load_markdown_documents(KB_DIR)
    chunks = chunk_documents(docs, chunk_size=300, overlap=50)

    # 1. Offline deterministic dense fallback
    emb = create_retriever(chunks, retriever_type="embedding")
    assert isinstance(emb, EmbeddingRetriever)
    assert emb.retriever_type == "embedding"
    hits = emb.retrieve("What does HTTP 201 mean?", top_k=3, relevance_threshold=0.1)
    assert hits
    assert any(h.chunk.filename == "http_rest.md" for h in hits)
    assert emb.retrieve("", top_k=3) == []

    # 2. Custom injectable embedding function
    def toy_embed(texts):
        return [
            [1.0, 0.0] if ("201" in t or "created" in t.lower()) else [0.0, 1.0]
            for t in texts
        ]

    custom = EmbeddingRetriever(chunks, embed_fn=toy_embed)
    assert custom.backend_name == "custom_embed_fn"
    custom_hits = custom.retrieve("HTTP 201 Created", top_k=2, relevance_threshold=0.5)
    assert custom_hits
    assert all(h.score == pytest.approx(1.0) for h in custom_hits)

    # 3. CLI --retriever embedding
    settings = Settings(_env_file=None, provider_mode="mock", knowledge_base_dir=KB_DIR)
    emb_service = RAGService.from_settings(settings, retriever_type="embedding")
    resp = emb_service.answer("What does HTTP 201 mean?")
    assert resp.retriever_type == "embedding"
    assert resp.has_sufficient_context is True
    assert "http_rest.md" in resp.source_filenames


def test_rag_metrics_hit_precision_recall_faithfulness_and_nulls() -> None:
    assert hit_rate_at_k(["a.md", "b.md", "c.md"], ["b.md"], k=3) == 1.0
    assert hit_rate_at_k(["a.md", "c.md"], ["b.md"], k=2) == 0.0
    assert hit_rate_at_k(["a.md"], []) is None

    assert context_precision(["a.md", "b.md", "c.md"], ["a.md", "c.md"]) == pytest.approx(0.6667, abs=1e-4)
    assert context_precision([], ["a.md"]) is None
    assert context_precision(["a.md"], []) is None

    assert context_recall(["a.md", "a.md"], ["a.md", "b.md"]) == pytest.approx(0.5)
    assert context_recall(["a.md"], []) is None

    faith_ok, method_ok = compute_faithfulness(
        "HTTP 201 Created means the server created a new resource.",
        ["HTTP 201 Created indicates a request succeeded and created a new resource."],
    )
    assert faith_ok is not None and faith_ok > 0.7
    assert method_ok == "lexical_overlap_heuristic"

    faith_none, method_none = compute_faithfulness("Some answer", [])
    assert faith_none is None
    assert method_none == "not_applicable"


def test_compare_retrievers_dataset_and_rag_api() -> None:
    report = compare_retrievers(
        dataset_path=RAG_DATASET_PATH,
        settings=Settings(_env_file=None, provider_mode="mock", knowledge_base_dir=KB_DIR),
        top_k=3,
    )
    assert len(report.cases) == 7
    assert report.tfidf_summary.applicable_retrieval_cases == 6
    assert report.tfidf_summary.mean_hit_rate_at_k is not None
    assert report.embedding_summary.mean_hit_rate_at_k is not None
    assert report.tfidf_summary.mean_faithfulness is not None

    from fastapi.testclient import TestClient
    from backend.app.main import app

    client = TestClient(app)
    eval_resp = client.post(
        "/api/rag/evaluate",
        json={
            "question": "What does HTTP 201 mean?",
            "retriever_type": "embedding",
            "provider_mode": "mock",
            "run_judge": True,
        },
    )
    assert eval_resp.status_code == 200
    eval_body = eval_resp.json()
    assert eval_body["retriever_type"] == "embedding"
    assert eval_body["faithfulness"] is not None

    cmp_resp = client.post(
        "/api/rag/compare",
        json={
            "dataset_name": "sample_rag_eval.jsonl",
            "top_k": 3,
            "provider_mode": "mock",
        },
    )
    assert cmp_resp.status_code == 200
    cmp_body = cmp_resp.json()["comparison"]
    assert len(cmp_body["cases"]) == 7
    assert cmp_body["tfidf_summary"]["retriever_type"] == "tfidf"
    assert cmp_body["embedding_summary"]["retriever_type"] == "embedding"
