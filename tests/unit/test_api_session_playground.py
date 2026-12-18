"""Backend tests for session credential isolation, dynamic OpenRouter catalog, Playground, and multi-model comparison."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.config import DATASETS_DIR
from backend.app.main import create_app
from backend.app.services import OpenRouterCatalogService, SessionCredentialStore
from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.schemas import JudgeInput, JudgeResult
from eval_platform.providers import OpenRouterProvider


def test_session_credential_store_isolation_expiry_and_masking() -> None:
    store = SessionCredentialStore(ttl_seconds=60)
    secret_a = "sk-or-v1-alpha-user-secret-1234"
    secret_b = "sk-or-v1-beta-user-secret-9876"

    rec_a = store.connect(
        None,
        provider="openrouter",
        api_key=secret_a,
        generation_model="openai/gpt-4o-mini",
        judge_model="anthropic/claude-3.5-sonnet",
    )
    rec_b = store.connect(
        None,
        provider="openrouter",
        api_key=secret_b,
        generation_model="meta-llama/llama-3-8b-instruct:free",
    )

    assert rec_a.session_id != rec_b.session_id
    assert rec_a.masked_key is not None and secret_a not in rec_a.masked_key
    assert rec_b.masked_key is not None and secret_b not in rec_b.masked_key
    assert store.get(rec_a.session_id).api_key.get_secret_value() == secret_a  # type: ignore[union-attr]
    assert store.get(rec_b.session_id).api_key.get_secret_value() == secret_b  # type: ignore[union-attr]

    # Disconnecting A does not affect B
    cleared_a = store.disconnect(rec_a.session_id)
    assert cleared_a.api_key is None
    assert cleared_a.env_fallback_disabled is True
    assert store.get(rec_b.session_id) is not None

    # Expired session is evicted
    with store._lock:
        store._sessions[rec_b.session_id] = store._sessions[rec_b.session_id].model_copy(
            update={"expires_at": datetime.now(timezone.utc) - timedelta(seconds=5)}
        )
    assert store.get(rec_b.session_id) is None


def test_dynamic_openrouter_catalog_normalization_and_judge_400_fallback() -> None:
    def _mock_models(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "nvidia/nemotron-3-ultra-550b-a55b:free",
                            "name": "Nemotron 3 Ultra (Free)",
                            "context_length": 131072,
                            "pricing": {"prompt": "0", "completion": "0"},
                            "supported_parameters": ["temperature", "response_format", "tools"],
                            "description": "Free tier model",
                        },
                        {
                            "id": "openai/gpt-4o-mini",
                            "name": "GPT-4o mini",
                            "context_length": 128000,
                            "pricing": {"prompt": "0.00000015", "completion": "0.0000006"},
                            "supported_parameters": ["temperature", "tools"],
                        },
                    ]
                },
            )
        return httpx.Response(404)

    orig_client = httpx.Client
    svc = OpenRouterCatalogService(cache_ttl_seconds=60)
    import sys

    cat_mod = sys.modules["backend.app.services.openrouter_catalog"]
    orig_cat_client = cat_mod.httpx.Client
    cat_mod.httpx.Client = lambda *a, **kw: orig_client(
        *a, transport=httpx.MockTransport(_mock_models), **kw
    )
    try:
        items = svc.list_models(base_url="https://openrouter.ai/api/v1")
    finally:
        cat_mod.httpx.Client = orig_cat_client

    assert len(items) == 2
    assert items[0].is_free is True
    assert items[0].supports_json_mode is True
    assert items[1].prompt_price_per_million == pytest.approx(0.15)
    assert items[1].supports_json_mode is False

    # Test LLMJudge capability fallback when response_format triggers HTTP 400
    calls: list[dict] = []

    def _judge_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format not supported"}})
        valid_json = json.dumps(
            {
                "relevance_score": 5,
                "groundedness_score": 5,
                "groundedness_status": "applicable",
                "completeness_score": 5,
                "explanations": {
                    "relevance": "Directly answers.",
                    "groundedness": "Supported by context.",
                    "completeness": "Covers key fact.",
                },
                "overall_summary": "Accurate answer.",
                "flags": {"has_unsupported_claims": False, "has_missing_information": False},
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "test/no-schema-model",
                "choices": [{"message": {"role": "assistant", "content": valid_json}, "finish_reason": "stop"}],
            },
        )

    provider = OpenRouterProvider(
        api_key="sk-or-test-key",
        default_model="test/no-schema-model",
        client=orig_client(transport=httpx.MockTransport(_judge_transport)),
    )
    judge = LLMJudge(provider=provider, use_structured_output=True)
    outcome = judge.evaluate(
        JudgeInput(
            question="What is HTTP 201?",
            answer="201 Created.",
            context="201 Created indicates resource creation.",
        )
    )
    assert isinstance(outcome, JudgeResult)
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]


def test_api_session_connect_playground_dataset_delete_and_multi_model_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "stage_dynamic.sqlite3"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("LLM_MOCK_MODE", "true")

    app = create_app()
    client_a = TestClient(app)
    client_b = TestClient(app)
    secret_a = "sk-or-session-alpha-secret-4321"

    with client_a, client_b:
        # Session A connects dynamic key; raw secret never returns in JSON
        conn = client_a.post(
            "/api/providers/connect",
            json={
                "provider": "openrouter",
                "api_key": secret_a,
                "generation_model": "openai/gpt-4o-mini",
                "judge_model": "anthropic/claude-3.5-haiku",
            },
        )
        assert conn.status_code == 200
        cdata = conn.json()
        assert cdata["connected"] is True
        assert cdata["credential_source"] == "session"
        assert secret_a not in conn.text
        assert cdata["generation_model"] == "openai/gpt-4o-mini"
        assert cdata["judge_model"] == "anthropic/claude-3.5-haiku"

        # Session B must NOT see Session A's secret or generation model override
        status_b = client_b.get("/api/providers/status")
        assert status_b.status_code == 200
        assert status_b.json()["credential_source"] != "session"
        assert status_b.json()["generation_model"] != "openai/gpt-4o-mini"

        # Disconnect Session A cleanly clears session
        disc_a = client_a.post("/api/providers/disconnect")
        assert disc_a.status_code == 200
        assert disc_a.json()["connected"] is False

        # Playground single + side-by-side compare
        pg_gen = client_a.post(
            "/api/playground/generate",
            json={
                "provider_mode": "mock",
                "prompt": "Explain HTTP 201 Created.",
            },
        )
        assert pg_gen.status_code == 200
        assert pg_gen.json()["is_mock"] is True
        assert pg_gen.json()["content"]

        pg_cmp = client_a.post(
            "/api/playground/compare",
            json={
                "prompt": "Explain HTTP 201 Created.",
                "left_provider_mode": "mock",
                "left_model": "mock-default",
                "right_provider_mode": "mock",
                "right_model": "mock-alt",
            },
        )
        assert pg_cmp.status_code == 200
        assert pg_cmp.json()["left"]["content"]
        assert pg_cmp.json()["right"]["content"]

        # Multi-model comparison & missing routes (GET /api/evaluations, GET /api/experiments/{id}, DELETE dataset)
        exp = client_a.post(
            "/api/experiments",
            params={"db_path": str(db_path)},
            json={"name": "multi-cmp-exp"},
        )
        assert exp.status_code == 201
        exp_id = exp.json()["experiment"]["experiment_id"]

        cmp_models = client_a.post(
            "/api/compare/models",
            params={"db_path": str(db_path)},
            json={
                "dataset_name": "sample_eval.jsonl",
                "targets": [
                    {"provider_mode": "mock", "model_name": "mock-a", "label": "Mock A"},
                    {"provider_mode": "mock", "model_name": "mock-b", "label": "Mock B"},
                ],
                "run_judge": True,
                "persist": True,
            },
        )
        assert cmp_models.status_code == 200
        assert len(cmp_models.json()["entries"]) == 2
        assert len(cmp_models.json()["tradeoff_notes"]) >= 2

        evals_list = client_a.get("/api/evaluations", params={"db_path": str(db_path)})
        assert evals_list.status_code == 200
        assert len(evals_list.json()["evaluations"]) >= 2

        exp_detail = client_a.get(
            f"/api/experiments/{exp_id}", params={"db_path": str(db_path)}
        )
        assert exp_detail.status_code == 200
        assert exp_detail.json()["experiment"]["name"] == "multi-cmp-exp"

        # Protected built-in dataset cannot be deleted; temporary upload can be deleted cleanly
        assert client_a.delete("/api/datasets/phase5_eval.jsonl").status_code == 403
        temp_name = "test_delete_tmp.jsonl"
        row = json.dumps(
            {
                "id": "del-1",
                "category": "qa",
                "input": "What is 2+2?",
                "expected_behavior": "Say 4",
                "expected_phrases": ["4"],
            }
        )
        up = client_a.post(
            "/api/datasets",
            params={"overwrite": "true"},
            files={"file": (temp_name, (row + "\n").encode("utf-8"), "application/jsonl")},
        )
        assert up.status_code == 201
        del_resp = client_a.delete(f"/api/datasets/{temp_name}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert not (DATASETS_DIR / temp_name).exists()
