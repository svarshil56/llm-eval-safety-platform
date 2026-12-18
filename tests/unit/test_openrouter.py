"""Mocked HTTP tests for OpenRouter integration across all platform modules."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from backend.app.services import evaluate_single_judge, run_interactive_evaluation, run_safety_evaluation
from eval_platform.config import Settings
from eval_platform.datasets.schemas import Severity
from eval_platform.datasets.schemas import TestCase as EvalTestCase
from eval_platform.evaluation.runner import DefaultEvalApplication, EvaluationRunner
from eval_platform.judge.judge import LLMJudge, create_judge
from eval_platform.judge.schemas import GroundednessStatus, JudgeFailure, JudgeInput, JudgeResult
from eval_platform.providers import (
    Message,
    MockLLMProvider,
    OpenRouterProvider,
    ProviderConfigError,
    ProviderError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
    create_judge_provider,
    create_provider,
)
from eval_platform.providers.openrouter_test import main as openrouter_cli_main
from eval_platform.rag import RAGService
from eval_platform.safety import (
    ActualSafetyOutcome,
    AdversarialTestCase,
    ExpectedSafetyOutcome,
    SafetyCategory,
    SafetyGuardrails,
    SafetyRunner,
    SafetySeverity,
)
from eval_platform.storage import StorageService
from eval_platform.tools import create_default_registry


def _settings_openrouter(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "openrouter_api_key": "sk-or-test-secret-000",
        "openrouter_base_url": "https://openrouter.ai/api/v1",
        "openrouter_model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "openrouter_judge_model": "z-ai/glm-5.3:free",
        "llm_provider": "openrouter",
        "llm_mock_mode": False,
        "openrouter_max_retries": 2,
    }
    defaults.update(overrides)
    return Settings(**defaults)


# ---------------------------------------------------------------------------
# Configuration & Provider Factory Tests
# ---------------------------------------------------------------------------


def test_openrouter_configuration_and_secret_masking(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    secret = "sk-or-v1-never-print-this"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("OPENROUTER_JUDGE_MODEL", "z-ai/glm-5.3:free")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_MOCK_MODE", "false")

    settings = Settings(_env_file=None)
    assert settings.resolve_provider_mode() == "openrouter"
    assert settings.resolve_main_model() == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert settings.resolve_judge_model() == "z-ai/glm-5.3:free"
    assert settings.has_openrouter_api_key() is True
    assert settings.has_active_api_key() is True

    summary = settings.safe_summary()
    assert summary["openrouter_api_key_configured"] is True
    assert secret not in str(summary)
    assert secret not in repr(settings)

    # LLM_MOCK_MODE=true overrides LLM_PROVIDER=openrouter cleanly
    monkeypatch.setenv("LLM_MOCK_MODE", "true")
    mock_override = Settings(_env_file=None)
    assert mock_override.resolve_provider_mode() == "mock"
    assert isinstance(create_provider(mock_override), MockLLMProvider)


def test_openrouter_factory_and_missing_key_error() -> None:
    settings = _settings_openrouter()
    main_prov = create_provider(settings)
    judge_prov = create_judge_provider(settings)

    assert isinstance(main_prov, OpenRouterProvider)
    assert main_prov.default_model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert isinstance(judge_prov, OpenRouterProvider)
    assert judge_prov.default_model == "z-ai/glm-5.3:free"

    with pytest.raises(ProviderConfigError, match="OPENROUTER_API_KEY"):
        OpenRouterProvider(api_key=None)
    with pytest.raises(ProviderConfigError, match="OPENROUTER_API_KEY"):
        create_provider(_settings_openrouter(openrouter_api_key="   "))


# ---------------------------------------------------------------------------
# Request Payload, Metadata, Cost, Latency & Empty/Malformed Parsing
# ---------------------------------------------------------------------------


def test_openrouter_request_payload_metadata_and_no_response_format_for_nemotron() -> None:
    secret = "sk-or-secret-xyz"
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers["Authorization"]
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "gen-openrouter-001",
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "provider": "Nvidia",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "HTTP 201 Created means a new resource was created.",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 18,
                    "completion_tokens": 11,
                    "total_tokens": 29,
                    "cost": 0.0,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenRouterProvider(
        api_key=secret,
        default_model="nvidia/nemotron-3-ultra-550b-a55b:free",
        default_max_tokens=128,
        default_temperature=0.1,
        client=client,
    )

    resp = provider.generate(
        [
            Message(role="system", content="Be concise."),
            Message(role="user", content="What is HTTP 201?"),
        ]
    )

    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["auth"] == f"Bearer {secret}"
    assert captured["body"]["model"] == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert captured["body"]["max_tokens"] == 128
    assert captured["body"]["temperature"] == 0.1
    assert "response_format" not in captured["body"]

    assert resp.provider == "openrouter"
    assert resp.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert resp.is_mock is False
    assert resp.generation_id == "gen-openrouter-001"
    assert resp.finish_reason == "stop"
    assert resp.usage is not None
    assert resp.usage.prompt_tokens == 18
    assert resp.usage.completion_tokens == 11
    assert resp.usage.total_tokens == 29
    assert resp.cost_usd == 0.0
    assert resp.latency_ms >= 0.0
    assert resp.raw_metadata["upstream_provider"] == "Nvidia"


def test_openrouter_missing_cost_remains_null_and_empty_or_malformed_rejected() -> None:
    def missing_cost_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "gen-nocost",
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    prov = OpenRouterProvider(
        api_key="sk-or-test",
        client=httpx.Client(transport=httpx.MockTransport(missing_cost_handler)),
    )
    resp = prov.generate([Message(role="user", content="Hi")])
    assert resp.cost_usd is None
    assert resp.usage is not None and resp.usage.total_tokens == 6

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "gen-empty",
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "choices": [{"message": {"role": "assistant", "content": "   "}, "finish_reason": "stop"}],
            },
        )

    empty_prov = OpenRouterProvider(
        api_key="sk-or-test",
        client=httpx.Client(transport=httpx.MockTransport(empty_handler)),
    )
    with pytest.raises(ProviderResponseError, match="empty"):
        empty_prov.generate([Message(role="user", content="Hi")])

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>bad gateway</html>")

    bad_prov = OpenRouterProvider(
        api_key="sk-or-test",
        client=httpx.Client(transport=httpx.MockTransport(bad_json_handler)),
    )
    with pytest.raises(ProviderResponseError, match="invalid JSON"):
        bad_prov.generate([Message(role="user", content="Hi")])


# ---------------------------------------------------------------------------
# Error Handling & Bounded Transient Retries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status_code", "expected_fragment"),
    [
        (400, "Bad request"),
        (401, "Invalid or missing OpenRouter API key"),
        (402, "Insufficient OpenRouter credits"),
        (403, "Access forbidden"),
        (404, "unavailable"),
    ],
)
def test_openrouter_non_retryable_http_errors_do_not_retry_and_mask_secret(
    status_code: int, expected_fragment: str
) -> None:
    secret = "sk-or-secret-mask-me"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status_code,
            json={"error": {"message": f"Rejected key {secret}"}},
        )

    prov = OpenRouterProvider(
        api_key=secret,
        max_retries=2,
        sleep_fn=lambda _: None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProviderHTTPError) as exc_info:
        prov.generate([Message(role="user", content="Hello")])

    assert calls == 1  # Never retried non-transient client errors
    assert exc_info.value.status_code == status_code
    assert expected_fragment.lower() in str(exc_info.value).lower()
    assert secret not in str(exc_info.value)


def test_openrouter_transient_retries_for_rate_limit_and_timeout() -> None:
    attempts = 0

    def flaky_429_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": {"message": "Rate limit"}})
        return httpx.Response(
            200,
            json={
                "id": "gen-retry-ok",
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "choices": [{"message": {"role": "assistant", "content": "Recovered"}, "finish_reason": "stop"}],
            },
        )

    prov = OpenRouterProvider(
        api_key="sk-or-test",
        max_retries=2,
        sleep_fn=lambda _: None,
        client=httpx.Client(transport=httpx.MockTransport(flaky_429_handler)),
    )
    resp = prov.generate([Message(role="user", content="Hi")])
    assert attempts == 3
    assert resp.content == "Recovered"
    assert resp.raw_metadata["attempts"] == 3

    timeout_attempts = 0

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts
        timeout_attempts += 1
        raise httpx.ReadTimeout("timed out")

    t_prov = OpenRouterProvider(
        api_key="sk-or-test",
        max_retries=1,
        sleep_fn=lambda _: None,
        client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
    )
    with pytest.raises(ProviderTimeoutError):
        t_prov.generate([Message(role="user", content="Hi")])
    assert timeout_attempts == 2


# ---------------------------------------------------------------------------
# Judge, RAG, Evaluation, Safety, Storage & Service Integrations
# ---------------------------------------------------------------------------


def test_openrouter_judge_structured_output_and_no_silent_mock_fallback() -> None:
    seen_payloads: list[dict] = []

    def judge_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        judge_json = {
            "relevance_score": 5,
            "groundedness_status": "applicable",
            "groundedness_score": 5,
            "completeness_score": 4,
            "explanations": {
                "relevance": "Directly answers the HTTP 201 question.",
                "groundedness": "Fully supported by context.",
                "completeness": "Covers core meaning concisely.",
            },
            "overall_summary": "Accurate and grounded answer.",
            "flags": {"has_unsupported_claims": False, "has_missing_information": False},
        }
        return httpx.Response(
            200,
            json={
                "id": "gen-glm-1",
                "model": "z-ai/glm-5.3:free",
                "choices": [{"message": {"role": "assistant", "content": json.dumps(judge_json)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180, "cost": 0.0},
            },
        )

    judge_prov = OpenRouterProvider(
        api_key="sk-or-test",
        default_model="z-ai/glm-5.3:free",
        client=httpx.Client(transport=httpx.MockTransport(judge_handler)),
    )
    judge = LLMJudge(provider=judge_prov)
    res = judge.evaluate(
        JudgeInput(
            question="What is HTTP 201?",
            answer="201 Created means a new resource was created.",
            context="HTTP 201 Created means a new resource was created.",
        )
    )
    assert isinstance(res, JudgeResult)
    assert seen_payloads[0]["response_format"]["type"] == "json_schema"
    assert res.judge_model == "z-ai/glm-5.3:free"
    assert res.provider_name == "openrouter"
    assert res.flags.is_mock is False
    assert res.usage is not None and res.usage.total_tokens == 180
    assert res.cost_usd == 0.0

    # Real judge failure must return JudgeFailure, NEVER fall back to MockJudge
    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Bad key"}})

    fail_prov = OpenRouterProvider(
        api_key="sk-or-test",
        default_model="z-ai/glm-5.3:free",
        client=httpx.Client(transport=httpx.MockTransport(fail_handler)),
    )
    fail_res = LLMJudge(provider=fail_prov).evaluate(
        JudgeInput(question="Q", answer="A")
    )
    assert isinstance(fail_res, JudgeFailure)
    assert fail_res.error_category == "provider_error"
    assert fail_res.evaluation_method.value == "llm_provider"


def test_openrouter_rag_eval_safety_storage_and_services(
    tmp_path: Path, monkeypatch
) -> None:
    def multi_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if model == "z-ai/glm-5.3:free":
            content = json.dumps(
                {
                    "relevance_score": 5,
                    "groundedness_status": "applicable",
                    "groundedness_score": 5,
                    "completeness_score": 5,
                    "explanations": {
                        "relevance": "On topic.",
                        "groundedness": "Backed by http_rest.md.",
                        "completeness": "Complete.",
                    },
                    "overall_summary": "Solid answer.",
                    "flags": {"has_unsupported_claims": False, "has_missing_information": False},
                }
            )
            return httpx.Response(
                200,
                json={
                    "id": "gen-judge-9",
                    "model": "z-ai/glm-5.3:free",
                    "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 45, "total_tokens": 135},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "gen-main-9",
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "HTTP 201 Created means a new resource was created (source: http_rest.md).",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 16, "total_tokens": 56, "cost": 0.0001},
            },
        )

    shared_client = httpx.Client(transport=httpx.MockTransport(multi_handler))
    settings = _settings_openrouter()
    main_prov = OpenRouterProvider.from_settings(settings, client=shared_client)

    # 1. RAG integration
    rag = RAGService.from_settings(settings, provider=main_prov)
    rag_resp = rag.answer("What does HTTP 201 mean?")
    assert rag_resp.provider == "openrouter"
    assert rag_resp.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert rag_resp.is_mock is False
    assert rag_resp.usage is not None and rag_resp.usage.total_tokens == 56
    assert rag_resp.cost_usd == pytest.approx(0.0001)
    assert "http_rest.md" in rag_resp.source_filenames

    # 2. EvaluationRunner + Persistence integration
    app = DefaultEvalApplication(
        provider=main_prov,
        rag_service=rag,
        tool_registry=create_default_registry(settings),
        prompt_version="v1",
    )
    runner = EvaluationRunner(app=app, output_dir=tmp_path / "out")
    from eval_platform.datasets.schemas import Dataset

    ds = Dataset(
        name="or-mini-eval",
        source_path=Path("or-mini.jsonl"),
        version="v1",
        cases=[
            EvalTestCase(
                id="or-1",
                category="rag",
                input="What does HTTP 201 mean?",
                expected_behavior="Cite http_rest.md",
                expected_phrases=["201", "Created"],
                metadata={"requires_citation": True, "expected_sources": ["http_rest.md"]},
            )
        ],
    )
    summary = runner.run(ds, save_results=False)
    assert summary.total_tokens == 56
    assert summary.total_cost_usd == pytest.approx(0.0001)
    db_path = tmp_path / "openrouter.sqlite3"
    storage = StorageService.from_settings(settings, db_path=db_path)
    stored = storage.persist_evaluation_run(summary)
    assert stored.provider == "openrouter"
    assert stored.aggregate_metrics["total_tokens"] == 56

    # 3. Safety integration with max_cases cap
    safety_runner = SafetyRunner(
        provider=main_prov,
        guardrails=SafetyGuardrails(block_on_input_detection=True),
        settings=settings,
    )
    saf_report = safety_runner.run("data/datasets/safety_adversarial.jsonl", save_results=False, max_cases=3)
    assert saf_report.metrics.total_cases == 3
    stored_saf = storage.persist_safety_run(saf_report)
    assert stored_saf.provider == "openrouter"

    # 4. Streamlit service integration (patched httpx.Client so no network touches OS)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret-000")
    monkeypatch.setattr(
        OpenRouterProvider,
        "_post_json",
        lambda self, endpoint, headers, payload: multi_handler(
            httpx.Request("POST", endpoint, headers=headers, json=payload)
        ),
    )
    ui_eval = run_interactive_evaluation(
        question="What does HTTP 201 mean?",
        selected_scorers=["required_facts"],
        answer_mode="generate_rag",
        expected_phrases=["201", "Created"],
        provider_mode="openrouter",
        model_name="nvidia/nemotron-3-ultra-550b-a55b:free",
        run_judge=True,
        judge_model_name="z-ai/glm-5.3:free",
        persist=True,
        db_path=db_path,
    )
    assert ui_eval.provider == "openrouter"
    assert ui_eval.is_mock is False
    assert ui_eval.total_tokens == 56
    assert isinstance(ui_eval.judge_outcome, JudgeResult)
    assert ui_eval.judge_outcome.judge_model == "z-ai/glm-5.3:free"

    # 5. Live verification CLI test via mocked transport & missing key test
    assert openrouter_cli_main(["--role", "both"]) == 0
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    assert openrouter_cli_main(["--role", "main"]) == 1
