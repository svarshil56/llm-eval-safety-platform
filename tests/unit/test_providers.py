"""Unit tests for LLM provider abstraction, mock provider, OpenAI-compatible provider, and logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from eval_platform.config import Settings
from eval_platform.providers import (
    LLMProvider,
    LLMResponse,
    Message,
    MockLLMProvider,
    MockRule,
    OpenAICompatibleProvider,
    ProviderConfigError,
    ProviderError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
    ToolCall,
    create_provider,
)
from eval_platform.providers.__main__ import main as provider_cli_main


def test_mock_provider_returns_deterministic_structured_responses() -> None:
    provider = MockLLMProvider(
        default_model="mock-v1",
        default_prompt_version="v1",
        rules=[
            MockRule(pattern="ping", response="pong", prompt_version="v1"),
            MockRule(pattern="ping", response="pong-v2", prompt_version="v2"),
        ],
    )

    assert isinstance(provider, LLMProvider)

    messages = [Message(role="user", content="Please ping the service.")]
    first = provider.generate(messages)
    second = provider.generate(messages)
    v2_response = provider.generate(messages, prompt_version="v2")

    assert first.content == "pong"
    assert second.content == "pong"
    assert first.provider == "mock"
    assert first.model == "mock-v1"
    assert first.prompt_version == "v1"
    assert first.usage is not None
    assert first.usage.total_tokens == first.usage.prompt_tokens + first.usage.completion_tokens
    assert v2_response.content == "pong-v2"
    assert v2_response.prompt_version == "v2"


def test_mock_provider_simulated_latency_and_fallback() -> None:
    provider = MockLLMProvider(simulated_latency_ms=15.0)
    response = provider.generate([Message(role="user", content="Summarize this short note.")])

    assert response.latency_ms >= 10.0
    assert "Deterministic response" in response.content


def test_provider_selection_defaults_to_mock_and_switches_to_real(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PROVIDER_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    mock_settings = Settings(_env_file=None)
    mock_provider = create_provider(mock_settings)
    assert isinstance(mock_provider, MockLLMProvider)

    real_settings = Settings(
        _env_file=None,
        provider_mode="openai_compatible",
        llm_api_key="sk-test-valid-key",
        llm_model="gpt-4o-mini",
        llm_timeout_seconds=10.0,
    )
    real_provider = create_provider(real_settings)
    assert isinstance(real_provider, OpenAICompatibleProvider)
    assert real_provider.default_model == "gpt-4o-mini"
    assert real_provider.timeout_seconds == 10.0


def test_real_provider_missing_key_raises_config_error() -> None:
    with pytest.raises(ProviderConfigError, match="LLM_API_KEY"):
        OpenAICompatibleProvider(api_key=None)

    with pytest.raises(ProviderConfigError, match="LLM_API_KEY"):
        OpenAICompatibleProvider(api_key="   ")

    settings = Settings(_env_file=None, provider_mode="openai_compatible", llm_api_key=None)
    with pytest.raises(ProviderConfigError, match="LLM_API_KEY"):
        create_provider(settings)


def test_openai_compatible_provider_parses_valid_response_and_tool_calls() -> None:
    secret_key = "sk-secret-do-not-leak"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == f"Bearer {secret_key}"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gpt-4o-mini"
        assert body["messages"][0]["role"] == "user"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "Checking calculator.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculator",
                                        "arguments": '{"expression": "2 + 2"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 8,
                    "total_tokens": 20,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        api_key=secret_key,
        default_model="gpt-4o-mini",
        client=client,
    )

    response = provider.generate(
        [Message(role="user", content="What is 2 + 2?")],
        prompt_version="v3",
    )

    assert response.provider == "openai_compatible"
    assert response.model == "gpt-4o-mini"
    assert response.prompt_version == "v3"
    assert response.content == "Checking calculator."
    assert response.finish_reason == "tool_calls"
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "calculator"
    assert response.tool_calls[0].arguments == {"expression": "2 + 2"}
    assert response.usage is not None
    assert response.usage.total_tokens == 20
    assert secret_key not in repr(provider)


def test_openai_compatible_provider_timeout_and_network_errors() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    timeout_client = httpx.Client(transport=httpx.MockTransport(timeout_handler))
    provider = OpenAICompatibleProvider(
        api_key="sk-timeout-secret",
        timeout_seconds=1.5,
        client=timeout_client,
    )

    with pytest.raises(ProviderTimeoutError, match="1.5s"):
        provider.generate([Message(role="user", content="Hello")])

    def network_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    network_client = httpx.Client(transport=httpx.MockTransport(network_handler))
    network_provider = OpenAICompatibleProvider(
        api_key="sk-network-secret",
        client=network_client,
    )

    with pytest.raises(ProviderError, match="ConnectError"):
        network_provider.generate([Message(role="user", content="Hello")])


def test_openai_compatible_provider_http_error_masks_secret() -> None:
    secret_key = "sk-sensitive-key-999"

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid API key provided: {secret_key}"}},
        )

    client = httpx.Client(transport=httpx.MockTransport(error_handler))
    provider = OpenAICompatibleProvider(api_key=secret_key, client=client)

    with pytest.raises(ProviderHTTPError) as exc_info:
        provider.generate([Message(role="user", content="Hello")])

    assert exc_info.value.status_code == 401
    assert secret_key not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


@pytest.mark.parametrize(
    "response_factory",
    [
        lambda: httpx.Response(200, content=b"{invalid json"),
        lambda: httpx.Response(200, json={"choices": []}),
        lambda: httpx.Response(200, json={"choices": [{"message": "not-a-dict"}]}),
        lambda: httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {"name": "calc", "arguments": "{bad"},
                                }
                            ],
                        }
                    }
                ]
            },
        ),
    ],
)
def test_openai_compatible_provider_rejects_malformed_responses(response_factory) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _request: response_factory())
    )
    provider = OpenAICompatibleProvider(api_key="sk-test-key", client=client)

    with pytest.raises(ProviderResponseError):
        provider.generate([Message(role="user", content="Hello")])


def test_provider_schemas_validate_required_fields() -> None:
    with pytest.raises(ValidationError):
        ToolCall(id=" ", name="calculator")

    with pytest.raises(ValidationError):
        LLMResponse(
            content="hi",
            provider="mock",
            model="mock-default",
            latency_ms=-1.0,
        )


def test_logging_captures_metadata_without_prompt_or_secret(caplog) -> None:
    secret_key = "sk-never-log-this-key"
    confidential_prompt = "CONFIDENTIAL_CUSTOMER_SSN_000_00_0000"

    def ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    provider = OpenAICompatibleProvider(api_key=secret_key, client=client)

    with caplog.at_level(logging.INFO, logger="eval_platform.providers"):
        provider.generate(
            [Message(role="user", content=confidential_prompt)],
            prompt_version="v-audit",
        )

    log_output = caplog.text
    assert "provider=openai_compatible" in log_output
    assert "model=gpt-4o-mini" in log_output
    assert "prompt_version=v-audit" in log_output
    assert "timestamp=" in log_output
    assert "latency_ms=" in log_output
    assert secret_key not in log_output
    assert confidential_prompt not in log_output


def test_provider_cli_runs_in_mock_mode(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PROVIDER_MODE", "mock")

    exit_code = provider_cli_main(["--prompt", "What is the HTTP status code?"])
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)

    assert exit_code == 0
    assert parsed["provider"] == "mock"
    assert "201" in parsed["content"]
