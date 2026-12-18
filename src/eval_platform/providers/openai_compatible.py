"""OpenAI-compatible HTTP LLM provider built on httpx."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic import SecretStr

from eval_platform.config import Settings
from eval_platform.providers.base import (
    LLMResponse,
    Message,
    ProviderConfigError,
    ProviderError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
    TokenUsage,
    ToolCall,
    log_provider_call,
)


class OpenAICompatibleProvider:
    """HTTP client adapter for OpenAI-compatible chat completion APIs."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None,
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-4o-mini",
        timeout_seconds: float = 30.0,
        default_prompt_version: str = "v1",
        client: httpx.Client | None = None,
    ) -> None:
        secret = self._normalize_api_key(api_key)
        if secret is None:
            raise ProviderConfigError(
                "LLM_API_KEY is required when provider_mode is 'openai_compatible'."
            )

        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ProviderConfigError("LLM_BASE_URL must be a non-empty URL.")

        cleaned_model = default_model.strip()
        if not cleaned_model:
            raise ProviderConfigError("LLM_MODEL must be a non-empty model name.")

        if timeout_seconds <= 0:
            raise ProviderConfigError("LLM_TIMEOUT_SECONDS must be greater than 0.")

        self._api_key = secret
        self.base_url = cleaned_url
        self.default_model = cleaned_model
        self.timeout_seconds = float(timeout_seconds)
        self.default_prompt_version = default_prompt_version.strip() or "v1"
        self._client = client

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        client: httpx.Client | None = None,
    ) -> OpenAICompatibleProvider:
        """Instantiate provider from validated Settings without exposing secrets."""
        return cls(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            default_model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            default_prompt_version=settings.prompt_version,
            client=client,
        )

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleProvider(base_url={self.base_url!r}, "
            f"default_model={self.default_model!r}, timeout_seconds={self.timeout_seconds!r})"
        )

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        prompt_version: str | None = None,
        logprobs: bool = False,
    ) -> LLMResponse:
        """Call the /chat/completions endpoint and return a normalized LLMResponse."""
        if not messages:
            raise ValueError("messages must not be empty")

        target_model = (model or self.default_model).strip() or self.default_model
        effective_prompt_version = (
            (prompt_version or self.default_prompt_version).strip()
            or self.default_prompt_version
        )

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [self._serialize_message(msg) for msg in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if logprobs:
            payload["logprobs"] = True

        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        endpoint = f"{self.base_url}/chat/completions"

        started = time.perf_counter()
        timestamp = datetime.now(timezone.utc)

        try:
            response = self._post_json(endpoint, headers, payload)
        except httpx.TimeoutException as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            log_provider_call(
                provider=self.provider_name,
                model=target_model,
                prompt_version=effective_prompt_version,
                timestamp=timestamp,
                latency_ms=latency_ms,
                status="timeout",
            )
            raise ProviderTimeoutError(
                f"Request to {endpoint} timed out after {self.timeout_seconds}s."
            ) from exc
        except httpx.RequestError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            log_provider_call(
                provider=self.provider_name,
                model=target_model,
                prompt_version=effective_prompt_version,
                timestamp=timestamp,
                latency_ms=latency_ms,
                status="request_error",
            )
            raise ProviderError(
                f"Network error calling {endpoint}: {type(exc).__name__}"
            ) from exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        if response.status_code >= 400:
            log_provider_call(
                provider=self.provider_name,
                model=target_model,
                prompt_version=effective_prompt_version,
                timestamp=timestamp,
                latency_ms=latency_ms,
                status=f"http_{response.status_code}",
            )
            raise ProviderHTTPError(
                response.status_code,
                self._extract_safe_http_error(response),
            )

        try:
            data = response.json()
        except ValueError as exc:
            log_provider_call(
                provider=self.provider_name,
                model=target_model,
                prompt_version=effective_prompt_version,
                timestamp=timestamp,
                latency_ms=latency_ms,
                status="invalid_json",
            )
            raise ProviderResponseError("Provider returned invalid JSON.") from exc

        parsed = self._parse_response_payload(
            data=data,
            fallback_model=target_model,
            prompt_version=effective_prompt_version,
            timestamp=timestamp,
            latency_ms=latency_ms,
        )

        log_provider_call(
            provider=self.provider_name,
            model=parsed.model,
            prompt_version=effective_prompt_version,
            timestamp=timestamp,
            latency_ms=latency_ms,
            status="ok",
        )
        return parsed

    def _post_json(
        self, endpoint: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> httpx.Response:
        if self._client is not None:
            return self._client.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.post(endpoint, headers=headers, json=payload)

    @staticmethod
    def _normalize_api_key(api_key: str | SecretStr | None) -> SecretStr | None:
        if api_key is None:
            return None
        if isinstance(api_key, SecretStr):
            raw = api_key.get_secret_value().strip()
            return SecretStr(raw) if raw else None
        cleaned = api_key.strip()
        return SecretStr(cleaned) if cleaned else None

    @staticmethod
    def _serialize_message(message: Message) -> dict[str, Any]:
        serialized: dict[str, Any] = {
            "role": message.role,
            "content": message.content,
        }
        if message.name is not None:
            serialized["name"] = message.name
        if message.tool_call_id is not None:
            serialized["tool_call_id"] = message.tool_call_id
        return serialized

    def _extract_safe_http_error(self, response: httpx.Response) -> str:
        secret = self._api_key.get_secret_value()
        try:
            payload = response.json()
        except ValueError:
            return "Upstream provider returned an error response."

        if isinstance(payload, dict):
            error_obj = payload.get("error")
            if isinstance(error_obj, dict) and isinstance(error_obj.get("message"), str):
                message = error_obj["message"].strip()
                if secret and secret in message:
                    message = message.replace(secret, "[REDACTED]")
                return message or "Upstream provider returned an error."
        return "Upstream provider returned an error response."

    def _parse_response_payload(
        self,
        *,
        data: Any,
        fallback_model: str,
        prompt_version: str,
        timestamp: datetime,
        latency_ms: float,
    ) -> LLMResponse:
        if not isinstance(data, dict):
            raise ProviderResponseError("Provider response JSON must be an object.")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("Provider response missing non-empty 'choices' list.")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise ProviderResponseError("Provider choice entry must be an object.")

        message_obj = first_choice.get("message")
        if not isinstance(message_obj, dict):
            raise ProviderResponseError("Provider choice missing 'message' object.")

        raw_content = message_obj.get("content")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            raise ProviderResponseError("Provider message 'content' must be a string or null.")

        tool_calls = self._parse_tool_calls(message_obj.get("tool_calls"))
        usage = self._parse_usage(data.get("usage"))
        sequence_probability = self._parse_sequence_probability(first_choice)
        response_model = data.get("model")
        model_name = (
            response_model.strip()
            if isinstance(response_model, str) and response_model.strip()
            else fallback_model
        )
        finish_reason = first_choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason.strip():
            finish_reason = "stop"

        raw_metadata: dict[str, Any] = {}
        if isinstance(data.get("id"), str):
            raw_metadata["response_id"] = data["id"]

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=model_name,
            prompt_version=prompt_version,
            timestamp=timestamp,
            latency_ms=latency_ms,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            sequence_probability=sequence_probability,
            raw_metadata=raw_metadata,
        )

    @staticmethod
    def _parse_sequence_probability(first_choice: dict[str, Any]) -> float | None:
        """Compute geometric-mean token probability strictly from finite logprobs when supplied."""
        lp_obj = first_choice.get("logprobs")
        if not isinstance(lp_obj, dict):
            return None
        content_lps = lp_obj.get("content")
        if not isinstance(content_lps, list) or not content_lps:
            return None
        log_values: list[float] = []
        for entry in content_lps:
            if not isinstance(entry, dict):
                continue
            val = entry.get("logprob")
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
                and float(val) <= 0.0
            ):
                log_values.append(float(val))
        if not log_values:
            return None
        mean_lp = sum(log_values) / len(log_values)
        prob = math.exp(mean_lp)
        return round(min(1.0, max(0.0, prob)), 6)

    @staticmethod
    def _parse_tool_calls(raw_tool_calls: Any) -> list[ToolCall]:
        if raw_tool_calls is None:
            return []
        if not isinstance(raw_tool_calls, list):
            raise ProviderResponseError("Provider message 'tool_calls' must be a list.")

        parsed_calls: list[ToolCall] = []
        for idx, item in enumerate(raw_tool_calls):
            if not isinstance(item, dict):
                raise ProviderResponseError(f"Tool call at index {idx} must be an object.")
            call_id = item.get("id")
            function_obj = item.get("function")
            if not isinstance(call_id, str) or not call_id.strip():
                raise ProviderResponseError(f"Tool call at index {idx} missing valid 'id'.")
            if not isinstance(function_obj, dict):
                raise ProviderResponseError(f"Tool call at index {idx} missing 'function' object.")

            name = function_obj.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ProviderResponseError(f"Tool call at index {idx} missing function 'name'.")

            raw_args = function_obj.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    arguments = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError as exc:
                    raise ProviderResponseError(
                        f"Tool call '{name}' has invalid JSON arguments."
                    ) from exc
            elif isinstance(raw_args, dict):
                arguments = raw_args
            else:
                raise ProviderResponseError(
                    f"Tool call '{name}' arguments must be a JSON string or object."
                )

            if not isinstance(arguments, dict):
                raise ProviderResponseError(
                    f"Tool call '{name}' arguments must decode to a JSON object."
                )

            parsed_calls.append(ToolCall(id=call_id, name=name, arguments=arguments))

        return parsed_calls

    @staticmethod
    def _parse_usage(raw_usage: Any) -> TokenUsage | None:
        if raw_usage is None:
            return None
        if not isinstance(raw_usage, dict):
            raise ProviderResponseError("Provider 'usage' must be an object.")

        prompt_tokens = raw_usage.get("prompt_tokens")
        completion_tokens = raw_usage.get("completion_tokens")
        total_tokens = raw_usage.get("total_tokens")
        if (
            isinstance(prompt_tokens, int)
            and isinstance(completion_tokens, int)
            and isinstance(total_tokens, int)
        ):
            return TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
        return None
