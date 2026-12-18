"""OpenRouter HTTP provider extending OpenAICompatibleProvider cleanly."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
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
    log_provider_call,
)
from eval_platform.providers.openai_compatible import OpenAICompatibleProvider

_TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_NON_RETRYABLE_STATUS_LABELS: dict[int, str] = {
    400: "Bad request or unsupported model parameters",
    401: "Invalid or missing OpenRouter API key",
    402: "Insufficient OpenRouter credits for requested model",
    403: "Access forbidden by OpenRouter or upstream provider",
    404: "Requested OpenRouter model or endpoint unavailable",
}


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenAI-compatible client tailored for OpenRouter with bounded transient retries."""

    provider_name = "openrouter"

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None,
        base_url: str = "https://openrouter.ai/api/v1",
        default_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free",
        timeout_seconds: float = 30.0,
        default_prompt_version: str = "v1",
        default_temperature: float = 0.0,
        default_max_tokens: int | None = None,
        max_retries: int = 2,
        app_title: str = "LLM Evaluation & Safety Platform",
        site_url: str | None = None,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        secret = self._normalize_api_key(api_key)
        if secret is None:
            raise ProviderConfigError(
                "OPENROUTER_API_KEY is required when provider is 'openrouter'."
            )
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ProviderConfigError("OPENROUTER_BASE_URL must be a non-empty URL.")
        cleaned_model = default_model.strip()
        if not cleaned_model:
            raise ProviderConfigError("OPENROUTER_MODEL must be a non-empty model ID.")
        if max_retries < 0:
            raise ProviderConfigError("OPENROUTER_MAX_RETRIES must be >= 0.")

        super().__init__(
            api_key=secret,
            base_url=cleaned_url,
            default_model=cleaned_model,
            timeout_seconds=timeout_seconds,
            default_prompt_version=default_prompt_version,
            client=client,
        )
        self.default_temperature = float(default_temperature)
        self.default_max_tokens = default_max_tokens
        self.max_retries = int(max_retries)
        self.app_title = app_title.strip() or "LLM Evaluation & Safety Platform"
        self.site_url = site_url.strip() if site_url and site_url.strip() else None
        self._sleep_fn = sleep_fn

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        model_override: str | None = None,
        client: httpx.Client | None = None,
    ) -> OpenRouterProvider:
        """Instantiate OpenRouterProvider from Settings without exposing API keys."""
        target_model = (
            model_override.strip()
            if model_override and model_override.strip()
            else settings.openrouter_model
        )
        return cls(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            default_model=target_model,
            timeout_seconds=settings.llm_timeout_seconds,
            default_prompt_version=settings.prompt_version,
            default_temperature=settings.openrouter_temperature,
            default_max_tokens=settings.openrouter_max_tokens,
            max_retries=settings.openrouter_max_retries,
            app_title=settings.openrouter_app_title,
            site_url=settings.openrouter_site_url,
            client=client,
        )

    def __repr__(self) -> str:
        return (
            f"OpenRouterProvider(base_url={self.base_url!r}, "
            f"default_model={self.default_model!r}, "
            f"timeout_seconds={self.timeout_seconds!r}, "
            f"max_retries={self.max_retries!r})"
        )

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        prompt_version: str | None = None,
        response_format: dict[str, Any] | None = None,
        logprobs: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request to OpenRouter with bounded transient retries."""
        if not messages:
            raise ValueError("messages must not be empty")

        target_model = (model or self.default_model).strip() or self.default_model
        effective_prompt_version = (
            (prompt_version or self.default_prompt_version).strip()
            or self.default_prompt_version
        )
        effective_temp = (
            self.default_temperature if temperature is None else float(temperature)
        )
        effective_max_tokens = (
            self.default_max_tokens if max_tokens is None else max_tokens
        )

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [self._serialize_message(msg) for msg in messages],
            "temperature": effective_temp,
        }
        if effective_max_tokens is not None:
            payload["max_tokens"] = effective_max_tokens
        if response_format is not None:
            payload["response_format"] = response_format
        if logprobs:
            payload["logprobs"] = True

        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "X-Title": self.app_title,
        }
        if self.site_url:
            headers["HTTP-Referer"] = self.site_url

        endpoint = f"{self.base_url}/chat/completions"
        total_attempts = 1 + self.max_retries

        for attempt in range(1, total_attempts + 1):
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
                if attempt < total_attempts:
                    self._sleep_fn(self._backoff_seconds(attempt))
                    continue
                raise ProviderTimeoutError(
                    f"Request to {endpoint} timed out after {self.timeout_seconds}s."
                ) from exc
            except (httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                log_provider_call(
                    provider=self.provider_name,
                    model=target_model,
                    prompt_version=effective_prompt_version,
                    timestamp=timestamp,
                    latency_ms=latency_ms,
                    status="network_error",
                )
                if attempt < total_attempts:
                    self._sleep_fn(self._backoff_seconds(attempt))
                    continue
                raise ProviderError(
                    f"Network error calling {endpoint}: {type(exc).__name__}"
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
                    f"Request error calling {endpoint}: {type(exc).__name__}"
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
                if response.status_code in _TRANSIENT_HTTP_STATUSES and attempt < total_attempts:
                    self._sleep_fn(self._backoff_seconds(attempt, response=response))
                    continue
                safe_msg = self._build_safe_http_error(response)
                raise ProviderHTTPError(response.status_code, safe_msg)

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
                raise ProviderResponseError("OpenRouter returned invalid JSON.") from exc

            parsed = self._parse_response_payload(
                data=data,
                fallback_model=target_model,
                prompt_version=effective_prompt_version,
                timestamp=timestamp,
                latency_ms=latency_ms,
            )

            if not parsed.content.strip() and not parsed.tool_calls:
                log_provider_call(
                    provider=self.provider_name,
                    model=parsed.model,
                    prompt_version=effective_prompt_version,
                    timestamp=timestamp,
                    latency_ms=latency_ms,
                    status="empty_response",
                )
                raise ProviderResponseError(
                    "OpenRouter returned an empty response with no content or tool calls."
                )

            generation_id = (
                data.get("id").strip()
                if isinstance(data, dict)
                and isinstance(data.get("id"), str)
                and data.get("id").strip()
                else None
            )
            cost_usd = _parse_cost_usd(data)
            enriched_meta = dict(parsed.raw_metadata)
            enriched_meta["attempts"] = attempt
            if generation_id is not None:
                enriched_meta["generation_id"] = generation_id
            if cost_usd is not None:
                enriched_meta["cost_usd"] = cost_usd
            if isinstance(data, dict) and isinstance(data.get("provider"), str):
                enriched_meta["upstream_provider"] = data["provider"]

            log_provider_call(
                provider=self.provider_name,
                model=parsed.model,
                prompt_version=effective_prompt_version,
                timestamp=timestamp,
                latency_ms=latency_ms,
                status="ok",
            )
            return parsed.model_copy(
                update={
                    "generation_id": generation_id,
                    "cost_usd": cost_usd,
                    "is_mock": False,
                    "raw_metadata": enriched_meta,
                }
            )

        raise ProviderError("OpenRouter request failed after bounded retries.")

    def _build_safe_http_error(self, response: httpx.Response) -> str:
        detail = self._extract_safe_http_error(response)
        prefix = _NON_RETRYABLE_STATUS_LABELS.get(response.status_code)
        if response.status_code == 429:
            prefix = "OpenRouter rate limit exceeded"
        elif response.status_code == 408:
            prefix = "OpenRouter request timeout"
        elif response.status_code >= 500:
            prefix = "OpenRouter upstream server error"
        if prefix and detail == "Upstream provider returned an error response.":
            return prefix
        if prefix and prefix.lower() not in detail.lower():
            return f"{prefix}: {detail}"
        return detail

    @staticmethod
    def _backoff_seconds(
        attempt: int, *, response: httpx.Response | None = None
    ) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    parsed = float(retry_after)
                    if parsed >= 0:
                        return min(parsed, 5.0)
                except ValueError:
                    pass
        return min(0.5 * (2 ** (attempt - 1)), 4.0)


def _parse_cost_usd(data: Any) -> float | None:
    """Extract numeric usage cost only when explicitly supplied by OpenRouter."""
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    candidates: list[Any] = []
    if isinstance(usage, dict):
        candidates.extend([usage.get("cost"), usage.get("total_cost")])
    candidates.extend([data.get("cost"), data.get("total_cost")])

    for val in candidates:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            return float(val)
    return None
