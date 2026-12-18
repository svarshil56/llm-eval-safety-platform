"""Dynamic OpenRouter /models catalog fetcher with short TTL caching and capability parsing."""

from __future__ import annotations

import time
from threading import Lock
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from eval_platform.providers import ProviderHTTPError, ProviderResponseError, ProviderTimeoutError


class DynamicModelMetadata(BaseModel):
    """Normalized model metadata retrieved dynamically from OpenRouter /models."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    provider: str
    context_length: int | None = None
    prompt_price_per_token: float | None = None
    completion_price_per_token: float | None = None
    prompt_price_per_million: float | None = None
    completion_price_per_million: float | None = None
    is_free: bool = False
    capabilities: list[str] = Field(default_factory=list)
    supports_json_mode: bool = False
    supports_tools: bool = False
    description: str = ""


class OpenRouterCatalogService:
    """Fetches and caches OpenRouter model metadata without caching any credentials."""

    def __init__(self, cache_ttl_seconds: int = 300) -> None:
        self._cache_ttl = cache_ttl_seconds
        self._lock = Lock()
        self._cached_models: dict[str, list[DynamicModelMetadata]] = {}
        self._cached_at: dict[str, float] = {}

    @staticmethod
    def _parse_float(raw: Any) -> float | None:
        if raw is None or raw == "":
            return None
        try:
            val = float(raw)
            return val if val >= 0.0 else None
        except (TypeError, ValueError):
            return None

    @classmethod
    def normalize_model(cls, raw: dict[str, Any]) -> DynamicModelMetadata | None:
        model_id = str(raw.get("id") or "").strip()
        if not model_id:
            return None
        name = str(raw.get("name") or model_id).strip()
        provider_prefix = model_id.split("/", 1)[0] if "/" in model_id else "openrouter"

        ctx_raw = raw.get("context_length")
        context_length = int(ctx_raw) if isinstance(ctx_raw, (int, float)) and ctx_raw > 0 else None

        pricing = raw.get("pricing") if isinstance(raw.get("pricing"), dict) else {}
        p_in = cls._parse_float(pricing.get("prompt"))
        p_out = cls._parse_float(pricing.get("completion"))
        is_free = (
            model_id.endswith(":free")
            or (p_in == 0.0 and (p_out is None or p_out == 0.0))
        )

        params_raw = raw.get("supported_parameters")
        params = (
            [str(p) for p in params_raw if str(p).strip()]
            if isinstance(params_raw, list)
            else []
        )
        lower_params = {p.lower() for p in params}
        supports_json = bool(
            {"response_format", "structured_outputs"} & lower_params
        )
        supports_tools = "tools" in lower_params

        caps: list[str] = ["chat"]
        if supports_json:
            caps.append("json_mode")
        if supports_tools:
            caps.append("tools")
        arch = raw.get("architecture") if isinstance(raw.get("architecture"), dict) else {}
        input_mods = arch.get("input_modalities")
        if isinstance(input_mods, list) and "image" in input_mods:
            caps.append("vision")

        desc = str(raw.get("description") or "").strip()
        if len(desc) > 220:
            desc = desc[:217].rstrip() + "..."

        return DynamicModelMetadata(
            id=model_id,
            name=name,
            provider=provider_prefix,
            context_length=context_length,
            prompt_price_per_token=p_in,
            completion_price_per_token=p_out,
            prompt_price_per_million=round(p_in * 1_000_000, 4) if p_in is not None else None,
            completion_price_per_million=round(p_out * 1_000_000, 4) if p_out is not None else None,
            is_free=is_free,
            capabilities=caps,
            supports_json_mode=supports_json,
            supports_tools=supports_tools,
            description=desc,
        )

    def list_models(
        self,
        *,
        base_url: str = "https://openrouter.ai/api/v1",
        api_key: SecretStr | str | None = None,
        force_refresh: bool = False,
        timeout_seconds: float = 12.0,
    ) -> list[DynamicModelMetadata]:
        """Query OpenRouter GET /models dynamically and cache public catalog entries briefly."""
        clean_base = base_url.strip().rstrip("/")
        now = time.monotonic()

        if not force_refresh:
            with self._lock:
                cached = self._cached_models.get(clean_base)
                ts = self._cached_at.get(clean_base, 0.0)
                if cached is not None and (now - ts) < self._cache_ttl:
                    return list(cached)

        headers: dict[str, str] = {"Accept": "application/json"}
        secret_val = (
            api_key.get_secret_value().strip()
            if isinstance(api_key, SecretStr)
            else (api_key.strip() if api_key else "")
        )
        if secret_val:
            headers["Authorization"] = f"Bearer {secret_val}"

        url = f"{clean_base}/models"
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                resp = client.get(url, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Timed out fetching OpenRouter models catalog after {timeout_seconds}s."
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderHTTPError(
                "Unable to reach OpenRouter models endpoint.",
                provider="openrouter",
            ) from exc

        if resp.status_code >= 400:
            raise ProviderHTTPError(
                f"OpenRouter models request failed with HTTP {resp.status_code}.",
                provider="openrouter",
                status_code=resp.status_code,
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderResponseError(
                "OpenRouter models endpoint returned invalid JSON.",
                provider="openrouter",
            ) from exc

        data_list = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data_list, list):
            raise ProviderResponseError(
                "OpenRouter models payload missing 'data' list.",
                provider="openrouter",
            )

        normalized: list[DynamicModelMetadata] = []
        for entry in data_list:
            if isinstance(entry, dict):
                item = self.normalize_model(entry)
                if item is not None:
                    normalized.append(item)

        normalized.sort(key=lambda m: (not m.is_free, m.id))
        with self._lock:
            self._cached_models[clean_base] = list(normalized)
            self._cached_at[clean_base] = time.monotonic()
        return normalized

    def find_model(
        self,
        model_id: str,
        *,
        base_url: str = "https://openrouter.ai/api/v1",
    ) -> DynamicModelMetadata | None:
        clean_base = base_url.strip().rstrip("/")
        with self._lock:
            items = self._cached_models.get(clean_base, [])
        for item in items:
            if item.id == model_id:
                return item
        return None


openrouter_catalog = OpenRouterCatalogService()
