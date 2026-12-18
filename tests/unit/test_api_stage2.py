"""Stage 2 FastAPI tests: health, sanitized settings, model catalog, and provider probe."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_and_sanitized_settings_hide_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_or = "sk-or-secret-value-never-leak-999"
    secret_oai = "sk-openai-secret-never-leak-888"
    db_path = tmp_path / "api_stage2.sqlite3"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret_or)
    monkeypatch.setenv("LLM_API_KEY", secret_oai)
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("LLM_MOCK_MODE", "true")

    with TestClient(app) as client:
        health = client.get("/api/health", params={"db_path": str(db_path)})
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["openrouter_api_key_configured"] is True
        assert h_data["openai_api_key_configured"] is True
        assert secret_or not in json.dumps(h_data)
        assert secret_oai not in json.dumps(h_data)

        settings_resp = client.get("/api/settings")
        assert settings_resp.status_code == 200
        s_data = settings_resp.json()
        assert s_data["effective_provider_mode"] == "mock"
        assert s_data["openrouter_api_key_configured"] is True
        assert secret_or not in json.dumps(s_data)
        assert secret_oai not in json.dumps(s_data)

        models_resp = client.get("/api/models")
        assert models_resp.status_code == 200
        m_data = models_resp.json()
        assert any(m["provider"] == "mock" and m["is_mock"] is True for m in m_data["models"])
        assert any(m["provider"] == "openrouter" and m["available"] is True for m in m_data["models"])


def test_provider_test_mock_and_real_error_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_or = "sk-or-probe-secret-777"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret_or)
    monkeypatch.setenv("LLM_MOCK_MODE", "true")

    with TestClient(app) as client:
        # 1. Mock connectivity probe succeeds deterministically
        ok_resp = client.post(
            "/api/providers/test",
            json={"provider_mode": "mock", "role": "main", "prompt": "What does HTTP 201 mean?"},
        )
        assert ok_resp.status_code == 200
        ok_data = ok_resp.json()
        assert ok_data["success"] is True
        assert ok_data["is_mock"] is True
        assert ok_data["provider"] == "mock"
        assert ok_data["response_preview"]

        # 2. Missing/blank OpenRouter key returns explicit 400 error without silent mock fallback
        monkeypatch.setenv("OPENROUTER_API_KEY", "")
        missing_resp = client.post(
            "/api/providers/test",
            json={"provider_mode": "openrouter", "role": "main"},
        )
        assert missing_resp.status_code == 400
        err_data = missing_resp.json()
        assert err_data["error"] == "provider_config_error"

        # 3. Upstream HTTP 401 never leaks secret or substitutes mock output
        monkeypatch.setenv("OPENROUTER_API_KEY", secret_or)

        def _mock_401(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={"error": {"message": f"Invalid key {secret_or}"}},
            )

        orig_client = httpx.Client

        def _patched_client(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(_mock_401)
            return orig_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "Client", _patched_client)
        fail_resp = client.post(
            "/api/providers/test",
            json={"provider_mode": "openrouter", "role": "main"},
        )
        assert fail_resp.status_code == 401
        assert secret_or not in fail_resp.text
