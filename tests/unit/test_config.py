"""Unit tests for environment-driven application configuration."""

from __future__ import annotations

from pathlib import Path

from eval_platform.config import Settings, get_settings


def test_default_settings_run_in_mock_mode_without_api_key(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    for var in (
        "APP_ENV",
        "LOG_LEVEL",
        "PROVIDER_MODE",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "DATABASE_PATH",
        "DEFAULT_DATASET_PATH",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = get_settings()

    assert settings.app_env == "development"
    assert settings.provider_mode == "mock"
    assert settings.llm_model == "mock-default"
    assert settings.has_api_key() is False


def test_settings_load_from_env_and_mask_secret(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    secret_value = "sk-test-super-secret-value-123"
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("PROVIDER_MODE", "openai_compatible")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("LLM_API_KEY", secret_value)

    settings = Settings(_env_file=None)
    summary = settings.safe_summary()

    assert settings.app_env == "test"
    assert settings.provider_mode == "openai_compatible"
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.has_api_key() is True
    assert summary["api_key_configured"] is True
    assert secret_value not in str(summary)
    assert secret_value not in repr(settings)


def test_whitespace_api_key_counts_as_unconfigured(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "   ")

    settings = Settings(_env_file=None)

    assert settings.has_api_key() is False
    assert settings.safe_summary()["api_key_configured"] is False


def test_settings_load_from_dotenv_file(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LOG_LEVEL=DEBUG\nLLM_MODEL=local-llama\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.log_level == "DEBUG"
    assert settings.llm_model == "local-llama"


def test_provider_runtime_settings_defaults_and_overrides(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("PROMPT_VERSION", "v2-safety")
    monkeypatch.setenv("MOCK_LATENCY_MS", "25")

    settings = Settings(_env_file=None)
    summary = settings.safe_summary()

    assert settings.llm_timeout_seconds == 12.5
    assert settings.prompt_version == "v2-safety"
    assert settings.mock_latency_ms == 25.0
    assert summary["llm_timeout_seconds"] == 12.5
    assert summary["prompt_version"] == "v2-safety"
    assert summary["mock_latency_ms"] == 25.0
