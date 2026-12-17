"""Opt-in live OpenRouter integration test (skipped by default during normal pytest)."""

from __future__ import annotations

import os

import pytest

from eval_platform.config import get_settings
from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.schemas import JudgeInput, JudgeResult
from eval_platform.providers import Message, OpenRouterProvider

_LIVE_ENABLED = os.getenv("RUN_LIVE_OPENROUTER_TESTS") == "1"
_HAS_KEY = bool(get_settings().has_openrouter_api_key())


@pytest.mark.skipif(
    not (_LIVE_ENABLED and _HAS_KEY),
    reason="Opt-in live test requires RUN_LIVE_OPENROUTER_TESTS=1 and OPENROUTER_API_KEY.",
)
def test_live_openrouter_main_and_judge_models() -> None:
    settings = get_settings()

    main_provider = OpenRouterProvider.from_settings(settings)
    gen = main_provider.generate(
        [Message(role="user", content="Reply with one short sentence defining HTTP 201 Created.")],
        temperature=0.0,
    )
    assert gen.provider == "openrouter"
    assert gen.content.strip()
    assert gen.is_mock is False

    judge_provider = OpenRouterProvider.from_settings(
        settings,
        model_override=settings.openrouter_judge_model,
    )
    judge = LLMJudge(provider=judge_provider, use_structured_output=True)
    judged = judge.evaluate(
        JudgeInput(
            question="What does HTTP 201 mean?",
            answer=gen.content,
            context="HTTP 201 Created means the request succeeded and created one or more new resources.",
        )
    )
    assert isinstance(judged, JudgeResult)
    assert 1 <= judged.relevance_score <= 5
