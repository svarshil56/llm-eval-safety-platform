"""Live OpenRouter connection verification CLI without exposing API keys."""

from __future__ import annotations

import argparse
import logging
import sys

from eval_platform.config import get_settings
from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.schemas import JudgeFailure, JudgeInput
from eval_platform.providers import (
    Message,
    OpenRouterProvider,
    ProviderConfigError,
    ProviderError,
)


def main(argv: list[str] | None = None) -> int:
    """Verify OpenRouter connectivity for the configured main and/or judge model."""
    parser = argparse.ArgumentParser(
        prog="python -m eval_platform.providers.openrouter_test",
        description="Verify live OpenRouter API connectivity for main and judge models.",
    )
    parser.add_argument(
        "--role",
        choices=["main", "judge", "both", "qa-and-judge"],
        default="main",
        help=(
            "Which model role to test: 'main' (OPENROUTER_MODEL), "
            "'judge' (OPENROUTER_JUDGE_MODEL), 'both', or 'qa-and-judge' (answer + judge)."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional explicit OpenRouter model slug override.",
    )
    parser.add_argument(
        "--prompt",
        default="In one short sentence, what does HTTP status code 201 mean?",
        help="User prompt to send to the main model.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s %(message)s",
    )

    if not settings.has_openrouter_api_key():
        print(
            "Configuration error: OPENROUTER_API_KEY is not set in environment or .env. "
            "Set OPENROUTER_API_KEY to verify live OpenRouter connectivity.",
            file=sys.stderr,
        )
        return 1

    if args.role == "main":
        return _check_main_model(settings, model_override=args.model, prompt=args.prompt)

    if args.role == "judge":
        return _check_judge_model(settings, model_override=args.model)

    if args.role == "both":
        rc_main = _check_main_model(settings, model_override=args.model, prompt=args.prompt)
        print()
        rc_judge = _check_judge_model(settings, model_override=args.model)
        return 0 if (rc_main == 0 and rc_judge == 0) else 1

    # qa-and-judge: generate real answer via main model, then judge it via judge model
    try:
        main_provider = OpenRouterProvider.from_settings(
            settings, model_override=args.model
        )
        gen_resp = main_provider.generate(
            [
                Message(
                    role="system",
                    content="Answer concisely and accurately.",
                ),
                Message(role="user", content=args.prompt),
            ],
            temperature=0.0,
        )
    except ProviderError as exc:
        print(f"Main model request failed: {exc}", file=sys.stderr)
        return 1

    _print_provider_report(
        title="Main Generation Model",
        model=gen_resp.model,
        response_text=gen_resp.content,
        prompt_tokens=gen_resp.usage.prompt_tokens if gen_resp.usage else None,
        completion_tokens=gen_resp.usage.completion_tokens if gen_resp.usage else None,
        latency_ms=gen_resp.latency_ms,
        cost_usd=gen_resp.cost_usd,
    )
    print()

    try:
        judge_provider = OpenRouterProvider.from_settings(
            settings,
            model_override=settings.openrouter_judge_model,
        )
    except ProviderError as exc:
        print(f"Judge provider initialization failed: {exc}", file=sys.stderr)
        return 1

    judge = LLMJudge(provider=judge_provider, use_structured_output=True)
    outcome = judge.evaluate(
        JudgeInput(
            question=args.prompt,
            answer=gen_resp.content,
            context=(
                "http_rest.md: HTTP 201 Created indicates that the request has succeeded "
                "and resulted in a new resource being created."
            ),
        )
    )
    if isinstance(outcome, JudgeFailure):
        print(
            f"Judge evaluation failed ({outcome.error_category}): {outcome.error_message}",
            file=sys.stderr,
        )
        return 1

    _print_provider_report(
        title="Independent Judge Model",
        model=outcome.judge_model,
        response_text=(
            f"Relevance={outcome.relevance_score}, Groundedness={outcome.groundedness_score}, "
            f"Completeness={outcome.completeness_score} | {outcome.overall_summary}"
        ),
        prompt_tokens=outcome.usage.prompt_tokens if outcome.usage else None,
        completion_tokens=outcome.usage.completion_tokens if outcome.usage else None,
        latency_ms=outcome.latency_ms,
        cost_usd=outcome.cost_usd,
    )
    return 0


def _check_main_model(settings, *, model_override: str | None, prompt: str) -> int:
    try:
        provider = OpenRouterProvider.from_settings(settings, model_override=model_override)
        resp = provider.generate(
            [Message(role="user", content=prompt)],
            temperature=0.0,
        )
    except (ProviderConfigError, ProviderError, ValueError) as exc:
        print(f"Main OpenRouter check failed: {exc}", file=sys.stderr)
        return 1

    _print_provider_report(
        title="Main Model Verification",
        model=resp.model,
        response_text=resp.content,
        prompt_tokens=resp.usage.prompt_tokens if resp.usage else None,
        completion_tokens=resp.usage.completion_tokens if resp.usage else None,
        latency_ms=resp.latency_ms,
        cost_usd=resp.cost_usd,
    )
    return 0


def _check_judge_model(settings, *, model_override: str | None) -> int:
    judge_slug = model_override or settings.openrouter_judge_model
    try:
        provider = OpenRouterProvider.from_settings(settings, model_override=judge_slug)
    except (ProviderConfigError, ProviderError) as exc:
        print(f"Judge OpenRouter init failed: {exc}", file=sys.stderr)
        return 1

    judge = LLMJudge(provider=provider, use_structured_output=True)
    outcome = judge.evaluate(
        JudgeInput(
            question="What does HTTP 201 mean?",
            answer="HTTP 201 Created means the request succeeded and created a new resource.",
            context="HTTP 201 Created indicates a request has fulfilled and created one or more new resources.",
        )
    )
    if isinstance(outcome, JudgeFailure):
        print(
            f"Judge OpenRouter check failed ({outcome.error_category}): {outcome.error_message}",
            file=sys.stderr,
        )
        return 1

    _print_provider_report(
        title="Judge Model Verification (Structured JSON)",
        model=outcome.judge_model,
        response_text=(
            f"Relevance={outcome.relevance_score}, Groundedness={outcome.groundedness_score}, "
            f"Completeness={outcome.completeness_score} | {outcome.overall_summary}"
        ),
        prompt_tokens=outcome.usage.prompt_tokens if outcome.usage else None,
        completion_tokens=outcome.usage.completion_tokens if outcome.usage else None,
        latency_ms=outcome.latency_ms,
        cost_usd=outcome.cost_usd,
    )
    return 0


def _print_provider_report(
    *,
    title: str,
    model: str,
    response_text: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    latency_ms: float,
    cost_usd: float | None,
) -> None:
    print(f"[{title}]")
    print("Provider: OpenRouter")
    print("Status: Connected")
    print(f"Model: {model}")
    print(f"Response: {response_text.strip()}")
    print(f"Prompt tokens: {prompt_tokens if prompt_tokens is not None else 'N/A'}")
    print(f"Completion tokens: {completion_tokens if completion_tokens is not None else 'N/A'}")
    print(f"Latency: {latency_ms} ms")
    print(f"Cost: {cost_usd if cost_usd is not None else 'N/A'}")


if __name__ == "__main__":
    raise SystemExit(main())
