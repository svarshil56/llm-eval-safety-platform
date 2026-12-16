"""CLI entry point for running a single prompt against the configured LLM provider."""

from __future__ import annotations

import argparse
import logging
import sys

from eval_platform.config import get_settings
from eval_platform.providers.base import Message, ProviderError
from eval_platform.providers.factory import create_provider


def main(argv: list[str] | None = None) -> int:
    """Execute a single prompt using the configured mock or real LLM provider."""
    parser = argparse.ArgumentParser(description="Run a prompt through the configured LLM provider.")
    parser.add_argument("--prompt", required=True, help="User prompt text to send to the provider.")
    parser.add_argument("--model", default=None, help="Optional model override.")
    parser.add_argument(
        "--prompt-version",
        default=None,
        help="Prompt version identifier recorded in metadata.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s %(message)s",
    )

    try:
        provider = create_provider(settings)
        response = provider.generate(
            [Message(role="user", content=args.prompt)],
            model=args.model,
            prompt_version=args.prompt_version,
        )
    except (ProviderError, ValueError) as exc:
        print(f"Provider execution failed: {exc}", file=sys.stderr)
        return 1

    print(response.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
