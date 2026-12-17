"""CLI entry point for testing allowlisted tool execution and provider tool calls."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

from eval_platform.config import get_settings
from eval_platform.providers import Message, ProviderError, create_provider
from eval_platform.rag.documents import DocumentLoadError
from eval_platform.tools.registry import create_default_registry


def main(argv: list[str] | None = None) -> int:
    """Execute a direct allowlisted tool call or a single-step provider tool call."""
    parser = argparse.ArgumentParser(
        description="Execute or validate safe tool calls through the allowlisted ToolRegistry."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tool", help="Tool name to invoke through the registry.")
    group.add_argument(
        "--prompt",
        help="Prompt sent to the configured LLMProvider, followed by single-step tool execution.",
    )
    parser.add_argument(
        "--args",
        default="{}",
        help="JSON object of arguments when using --tool.",
    )
    parser.add_argument(
        "--kb-dir",
        default=None,
        help="Optional knowledge-base directory override.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s %(message)s",
    )

    try:
        registry = create_default_registry(settings, knowledge_base_dir=args.kb_dir)
    except (FileNotFoundError, DocumentLoadError) as exc:
        print(f"Failed to initialize tool registry: {exc}", file=sys.stderr)
        return 1

    if args.tool is not None:
        try:
            parsed_args: Any = json.loads(args.args)
        except json.JSONDecodeError as exc:
            print(f"Invalid JSON in --args: {exc.msg}", file=sys.stderr)
            return 1

        result = registry.execute(args.tool, parsed_args)
        print(result.model_dump_json(indent=2))
        return 0

    try:
        provider = create_provider(settings)
        llm_response = provider.generate(
            [Message(role="user", content=args.prompt)],
            prompt_version=settings.prompt_version,
        )
    except (ProviderError, ValueError) as exc:
        print(f"Provider execution failed: {exc}", file=sys.stderr)
        return 1

    tool_results = registry.process_provider_response(llm_response)
    payload = {
        "provider_response": llm_response.model_dump(mode="json"),
        "tool_results": [item.model_dump(mode="json") for item in tool_results],
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
