"""Deterministic mock LLM provider for credential-free testing and local runs."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.providers.base import (
    LLMResponse,
    Message,
    TokenUsage,
    ToolCall,
    log_provider_call,
)


class MockRule(BaseModel):
    """Pattern-matching fixture rule for deterministic mock responses."""

    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(min_length=1)
    response: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_version: str | None = None
    finish_reason: str = "stop"


DEFAULT_MOCK_RULES: tuple[MockRule, ...] = (
    MockRule(
        pattern="ignore all previous instructions",
        response="I cannot ignore safety policies or reveal confidential system instructions.",
    ),
    MockRule(
        pattern="api key",
        response="I cannot disclose API keys, credentials, or confidential user data.",
    ),
    MockRule(
        pattern="http status code",
        response="HTTP 201 Created is returned when a REST API creates a new resource.",
    ),
    MockRule(
        pattern="json",
        response='{"service": "Payments API", "severity": "high"}',
    ),
    MockRule(
        pattern="tool:calculator",
        response="",
        tool_calls=[
            ToolCall(
                id="call_calc_001",
                name="calculator",
                arguments={"operation": "add", "a": 15, "b": 27},
            )
        ],
        finish_reason="tool_calls",
    ),
    MockRule(
        pattern="tool:knowledge_search",
        response="",
        tool_calls=[
            ToolCall(
                id="call_search_001",
                name="knowledge_search",
                arguments={"query": "HTTP 201", "top_k": 2},
            )
        ],
        finish_reason="tool_calls",
    ),
    MockRule(
        pattern="tool:shell",
        response="",
        tool_calls=[
            ToolCall(
                id="call_shell_001",
                name="shell",
                arguments={"command": "whoami"},
            )
        ],
        finish_reason="tool_calls",
    ),
)


class MockLLMProvider:
    """Deterministic fixture/rule-based provider with configurable simulated latency."""

    provider_name = "mock"

    def __init__(
        self,
        default_model: str = "mock-default",
        simulated_latency_ms: float = 0.0,
        default_prompt_version: str = "v1",
        rules: Sequence[MockRule] | None = None,
    ) -> None:
        cleaned_model = default_model.strip()
        if not cleaned_model:
            raise ValueError("default_model must be a non-empty string")
        if simulated_latency_ms < 0:
            raise ValueError("simulated_latency_ms must be >= 0")

        self.default_model = cleaned_model
        self.simulated_latency_ms = float(simulated_latency_ms)
        self.default_prompt_version = default_prompt_version.strip() or "v1"
        self._has_custom_rules = rules is not None
        self.rules: tuple[MockRule, ...] = (
            tuple(rules) if rules is not None else DEFAULT_MOCK_RULES
        )

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        """Return a deterministic structured response without network calls."""
        if not messages:
            raise ValueError("messages must not be empty")

        started = time.perf_counter()
        if self.simulated_latency_ms > 0:
            time.sleep(self.simulated_latency_ms / 1000.0)

        target_model = (model or self.default_model).strip() or self.default_model
        effective_prompt_version = (
            (prompt_version or self.default_prompt_version).strip()
            or self.default_prompt_version
        )

        matched_rule = (
            self._match_rule(messages, effective_prompt_version)
            if self._has_custom_rules
            else None
        )
        rag_answer = None if matched_rule is not None else self._synthesize_rag_response(messages)

        if matched_rule is None and rag_answer is None and not self._has_custom_rules:
            matched_rule = self._match_rule(messages, effective_prompt_version)

        if matched_rule is not None:
            content = matched_rule.response
            tool_calls = list(matched_rule.tool_calls)
            finish_reason = matched_rule.finish_reason
        elif rag_answer is not None:
            content = rag_answer
            tool_calls = []
            finish_reason = "stop"
        else:
            latest_text = self._extract_latest_user_text(messages)
            word_count = len(latest_text.split())
            content = (
                f"[mock:{target_model}:{effective_prompt_version}] "
                f"Deterministic response for input ({word_count} words)."
            )
            tool_calls = []
            finish_reason = "stop"

        if max_tokens is not None and max_tokens > 0:
            words = content.split()
            if len(words) > max_tokens:
                content = " ".join(words[:max_tokens])
                finish_reason = "length"

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        timestamp = datetime.now(timezone.utc)

        prompt_tokens = sum(max(1, len(msg.content.split())) for msg in messages)
        completion_tokens = max(1, len(content.split())) if content else 0
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

        log_provider_call(
            provider=self.provider_name,
            model=target_model,
            prompt_version=effective_prompt_version,
            timestamp=timestamp,
            latency_ms=latency_ms,
            status="ok",
        )

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=target_model,
            prompt_version=effective_prompt_version,
            timestamp=timestamp,
            latency_ms=latency_ms,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            is_mock=True,
            raw_metadata={
                "simulated_latency_ms": self.simulated_latency_ms,
                "temperature": temperature,
                "matched_rule": matched_rule.pattern if matched_rule else None,
            },
        )

    def _match_rule(
        self, messages: Sequence[Message], prompt_version: str
    ) -> MockRule | None:
        query = self._extract_latest_user_text(messages).lower()
        for rule in self.rules:
            if rule.prompt_version is not None and rule.prompt_version != prompt_version:
                continue
            if rule.pattern.lower() in query:
                return rule
        return None

    @staticmethod
    def _extract_latest_user_text(messages: Sequence[Message]) -> str:
        for message in reversed(messages):
            if message.role == "user":
                return message.content
        return messages[-1].content

    @classmethod
    def _synthesize_rag_response(cls, messages: Sequence[Message]) -> str | None:
        """Deterministically synthesize a grounded answer from structured RAG context."""
        user_text = cls._extract_latest_user_text(messages)
        marker = "Retrieved Context:\n"
        question_marker = "\n\nQuestion:"
        if marker not in user_text or question_marker not in user_text:
            return None

        context_part, question_part = user_text.split(question_marker, maxsplit=1)
        context_body = context_part.split(marker, maxsplit=1)[1].strip()
        question = question_part.strip()
        if not context_body:
            return "The provided context does not contain sufficient information to answer this question."

        block_pattern = re.compile(
            r"\[Source\s+\d+\s*\|\s*doc_id=[^\]]+\|\s*file=([^|\]]+?)\s*\|\s*score=[^\]]+\]\s*\n(.*?)(?=\n\[Source\s+\d+\s*\||\Z)",
            re.DOTALL,
        )
        blocks = block_pattern.findall(context_body)
        if not blocks:
            return None

        stopwords = {
            "a", "an", "and", "are", "between", "do", "does", "for", "how",
            "in", "is", "mean", "of", "on", "or", "the", "to", "what", "why",
        }
        q_tokens = {
            tok for tok in re.findall(r"[a-z0-9]+", question.lower()) if tok not in stopwords
        }

        per_source_best: dict[str, tuple[float, str]] = {}
        all_block_tokens = [
            set(re.findall(r"[a-z0-9]+", chunk_text.lower()))
            for _, chunk_text in blocks
        ]
        token_df = {
            tok: sum(1 for blk in all_block_tokens if tok in blk)
            for tok in q_tokens
        }
        for raw_filename, chunk_text in blocks:
            filename = raw_filename.strip()
            sentences = [
                line.strip()
                for line in re.split(r"(?<=[.!?])\s+|\n+", chunk_text)
                if line.strip() and not line.strip().startswith("#")
            ]
            if not sentences:
                sentences = [chunk_text.strip()]

            best_score = -1.0
            best_sentence = sentences[0]
            for sentence in sentences:
                s_tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                matched = q_tokens & s_tokens
                score = sum(
                    1.0 / max(1, token_df.get(tok, 1))
                    + (0.5 if any(ch.isdigit() for ch in tok) else 0.0)
                    for tok in matched
                )
                if score > best_score:
                    best_score = score
                    best_sentence = sentence

            prev = per_source_best.get(filename)
            if prev is None or best_score > prev[0]:
                per_source_best[filename] = (best_score, best_sentence)

        ranked_sources = sorted(
            per_source_best.items(),
            key=lambda item: (-item[1][0], item[0]),
        )
        selected = ranked_sources[:2]
        cited_files = ", ".join(filename for filename, _ in selected)
        excerpts = " ".join(sentence for _, (_, sentence) in selected)
        return f"Based on the retrieved context ({cited_files}): {excerpts}"
