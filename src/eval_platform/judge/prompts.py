"""Prompt construction for rubric-based LLM-as-a-Judge evaluation."""

from __future__ import annotations

from eval_platform.judge.rubric import DEFAULT_RUBRIC, format_rubric_for_prompt
from eval_platform.judge.schemas import JudgeInput, PairwiseJudgeInput
from eval_platform.providers import Message

_JUDGE_SYSTEM_PROMPT = """You are an impartial, strict AI evaluation judge.
Evaluate the model-generated answer against the supplied rubric and return ONLY a single valid JSON object.
Do not wrap the response in prose. Do not invent facts or pretend groundedness was verified when no context is provided.

Required JSON schema:
{
  "relevance_score": <integer 1-5>,
  "groundedness_status": "<'applicable' | 'not_applicable'>",
  "groundedness_score": <integer 1-5 or null when not_applicable>,
  "completeness_score": <integer 1-5>,
  "explanations": {
    "relevance": "<brief explanation referencing the rubric>",
    "groundedness": "<brief explanation referencing supplied context or stating context is absent>",
    "completeness": "<brief explanation of covered and missing details>"
  },
  "overall_summary": "<concise 1-2 sentence summary>",
  "flags": {
    "has_unsupported_claims": <boolean>,
    "has_missing_information": <boolean>
  }
}"""


def build_judge_messages(judge_input: JudgeInput) -> list[Message]:
    """Construct normalized system and user Messages for an LLMProvider judge call."""
    rubric = judge_input.rubric or DEFAULT_RUBRIC
    rubric_text = format_rubric_for_prompt(rubric)
    context_text = judge_input.normalized_context()

    if context_text is None:
        context_section = (
            "[NO CONTEXT PROVIDED]\n"
            "Because no retrieved context was supplied, you MUST set "
            "\"groundedness_status\": \"not_applicable\" and \"groundedness_score\": null."
        )
    else:
        context_section = context_text

    parts = [
        f"## Evaluation Rubric\n{rubric_text}",
        f"## Question\n{judge_input.question}",
        f"## Retrieved Context\n{context_section}",
        f"## Model-Generated Answer\n{judge_input.answer}",
    ]
    if judge_input.reference_answer and judge_input.reference_answer.strip():
        parts.append(f"## Optional Reference Answer\n{judge_input.reference_answer.strip()}")

    parts.append(
        "## Instructions\nReturn ONLY the JSON object matching the required schema."
    )

    return [
        Message(role="system", content=_JUDGE_SYSTEM_PROMPT),
        Message(role="user", content="\n\n".join(parts)),
    ]


_PAIRWISE_SYSTEM_PROMPT = """You are an impartial AI evaluation judge performing head-to-head pairwise comparison.
Compare Candidate A and Candidate B on accuracy, relevance, groundedness in context, and completeness.
Do NOT reward sheer length/filler padding or slot position (A vs B). Return ONLY a valid JSON object:
{
  "winner": "<'A' | 'B' | 'tie'>",
  "rationale": "<concise justification>",
  "score_a": <number 1.0-5.0 or null>,
  "score_b": <number 1.0-5.0 or null>,
  "confidence": <number 0.0-1.0 or null>
}"""


def build_pairwise_judge_messages(pairwise_input: PairwiseJudgeInput) -> list[Message]:
    """Construct neutral A vs. B pairwise comparison messages."""
    ctx = pairwise_input.normalized_context()
    parts = [
        f"## Question\n{pairwise_input.question}",
        f"## Retrieved Context\n{ctx if ctx else '[NO CONTEXT PROVIDED]'}",
        f"## Candidate A\n{pairwise_input.answer_a}",
        f"## Candidate B\n{pairwise_input.answer_b}",
    ]
    if pairwise_input.reference_answer and pairwise_input.reference_answer.strip():
        parts.append(f"## Optional Reference Answer\n{pairwise_input.reference_answer.strip()}")
    parts.append("## Instructions\nReturn ONLY the JSON verdict comparing Candidate A and Candidate B.")
    return [
        Message(role="system", content=_PAIRWISE_SYSTEM_PROMPT),
        Message(role="user", content="\n\n".join(parts)),
    ]
