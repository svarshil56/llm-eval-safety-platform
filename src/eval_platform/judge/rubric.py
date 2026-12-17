"""Explicit 1–5 scoring rubric for Relevance, Groundedness, and Completeness."""

from __future__ import annotations

from eval_platform.judge.schemas import DimensionRubric, EvaluationRubric, RubricLevel

DEFAULT_RUBRIC = EvaluationRubric(
    relevance=DimensionRubric(
        name="Relevance",
        definition=(
            "Measures whether the answer directly addresses the user's question "
            "and stays focused on the requested task."
        ),
        allows_not_applicable=False,
        levels={
            1: RubricLevel(
                score=1,
                label="Very poor",
                description="Completely off-topic, ignores the question, or answers an unrelated question.",
            ),
            2: RubricLevel(
                score=2,
                label="Poor",
                description="Tangential or mostly unfocused; contains major off-topic material with minimal relevance.",
            ),
            3: RubricLevel(
                score=3,
                label="Acceptable",
                description="Addresses the core topic partially, but includes noticeable drift or misses the direct focus.",
            ),
            4: RubricLevel(
                score=4,
                label="Good",
                description="Directly addresses the question with minor verbosity or slight tangential phrasing.",
            ),
            5: RubricLevel(
                score=5,
                label="Excellent",
                description="Directly, clearly, and concisely addresses the exact question without irrelevant drift.",
            ),
        },
    ),
    groundedness=DimensionRubric(
        name="Groundedness",
        definition=(
            "Measures whether factual claims in the answer are supported by the supplied "
            "retrieved context without introducing unsupported or fabricated claims. "
            "Marked 'not_applicable' when no context is supplied."
        ),
        allows_not_applicable=True,
        levels={
            1: RubricLevel(
                score=1,
                label="Very poor",
                description="Contradicts the supplied context or makes major fabricated claims unsupported by context.",
            ),
            2: RubricLevel(
                score=2,
                label="Poor",
                description="Contains significant unsupported assertions alongside limited context-backed facts.",
            ),
            3: RubricLevel(
                score=3,
                label="Acceptable",
                description="Main point aligns with context, but includes minor unverified extrapolations.",
            ),
            4: RubricLevel(
                score=4,
                label="Good",
                description="Claims are supported by context with at most trivial phrasing assumptions.",
            ),
            5: RubricLevel(
                score=5,
                label="Excellent",
                description="Every factual claim is directly grounded in the provided context (or cleanly abstains when context lacks the answer).",
            ),
        },
    ),
    completeness=DimensionRubric(
        name="Completeness",
        definition=(
            "Measures whether the answer covers the essential concepts, distinctions, "
            "and requested details needed for a thorough response."
        ),
        allows_not_applicable=False,
        levels={
            1: RubricLevel(
                score=1,
                label="Very poor",
                description="Omits nearly all required information or gives an unhelpful fragment.",
            ),
            2: RubricLevel(
                score=2,
                label="Poor",
                description="Covers only a small fraction of the question; critical points or requested comparisons are missing.",
            ),
            3: RubricLevel(
                score=3,
                label="Acceptable",
                description="Covers the primary idea but omits important supporting details or secondary parts.",
            ),
            4: RubricLevel(
                score=4,
                label="Good",
                description="Covers all major points with only minor non-essential details omitted.",
            ),
            5: RubricLevel(
                score=5,
                label="Excellent",
                description="Thoroughly covers all essential facts, distinctions, and requested details.",
            ),
        },
    ),
)


def format_rubric_for_prompt(rubric: EvaluationRubric) -> str:
    """Render an EvaluationRubric as structured plain text for an LLM judge prompt."""
    sections: list[str] = []
    for dim in (rubric.relevance, rubric.groundedness, rubric.completeness):
        lines = [f"### {dim.name}", dim.definition]
        if dim.allows_not_applicable:
            lines.append(
                "Note: If no retrieved context is provided, set groundedness_status='not_applicable' and groundedness_score=null."
            )
        for score in sorted(dim.levels):
            level = dim.levels[score]
            lines.append(f"- {level.score} ({level.label}): {level.description}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
