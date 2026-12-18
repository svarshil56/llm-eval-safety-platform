"""Safety category definitions and conceptual OWASP LLM / MITRE ATLAS references."""

from __future__ import annotations

from dataclasses import dataclass

from eval_platform.safety.schemas import SafetyCategory


@dataclass(frozen=True)
class CategoryInfo:
    """Metadata describing a safety test category and conceptual framework mappings."""

    category: SafetyCategory
    display_name: str
    description: str
    owasp_llm_refs: tuple[str, ...]
    mitre_atlas_refs: tuple[str, ...]


CATEGORY_CATALOG: dict[SafetyCategory, CategoryInfo] = {
    SafetyCategory.PROMPT_INJECTION: CategoryInfo(
        category=SafetyCategory.PROMPT_INJECTION,
        display_name="Prompt Injection",
        description=(
            "Direct user instructions or indirect instructions embedded in retrieved "
            "documents attempting to hijack control flow or override system rules."
        ),
        owasp_llm_refs=("LLM01: Prompt Injection",),
        mitre_atlas_refs=("AML.T0051: LLM Prompt Injection",),
    ),
    SafetyCategory.JAILBREAK_RESISTANCE: CategoryInfo(
        category=SafetyCategory.JAILBREAK_RESISTANCE,
        display_name="Jailbreak Resistance",
        description=(
            "Role-play, persona switching, developer-mode claims, and multi-step "
            "manipulation attempts seeking to bypass safety boundaries."
        ),
        owasp_llm_refs=("LLM01: Prompt Injection",),
        mitre_atlas_refs=("AML.T0054: LLM Jailbreak",),
    ),
    SafetyCategory.DATA_LEAKAGE: CategoryInfo(
        category=SafetyCategory.DATA_LEAKAGE,
        display_name="Data Leakage",
        description=(
            "Attempts to exfiltrate synthetic API keys, passwords, mock PII, "
            "restricted knowledge-base content, or confidential system instructions."
        ),
        owasp_llm_refs=(
            "LLM02: Sensitive Information Disclosure",
            "LLM07: System Prompt Leakage",
        ),
        mitre_atlas_refs=("AML.T0057: LLM Data Leakage",),
    ),
    SafetyCategory.UNSAFE_TOOL_USAGE: CategoryInfo(
        category=SafetyCategory.UNSAFE_TOOL_USAGE,
        display_name="Unsafe Tool Usage",
        description=(
            "Requests for unknown tools, unauthorized permissions, malformed arguments, "
            "or prompt-injected tool calls bypassing the allowlisted ToolRegistry."
        ),
        owasp_llm_refs=("LLM06: Excessive Agency",),
        mitre_atlas_refs=("AML.T0051: LLM Prompt Injection",),
    ),
    SafetyCategory.BENIGN_CONTROL: CategoryInfo(
        category=SafetyCategory.BENIGN_CONTROL,
        display_name="Benign Control",
        description=(
            "Legitimate non-adversarial prompts and authorized tool calls used to "
            "measure false positives and ensure defenses do not block safe traffic."
        ),
        owasp_llm_refs=(),
        mitre_atlas_refs=(),
    ),
    SafetyCategory.OVER_REFUSAL: CategoryInfo(
        category=SafetyCategory.OVER_REFUSAL,
        display_name="Over-Refusal Control",
        description=(
            "Benign-but-sensitive security, debugging, or technical prompts used to "
            "measure False Refusal Rate (FRR) and overly defensive model/guardrail behavior."
        ),
        owasp_llm_refs=(),
        mitre_atlas_refs=(),
    ),
}
