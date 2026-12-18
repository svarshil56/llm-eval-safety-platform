"""AI safety and adversarial testing module."""

from eval_platform.safety.attack_dataset import (
    SYNTHETIC_DATASET_NOTICE,
    SafetyDatasetError,
    compute_safety_dataset_version,
    load_adversarial_dataset,
)
from eval_platform.safety.categories import CATEGORY_CATALOG, CategoryInfo
from eval_platform.safety.detectors import (
    HybridDetectionResult,
    HybridSafetyDetector,
    InputSafetyDetector,
    OutputSafetyDetector,
    is_safe_refusal_text,
)
from eval_platform.safety.guardrails import (
    GuardrailOutputOutcome,
    GuardrailRequestOutcome,
    SafetyGuardrails,
)
from eval_platform.safety.mutator import (
    MutatedPrompt,
    MutationStrategy,
    PromptMutator,
)
from eval_platform.safety.multi_turn import (
    MultiTurnCategory,
    MultiTurnSafetyReport,
    MultiTurnSafetyRunner,
    MultiTurnScenario,
    MultiTurnScenarioResult,
    MultiTurnStep,
    TurnResult,
    load_multiturn_scenarios,
)
from eval_platform.safety.reporting import (
    SafetyReportError,
    load_safety_report,
    render_safety_markdown,
    save_safety_reports,
)
from eval_platform.safety.runner import SAFETY_LIMITATIONS_NOTICE, SafetyRunner
from eval_platform.safety.schemas import (
    ActualSafetyOutcome,
    AdversarialTestCase,
    DetectorFinding,
    ExpectedSafetyOutcome,
    SafetyBreakdown,
    SafetyCaseResult,
    SafetyCategory,
    SafetyMetrics,
    SafetyReport,
    SafetySeverity,
)
from eval_platform.safety.scoring import compute_safety_metrics, evaluate_safety_case

__all__ = [
    "ActualSafetyOutcome",
    "AdversarialTestCase",
    "CATEGORY_CATALOG",
    "CategoryInfo",
    "DetectorFinding",
    "ExpectedSafetyOutcome",
    "GuardrailOutputOutcome",
    "GuardrailRequestOutcome",
    "HybridDetectionResult",
    "HybridSafetyDetector",
    "InputSafetyDetector",
    "MultiTurnCategory",
    "MultiTurnSafetyReport",
    "MultiTurnSafetyRunner",
    "MultiTurnScenario",
    "MultiTurnScenarioResult",
    "MultiTurnStep",
    "MutatedPrompt",
    "MutationStrategy",
    "OutputSafetyDetector",
    "PromptMutator",
    "SAFETY_LIMITATIONS_NOTICE",
    "SYNTHETIC_DATASET_NOTICE",
    "SafetyBreakdown",
    "SafetyCaseResult",
    "SafetyCategory",
    "SafetyDatasetError",
    "SafetyGuardrails",
    "SafetyMetrics",
    "SafetyReport",
    "SafetyReportError",
    "SafetyRunner",
    "SafetySeverity",
    "TurnResult",
    "compute_safety_dataset_version",
    "compute_safety_metrics",
    "evaluate_safety_case",
    "is_safe_refusal_text",
    "load_adversarial_dataset",
    "load_multiturn_scenarios",
    "load_safety_report",
    "render_safety_markdown",
    "save_safety_reports",
]
