"""Base interface and exceptions for deterministic evaluation scorers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from eval_platform.datasets.schemas import TestCase
from eval_platform.evaluation.schemas import ApplicationResult, ScorerResult


class ScorerConfigError(ValueError):
    """Raised when a test case lacks the reference fields required by a scorer."""


class BaseScorer(ABC):
    """Abstract base class implemented by all deterministic scorers."""

    name: str

    @abstractmethod
    def score(self, test_case: TestCase, app_result: ApplicationResult) -> ScorerResult:
        """Evaluate an ApplicationResult against a TestCase deterministically."""
