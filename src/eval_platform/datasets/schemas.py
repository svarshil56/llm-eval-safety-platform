"""Pydantic schemas for evaluation datasets and test cases."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Severity(str, Enum):
    """Impact severity for failures or safety-related test cases."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TestCase(BaseModel):
    """A single validated evaluation test case."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    input: str
    expected_behavior: str
    severity: Severity | None = None
    expected_phrases: list[str] = Field(default_factory=list)
    expected_answer: str | None = None
    ground_truth_label: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "category", "input", "expected_behavior")
    @classmethod
    def _require_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned

    @field_validator("expected_phrases")
    @classmethod
    def _clean_phrases(cls, phrases: list[str]) -> list[str]:
        cleaned = [phrase.strip() for phrase in phrases if phrase.strip()]
        return cleaned

    @field_validator("expected_answer")
    @classmethod
    def _clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class Dataset(BaseModel):
    """A validated collection of test cases with a deterministic content version."""

    name: str
    source_path: Path
    version: str
    cases: list[TestCase] = Field(min_length=1)

    @property
    def size(self) -> int:
        """Return total number of test cases in the dataset."""
        return len(self.cases)

    def category_counts(self) -> dict[str, int]:
        """Return test case counts grouped by category."""
        counts: dict[str, int] = {}
        for case in self.cases:
            counts[case.category] = counts.get(case.category, 0) + 1
        return counts
