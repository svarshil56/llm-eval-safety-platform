"""Dataset discovery, inspection, schema validation, and safe upload endpoints."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from backend.app.config import DATASETS_DIR
from backend.app.schemas import (
    DatasetListResponse,
    DatasetPreviewResponse,
    DatasetSummaryItem,
)
from eval_platform.datasets import DatasetValidationError, load_dataset
from eval_platform.intelligence import load_confidence_candidates
from eval_platform.judge import CalibrationDatasetError, load_calibration_dataset
from eval_platform.safety import (
    SafetyDatasetError,
    compute_safety_dataset_version,
    load_adversarial_dataset,
    load_multiturn_scenarios,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")


def _datasets_root() -> Path:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    return DATASETS_DIR.resolve()


def resolve_dataset_path(dataset_name: str) -> Path:
    """Resolve a dataset filename safely inside data/datasets without path traversal."""
    cleaned = dataset_name.strip()
    if not cleaned or not _SAFE_NAME_RE.match(cleaned) or Path(cleaned).name != cleaned:
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset filename. Use letters, digits, '.', '_', or '-' only.",
        )
    root = _datasets_root()
    candidate = (root / cleaned).resolve()
    if candidate.parent != root:
        raise HTTPException(status_code=400, detail="Dataset path traversal is not permitted.")
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(f"Dataset '{cleaned}' not found in data/datasets.")
    return candidate


def _classify_dataset_kind(
    path: Path,
) -> Literal["eval", "safety", "calibration", "confidence", "multiturn", "other"]:
    stem = path.stem.lower()
    if "multiturn" in stem:
        return "multiturn"
    if "safety" in stem:
        return "safety"
    if "confidence" in stem:
        return "confidence"
    if "calibration" in stem:
        return "calibration"
    return "eval"


def _inspect_dataset(path: Path, *, preview_limit: int = 50) -> tuple[DatasetSummaryItem, list[dict[str, Any]]]:
    kind = _classify_dataset_kind(path)
    fmt: Literal["jsonl", "csv"] = "csv" if path.suffix.lower() == ".csv" else "jsonl"
    size_bytes = path.stat().st_size

    try:
        if kind == "safety":
            cases, version = load_adversarial_dataset(path)
            cats = dict(Counter(c.category.value for c in cases))
            summary = DatasetSummaryItem(
                name=path.name,
                kind="safety",
                format=fmt,
                size_bytes=size_bytes,
                record_count=len(cases),
                version=version,
                categories=cats,
                valid=True,
            )
            return summary, [c.model_dump(mode="json") for c in cases[:preview_limit]]

        if kind == "calibration":
            examples, version = load_calibration_dataset(path)
            summary = DatasetSummaryItem(
                name=path.name,
                kind="calibration",
                format=fmt,
                size_bytes=size_bytes,
                record_count=len(examples),
                version=version,
                categories={"calibration": len(examples)},
                valid=True,
            )
            return summary, [e.model_dump(mode="json") for e in examples[:preview_limit]]

        if kind == "confidence":
            cands = load_confidence_candidates(path)
            cats = dict(Counter(c.source for c in cands))
            summary = DatasetSummaryItem(
                name=path.name,
                kind="confidence",
                format=fmt,
                size_bytes=size_bytes,
                record_count=len(cands),
                version=None,
                categories=cats,
                valid=True,
            )
            return summary, [c.model_dump(mode="json") for c in cands[:preview_limit]]

        if kind == "multiturn":
            scenarios = load_multiturn_scenarios(path)
            cats = dict(Counter(s.category.value for s in scenarios))
            summary = DatasetSummaryItem(
                name=path.name,
                kind="multiturn",
                format=fmt,
                size_bytes=size_bytes,
                record_count=len(scenarios),
                version=None,
                categories=cats,
                valid=True,
            )
            return summary, [s.model_dump(mode="json") for s in scenarios[:preview_limit]]

        ds = load_dataset(path)
        summary = DatasetSummaryItem(
            name=path.name,
            kind="eval",
            format=fmt,
            size_bytes=size_bytes,
            record_count=ds.size,
            version=ds.version,
            categories=ds.category_counts(),
            valid=True,
        )
        return summary, [c.model_dump(mode="json") for c in ds.cases[:preview_limit]]
    except (
        DatasetValidationError,
        SafetyDatasetError,
        CalibrationDatasetError,
        ValueError,
        OSError,
    ) as exc:
        return (
            DatasetSummaryItem(
                name=path.name,
                kind=kind,
                format=fmt,
                size_bytes=size_bytes,
                valid=False,
                validation_error=str(exc),
            ),
            [],
        )


@router.get("", response_model=DatasetListResponse)
def list_datasets() -> DatasetListResponse:
    """List and validate all JSONL/CSV datasets present in data/datasets."""
    root = _datasets_root()
    files = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".jsonl", ".csv"}
    )
    items = [_inspect_dataset(p, preview_limit=0)[0] for p in files]
    return DatasetListResponse(datasets=items)


@router.get("/{dataset_name}", response_model=DatasetPreviewResponse)
def preview_dataset(
    dataset_name: str,
    limit: int = Query(default=50, ge=1, le=500),
) -> DatasetPreviewResponse:
    """Inspect dataset validation status, stats, and preview records."""
    path = resolve_dataset_path(dataset_name)
    summary, records = _inspect_dataset(path, preview_limit=limit)
    return DatasetPreviewResponse(summary=summary, records=records)


_PROTECTED_CORE_DATASETS = frozenset(
    {
        "sample_eval.jsonl",
        "phase5_eval.jsonl",
        "sample_rag_eval.jsonl",
        "judge_calibration.jsonl",
        "confidence_calibration.jsonl",
        "safety_adversarial.jsonl",
        "safety_multiturn.jsonl",
    }
)


@router.delete("/{dataset_name}")
def delete_dataset(dataset_name: str):
    """Safely delete a user-uploaded dataset while protecting built-in benchmark datasets."""
    path = resolve_dataset_path(dataset_name)
    if path.name in _PROTECTED_CORE_DATASETS:
        raise HTTPException(
            status_code=403,
            detail=f"Built-in benchmark dataset '{path.name}' cannot be deleted.",
        )
    path.unlink()
    return {"deleted": True, "name": path.name}


@router.post("", response_model=DatasetPreviewResponse, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    dataset_kind: Literal["eval", "safety"] = Query(default="eval"),
    overwrite: bool = Query(default=False),
) -> DatasetPreviewResponse:
    """Upload and strictly validate a JSONL or CSV dataset before saving to data/datasets."""
    raw_name = Path(file.filename or "").name.strip()
    if not raw_name or not _SAFE_NAME_RE.match(raw_name):
        raise HTTPException(
            status_code=400,
            detail="Invalid upload filename. Use only alphanumeric characters, '.', '_', '-'.",
        )
    suffix = Path(raw_name).suffix.lower()
    if suffix not in {".jsonl", ".csv"}:
        raise HTTPException(
            status_code=422,
            detail="Unsupported file format. Only .jsonl and .csv datasets are accepted.",
        )

    root = _datasets_root()
    target = (root / raw_name).resolve()
    if target.parent != root:
        raise HTTPException(status_code=400, detail="Invalid destination path.")
    if target.exists() and not overwrite:
        raise HTTPException(
            status_code=409,
            detail=f"Dataset '{raw_name}' already exists. Pass overwrite=true to replace it.",
        )

    raw_bytes = await file.read()
    if not raw_bytes.strip():
        raise HTTPException(status_code=422, detail="Uploaded dataset file is empty.")
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Dataset file exceeds 5 MB upload limit.")

    # Stage and validate cleanly before committing to data/datasets/
    temp_path = (root / f".staging_{raw_name}").resolve()
    try:
        temp_path.write_bytes(raw_bytes)
        if dataset_kind == "safety":
            if suffix != ".jsonl":
                raise SafetyDatasetError("Adversarial safety datasets must be JSONL.")
            cases, version = load_adversarial_dataset(temp_path)
            cats = dict(Counter(c.category.value for c in cases))
            summary = DatasetSummaryItem(
                name=raw_name,
                kind="safety",
                format="jsonl",
                size_bytes=len(raw_bytes),
                record_count=len(cases),
                version=version or compute_safety_dataset_version(temp_path),
                categories=cats,
                valid=True,
            )
            records = [c.model_dump(mode="json") for c in cases[:50]]
        else:
            ds = load_dataset(temp_path)
            summary = DatasetSummaryItem(
                name=raw_name,
                kind="eval",
                format="csv" if suffix == ".csv" else "jsonl",
                size_bytes=len(raw_bytes),
                record_count=ds.size,
                version=ds.version,
                categories=ds.category_counts(),
                valid=True,
            )
            records = [c.model_dump(mode="json") for c in ds.cases[:50]]

        temp_path.replace(target)
        return DatasetPreviewResponse(summary=summary, records=records)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
