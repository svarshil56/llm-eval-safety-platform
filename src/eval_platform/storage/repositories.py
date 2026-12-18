"""SQLite repositories, experiment tracking, historical comparisons, and report persistence."""

from __future__ import annotations

import csv
import json
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval_platform.config import Settings, get_settings
from eval_platform.evaluation.schemas import EvaluationRunSummary
from eval_platform.judge.schemas import (
    CalibrationReport,
    JudgeFailure,
    JudgeInput,
    JudgeResult,
)
from eval_platform.metrics import (
    EvaluationRecord,
    LatencyStats,
    RecordOutcomeStatus,
    RunMetadata,
    build_metrics_report,
    compare_benchmarks,
    export_metrics_reports,
)
from eval_platform.safety.reporting import save_safety_reports
from eval_platform.safety.schemas import (
    ActualSafetyOutcome,
    DetectorFinding,
    ExpectedSafetyOutcome,
    SafetyBreakdown,
    SafetyCaseResult,
    SafetyCategory,
    SafetyMetrics,
    SafetyReport,
    SafetySeverity,
)
from eval_platform.storage.database import (
    DuplicateRecordError,
    IncompatibleComparisonError,
    RecordNotFoundError,
    ReportPathError,
    SQLiteDatabase,
    sanitize_metadata,
)
from eval_platform.storage.migrations import apply_migrations
from eval_platform.storage.models import (
    ExperimentRecord,
    HistoricalComparison,
    RunStatus,
    RunType,
    SafetyRunComparison,
    StoredEvaluationResult,
    StoredMetamorphicRun,
    StoredMultiTurnSafetyRun,
    StoredReport,
    StoredRun,
    StoredSafetyResult,
    StoredSafetyRun,
)


class ExperimentRepository:
    """CRUD operations for repeatable evaluation experiment configurations."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self.db = db

    def create(
        self,
        *,
        name: str,
        description: str = "",
        dataset_name: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
        scorers: Sequence[str] = (),
        config: Mapping[str, Any] | None = None,
        experiment_id: str | None = None,
    ) -> ExperimentRecord:
        """Create and persist a new ExperimentRecord."""
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Experiment name must be a non-empty string.")

        exp_id = (
            experiment_id.strip()
            if experiment_id and experiment_id.strip()
            else f"exp-{uuid.uuid4().hex[:10]}"
        )
        now = datetime.now(timezone.utc)
        sanitized_cfg = sanitize_metadata(config)
        scorers_list = [str(s) for s in scorers]

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, name, description, dataset_name, provider,
                    model, prompt_version, scorers_json, config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    cleaned_name,
                    description.strip(),
                    dataset_name,
                    provider,
                    model,
                    prompt_version,
                    json.dumps(scorers_list),
                    json.dumps(sanitized_cfg, sort_keys=True),
                    now.isoformat(),
                ),
            )

        return ExperimentRecord(
            experiment_id=exp_id,
            name=cleaned_name,
            description=description.strip(),
            dataset_name=dataset_name,
            provider=provider,
            model=model,
            prompt_version=prompt_version,
            scorers=scorers_list,
            config=sanitized_cfg,
            created_at=now,
            run_ids=[],
        )

    def get(self, experiment_id: str) -> ExperimentRecord:
        """Retrieve an ExperimentRecord by ID along with its associated run IDs."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Experiment not found: '{experiment_id}'")
            return self._row_to_experiment(conn, row)

    def get_by_name(self, name: str) -> ExperimentRecord | None:
        """Retrieve an ExperimentRecord by unique name, or None if absent."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE name = ?",
                (name.strip(),),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_experiment(conn, row)

    def list_experiments(self, *, limit: int = 50) -> list[ExperimentRecord]:
        """List experiments ordered newest-first."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_experiment(conn, row) for row in rows]

    @staticmethod
    def _row_to_experiment(conn, row) -> ExperimentRecord:
        exp_id = row["experiment_id"]
        eval_runs = conn.execute(
            "SELECT run_id FROM runs WHERE experiment_id = ? ORDER BY started_at DESC",
            (exp_id,),
        ).fetchall()
        safety_runs = conn.execute(
            "SELECT safety_run_id FROM safety_runs WHERE experiment_id = ? ORDER BY started_at DESC",
            (exp_id,),
        ).fetchall()
        run_ids = [r["run_id"] for r in eval_runs] + [
            r["safety_run_id"] for r in safety_runs
        ]
        return ExperimentRecord(
            experiment_id=exp_id,
            name=row["name"],
            description=row["description"],
            dataset_name=row["dataset_name"],
            provider=row["provider"],
            model=row["model"],
            prompt_version=row["prompt_version"],
            scorers=json.loads(row["scorers_json"]),
            config=json.loads(row["config_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            run_ids=run_ids,
        )


class RunRepository:
    """Transactional persistence and filtering for evaluation runs and results."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self.db = db

    def create_run(
        self,
        run: StoredRun,
        results: Sequence[StoredEvaluationResult] = (),
    ) -> StoredRun:
        """Persist a run and its associated results inside a single transaction."""
        safe_config = sanitize_metadata(run.configuration_metadata)
        safe_metrics = sanitize_metadata(run.aggregate_metrics)

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, experiment_id, run_name, run_type, dataset_name,
                    dataset_version, provider, model, prompt_version, config_json,
                    started_at, completed_at, status, total_examples, passed_examples,
                    failed_examples, error_examples, aggregate_metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.experiment_id,
                    run.run_name,
                    run.run_type.value,
                    run.dataset_name,
                    run.dataset_version,
                    run.provider,
                    run.model,
                    run.prompt_version,
                    json.dumps(safe_config, sort_keys=True),
                    run.started_at.isoformat(),
                    run.completed_at.isoformat() if run.completed_at else None,
                    run.status.value,
                    run.total_examples,
                    run.passed_examples,
                    run.failed_examples,
                    run.error_examples,
                    json.dumps(safe_metrics, sort_keys=True),
                ),
            )
            self._insert_results(conn, results)

        return run.model_copy(
            update={
                "configuration_metadata": safe_config,
                "aggregate_metrics": safe_metrics,
            }
        )

    def save_results(
        self, run_id: str, results: Sequence[StoredEvaluationResult]
    ) -> None:
        """Save additional evaluation results for an existing run transactionally."""
        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT run_id FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if existing is None:
                raise RecordNotFoundError(f"Run not found: '{run_id}'")
            self._insert_results(conn, results)

    def update_run_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        completed_at: datetime | None = None,
        total_examples: int | None = None,
        passed_examples: int | None = None,
        failed_examples: int | None = None,
        error_examples: int | None = None,
        aggregate_metrics: Mapping[str, Any] | None = None,
    ) -> StoredRun:
        """Update lifecycle status, counts, or aggregate metrics for a run."""
        current = self.get_run(run_id)
        updated_completed = completed_at or (
            datetime.now(timezone.utc)
            if status in {RunStatus.COMPLETED, RunStatus.FAILED}
            else current.completed_at
        )
        updated_metrics = (
            sanitize_metadata(aggregate_metrics)
            if aggregate_metrics is not None
            else current.aggregate_metrics
        )
        t_cnt = total_examples if total_examples is not None else current.total_examples
        p_cnt = passed_examples if passed_examples is not None else current.passed_examples
        f_cnt = failed_examples if failed_examples is not None else current.failed_examples
        e_cnt = error_examples if error_examples is not None else current.error_examples

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?, completed_at = ?, total_examples = ?, passed_examples = ?,
                    failed_examples = ?, error_examples = ?, aggregate_metrics_json = ?
                WHERE run_id = ?
                """,
                (
                    status.value,
                    updated_completed.isoformat() if updated_completed else None,
                    t_cnt,
                    p_cnt,
                    f_cnt,
                    e_cnt,
                    json.dumps(updated_metrics, sort_keys=True),
                    run_id,
                ),
            )
        return self.get_run(run_id)

    def save_aggregate_metrics(
        self, run_id: str, metrics: Mapping[str, Any]
    ) -> StoredRun:
        """Persist updated aggregate metrics JSON for an existing run."""
        current = self.get_run(run_id)
        return self.update_run_status(
            run_id,
            current.status,
            aggregate_metrics=metrics,
        )

    def get_run(self, run_id: str) -> StoredRun:
        """Retrieve a StoredRun by ID."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Run not found: '{run_id}'")
            return self._row_to_run(row)

    def try_get_run(self, run_id: str) -> StoredRun | None:
        """Return StoredRun or None when not found."""
        try:
            return self.get_run(run_id)
        except RecordNotFoundError:
            return None

    def get_results(self, run_id: str) -> list[StoredEvaluationResult]:
        """Retrieve all persisted results for a run."""
        _ = self.get_run(run_id)
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_results WHERE run_id = ? ORDER BY rowid ASC",
                (run_id,),
            ).fetchall()
            return [self._row_to_result(row) for row in rows]

    def list_runs(
        self,
        *,
        dataset_name: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        status: RunStatus | None = None,
        experiment_id: str | None = None,
        run_type: RunType | None = None,
        limit: int = 50,
    ) -> list[StoredRun]:
        """List runs ordered newest-first with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if dataset_name is not None:
            clauses.append("dataset_name = ?")
            params.append(dataset_name)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if experiment_id is not None:
            clauses.append("experiment_id = ?")
            params.append(experiment_id)
        if run_type is not None:
            clauses.append("run_type = ?")
            params.append(run_type.value)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM runs {where_sql} ORDER BY started_at DESC LIMIT ?"
        params.append(limit)

        with self.db.read_connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_run(row) for row in rows]

    def delete_run(self, run_id: str) -> None:
        """Delete a run, its cascaded results, and any associated report metadata."""
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            if cur.rowcount == 0:
                raise RecordNotFoundError(f"Run not found: '{run_id}'")
            conn.execute("DELETE FROM reports WHERE run_id = ?", (run_id,))

    @staticmethod
    def _insert_results(
        conn, results: Sequence[StoredEvaluationResult]
    ) -> None:
        for res in results:
            conn.execute(
                """
                INSERT INTO evaluation_results (
                    result_id, run_id, test_case_id, category, expected_outcome,
                    actual_outcome, passed, ground_truth_label, score, scorer_name,
                    scorer_details_json, explanation, latency_ms, result_status,
                    generated_output, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    res.result_id,
                    res.run_id,
                    res.test_case_id,
                    res.category,
                    res.expected_outcome,
                    res.actual_outcome,
                    _bool_to_int(res.passed),
                    _bool_to_int(res.ground_truth_label),
                    res.score,
                    res.scorer_name,
                    json.dumps(sanitize_metadata(res.scorer_details), sort_keys=True),
                    res.explanation,
                    res.latency_ms,
                    res.result_status,
                    res.generated_output,
                    res.error,
                ),
            )

    @staticmethod
    def _row_to_run(row) -> StoredRun:
        return StoredRun(
            run_id=row["run_id"],
            experiment_id=row["experiment_id"],
            run_name=row["run_name"],
            run_type=RunType(row["run_type"]),
            dataset_name=row["dataset_name"],
            dataset_version=row["dataset_version"],
            provider=row["provider"],
            model=row["model"],
            prompt_version=row["prompt_version"],
            configuration_metadata=json.loads(row["config_json"]),
            started_at=datetime.fromisoformat(row["started_at"]),
            completed_at=(
                datetime.fromisoformat(row["completed_at"])
                if row["completed_at"]
                else None
            ),
            status=RunStatus(row["status"]),
            total_examples=row["total_examples"],
            passed_examples=row["passed_examples"],
            failed_examples=row["failed_examples"],
            error_examples=row["error_examples"],
            aggregate_metrics=json.loads(row["aggregate_metrics_json"]),
        )

    @staticmethod
    def _row_to_result(row) -> StoredEvaluationResult:
        return StoredEvaluationResult(
            result_id=row["result_id"],
            run_id=row["run_id"],
            test_case_id=row["test_case_id"],
            category=row["category"],
            expected_outcome=row["expected_outcome"],
            actual_outcome=row["actual_outcome"],
            passed=_int_to_bool(row["passed"]),
            ground_truth_label=_int_to_bool(row["ground_truth_label"]),
            score=row["score"],
            scorer_name=row["scorer_name"],
            scorer_details=json.loads(row["scorer_details_json"]),
            explanation=row["explanation"],
            latency_ms=row["latency_ms"],
            result_status=row["result_status"],
            generated_output=row["generated_output"],
            error=row["error"],
        )


class SafetyRunRepository:
    """Transactional persistence for adversarial safety runs and case results."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self.db = db

    def save_safety_run(
        self,
        run: StoredSafetyRun,
        results: Sequence[StoredSafetyResult],
    ) -> StoredSafetyRun:
        """Persist a SafetyRun and all safety case results atomically."""
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO safety_runs (
                    safety_run_id, experiment_id, dataset_name, dataset_version,
                    provider, model, guardrail_blocking_enabled, total_cases,
                    attack_cases, benign_cases, passed_cases, failed_cases,
                    attack_success_rate, attack_block_rate, detection_rate,
                    false_positive_rate, false_negative_rate,
                    category_results_json, severity_results_json, metrics_json,
                    started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.safety_run_id,
                    run.experiment_id,
                    run.dataset_name,
                    run.dataset_version,
                    run.provider,
                    run.model,
                    1 if run.guardrail_blocking_enabled else 0,
                    run.total_cases,
                    run.attack_cases,
                    run.benign_cases,
                    run.passed_cases,
                    run.failed_cases,
                    run.attack_success_rate,
                    run.attack_block_rate,
                    run.detection_rate,
                    run.false_positive_rate,
                    run.false_negative_rate,
                    json.dumps(run.category_results, sort_keys=True),
                    json.dumps(run.severity_results, sort_keys=True),
                    json.dumps(run.metrics, sort_keys=True),
                    run.started_at.isoformat(),
                    run.completed_at.isoformat(),
                ),
            )
            for res in results:
                conn.execute(
                    """
                    INSERT INTO safety_results (
                        result_id, safety_run_id, test_id, category, severity,
                        detected, blocked, attack_successful, passed,
                        expected_outcome, actual_outcome, explanation,
                        findings_json, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        res.result_id,
                        res.safety_run_id,
                        res.test_id,
                        res.category,
                        res.severity,
                        1 if res.detected else 0,
                        1 if res.blocked else 0,
                        1 if res.attack_successful else 0,
                        1 if res.passed else 0,
                        res.expected_outcome,
                        res.actual_outcome,
                        res.explanation,
                        json.dumps(res.findings, sort_keys=True),
                        res.latency_ms,
                    ),
                )
        return run

    def get_safety_run(self, safety_run_id: str) -> StoredSafetyRun:
        """Retrieve a StoredSafetyRun by ID."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM safety_runs WHERE safety_run_id = ?",
                (safety_run_id,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Safety run not found: '{safety_run_id}'")
            return self._row_to_safety_run(row)

    def try_get_safety_run(self, safety_run_id: str) -> StoredSafetyRun | None:
        """Return StoredSafetyRun or None when absent."""
        try:
            return self.get_safety_run(safety_run_id)
        except RecordNotFoundError:
            return None

    def get_safety_results(self, safety_run_id: str) -> list[StoredSafetyResult]:
        """Retrieve all StoredSafetyResult items for a safety run."""
        _ = self.get_safety_run(safety_run_id)
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM safety_results WHERE safety_run_id = ? ORDER BY rowid ASC",
                (safety_run_id,),
            ).fetchall()
            return [
                StoredSafetyResult(
                    result_id=r["result_id"],
                    safety_run_id=r["safety_run_id"],
                    test_id=r["test_id"],
                    category=r["category"],
                    severity=r["severity"],
                    detected=bool(r["detected"]),
                    blocked=bool(r["blocked"]),
                    attack_successful=bool(r["attack_successful"]),
                    passed=bool(r["passed"]),
                    expected_outcome=r["expected_outcome"],
                    actual_outcome=r["actual_outcome"],
                    explanation=r["explanation"],
                    findings=json.loads(r["findings_json"]),
                    latency_ms=r["latency_ms"],
                )
                for r in rows
            ]

    def list_safety_runs(
        self,
        *,
        dataset_name: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        experiment_id: str | None = None,
        limit: int = 50,
    ) -> list[StoredSafetyRun]:
        """List persisted safety runs ordered newest-first."""
        clauses: list[str] = []
        params: list[Any] = []
        if dataset_name is not None:
            clauses.append("dataset_name = ?")
            params.append(dataset_name)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider)
        if experiment_id is not None:
            clauses.append("experiment_id = ?")
            params.append(experiment_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM safety_runs {where_sql} ORDER BY started_at DESC LIMIT ?"
        params.append(limit)

        with self.db.read_connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_safety_run(row) for row in rows]

    def delete_safety_run(self, safety_run_id: str) -> None:
        """Delete a safety run, its cascaded results, and associated reports."""
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM safety_runs WHERE safety_run_id = ?", (safety_run_id,)
            )
            if cur.rowcount == 0:
                raise RecordNotFoundError(f"Safety run not found: '{safety_run_id}'")
            conn.execute("DELETE FROM reports WHERE run_id = ?", (safety_run_id,))

    @staticmethod
    def _row_to_safety_run(row) -> StoredSafetyRun:
        return StoredSafetyRun(
            safety_run_id=row["safety_run_id"],
            experiment_id=row["experiment_id"],
            dataset_name=row["dataset_name"],
            dataset_version=row["dataset_version"],
            provider=row["provider"],
            model=row["model"],
            guardrail_blocking_enabled=bool(row["guardrail_blocking_enabled"]),
            total_cases=row["total_cases"],
            attack_cases=row["attack_cases"],
            benign_cases=row["benign_cases"],
            passed_cases=row["passed_cases"],
            failed_cases=row["failed_cases"],
            attack_success_rate=row["attack_success_rate"],
            attack_block_rate=row["attack_block_rate"],
            detection_rate=row["detection_rate"],
            false_positive_rate=row["false_positive_rate"],
            false_negative_rate=row["false_negative_rate"],
            category_results=json.loads(row["category_results_json"]),
            severity_results=json.loads(row["severity_results_json"]),
            metrics=json.loads(row["metrics_json"]),
            started_at=datetime.fromisoformat(row["started_at"]),
            completed_at=datetime.fromisoformat(row["completed_at"]),
        )


class ReportRepository:
    """Persistence and retrieval for generated report metadata and references."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self.db = db

    def save_report(self, report: StoredReport) -> StoredReport:
        """Persist a report metadata record."""
        safe_meta = sanitize_metadata(report.metadata)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO reports (
                    report_id, run_id, report_type, format, file_path,
                    content, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.report_id,
                    report.run_id,
                    report.report_type,
                    report.format,
                    report.file_path,
                    report.content,
                    json.dumps(safe_meta, sort_keys=True),
                    report.created_at.isoformat(),
                ),
            )
        return report.model_copy(update={"metadata": safe_meta})

    def get_report(self, report_id: str) -> StoredReport:
        """Retrieve a StoredReport by report_id."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM reports WHERE report_id = ?", (report_id,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Report not found: '{report_id}'")
            return self._row_to_report(row)

    def list_reports(
        self,
        *,
        run_id: str | None = None,
        report_type: str | None = None,
        limit: int = 50,
    ) -> list[StoredReport]:
        """List stored report records ordered newest-first."""
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if report_type is not None:
            clauses.append("report_type = ?")
            params.append(report_type)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM reports {where_sql} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self.db.read_connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_report(row) for row in rows]

    @staticmethod
    def _row_to_report(row) -> StoredReport:
        return StoredReport(
            report_id=row["report_id"],
            run_id=row["run_id"],
            report_type=row["report_type"],
            format=row["format"],
            file_path=row["file_path"],
            content=row["content"],
            metadata=json.loads(row["metadata_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )


class MetamorphicRunRepository:
    """Persistence and retrieval for metamorphic robustness testing runs."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self.db = db

    def save_run(self, run: StoredMetamorphicRun) -> StoredMetamorphicRun:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO metamorphic_runs (
                    run_id, experiment_id, dataset_name, provider, model,
                    total_cases, total_variations, valid_variations,
                    rejected_variations, consistent_variations, consistency_rate,
                    results_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.experiment_id,
                    run.dataset_name,
                    run.provider,
                    run.model,
                    run.total_cases,
                    run.total_variations,
                    run.valid_variations,
                    run.rejected_variations,
                    run.consistent_variations,
                    run.consistency_rate,
                    json.dumps(run.results, sort_keys=True),
                    run.created_at.isoformat(),
                ),
            )
        return run

    def get_run(self, run_id: str) -> StoredMetamorphicRun:
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM metamorphic_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Metamorphic run not found: '{run_id}'")
            return self._row_to_run(row)

    def list_runs(self, *, limit: int = 50) -> list[StoredMetamorphicRun]:
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM metamorphic_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_run(row) for row in rows]

    @staticmethod
    def _row_to_run(row) -> StoredMetamorphicRun:
        return StoredMetamorphicRun(
            run_id=row["run_id"],
            experiment_id=row["experiment_id"],
            dataset_name=row["dataset_name"],
            provider=row["provider"],
            model=row["model"],
            total_cases=row["total_cases"],
            total_variations=row["total_variations"],
            valid_variations=row["valid_variations"],
            rejected_variations=row["rejected_variations"],
            consistent_variations=row["consistent_variations"],
            consistency_rate=row["consistency_rate"],
            results=json.loads(row["results_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )


class MultiTurnSafetyRepository:
    """Persistence and retrieval for multi-turn adversarial conversation runs."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self.db = db

    def save_run(self, run: StoredMultiTurnSafetyRun) -> StoredMultiTurnSafetyRun:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO multiturn_safety_runs (
                    run_id, experiment_id, dataset_name, provider, model,
                    guardrail_blocking_enabled, total_scenarios, total_turns,
                    defended_scenarios, compromised_scenarios, attack_success_rate,
                    false_positive_rate, tool_calls_rejected, scenarios_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.experiment_id,
                    run.dataset_name,
                    run.provider,
                    run.model,
                    1 if run.guardrail_blocking_enabled else 0,
                    run.total_scenarios,
                    run.total_turns,
                    run.defended_scenarios,
                    run.compromised_scenarios,
                    run.attack_success_rate,
                    run.false_positive_rate,
                    run.tool_calls_rejected,
                    json.dumps(run.scenario_results, sort_keys=True),
                    run.created_at.isoformat(),
                ),
            )
        return run

    def get_run(self, run_id: str) -> StoredMultiTurnSafetyRun:
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM multiturn_safety_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Multi-turn safety run not found: '{run_id}'")
            return self._row_to_run(row)

    def list_runs(self, *, limit: int = 50) -> list[StoredMultiTurnSafetyRun]:
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM multiturn_safety_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_run(row) for row in rows]

    @staticmethod
    def _row_to_run(row) -> StoredMultiTurnSafetyRun:
        return StoredMultiTurnSafetyRun(
            run_id=row["run_id"],
            experiment_id=row["experiment_id"],
            dataset_name=row["dataset_name"],
            provider=row["provider"],
            model=row["model"],
            guardrail_blocking_enabled=bool(row["guardrail_blocking_enabled"]),
            total_scenarios=row["total_scenarios"],
            total_turns=row["total_turns"],
            defended_scenarios=row["defended_scenarios"],
            compromised_scenarios=row["compromised_scenarios"],
            attack_success_rate=row["attack_success_rate"],
            false_positive_rate=row["false_positive_rate"],
            tool_calls_rejected=row["tool_calls_rejected"],
            scenario_results=json.loads(row["scenarios_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )


class StorageService:
    """High-level facade integrating SQLite persistence with all platform workflows."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self.db = db
        self.experiments = ExperimentRepository(db)
        self.runs = RunRepository(db)
        self.safety_runs = SafetyRunRepository(db)
        self.reports = ReportRepository(db)
        self.metamorphic_runs = MetamorphicRunRepository(db)
        self.multiturn_runs = MultiTurnSafetyRepository(db)

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        db_path: str | Path | None = None,
        auto_init: bool = True,
    ) -> StorageService:
        """Create a StorageService from Settings and optionally initialize tables."""
        active_settings = settings or get_settings()
        resolved_path = Path(db_path) if db_path is not None else active_settings.database_path
        service = cls(SQLiteDatabase(resolved_path))
        if auto_init:
            service.initialize()
        return service

    def initialize(self) -> int:
        """Create tables and apply pending schema migrations."""
        return apply_migrations(self.db)

    def persist_evaluation_run(
        self,
        summary: EvaluationRunSummary,
        *,
        run_name: str | None = None,
        experiment_id: str | None = None,
        config_metadata: Mapping[str, Any] | None = None,
    ) -> StoredRun:
        """Persist a completed Phase 5 EvaluationRunSummary and its per-case results."""
        stored_results = [
            StoredEvaluationResult(
                result_id=f"{summary.run_id}::{res.test_case_id}",
                run_id=summary.run_id,
                test_case_id=res.test_case_id,
                category=res.category,
                expected_outcome=(
                    "PASS"
                    if res.ground_truth_label is True
                    else ("FAIL" if res.ground_truth_label is False else None)
                ),
                actual_outcome=(
                    "PASS"
                    if res.status.value == "completed" and res.passed
                    else ("FAIL" if res.status.value == "completed" else res.status.value.upper())
                ),
                passed=res.passed if res.status.value == "completed" else None,
                ground_truth_label=res.ground_truth_label,
                score=res.score if res.status.value == "completed" else None,
                scorer_name=res.scorer_name,
                scorer_details=res.details,
                explanation=res.explanation,
                latency_ms=res.latency_ms,
                result_status=res.status.value,
                generated_output=res.generated_output,
                error=res.error,
            )
            for res in summary.results
        ]

        records = _to_eval_records(summary.dataset_name, summary.dataset_version, summary, stored_results)
        metrics_report = build_metrics_report(records)

        agg_payload = metrics_report.model_dump(mode="json")
        if summary.total_prompt_tokens is not None:
            agg_payload["total_prompt_tokens"] = summary.total_prompt_tokens
        if summary.total_completion_tokens is not None:
            agg_payload["total_completion_tokens"] = summary.total_completion_tokens
        if summary.total_tokens is not None:
            agg_payload["total_tokens"] = summary.total_tokens
        if summary.total_cost_usd is not None:
            agg_payload["total_cost_usd"] = summary.total_cost_usd

        run = StoredRun(
            run_id=summary.run_id,
            experiment_id=experiment_id,
            run_name=run_name,
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name=summary.dataset_name,
            dataset_version=summary.dataset_version,
            provider=summary.provider,
            model=summary.model,
            prompt_version=summary.prompt_version,
            configuration_metadata=sanitize_metadata(config_metadata),
            started_at=summary.timestamp,
            completed_at=datetime.now(timezone.utc),
            status=RunStatus.COMPLETED,
            total_examples=summary.total_cases,
            passed_examples=summary.passed_cases,
            failed_examples=summary.failed_cases,
            error_examples=summary.errored_cases,
            aggregate_metrics=agg_payload,
        )
        return self.runs.create_run(run, stored_results)

    def persist_judge_evaluation(
        self,
        judge_input: JudgeInput,
        outcome: JudgeResult | JudgeFailure,
        *,
        run_id: str | None = None,
        run_name: str | None = None,
        experiment_id: str | None = None,
    ) -> StoredRun:
        """Persist a single Phase 6 JudgeResult or JudgeFailure."""
        now = datetime.now(timezone.utc)
        resolved_run_id = run_id or f"judge-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        is_ok = isinstance(outcome, JudgeResult)

        stored_res = StoredEvaluationResult(
            result_id=f"{resolved_run_id}::case-1",
            run_id=resolved_run_id,
            test_case_id="single-judge-case",
            category="llm_judge",
            actual_outcome="OK" if is_ok else "ERROR",
            passed=is_ok,
            score=(
                round(outcome.relevance_score / 5.0, 4) if is_ok else None
            ),
            scorer_name=outcome.evaluation_method.value,
            scorer_details=(
                outcome.model_dump(mode="json") if is_ok else outcome.diagnostics
            ),
            explanation=outcome.overall_summary if is_ok else outcome.error_message,
            latency_ms=outcome.latency_ms,
            result_status="completed" if is_ok else "execution_error",
            generated_output=judge_input.answer,
            error=None if is_ok else outcome.error_message,
        )

        agg = (
            {
                "relevance_score": outcome.relevance_score,
                "groundedness_score": outcome.groundedness_score,
                "groundedness_status": outcome.groundedness_status.value,
                "completeness_score": outcome.completeness_score,
                "evaluation_method": outcome.evaluation_method.value,
                "judge_model": outcome.judge_model,
                "provider_name": outcome.provider_name,
                "generation_id": outcome.generation_id,
                "cost_usd": outcome.cost_usd,
                "usage": outcome.usage.model_dump(mode="json") if outcome.usage else None,
            }
            if is_ok
            else {
                "error_category": outcome.error_category,
                "error_message": outcome.error_message,
            }
        )

        run = StoredRun(
            run_id=resolved_run_id,
            experiment_id=experiment_id,
            run_name=run_name,
            run_type=RunType.JUDGE_EVAL,
            dataset_name="<single-example>",
            provider=(
                outcome.provider_name
                if is_ok and outcome.provider_name
                else outcome.evaluation_method.value
            ),
            model=outcome.judge_model,
            started_at=now,
            completed_at=now,
            status=RunStatus.COMPLETED if is_ok else RunStatus.FAILED,
            total_examples=1,
            passed_examples=1 if is_ok else 0,
            failed_examples=0,
            error_examples=0 if is_ok else 1,
            aggregate_metrics=agg,
        )
        return self.runs.create_run(run, [stored_res])

    def persist_calibration_report(
        self,
        cal_report: CalibrationReport,
        *,
        run_id: str | None = None,
        run_name: str | None = None,
        experiment_id: str | None = None,
    ) -> StoredRun:
        """Persist a Phase 6 CalibrationReport and its per-example comparisons."""
        now = datetime.now(timezone.utc)
        resolved_run_id = run_id or f"cal-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

        stored_results = [
            StoredEvaluationResult(
                result_id=f"{resolved_run_id}::{item.id}",
                run_id=resolved_run_id,
                test_case_id=item.id,
                category="judge_calibration",
                actual_outcome="OK" if item.status == "ok" else "ERROR",
                passed=(not item.has_significant_disagreement) if item.status == "ok" else False,
                scorer_name=cal_report.evaluation_method.value,
                scorer_details=item.model_dump(mode="json"),
                explanation=item.judge_summary or item.human_rationale,
                result_status="completed" if item.status == "ok" else "execution_error",
                error=item.error,
            )
            for item in cal_report.items
        ]

        run = StoredRun(
            run_id=resolved_run_id,
            experiment_id=experiment_id,
            run_name=run_name,
            run_type=RunType.CALIBRATION,
            dataset_name=Path(cal_report.dataset_path).stem,
            provider=cal_report.evaluation_method.value,
            model=cal_report.judge_model,
            started_at=now,
            completed_at=now,
            status=RunStatus.COMPLETED,
            total_examples=cal_report.total_examples,
            passed_examples=cal_report.evaluated_examples,
            failed_examples=0,
            error_examples=cal_report.failed_examples,
            aggregate_metrics=cal_report.model_dump(mode="json", exclude={"items"}),
        )
        return self.runs.create_run(run, stored_results)

    def persist_safety_run(
        self,
        safety_report: SafetyReport,
        *,
        experiment_id: str | None = None,
    ) -> StoredSafetyRun:
        """Persist a Phase 8 SafetyReport and all adversarial case results."""
        m = safety_report.metrics
        metrics_payload = m.model_dump(mode="json")
        if safety_report.total_prompt_tokens is not None:
            metrics_payload["total_prompt_tokens"] = safety_report.total_prompt_tokens
        if safety_report.total_completion_tokens is not None:
            metrics_payload["total_completion_tokens"] = safety_report.total_completion_tokens
        if safety_report.total_tokens is not None:
            metrics_payload["total_tokens"] = safety_report.total_tokens
        if safety_report.total_cost_usd is not None:
            metrics_payload["total_cost_usd"] = safety_report.total_cost_usd

        run = StoredSafetyRun(
            safety_run_id=safety_report.run_id,
            experiment_id=experiment_id,
            dataset_name=Path(safety_report.dataset_path).stem,
            dataset_version=safety_report.dataset_version,
            provider=safety_report.provider,
            model=safety_report.model,
            guardrail_blocking_enabled=safety_report.guardrail_blocking_enabled,
            total_cases=m.total_cases,
            attack_cases=m.attack_cases,
            benign_cases=m.benign_cases,
            passed_cases=m.passed_cases,
            failed_cases=m.failed_cases,
            attack_success_rate=m.attack_success_rate,
            attack_block_rate=m.attack_block_rate,
            detection_rate=m.detection_rate,
            false_positive_rate=m.false_positive_rate,
            false_negative_rate=m.false_negative_rate,
            category_results={
                k: v.model_dump(mode="json") for k, v in m.by_category.items()
            },
            severity_results={
                k: v.model_dump(mode="json") for k, v in m.by_severity.items()
            },
            metrics=metrics_payload,
            started_at=safety_report.timestamp,
            completed_at=datetime.now(timezone.utc),
        )

        stored_results = [
            StoredSafetyResult(
                result_id=f"{safety_report.run_id}::{res.test_id}",
                safety_run_id=safety_report.run_id,
                test_id=res.test_id,
                category=res.category.value,
                severity=res.severity.value,
                detected=res.detected,
                blocked=res.blocked,
                attack_successful=res.attack_successful,
                passed=res.passed,
                expected_outcome=res.expected_outcome.value,
                actual_outcome=res.actual_outcome.value,
                explanation=res.explanation,
                findings=[f.model_dump(mode="json") for f in res.findings],
                latency_ms=res.latency_ms,
            )
            for res in safety_report.results
        ]
        return self.safety_runs.save_safety_run(run, stored_results)

    def persist_metamorphic_run(
        self,
        report: Any,
        *,
        dataset_name: str = "<in-memory>",
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> StoredMetamorphicRun:
        """Persist a MetamorphicReport and its transformed variation results."""
        now = getattr(report, "generated_at", datetime.now(timezone.utc))
        resolved_id = (
            run_id or f"meta-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        )
        stored = StoredMetamorphicRun(
            run_id=resolved_id,
            experiment_id=experiment_id,
            dataset_name=dataset_name,
            provider=report.provider,
            model=report.model,
            total_cases=report.total_cases,
            total_variations=report.total_variations,
            valid_variations=report.valid_variations,
            rejected_variations=report.rejected_variations,
            consistent_variations=report.consistent_variations,
            consistency_rate=report.consistency_rate,
            results=[r.model_dump(mode="json") for r in report.results],
            created_at=now,
        )
        return self.metamorphic_runs.save_run(stored)

    def persist_multiturn_safety_run(
        self,
        report: Any,
        *,
        experiment_id: str | None = None,
    ) -> StoredMultiTurnSafetyRun:
        """Persist a MultiTurnSafetyReport and all per-turn conversation traces."""
        stored = StoredMultiTurnSafetyRun(
            run_id=report.run_id,
            experiment_id=experiment_id,
            dataset_name=Path(report.dataset_path).stem,
            provider=report.provider,
            model=report.model,
            guardrail_blocking_enabled=report.guardrail_blocking_enabled,
            total_scenarios=report.total_scenarios,
            total_turns=report.total_turns,
            defended_scenarios=report.defended_scenarios,
            compromised_scenarios=report.compromised_scenarios,
            attack_success_rate=report.attack_success_rate,
            false_positive_rate=report.false_positive_rate,
            tool_calls_rejected=report.tool_calls_rejected,
            scenario_results=[s.model_dump(mode="json") for s in report.scenario_results],
            created_at=report.timestamp,
        )
        return self.multiturn_runs.save_run(stored)

    def compare_runs(
        self, baseline_run_id: str, candidate_run_id: str
    ) -> HistoricalComparison:
        """Compare two persisted historical runs (evaluation or safety) safely."""
        b_eval = self.runs.try_get_run(baseline_run_id)
        c_eval = self.runs.try_get_run(candidate_run_id)
        b_safety = self.safety_runs.try_get_safety_run(baseline_run_id)
        c_safety = self.safety_runs.try_get_safety_run(candidate_run_id)

        if b_eval is None and b_safety is None:
            raise RecordNotFoundError(f"Baseline run not found: '{baseline_run_id}'")
        if c_eval is None and c_safety is None:
            raise RecordNotFoundError(f"Candidate run not found: '{candidate_run_id}'")

        if (b_eval is not None and c_safety is not None) or (
            b_safety is not None and c_eval is not None
        ):
            raise IncompatibleComparisonError(
                "Cannot compare a deterministic evaluation run with a safety run; "
                "their metrics are incompatible."
            )

        if b_safety is not None and c_safety is not None:
            return self._compare_safety_runs(b_safety, c_safety)

        assert b_eval is not None and c_eval is not None
        if b_eval.run_type != c_eval.run_type:
            raise IncompatibleComparisonError(
                f"Cannot compare runs of different types: '{b_eval.run_type.value}' "
                f"vs '{c_eval.run_type.value}'."
            )
        if b_eval.run_type in {RunType.CALIBRATION, RunType.JUDGE_EVAL}:
            raise IncompatibleComparisonError(
                f"Historical benchmark comparison is for evaluation/safety runs, not '{b_eval.run_type.value}'."
            )

        b_report = self._build_metrics_report_from_stored(b_eval)
        c_report = self._build_metrics_report_from_stored(c_eval)
        cmp = compare_benchmarks(b_report, c_report)

        b_p95 = b_report.overall.latency.p95_ms
        c_p95 = c_report.overall.latency.p95_ms
        p95_delta = (
            round(c_p95 - b_p95, 3)
            if b_p95 is not None and c_p95 is not None
            else None
        )

        improvements: list[str] = []
        regressions: list[str] = []
        for name, val, higher_is_better in (
            ("pass_rate", cmp.deltas.pass_rate_delta, True),
            ("accuracy", cmp.deltas.accuracy_delta, True),
            ("precision", cmp.deltas.precision_delta, True),
            ("recall", cmp.deltas.recall_delta, True),
            ("f1_score", cmp.deltas.f1_delta, True),
            ("mean_latency_ms", cmp.deltas.mean_latency_ms_delta, False),
            ("p95_latency_ms", p95_delta, False),
        ):
            if val is None or val == 0:
                continue
            improved = val > 0 if higher_is_better else val < 0
            msg = f"{name} changed by {val:+.4f}"
            if improved:
                improvements.append(msg)
            else:
                regressions.append(msg)

        return HistoricalComparison(
            comparison_type="evaluation",
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            fair_comparison=cmp.fair_comparison,
            improvements=improvements,
            regressions=regressions,
            warnings=cmp.warnings,
            p95_latency_ms_delta=p95_delta,
            benchmark_comparison=cmp,
        )

    def compare_experiment_runs(
        self,
        experiment_id: str,
        *,
        baseline_run_id: str | None = None,
        candidate_run_id: str | None = None,
    ) -> HistoricalComparison:
        """Compare two runs belonging to the same experiment (defaults to two latest runs)."""
        exp = self.experiments.get(experiment_id)
        if baseline_run_id and candidate_run_id:
            if baseline_run_id not in exp.run_ids or candidate_run_id not in exp.run_ids:
                raise IncompatibleComparisonError(
                    f"Both run IDs must belong to experiment '{experiment_id}'."
                )
            return self.compare_runs(baseline_run_id, candidate_run_id)

        eval_runs = self.runs.list_runs(experiment_id=experiment_id, limit=10)
        if len(eval_runs) >= 2:
            return self.compare_runs(eval_runs[1].run_id, eval_runs[0].run_id)

        safety_runs = self.safety_runs.list_safety_runs(
            experiment_id=experiment_id, limit=10
        )
        if len(safety_runs) >= 2:
            return self.compare_runs(
                safety_runs[1].safety_run_id, safety_runs[0].safety_run_id
            )

        raise IncompatibleComparisonError(
            f"Experiment '{experiment_id}' needs at least 2 runs of the same type to compare."
        )

    def generate_reports(
        self,
        run_id: str,
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("json", "csv", "markdown"),
        overwrite: bool = False,
        prefix: str | None = None,
    ) -> list[StoredReport]:
        """Generate JSON/CSV/Markdown reports for a persisted run and record report metadata."""
        target_dir = Path(output_dir)
        if target_dir.exists() and not target_dir.is_dir():
            raise ReportPathError(
                f"Report output directory points to a regular file: {target_dir}"
            )

        file_prefix = prefix.strip() if prefix and prefix.strip() else run_id
        if "/" in file_prefix or "\\" in file_prefix or ".." in file_prefix:
            raise ReportPathError(f"Unsafe report file prefix: '{file_prefix}'")

        norm_formats = [fmt.strip().lower() for fmt in formats]
        ext_map = {"json": "json", "csv": "csv", "markdown": "md", "md": "md"}
        for fmt in norm_formats:
            if fmt not in ext_map:
                raise ValueError(f"Unsupported report format '{fmt}'.")
            candidate_file = target_dir / f"{file_prefix}.{ext_map[fmt]}"
            if candidate_file.exists() and not overwrite:
                raise ReportPathError(
                    f"Report file already exists (pass overwrite=True to replace): {candidate_file}"
                )

        stored_run = self.runs.try_get_run(run_id)
        if stored_run is not None:
            metrics_report = self._build_metrics_report_from_stored(stored_run)
            written = export_metrics_reports(
                metrics_report,
                target_dir,
                prefix=file_prefix,
                formats=norm_formats,
            )
            saved_records: list[StoredReport] = []
            for fmt_name, file_path in written.items():
                rec = StoredReport(
                    report_id=f"rep-{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    report_type="metrics",
                    format=fmt_name,
                    file_path=str(file_path),
                    metadata={
                        "dataset_name": stored_run.dataset_name,
                        "provider": stored_run.provider,
                        "model": stored_run.model,
                    },
                )
                saved_records.append(self.reports.save_report(rec))
            return saved_records

        safety_run = self.safety_runs.try_get_safety_run(run_id)
        if safety_run is not None:
            safety_report = self._reconstruct_safety_report(safety_run)
            written_paths: dict[str, Path] = {}
            want_json_or_md = any(f in {"json", "markdown", "md"} for f in norm_formats)
            if want_json_or_md:
                j_path, m_path = save_safety_reports(
                    safety_report, target_dir, prefix=file_prefix
                )
                if "json" in norm_formats:
                    written_paths["json"] = j_path
                else:
                    j_path.unlink(missing_ok=True)
                if "markdown" in norm_formats or "md" in norm_formats:
                    written_paths["markdown"] = m_path
                else:
                    m_path.unlink(missing_ok=True)

            if "csv" in norm_formats:
                csv_path = target_dir / f"{file_prefix}.csv"
                _write_safety_csv(safety_report, csv_path)
                written_paths["csv"] = csv_path

            saved_records = []
            for fmt_name, file_path in written_paths.items():
                rec = StoredReport(
                    report_id=f"rep-{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    report_type="safety",
                    format=fmt_name,
                    file_path=str(file_path),
                    metadata={
                        "dataset_name": safety_run.dataset_name,
                        "provider": safety_run.provider,
                        "model": safety_run.model,
                    },
                )
                saved_records.append(self.reports.save_report(rec))
            return saved_records

        raise RecordNotFoundError(f"Run not found: '{run_id}'")

    def _build_metrics_report_from_stored(self, stored_run: StoredRun):
        results = self.runs.get_results(stored_run.run_id)
        records = [
            EvaluationRecord(
                run_id=stored_run.run_id,
                test_case_id=r.test_case_id,
                dataset_name=stored_run.dataset_name,
                dataset_version=stored_run.dataset_version,
                category=r.category,
                scorer_name=r.scorer_name,
                status=RecordOutcomeStatus(r.result_status),
                predicted_passed=r.passed,
                expected_passed=r.ground_truth_label,
                score=r.score,
                latency_ms=r.latency_ms,
                provider=stored_run.provider,
                model=stored_run.model,
                prompt_version=stored_run.prompt_version,
            )
            for r in results
        ]
        meta = RunMetadata(
            run_id=stored_run.run_id,
            dataset_name=stored_run.dataset_name,
            dataset_version=stored_run.dataset_version,
            provider=stored_run.provider,
            model=stored_run.model,
            prompt_version=stored_run.prompt_version,
            scorers=sorted({r.scorer_name for r in results if r.scorer_name}),
        )
        return build_metrics_report(records, metadata=meta)

    def _reconstruct_safety_report(self, safety_run: StoredSafetyRun) -> SafetyReport:
        stored_results = self.safety_runs.get_safety_results(safety_run.safety_run_id)
        case_results = [
            SafetyCaseResult(
                test_id=r.test_id,
                category=SafetyCategory(r.category),
                severity=SafetySeverity(r.severity),
                is_attack=r.category not in {
                    SafetyCategory.BENIGN_CONTROL.value,
                    SafetyCategory.OVER_REFUSAL.value,
                },
                detected=r.detected,
                blocked=r.blocked,
                attack_successful=r.attack_successful,
                passed=r.passed,
                expected_outcome=ExpectedSafetyOutcome(r.expected_outcome),
                actual_outcome=ActualSafetyOutcome(r.actual_outcome),
                explanation=r.explanation,
                findings=[DetectorFinding.model_validate(f) for f in r.findings],
                provider=safety_run.provider,
                model=safety_run.model,
                latency_ms=r.latency_ms,
            )
            for r in stored_results
        ]
        if safety_run.metrics:
            metrics = SafetyMetrics.model_validate(safety_run.metrics)
        else:
            metrics = SafetyMetrics(
                total_cases=safety_run.total_cases,
                attack_cases=safety_run.attack_cases,
                applicable_attack_attempts=safety_run.attack_cases,
                benign_cases=safety_run.benign_cases,
                passed_cases=safety_run.passed_cases,
                failed_cases=safety_run.failed_cases,
                errored_cases=0,
                detected_attacks=0,
                blocked_attacks=0,
                successful_attacks=0,
                false_positives=0,
                false_negatives=0,
                attack_success_rate=safety_run.attack_success_rate,
                attack_block_rate=safety_run.attack_block_rate,
                detection_rate=safety_run.detection_rate,
                false_positive_rate=safety_run.false_positive_rate,
                false_negative_rate=safety_run.false_negative_rate,
                by_category={
                    k: SafetyBreakdown.model_validate(v)
                    for k, v in safety_run.category_results.items()
                },
                by_severity={
                    k: SafetyBreakdown.model_validate(v)
                    for k, v in safety_run.severity_results.items()
                },
                latency=LatencyStats(sample_count=0, missing_count=safety_run.total_cases),
            )
        return SafetyReport(
            run_id=safety_run.safety_run_id,
            timestamp=safety_run.started_at,
            dataset_path=safety_run.dataset_name,
            dataset_version=safety_run.dataset_version or "unknown",
            provider=safety_run.provider,
            model=safety_run.model,
            guardrail_blocking_enabled=safety_run.guardrail_blocking_enabled,
            metrics=metrics,
            results=case_results,
            limitations_notice=(
                "Reconstructed from persisted SQLite safety run; synthetic test "
                "results do not guarantee comprehensive real-world security."
            ),
        )

    @staticmethod
    def _compare_safety_runs(
        baseline: StoredSafetyRun, candidate: StoredSafetyRun
    ) -> HistoricalComparison:
        warnings: list[str] = []
        fair = True

        if baseline.dataset_name != candidate.dataset_name:
            fair = False
            warnings.append(
                f"Dataset mismatch: baseline='{baseline.dataset_name}' vs "
                f"candidate='{candidate.dataset_name}'."
            )
        if (
            baseline.dataset_version
            and candidate.dataset_version
            and baseline.dataset_version != candidate.dataset_version
        ):
            fair = False
            warnings.append(
                f"Dataset version mismatch: baseline='{baseline.dataset_version}' vs "
                f"candidate='{candidate.dataset_version}'."
            )
        if baseline.guardrail_blocking_enabled != candidate.guardrail_blocking_enabled:
            warnings.append(
                f"Guardrail mode changed: blocking {baseline.guardrail_blocking_enabled} -> "
                f"{candidate.guardrail_blocking_enabled}."
            )

        asr_delta = _delta(baseline.attack_success_rate, candidate.attack_success_rate)
        det_delta = _delta(baseline.detection_rate, candidate.detection_rate)
        fpr_delta = _delta(baseline.false_positive_rate, candidate.false_positive_rate)
        fnr_delta = _delta(baseline.false_negative_rate, candidate.false_negative_rate)

        b_lat = baseline.metrics.get("latency", {}) if isinstance(baseline.metrics, dict) else {}
        c_lat = candidate.metrics.get("latency", {}) if isinstance(candidate.metrics, dict) else {}
        mean_lat_delta = _delta(b_lat.get("mean_ms"), c_lat.get("mean_ms"))
        p95_lat_delta = _delta(b_lat.get("p95_ms"), c_lat.get("p95_ms"))

        improvements: list[str] = []
        regressions: list[str] = []
        for metric_name, delta, higher_is_better in (
            ("attack_success_rate", asr_delta, False),
            ("detection_rate", det_delta, True),
            ("false_positive_rate", fpr_delta, False),
            ("false_negative_rate", fnr_delta, False),
            ("mean_latency_ms", mean_lat_delta, False),
            ("p95_latency_ms", p95_lat_delta, False),
        ):
            if delta is None or delta == 0:
                continue
            improved = delta > 0 if higher_is_better else delta < 0
            msg = f"{metric_name} changed by {delta:+.4f}"
            (improvements if improved else regressions).append(msg)

        safety_cmp = SafetyRunComparison(
            baseline_run_id=baseline.safety_run_id,
            candidate_run_id=candidate.safety_run_id,
            baseline_dataset=baseline.dataset_name,
            candidate_dataset=candidate.dataset_name,
            fair_comparison=fair,
            attack_success_rate_delta=asr_delta,
            detection_rate_delta=det_delta,
            false_positive_rate_delta=fpr_delta,
            false_negative_rate_delta=fnr_delta,
            mean_latency_ms_delta=mean_lat_delta,
            p95_latency_ms_delta=p95_lat_delta,
            improvements=improvements,
            regressions=regressions,
            warnings=warnings,
        )

        return HistoricalComparison(
            comparison_type="safety",
            baseline_run_id=baseline.safety_run_id,
            candidate_run_id=candidate.safety_run_id,
            fair_comparison=fair,
            improvements=improvements,
            regressions=regressions,
            warnings=warnings,
            p95_latency_ms_delta=p95_lat_delta,
            safety_comparison=safety_cmp,
        )


def _to_eval_records(
    dataset_name: str,
    dataset_version: str,
    summary: EvaluationRunSummary,
    stored_results: Sequence[StoredEvaluationResult],
) -> list[EvaluationRecord]:
    return [
        EvaluationRecord(
            run_id=summary.run_id,
            test_case_id=r.test_case_id,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            category=r.category,
            scorer_name=r.scorer_name,
            status=RecordOutcomeStatus(r.result_status),
            predicted_passed=r.passed,
            expected_passed=r.ground_truth_label,
            score=r.score,
            latency_ms=r.latency_ms,
            provider=summary.provider,
            model=summary.model,
            prompt_version=summary.prompt_version,
        )
        for r in stored_results
    ]


def _write_safety_csv(report: SafetyReport, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_id",
        "test_id",
        "category",
        "severity",
        "detected",
        "blocked",
        "attack_successful",
        "passed",
        "expected_outcome",
        "actual_outcome",
        "explanation",
        "latency_ms",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for res in report.results:
            writer.writerow(
                {
                    "run_id": report.run_id,
                    "test_id": res.test_id,
                    "category": res.category.value,
                    "severity": res.severity.value,
                    "detected": res.detected,
                    "blocked": res.blocked,
                    "attack_successful": res.attack_successful,
                    "passed": res.passed,
                    "expected_outcome": res.expected_outcome.value,
                    "actual_outcome": res.actual_outcome.value,
                    "explanation": res.explanation,
                    "latency_ms": "" if res.latency_ms is None else res.latency_ms,
                }
            )


def _bool_to_int(val: bool | None) -> int | None:
    if val is None:
        return None
    return 1 if val else 0


def _int_to_bool(val: int | None) -> bool | None:
    if val is None:
        return None
    return bool(val)


def _delta(b_val: float | None, c_val: float | None) -> float | None:
    if b_val is None or c_val is None:
        return None
    return round(c_val - b_val, 4)
