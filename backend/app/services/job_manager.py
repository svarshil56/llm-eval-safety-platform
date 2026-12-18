"""Thread-pooled background job manager for long-running evaluations and safety suites."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict


class JobRecord(BaseModel):
    """Status snapshot for a background evaluation or safety execution."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    job_type: Literal["dataset_evaluation", "safety_suite", "multiturn_safety", "metamorphic"]
    status: Literal["queued", "running", "completed", "failed"]
    progress_message: str
    run_id: str | None = None
    result_summary: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class BackgroundJobManager:
    """Bounded worker pool tracking background evaluation jobs in memory."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="eval-job")
        self._lock = Lock()
        self._jobs: dict[str, JobRecord] = {}

    def submit(
        self,
        job_type: Literal["dataset_evaluation", "safety_suite", "multiturn_safety", "metamorphic"],
        fn: Callable[[], tuple[str | None, dict[str, Any]]],
        *,
        initial_message: str = "Queued for execution",
    ) -> JobRecord:
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        record = JobRecord(
            job_id=job_id,
            job_type=job_type,
            status="queued",
            progress_message=initial_message,
            created_at=datetime.now(timezone.utc),
        )
        with self._lock:
            self._jobs[job_id] = record
            # Keep bounded history in memory
            if len(self._jobs) > 200:
                oldest = next(iter(self._jobs))
                self._jobs.pop(oldest, None)

        def _runner() -> None:
            with self._lock:
                self._jobs[job_id] = self._jobs[job_id].model_copy(
                    update={"status": "running", "progress_message": "Running evaluation engine..."}
                )
            try:
                run_id, summary = fn()
                with self._lock:
                    self._jobs[job_id] = self._jobs[job_id].model_copy(
                        update={
                            "status": "completed",
                            "progress_message": "Completed successfully.",
                            "run_id": run_id,
                            "result_summary": summary,
                            "completed_at": datetime.now(timezone.utc),
                        }
                    )
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id] = self._jobs[job_id].model_copy(
                        update={
                            "status": "failed",
                            "progress_message": "Execution failed.",
                            "error": str(exc),
                            "completed_at": datetime.now(timezone.utc),
                        }
                    )

        self._executor.submit(_runner)
        return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 30) -> list[JobRecord]:
        with self._lock:
            items = list(self._jobs.values())
        items.sort(key=lambda j: j.created_at, reverse=True)
        return items[:limit]


job_manager = BackgroundJobManager()
