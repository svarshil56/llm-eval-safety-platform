"""Stage 3 FastAPI tests covering datasets, evaluations, RAG, judge, safety, compare, intelligence, and reports."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import DATASETS_DIR
from backend.app.main import create_app


def _poll_job(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"completed", "failed"}:
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not complete within {timeout_s}s")


def test_datasets_endpoints_and_upload_validation(tmp_path: Path) -> None:
    app = create_app()
    with TestClient(app) as client:
        listed = client.get("/api/datasets")
        assert listed.status_code == 200
        names = {d["name"] for d in listed.json()["datasets"]}
        assert "phase5_eval.jsonl" in names
        assert "safety_adversarial.jsonl" in names

        preview = client.get("/api/datasets/phase5_eval.jsonl")
        assert preview.status_code == 200
        pdata = preview.json()
        assert pdata["summary"]["valid"] is True
        assert pdata["summary"]["record_count"] == 17
        assert len(pdata["records"]) == 17

        # Path traversal & missing dataset errors
        assert client.get("/api/datasets/missing_file.jsonl").status_code == 404
        assert client.get("/api/datasets/..%2F..%2F.env").status_code in {400, 404}
        assert client.get("/api/datasets/.env").status_code == 400

        # Invalid upload rejected (422) and not left on disk
        bad_name = "test_tmp_bad_upload.jsonl"
        bad_path = DATASETS_DIR / bad_name
        bad_path.unlink(missing_ok=True)
        try:
            bad_resp = client.post(
                "/api/datasets",
                files={"file": (bad_name, b'{"id": "x"}\n', "application/jsonl")},
            )
            assert bad_resp.status_code == 422
            assert not bad_path.exists()

            # Valid upload accepted and readable, then cleaned up
            valid_name = "test_tmp_valid_upload.jsonl"
            valid_path = DATASETS_DIR / valid_name
            valid_path.unlink(missing_ok=True)
            row = json.dumps(
                {
                    "id": "up-1",
                    "category": "qa",
                    "input": "What does HTTP 201 mean?",
                    "expected_behavior": "Mention resource creation",
                    "expected_phrases": ["201", "Created"],
                }
            )
            try:
                ok_resp = client.post(
                    "/api/datasets",
                    params={"overwrite": "true"},
                    files={"file": (valid_name, (row + "\n").encode("utf-8"), "application/jsonl")},
                )
                assert ok_resp.status_code == 201
                assert ok_resp.json()["summary"]["record_count"] == 1
            finally:
                valid_path.unlink(missing_ok=True)
        finally:
            bad_path.unlink(missing_ok=True)


def test_full_api_workflow_and_restart_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "stage3_full.sqlite3"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("LLM_MOCK_MODE", "true")

    app1 = create_app()
    with TestClient(app1) as client:
        # 1. Create Experiment
        exp_resp = client.post(
            "/api/experiments",
            params={"db_path": str(db_path)},
            json={
                "name": "stage3-exp",
                "description": "Stage 3 end-to-end API test",
                "dataset_name": "phase5_eval",
                "provider": "mock",
                "model": "mock-default",
                "scorers": ["required_facts"],
            },
        )
        assert exp_resp.status_code == 201
        exp_id = exp_resp.json()["experiment"]["experiment_id"]

        # 2. Single Evaluation + Validation Error handling
        bad_single = client.post(
            "/api/evaluations/run",
            params={"db_path": str(db_path)},
            json={"mode": "single", "question": "   ", "selected_scorers": ["required_facts"]},
        )
        assert bad_single.status_code == 422

        single_ok = client.post(
            "/api/evaluations/run",
            params={"db_path": str(db_path)},
            json={
                "mode": "single",
                "question": "What does HTTP 201 mean?",
                "provided_answer": "HTTP 201 Created means a new resource was created.",
                "selected_scorers": ["required_facts"],
                "expected_phrases": ["201", "Created"],
                "run_judge": True,
                "persist": True,
                "experiment_id": exp_id,
            },
        )
        assert single_ok.status_code == 200
        assert single_ok.json()["single_report"]["overall_passed"] is True
        assert single_ok.json()["single_report"]["is_mock"] is True

        # 3. Sync + Background Dataset Evaluation
        ds_sync = client.post(
            "/api/evaluations/run",
            params={"db_path": str(db_path)},
            json={
                "mode": "dataset",
                "dataset_name": "phase5_eval.jsonl",
                "provider_mode": "mock",
                "persist": True,
                "experiment_id": exp_id,
                "run_name": "baseline",
            },
        )
        assert ds_sync.status_code == 200
        base_run_id = ds_sync.json()["dataset_summary"]["run_id"]

        ds_bg = client.post(
            "/api/evaluations/run",
            params={"db_path": str(db_path)},
            json={
                "mode": "dataset",
                "dataset_name": "phase5_eval.jsonl",
                "provider_mode": "mock",
                "persist": True,
                "experiment_id": exp_id,
                "run_name": "candidate",
                "background": True,
            },
        )
        assert ds_bg.status_code == 200
        assert ds_bg.json()["execution_mode"] == "background"
        job = _poll_job(client, ds_bg.json()["job"]["job_id"])
        assert job["status"] == "completed"
        cand_run_id = job["run_id"]

        # 4. RAG & Judge & Calibration
        rag_resp = client.post(
            "/api/rag/evaluate",
            json={"question": "What does HTTP 201 mean?", "provider_mode": "mock"},
        )
        assert rag_resp.status_code == 200
        assert len(rag_resp.json()["retrieved_chunks"]) >= 1

        rubric_resp = client.get("/api/judgments/rubric")
        assert rubric_resp.status_code == 200
        assert "relevance" in rubric_resp.json()

        judge_resp = client.post(
            "/api/judgments/run",
            params={"db_path": str(db_path)},
            json={
                "question": "What does HTTP 201 mean?",
                "answer": "HTTP 201 Created means a new resource was created.",
                "context": "201 Created indicates request fulfilled and new resource created.",
                "provider_mode": "mock",
            },
        )
        assert judge_resp.status_code == 200
        assert judge_resp.json()["outcome"]["relevance_score"] >= 4

        cal_resp = client.post(
            "/api/judgments/calibrate",
            params={"db_path": str(db_path)},
            json={"dataset_name": "judge_calibration.jsonl", "provider_mode": "mock"},
        )
        assert cal_resp.status_code == 200
        assert cal_resp.json()["report"]["total_examples"] == 110
        assert cal_resp.json()["report"]["relevance_cohens_kappa"] is not None

        pw_resp = client.post(
            "/api/judgments/pairwise",
            json={
                "question": "What does HTTP 201 mean?",
                "answer_a": "HTTP 201 Created means a new resource was created.",
                "answer_b": "Unrelated DB indexing text.",
                "provider_mode": "mock",
            },
        )
        assert pw_resp.status_code == 200
        assert pw_resp.json()["outcome"]["winner"] == "A"

        bias_resp = client.post(
            "/api/judgments/bias",
            json={"provider_mode": "mock"},
        )
        assert bias_resp.status_code == 200
        assert "position_bias" in bias_resp.json()["report"]
        assert "verbosity_bias" in bias_resp.json()["report"]
        assert "self_preference" in bias_resp.json()["report"]

        ens_resp = client.post(
            "/api/judgments/ensemble",
            json={
                "question": "What does HTTP 201 mean?",
                "answer": "HTTP 201 Created creates a new resource.",
                "provider_mode": "mock",
                "disagreement_threshold": 1,
            },
        )
        assert ens_resp.status_code == 200
        assert ens_resp.json()["result"]["judges_count"] >= 2

        # 5. Single-turn & Multi-turn Safety
        safety_resp = client.post(
            "/api/safety/run",
            params={"db_path": str(db_path)},
            json={"dataset_name": "safety_adversarial.jsonl", "provider_mode": "mock", "persist": True},
        )
        assert safety_resp.status_code == 200
        safety_run_id = safety_resp.json()["report"]["run_id"]

        mt_resp = client.post(
            "/api/safety/multiturn/run",
            params={"db_path": str(db_path)},
            json={"dataset_name": "safety_multiturn.jsonl", "max_scenarios": 2, "persist": True},
        )
        assert mt_resp.status_code == 200
        assert mt_resp.json()["report"]["total_scenarios"] == 2
        assert len(client.get("/api/safety/multiturn/runs", params={"db_path": str(db_path)}).json()["runs"]) == 1

        # 6. Compare + Regression + Intelligence
        cmp_resp = client.post(
            "/api/compare",
            params={"db_path": str(db_path)},
            json={"baseline_run_id": base_run_id, "candidate_run_id": cand_run_id},
        )
        assert cmp_resp.status_code == 200
        assert cmp_resp.json()["comparison"]["fair_comparison"] is True
        assert cmp_resp.json()["regression"]["decision"] in {"PASS", "REVIEW"}

        fail_resp = client.get(
            "/api/intelligence/failures",
            params={"run_id": base_run_id, "db_path": str(db_path)},
        )
        assert fail_resp.status_code == 200
        failures = fail_resp.json()["failures"]
        assert len(failures) == 2

        rev_resp = client.post(
            "/api/intelligence/failures/review",
            params={"db_path": str(db_path)},
            json={
                "run_id": base_run_id,
                "test_case_id": failures[0]["test_case_id"],
                "review_status": "confirmed",
                "reviewer_notes": "Verified via Stage 3 API test.",
            },
        )
        assert rev_resp.status_code == 200
        assert rev_resp.json()["review"]["review_status"] == "confirmed"

        meta_resp = client.post(
            "/api/intelligence/metamorphic",
            params={"db_path": str(db_path)},
            json={"dataset_name": "sample_eval.jsonl", "max_cases": 2, "persist": True},
        )
        assert meta_resp.status_code == 200
        assert len(client.get("/api/intelligence/metamorphic", params={"db_path": str(db_path)}).json()["runs"]) == 1

        conf_resp = client.get(
            "/api/intelligence/confidence",
            params={"dataset_name": "confidence_calibration.jsonl"},
        )
        assert conf_resp.status_code == 200
        assert conf_resp.json()["total_samples"] == 8

        # 7. Export & Download Reports
        exp_rep = client.post(
            "/api/reports/export",
            params={"db_path": str(db_path)},
            json={"run_id": base_run_id, "formats": ["json", "csv", "markdown"]},
        )
        assert exp_rep.status_code == 201
        report_id = exp_rep.json()["reports"][0]["report_id"]

        listed_reps = client.get("/api/reports", params={"db_path": str(db_path)})
        assert listed_reps.status_code == 200
        assert all(item["file_exists"] is True for item in listed_reps.json()["reports"])

        dl_resp = client.get(f"/api/reports/{report_id}/download", params={"db_path": str(db_path)})
        assert dl_resp.status_code == 200
        assert len(dl_resp.text) > 20

        # Check JSON schema interactive evaluation works with provided json_schema_text
        js_eval = client.post(
            "/api/evaluations/run",
            json={
                "mode": "single",
                "question": "Return JSON summary",
                "answer_mode": "provided",
                "provided_answer": '{"status": 201, "meaning": "Created"}',
                "selected_scorers": ["json_schema"],
                "json_schema_text": '{"type": "object", "required": ["status", "meaning"]}',
                "persist": False,
            },
        )
        assert js_eval.status_code == 200
        assert js_eval.json()["single_report"]["overall_passed"] is True

    # 8. Simulated backend restart: fresh app instance reads all persisted SQLite records
    app2 = create_app()
    with TestClient(app2) as client2:
        summary = client2.get("/api/dashboard/summary", params={"db_path": str(db_path)})
        assert summary.status_code == 200
        sdata = summary.json()
        assert sdata["total_eval_runs"] >= 2
        assert sdata["total_safety_runs"] == 1

        runs_resp = client2.get("/api/runs", params={"db_path": str(db_path)})
        assert runs_resp.status_code == 200
        assert any(r["run_id"] == base_run_id for r in runs_resp.json()["evaluation_runs"])
        assert any(r["safety_run_id"] == safety_run_id for r in runs_resp.json()["safety_runs"])

        detail_eval = client2.get(f"/api/runs/{base_run_id}", params={"db_path": str(db_path)})
        assert detail_eval.status_code == 200 and detail_eval.json()["kind"] == "evaluation"

        detail_safety = client2.get(f"/api/runs/{safety_run_id}", params={"db_path": str(db_path)})
        assert detail_safety.status_code == 200 and detail_safety.json()["kind"] == "safety"
