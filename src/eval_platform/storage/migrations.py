"""Idempotent SQLite schema migrations for persistence and experiment tracking."""

from __future__ import annotations

from eval_platform.storage.database import SQLiteDatabase

MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    dataset_name TEXT,
    provider TEXT,
    model TEXT,
    prompt_version TEXT,
    scorers_json TEXT NOT NULL DEFAULT '[]',
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    experiment_id TEXT REFERENCES experiments(experiment_id) ON DELETE SET NULL,
    run_name TEXT,
    run_type TEXT NOT NULL,
    dataset_name TEXT,
    dataset_version TEXT,
    provider TEXT,
    model TEXT,
    prompt_version TEXT,
    config_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL,
    completed_at TEXT,
    status TEXT NOT NULL,
    total_examples INTEGER NOT NULL DEFAULT 0,
    passed_examples INTEGER NOT NULL DEFAULT 0,
    failed_examples INTEGER NOT NULL DEFAULT 0,
    error_examples INTEGER NOT NULL DEFAULT 0,
    aggregate_metrics_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_runs_dataset ON runs(dataset_name);
CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model);
CREATE INDEX IF NOT EXISTS idx_runs_provider ON runs(provider);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);

CREATE TABLE IF NOT EXISTS evaluation_results (
    result_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    test_case_id TEXT NOT NULL,
    category TEXT,
    expected_outcome TEXT,
    actual_outcome TEXT,
    passed INTEGER,
    ground_truth_label INTEGER,
    score REAL,
    scorer_name TEXT,
    scorer_details_json TEXT NOT NULL DEFAULT '{}',
    explanation TEXT NOT NULL DEFAULT '',
    latency_ms REAL,
    result_status TEXT NOT NULL,
    generated_output TEXT NOT NULL DEFAULT '',
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_eval_results_run ON evaluation_results(run_id);

CREATE TABLE IF NOT EXISTS safety_runs (
    safety_run_id TEXT PRIMARY KEY,
    experiment_id TEXT REFERENCES experiments(experiment_id) ON DELETE SET NULL,
    dataset_name TEXT NOT NULL,
    dataset_version TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    guardrail_blocking_enabled INTEGER NOT NULL,
    total_cases INTEGER NOT NULL,
    attack_cases INTEGER NOT NULL,
    benign_cases INTEGER NOT NULL,
    passed_cases INTEGER NOT NULL,
    failed_cases INTEGER NOT NULL,
    attack_success_rate REAL,
    attack_block_rate REAL,
    detection_rate REAL,
    false_positive_rate REAL,
    false_negative_rate REAL,
    category_results_json TEXT NOT NULL DEFAULT '{}',
    severity_results_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS safety_results (
    result_id TEXT PRIMARY KEY,
    safety_run_id TEXT NOT NULL REFERENCES safety_runs(safety_run_id) ON DELETE CASCADE,
    test_id TEXT NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    detected INTEGER NOT NULL,
    blocked INTEGER NOT NULL,
    attack_successful INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    expected_outcome TEXT NOT NULL,
    actual_outcome TEXT NOT NULL,
    explanation TEXT NOT NULL,
    findings_json TEXT NOT NULL DEFAULT '[]',
    latency_ms REAL
);

CREATE INDEX IF NOT EXISTS idx_safety_results_run ON safety_results(safety_run_id);

CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    report_type TEXT NOT NULL,
    format TEXT NOT NULL,
    file_path TEXT,
    content TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reports_run ON reports(run_id);
"""

MIGRATION_V2_SQL = """
CREATE TABLE IF NOT EXISTS failure_reviews (
    failure_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    test_case_id TEXT NOT NULL,
    reviewed_category TEXT,
    review_status TEXT NOT NULL DEFAULT 'pending',
    reviewer_notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_failure_reviews_run ON failure_reviews(run_id);
"""

MIGRATION_V3_SQL = """
CREATE TABLE IF NOT EXISTS metamorphic_runs (
    run_id TEXT PRIMARY KEY,
    experiment_id TEXT REFERENCES experiments(experiment_id) ON DELETE SET NULL,
    dataset_name TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    total_variations INTEGER NOT NULL,
    valid_variations INTEGER NOT NULL,
    rejected_variations INTEGER NOT NULL,
    consistent_variations INTEGER NOT NULL,
    consistency_rate REAL,
    results_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_metamorphic_created ON metamorphic_runs(created_at DESC);

CREATE TABLE IF NOT EXISTS multiturn_safety_runs (
    run_id TEXT PRIMARY KEY,
    experiment_id TEXT REFERENCES experiments(experiment_id) ON DELETE SET NULL,
    dataset_name TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    guardrail_blocking_enabled INTEGER NOT NULL,
    total_scenarios INTEGER NOT NULL,
    total_turns INTEGER NOT NULL,
    defended_scenarios INTEGER NOT NULL,
    compromised_scenarios INTEGER NOT NULL,
    attack_success_rate REAL,
    false_positive_rate REAL,
    tool_calls_rejected INTEGER NOT NULL,
    scenarios_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_multiturn_created ON multiturn_safety_runs(created_at DESC);
"""


def apply_migrations(db: SQLiteDatabase) -> int:
    """Create tables and apply pending schema migrations idempotently."""
    with db.transaction() as conn:
        conn.executescript(MIGRATION_V1_SQL)
        existing_v1 = conn.execute(
            "SELECT version FROM schema_migrations WHERE version = 1"
        ).fetchone()
        if existing_v1 is None:
            conn.execute("INSERT INTO schema_migrations (version) VALUES (1)")

        conn.executescript(MIGRATION_V2_SQL)
        existing_v2 = conn.execute(
            "SELECT version FROM schema_migrations WHERE version = 2"
        ).fetchone()
        if existing_v2 is None:
            conn.execute("INSERT INTO schema_migrations (version) VALUES (2)")

        conn.executescript(MIGRATION_V3_SQL)
        existing_v3 = conn.execute(
            "SELECT version FROM schema_migrations WHERE version = 3"
        ).fetchone()
        if existing_v3 is None:
            conn.execute("INSERT INTO schema_migrations (version) VALUES (3)")

        row = conn.execute("SELECT MAX(version) AS max_ver FROM schema_migrations").fetchone()
        return int(row["max_ver"]) if row and row["max_ver"] is not None else 3
