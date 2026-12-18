# CI/CD Regression Gate Integration

AI Eval Studio provides a deterministic offline **CI Regression Gate** CLI (`python -m eval_platform.ci_gate`) and a reusable **GitHub Actions** workflow (`.github/workflows/eval-gate.yml`) designed to catch quality regressions automatically on every Pull Request without requiring paid API credentials.

---

## 1. CLI Command (`eval_platform.ci_gate`)

### Compare Two Persisted Runs in SQLite

```powershell
python -m eval_platform.ci_gate `
  --db-path data/eval_runs.sqlite3 `
  --baseline-run <BASELINE_RUN_ID> `
  --candidate-run <CANDIDATE_RUN_ID> `
  --max-pass-drop 0.05 `
  --max-new-failures 0 `
  --json-out reports/ci_gate.json `
  --markdown-out reports/ci_gate.md
```

### Standalone Mock-Mode Gate (Zero Prior DB Required)

```powershell
python -m eval_platform.ci_gate `
  --dataset data/datasets/phase5_eval.jsonl `
  --markdown-out reports/ci_gate.md
```

### Exit Codes

| Exit Code | Decision / Condition |
| --- | --- |
| `0` | `PASS` (or `REVIEW` when `--fail-on-review` is omitted) |
| `1` | Input/configuration error, OR `REVIEW` when `--fail-on-review` is set |
| `2` | **`FAIL`** — threshold breached (pass-rate/precision/recall/F1 drop, judge drop, safety ASR increase, or new case failure) |

---

## 2. Reusable GitHub Action Workflow

`.github/workflows/eval-gate.yml` runs on every `pull_request` to `main`, `workflow_dispatch`, and `workflow_call`:

1. Installs Python `3.11` and `[api,dev]` dependencies cleanly with `PROVIDER_MODE=mock`.
2. Executes `pytest -q` (100% offline mock tests).
3. Runs `python -m eval_platform.ci_gate` writing both `$GITHUB_STEP_SUMMARY` and `reports/ci_gate.md`.
4. Updates (or creates) a deduplicated PR comment via `actions/github-script@v7` containing the regression verdict, metric deltas, newly failing test IDs, and statistical caveats.
5. Fails the PR check automatically whenever the regression gate emits exit code `2` (`FAIL`).

### Calling from Another Workflow

```yaml
jobs:
  llm-quality-gate:
    uses: ./.github/workflows/eval-gate.yml
    with:
      dataset: data/datasets/phase5_eval.jsonl
      max_pass_drop: "0.05"
      max_new_failures: "0"
      fail_on_review: false
```

---

## 3. Limitations in CI

- Default CI execution runs in **Mock mode** (`PROVIDER_MODE=mock`), verifying evaluator, dataset, scoring, and regression-gate integrity without external network flakiness or secret exposure in PR builds from forks.
- Small sample counts should still be interpreted with caution; see the statistical caveat printed at the bottom of every Markdown report.
