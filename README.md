# ChronoResolve

ChronoResolve is a remote-first research codebase for temporal, conflict-aware memory resolution on LongMemEval. The current optimization loop focuses on the real `oracle` split on `lab207`.

## Current Status

- Main environment: `ssh lab207` at `/data/ljy/data/AAAI7/chronoresolve`.
- Python policy: compatible with `3.10` to `3.12`; `lab207` defaults to `3.12` via user-level `uv`.
- Main command style: `uv sync --extra dev --extra ml` and `uv run ...`.
- Large files stay outside Git: `data/`, `models/`, and `artifacts/`.
- Latest known real `oracle` ChronoResolve run before this iteration:
  - `accuracy_normalized = 0.202`
  - `accuracy_exact = 0.064`
  - `accuracy_contains = 0.134`
  - `accuracy_template = 0.126`
  - `abstention_rate = 0.014`
  - `fallback_text_rate = 0.190`
  - `selected_evidence_has_gold_overlap = 0.564`

## Oracle Workflow

Prepare or reuse the official LongMemEval `oracle` prepared file:

```bash
uv run --extra ml python -m chronoresolve.prepare longmemeval \
  --config configs/longmemeval_full.yaml \
  --variant oracle
```

Run the main suite on prepared data:

```bash
uv run --extra ml python -m chronoresolve.run_suite \
  --config configs/longmemeval_full.yaml \
  --prepared-dir /data/ljy/data/AAAI7/artifacts/chronoresolve/prepared/longmemeval \
  --variant oracle
```

Summarize results:

```bash
uv run python -m chronoresolve.summarize_results \
  --artifact-root /data/ljy/data/AAAI7/artifacts/chronoresolve \
  --dataset longmemeval
```

## Diagnostics

Each run writes standard artifacts under `ARTIFACT_ROOT/<dataset>/<subset>/<method>/<run_name>`:

- `predictions.jsonl`
- `metrics.json`
- `run.log`

ChronoResolve also writes diagnostics under `ARTIFACT_ROOT/diagnostics/<run_name>`:

- `family_report.json` and `family_report.md`
- `relaxed_match_audit.jsonl`
- `evaluation_audit.json` and `evaluation_audit.md`
- `target_family_errors/<family>.jsonl`

The current diagnostic priority is to audit relaxed matching and improve `assistant_record_lookup` without overfitting other families.

## Ablations

Run lightweight ablations through the existing suite entrypoint:

```bash
uv run --extra ml python -m chronoresolve.run_suite \
  --config configs/longmemeval_full.yaml \
  --prepared-dir /data/ljy/data/AAAI7/artifacts/chronoresolve/prepared/longmemeval \
  --variant oracle \
  --skip-baselines \
  --ablation no_typed_renderer
```

Supported ablations:

- `full`
- `no_typed_renderer`
- `no_relaxed_normalization`
- `no_graph_conflict`

Summarize selected ablation run roots:

```bash
uv run python -m chronoresolve.summarize_ablations \
  --output-dir /data/ljy/data/AAAI7/artifacts/chronoresolve/summaries/ablation_oracle \
  <run_root_1> <run_root_2> <run_root_3>
```

## Local Gates

```bash
uv run ruff check .
uv run pytest -m unit
uv run pytest -m smoke
```

`all`, `s`, and `m` variants remain available for regression and milestone checks, but daily tuning should stay on real `oracle`.
