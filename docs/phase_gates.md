# Phase Gates

## Phase 1：仓库与脚手架
- `uv lock`
- `uv sync --extra dev`
- `uv run ruff check .`
- `uv run pytest -m unit`
- `uv run python -m chronoresolve.prepare --help`
- `uv run python -m chronoresolve.run_suite --help`

## Phase 2：远端环境与工作流
- `ssh lab207`
- `bash scripts/bootstrap_lab207.sh`
- `bash scripts/healthcheck_lab207.sh`
- `uv sync --extra dev --extra ml`
- `uv run ruff check .`
- `uv run pytest -m unit`
- `uv run pytest -m smoke`

## Phase 3：LongMemEval 全量下载与预处理
- `uv run --extra ml python -m chronoresolve.prepare longmemeval --config configs/longmemeval_full.yaml --variant oracle --download-if-missing`
- `uv run --extra ml python -m chronoresolve.prepare longmemeval --config configs/longmemeval_full.yaml --variant s --download-if-missing`
- `uv run --extra ml python -m chronoresolve.prepare longmemeval --config configs/longmemeval_full.yaml --variant m --download-if-missing`
- `uv run --extra ml python -m chronoresolve.prepare longmemeval --config configs/longmemeval_full.yaml --variant all --download-all`

## Phase 4：批量实验与结果汇总
- `uv run --extra ml python -m chronoresolve.run_suite --config configs/longmemeval_full.yaml --prepared-dir ${ARTIFACT_ROOT:-artifacts}/prepared/longmemeval --variant all`
- 检查每个 subset / method 均产出 `predictions.jsonl`、`metrics.json`、`run.log`
- `uv run python -m chronoresolve.summarize_results --artifact-root ${ARTIFACT_ROOT:-artifacts} --dataset longmemeval`