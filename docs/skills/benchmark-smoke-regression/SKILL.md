---
name: benchmark-smoke-regression
description: Run ChronoResolve smoke benchmarks and stage gates for fixtures or `LongMemEval` smoke subsets. Use when Codex or Claude Code needs to validate a phase, confirm a baseline still works, compare smoke outputs, or recover from small regression failures without running full experiments.
---

# benchmark-smoke-regression

- Run `uv run ruff check .` first.
- Run the smallest relevant `pytest` subset for the changed module.
- Prepare the smoke dataset with `uv run python -m chronoresolve.prepare longmemeval --subset smoke`.
- Run one baseline and one ChronoResolve pipeline.
- Verify `predictions.jsonl`, `metrics.json`, and `run.log` exist.
