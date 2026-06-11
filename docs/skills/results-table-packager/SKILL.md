---
name: results-table-packager
description: Turn ChronoResolve experiment artifacts into compact result summaries for paper writing and iteration. Use when Codex or Claude Code needs to read `metrics.json`, `predictions.jsonl`, and logs, summarize smoke or mainline results, compare methods, or draft table-ready metrics.
---

# results-table-packager

- Read `metrics.json` as the primary source of truth.
- Use `predictions.jsonl` only to inspect representative successes or failures.
- Extract the run name, dataset, method, accuracy, abstention metrics, and latency if present.
- Present comparisons in a compact table-oriented format.
