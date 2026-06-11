---
name: remote-lab207-executor
description: Execute ChronoResolve tasks on the `lab207` SSH host with the repository rooted at `/data/ljy/data/AAAI7/chronoresolve`. Use when Codex or Claude Code needs to bootstrap the remote environment, sync the project, run smoke or mainline experiments, collect logs, or recover from interrupted long-running jobs on `lab207`.
---

# remote-lab207-executor

- Enter the server with `ssh lab207`.
- Work from `/data/ljy/data/AAAI7/chronoresolve` unless the task explicitly targets shared data or model directories.
- Bootstrap the environment with `bash scripts/bootstrap_lab207.sh` before running project commands.
- Use `uv run ...` for Python commands.
- Write logs and outputs under `/data/ljy/data/AAAI7/artifacts/chronoresolve`.
