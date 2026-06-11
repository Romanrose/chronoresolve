# CLAUDE.md

本文档是 Claude Code 在 `lab207` 上执行 `ChronoResolve` 下一阶段工作的唯一操作手册。

## 1. 目标环境
- 连接方式：`ssh lab207`
- 远端根目录：`/data/ljy/data/AAAI7/chronoresolve`
- 数据目录：`/data/ljy/data/AAAI7/datasets`
- 模型目录：`/data/ljy/data/AAAI7/models`
- 产物目录：`/data/ljy/data/AAAI7/artifacts/chronoresolve`
- 真实 `LongMemEval` 目录：`/data/ljy/data/AAAI7/datasets/longmemeval`
- 项目兼容 Python `3.10` 到 `3.12`
- 远端默认使用 `uv` 管理的 Python `3.12`
- 系统 Python `3.6.9` 不修改

## 2. 标准启动顺序
```bash
ssh lab207
source ~/.local/bin/env
cd /data/ljy/data/AAAI7/chronoresolve
bash scripts/bootstrap_lab207.sh
bash scripts/healthcheck_lab207.sh
uv sync --extra dev --extra ml
uv run ruff check .
uv run pytest -m unit
uv run pytest -m smoke
```

## 3. 当前默认主线：oracle
当前默认优化闭环固定为 `LongMemEval oracle`，不以 `all variants` 作为日常调参入口。

日常主线命令：
```bash
uv run --extra ml python -m chronoresolve.prepare longmemeval \
  --config configs/longmemeval_full.yaml \
  --variant oracle

uv run --extra ml python -m chronoresolve.run_suite \
  --config configs/longmemeval_full.yaml \
  --prepared-dir /data/ljy/data/AAAI7/artifacts/chronoresolve/prepared/longmemeval \
  --variant oracle

uv run python -m chronoresolve.summarize_results \
  --artifact-root /data/ljy/data/AAAI7/artifacts/chronoresolve \
  --dataset longmemeval
```

执行要求：
- 日常 `oracle` 主线优先使用 `--prepared-dir`。
- 仅在 prepared 文件缺失时重新执行下载或准备。
- 当前阶段目标是把 `0.0 accuracy` 的根因定位并修正到“答案值抽取 + 规范评测”的链路上。

## 4. 回归与批量入口：s / m / all
- `--variant s` 与 `--variant m` 用于回归和后续迁移，不是当前默认调参主线。
- `--variant all` 与 `bash scripts/run_remote_longmemeval_all.sh` 用于整体验证和里程碑汇总。
- 保留现有批量能力，但不要把批量全跑当作当前阶段的首选调试流程。

常用回归入口：
```bash
uv run --extra ml python -m chronoresolve.run_suite \
  --config configs/longmemeval_full.yaml \
  --prepared-dir /data/ljy/data/AAAI7/artifacts/chronoresolve/prepared/longmemeval \
  --variant s

uv run --extra ml python -m chronoresolve.run_suite \
  --config configs/longmemeval_full.yaml \
  --prepared-dir /data/ljy/data/AAAI7/artifacts/chronoresolve/prepared/longmemeval \
  --variant m

bash scripts/run_remote_longmemeval_all.sh
```

## 5. 结果与日志检查
- 结果目录结构以 `ARTIFACT_ROOT/<dataset>/<subset>/<method>/<run_name>` 为准。
- 每次运行后至少检查 `predictions.jsonl`、`metrics.json`、`run.log`。
- 当前阶段重点关注 `oracle` 上是否出现非零分数，以及拒答率是否下降。
- 当前阶段的结果检查以问题定位为主，不把 `all` 全量结果当作唯一判断标准。

当前阶段实现要求：
- baseline 与 `chronoresolve` 不应继续直接返回整段证据文本。
- 下一轮实现应逐步转向“答案值抽取 + 归一化匹配”。
- `oracle` 是首个必须打通的优化闭环。
- 未来 `metrics.json` 应包含 `accuracy_raw` 与 `accuracy_normalized`，并保留兼容字段。
- 未来 `predictions.jsonl` 应包含原始预测、归一化预测、选中证据、抽取原因或拒答原因。
- 当前阶段调试优先观察 `accuracy_normalized`。

## 6. 已知约束与恢复策略
- `lab207` 可能无法稳定访问 Hugging Face。
- 若远端下载失败，优先使用已存在于 `/data/ljy/data/AAAI7/datasets/longmemeval` 的官方文件。
- 如果 prepared 文件已经存在，优先复用 `--prepared-dir`，不要让下载问题阻塞主线。
- `vLLM` 仅为可选增强路径，不进入当前阶段主流程。
- 如需快速确认环境健康，优先使用 `bash scripts/healthcheck_lab207.sh` 与 `bash scripts/run_remote_smoke.sh`。