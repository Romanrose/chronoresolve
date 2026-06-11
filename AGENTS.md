# AGENTS.md

`ChronoResolve` 是独立实现仓。
`F:\Peoject\AAAI\Awesome-GraphMemory` 仅作参考资料，不与本仓库混合开发。

## 工作方式
- 主环境固定为远端 `lab207`，通过 `ssh lab207` 进入。
- 本地与远端统一优先使用 `uv` 作为命令入口。
- 标准环境同步命令是 `uv sync --extra dev --extra ml`。
- 标准运行命令是 `uv run ...`；涉及模型或真实实验时显式带 `--extra ml`。
- `.venv + python` 只作为排障备用，不写成主规范入口。
- 除非文档明确说明，否则不要直接依赖系统 Python 跑主流程。

## 环境约束
- 项目兼容 Python `3.10` 到 `3.12`。
- 远端 `lab207` 默认使用 `uv` 管理的 Python `3.12`。
- 远端系统 Python `3.6.9` 不修改。
- 主线模型栈以 `transformers` 为准。
- `vLLM` 仅为可选增强路径，不是当前主线依赖。

## 数据与产物
- `data/`、`models/`、`artifacts/` 不纳入 Git。
- 所有实验结果统一写入 `ARTIFACT_ROOT`。
- 标准产物固定为 `predictions.jsonl`、`metrics.json`、`run.log`。
- 路径优先通过配置或环境变量注入，不在代码中写死机器相关绝对路径。

## 阶段 Gate
- 每阶段完成后至少执行一次 `uv run ruff check .`。
- 每阶段完成后至少执行与本阶段相关的 `pytest` 子集。
- 每阶段完成后至少执行一条最小 smoke 链路。
- Gate 未通过前，不进入下一阶段。

## 当前研究阶段
- 当前默认优化集是 `LongMemEval` 的 `oracle` 子集。
- 当前主要问题是方法返回证据片段，而不是可评测的规范答案值。
- 当前允许的主迭代方向是答案抽取、归一化评测、时序冲突解析。
- `s`、`m`、`all` 当前只用于回归检查和里程碑验证，不作为日常调参主线。

## 禁止事项
- 不新增或维护 `AGENT.md`、`agent.md`、`claude.md` 等规范镜像文件。
- 不把 `vLLM` 写成当前主线阻塞依赖。
- 不把 `all variants` 写成当前默认实验入口。
- 不在规范中鼓励直接使用系统 Python 运行主流程。

## 远端常用入口
- 初始化：`bash scripts/bootstrap_lab207.sh`
- 健康检查：`bash scripts/healthcheck_lab207.sh`
- 远端 smoke：`bash scripts/run_remote_smoke.sh`
- 远端批量回归：`bash scripts/run_remote_longmemeval_all.sh`