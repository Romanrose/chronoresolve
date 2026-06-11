# 软件工程规范

## 目录与职责

- `src/chronoresolve/`：业务代码
- `tests/`：测试，按 `unit` / `smoke` 分类
- `configs/`：YAML 配置，不在代码中硬编码实验参数
- `scripts/`：面向远端执行的 Bash/PowerShell 脚本
- `artifacts/`：运行产物，不入 Git

## 配置规则

- 所有路径从 YAML 读取，可被以下环境变量覆盖：
  - `PROJECT_ROOT`
  - `DATA_ROOT`
  - `MODEL_ROOT`
  - `ARTIFACT_ROOT`
  - `CUDA_VISIBLE_DEVICES`

## 日志与产物

- 每次运行必须产出：
  - `run.log`
  - `predictions.jsonl`
  - `metrics.json`
