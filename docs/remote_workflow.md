# 远端工作流

## 版本策略
- 项目兼容 Python `3.10`–`3.12`
- `lab207` 默认使用 `3.12`
- 系统 Python `3.6.9` 不改动

## 目录约定
- 项目根目录：`/data/ljy/data/AAAI7/chronoresolve`
- 数据目录：`/data/ljy/data/AAAI7/datasets`
- 模型目录：`/data/ljy/data/AAAI7/models`
- 产物目录：`/data/ljy/data/AAAI7/artifacts/chronoresolve`

## 本地同步
```powershell
cd F:\Peoject\AAAI\chronoresolve
powershell -ExecutionPolicy Bypass -File scripts/sync_to_lab207.ps1
```

## 远端初始化
```bash
ssh lab207
source ~/.local/bin/env
cd /data/ljy/data/AAAI7/chronoresolve
bash scripts/bootstrap_lab207.sh        # 默认 3.12
# 或 bash scripts/bootstrap_lab207.sh 3.10
bash scripts/healthcheck_lab207.sh
uv sync --extra dev --extra ml
```

## 远端测试 gate
```bash
uv run ruff check .
uv run pytest -m unit
uv run pytest -m smoke
```

## LongMemEval 下载与预处理
```bash
uv run --extra ml python -m chronoresolve.prepare longmemeval --config configs/longmemeval_full.yaml --variant all --download-all
```

远端真实数据默认放在：
- `/data/ljy/data/AAAI7/datasets/longmemeval/longmemeval_oracle.json`
- `/data/ljy/data/AAAI7/datasets/longmemeval/longmemeval_s_cleaned.json`
- `/data/ljy/data/AAAI7/datasets/longmemeval/longmemeval_m_cleaned.json`

标准化输出默认写入：
- `ARTIFACT_ROOT/prepared/longmemeval/oracle.json`
- `ARTIFACT_ROOT/prepared/longmemeval/s.json`
- `ARTIFACT_ROOT/prepared/longmemeval/m.json`

## 批量实验
```bash
uv run --extra ml python -m chronoresolve.run_suite \
  --config configs/longmemeval_full.yaml \
  --prepared-dir /data/ljy/data/AAAI7/artifacts/chronoresolve/prepared/longmemeval \
  --variant all
```

直接运行远端脚本：
```bash
bash scripts/run_remote_longmemeval_all.sh
```

## 结果汇总
```bash
uv run python -m chronoresolve.summarize_results --artifact-root /data/ljy/data/AAAI7/artifacts/chronoresolve --dataset longmemeval
```