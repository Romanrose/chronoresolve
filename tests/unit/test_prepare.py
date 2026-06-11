import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.unit
def test_prepare_variant_defaults_output_subset_to_variant(tmp_path: Path) -> None:
    env = {
        "ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "DATA_ROOT": str(Path(__file__).resolve().parents[2] / "data" / "fixtures"),
    }
    root = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        "-m",
        "chronoresolve.prepare",
        "longmemeval",
        "--config",
        "configs/longmemeval_oracle.yaml",
        "--variant",
        "oracle",
        "--limit",
        "1",
    ]
    result = subprocess.run(
        command,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout.strip())
    assert payload["subset"] == "oracle"
    assert payload["prepared"].endswith("oracle.json")