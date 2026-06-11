from argparse import Namespace
from pathlib import Path

import pytest

from chronoresolve.runner import build_run_specs


def build_config() -> dict:
    return {
        "paths": {
            "data_root": "data",
            "artifact_root": "artifacts",
        },
        "dataset": {
            "name": "longmemeval",
            "variant": "oracle",
            "subset": "oracle",
            "source_path": "data/longmemeval/longmemeval_oracle.json",
            "download_dir": "data/longmemeval",
            "prepared_dir": "artifacts/prepared/longmemeval",
        },
        "output": {
            "run_name_prefix": "test",
        },
    }


@pytest.mark.unit
def test_build_run_specs_accepts_prepared_file() -> None:
    config = build_config()
    args = Namespace(
        prepared_file="artifacts/prepared/longmemeval/oracle.json",
        prepared_dir=None,
        variant=None,
    )
    specs = build_run_specs(config, args)
    assert len(specs) == 1
    assert specs[0].subset == "oracle"
    assert specs[0].source_path == Path("artifacts/prepared/longmemeval/oracle.json")


@pytest.mark.unit
def test_build_run_specs_expands_prepared_dir_variants() -> None:
    config = build_config()
    args = Namespace(
        prepared_file=None,
        prepared_dir="artifacts/prepared/longmemeval",
        variant="all",
    )
    specs = build_run_specs(config, args)
    assert [spec.subset for spec in specs] == ["oracle", "s", "m"]
    assert specs[1].source_path == Path("artifacts/prepared/longmemeval/s.json")


@pytest.mark.unit
def test_build_run_specs_rejects_conflicting_prepared_inputs() -> None:
    config = build_config()
    args = Namespace(
        prepared_file="artifacts/prepared/longmemeval/oracle.json",
        prepared_dir="artifacts/prepared/longmemeval",
        variant=None,
    )
    with pytest.raises(ValueError):
        build_run_specs(config, args)