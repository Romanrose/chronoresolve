import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def prepare_all_variants(tmp_path: Path) -> tuple[dict[str, str], Path, dict]:
    env = dict(**os.environ)
    env["ARTIFACT_ROOT"] = str(tmp_path / "artifacts")
    data_root = tmp_path / "data"
    longmemeval_dir = data_root / "longmemeval"
    longmemeval_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    source = root / "data" / "fixtures" / "longmemeval" / "longmemeval_oracle.json"
    for filename in (
        "longmemeval_oracle.json",
        "longmemeval_s_cleaned.json",
        "longmemeval_m_cleaned.json",
    ):
        shutil.copyfile(source, longmemeval_dir / filename)
    env["DATA_ROOT"] = str(data_root)

    prepare_cmd = [
        sys.executable,
        "-m",
        "chronoresolve.prepare",
        "longmemeval",
        "--config",
        "configs/longmemeval_full.yaml",
        "--variant",
        "all",
        "--download-dir",
        str(data_root),
        "--limit",
        "1",
    ]
    prepare = subprocess.run(
        prepare_cmd,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return env, root, json.loads(prepare.stdout.strip())


@pytest.mark.smoke
def test_smoke_pipeline_runs_prepare_and_baseline(tmp_path: Path) -> None:
    env = dict(**os.environ)
    env["ARTIFACT_ROOT"] = str(tmp_path / "artifacts")
    root = Path(__file__).resolve().parents[2]

    prepare_cmd = [
        sys.executable,
        "-m",
        "chronoresolve.prepare",
        "longmemeval",
        "--subset",
        "smoke",
        "--config",
        "configs/longmemeval.yaml",
    ]
    prepare = subprocess.run(
        prepare_cmd,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(prepare.stdout.strip())
    assert payload["num_queries"] == 2

    baseline_cmd = [
        sys.executable,
        "-m",
        "chronoresolve.run_baseline",
        "--config",
        "configs/longmemeval.yaml",
        "--method",
        "bm25",
    ]
    run = subprocess.run(
        baseline_cmd,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    run_path = Path(run.stdout.strip())
    metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
    first_line = (run_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    prediction = json.loads(first_line)
    assert (run_path / "run.log").exists()
    assert "accuracy_normalized" in metrics
    assert "family_support_counts" in metrics
    assert "normalized_prediction" in prediction
    assert "selected_evidence" in prediction
    assert "question_family" in prediction
    assert "answer_kind" in prediction
    assert "query" in prediction
    assert "evidence_rank_reason" in prediction
    assert "answer_render_reason" in prediction
    assert "fallback_text_rate" in metrics
    diagnostics_dir = Path(env["ARTIFACT_ROOT"]) / "diagnostics" / run_path.name
    assert (diagnostics_dir / "summary.json").exists()


@pytest.mark.smoke
def test_prepare_accepts_official_longmemeval_format(tmp_path: Path) -> None:
    env = dict(**os.environ)
    env["ARTIFACT_ROOT"] = str(tmp_path / "artifacts")
    env["DATA_ROOT"] = str(Path(__file__).resolve().parents[2] / "data" / "fixtures")
    root = Path(__file__).resolve().parents[2]

    prepare_cmd = [
        sys.executable,
        "-m",
        "chronoresolve.prepare",
        "longmemeval",
        "--subset",
        "official-sample",
        "--config",
        "configs/longmemeval_oracle.yaml",
        "--limit",
        "1",
    ]
    prepare = subprocess.run(
        prepare_cmd,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(prepare.stdout.strip())
    assert payload["num_queries"] == 1
    assert payload["source_path"].endswith("longmemeval_oracle.json")


@pytest.mark.smoke
def test_prepare_all_variants_with_local_fixtures(tmp_path: Path) -> None:
    _, _, payload = prepare_all_variants(tmp_path)
    prepared_sets = payload["prepared_sets"]
    assert len(prepared_sets) == 3
    subsets = {item["subset"] for item in prepared_sets}
    assert subsets == {"oracle", "s", "m"}
    for item in prepared_sets:
        assert Path(item["prepared"]).exists()
        assert item["num_queries"] == 1


@pytest.mark.smoke
def test_batch_baseline_runs_on_all_prepared_variants(tmp_path: Path) -> None:
    env, root, payload = prepare_all_variants(tmp_path)
    prepared_dir = Path(payload["prepared_sets"][0]["prepared"]).parent

    baseline_cmd = [
        sys.executable,
        "-m",
        "chronoresolve.run_baseline",
        "--config",
        "configs/longmemeval_full.yaml",
        "--method",
        "bm25",
        "--prepared-dir",
        str(prepared_dir),
        "--variant",
        "all",
    ]
    run = subprocess.run(
        baseline_cmd,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(run.stdout.strip())
    runs = payload["runs"]
    assert len(runs) == 3
    assert {item["subset"] for item in runs} == {"oracle", "s", "m"}
    for item in runs:
        run_root = Path(item["run_root"])
        assert (run_root / "metrics.json").exists()
        assert (run_root / "predictions.jsonl").exists()
        assert (run_root / "run.log").exists()


@pytest.mark.smoke
def test_chronoresolve_accepts_prepared_file(tmp_path: Path) -> None:
    env, root, payload = prepare_all_variants(tmp_path)
    prepared_file = payload["prepared_sets"][0]["prepared"]

    command = [
        sys.executable,
        "-m",
        "chronoresolve.run_chronoresolve",
        "--config",
        "configs/longmemeval_full.yaml",
        "--prepared-file",
        prepared_file,
    ]
    run = subprocess.run(
        command,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    run_root = Path(run.stdout.strip())
    prediction_text = (run_root / "predictions.jsonl").read_text(encoding="utf-8")
    prediction = json.loads(prediction_text.splitlines()[0])
    metrics = json.loads((run_root / "metrics.json").read_text(encoding="utf-8"))
    assert (run_root / "run.log").exists()
    assert "abstain_reason" in prediction
    assert "question_family" in prediction
    assert "answer_kind" in prediction
    assert "selected_evidence" in prediction
    assert "question_family" in prediction
    assert "answer_kind" in prediction
    assert "accuracy_normalized" in metrics
    assert "family_support_counts" in metrics
    assert "accuracy_by_family" in metrics
    assert "fallback_text_rate" in metrics
    assert "query" in prediction
    assert "evidence_rank_reason" in prediction
    assert "answer_render_reason" in prediction
    diagnostics_dir = Path(env["ARTIFACT_ROOT"]) / "diagnostics" / run_root.name
    assert (diagnostics_dir / "summary.json").exists()


@pytest.mark.smoke
def test_run_suite_batches_all_prepared_variants(tmp_path: Path) -> None:
    env, root, payload = prepare_all_variants(tmp_path)
    prepared_dir = Path(payload["prepared_sets"][0]["prepared"]).parent

    command = [
        sys.executable,
        "-m",
        "chronoresolve.run_suite",
        "--config",
        "configs/longmemeval_full.yaml",
        "--prepared-dir",
        str(prepared_dir),
        "--variant",
        "all",
        "--baseline-methods",
        "bm25",
    ]
    run = subprocess.run(
        command,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(run.stdout.strip())
    assert payload["num_specs"] == 3
    assert payload["num_runs"] == 6
    assert {item["subset"] for item in payload["runs"]} == {"oracle", "s", "m"}


@pytest.mark.smoke
def test_summarize_results_outputs_summary_files(tmp_path: Path) -> None:
    env, root, payload = prepare_all_variants(tmp_path)
    prepared_dir = Path(payload["prepared_sets"][0]["prepared"]).parent

    command = [
        sys.executable,
        "-m",
        "chronoresolve.run_suite",
        "--config",
        "configs/longmemeval_full.yaml",
        "--prepared-dir",
        str(prepared_dir),
        "--variant",
        "all",
        "--baseline-methods",
        "bm25",
        "--skip-chronoresolve",
    ]
    subprocess.run(
        command,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    summary_cmd = [
        sys.executable,
        "-m",
        "chronoresolve.summarize_results",
        "--artifact-root",
        str(Path(env["ARTIFACT_ROOT"])),
        "--dataset",
        "longmemeval",
    ]
    summary = subprocess.run(
        summary_cmd,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(summary.stdout.strip())
    assert Path(payload["json"]).exists()
    assert Path(payload["csv"]).exists()
    assert payload["num_runs"] == 3
