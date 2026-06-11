from __future__ import annotations

import argparse
import json

from chronoresolve.run_baseline import run_one as run_baseline_one
from chronoresolve.run_chronoresolve import run_one as run_chronoresolve_one
from chronoresolve.runner import add_dataset_args, build_run_specs
from chronoresolve.utils.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ChronoResolve experiment suite")
    parser.add_argument("--config", default="configs/longmemeval_full.yaml")
    parser.add_argument("--baseline-methods", nargs="*", default=None)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-chronoresolve", action="store_true")
    parser.add_argument(
        "--ablation",
        choices=[
            "full",
            "no_typed_renderer",
            "no_relaxed_normalization",
            "no_graph_conflict",
        ],
        default="full",
    )
    add_dataset_args(parser)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    if args.ablation != "full":
        config.setdefault("ablations", {})[args.ablation] = True
        config.setdefault("output", {})["run_name_prefix"] = args.ablation
    specs = build_run_specs(config, args)
    baseline_methods = args.baseline_methods or list(config["baselines"]["methods"])

    runs: list[dict] = []
    for spec in specs:
        if not args.skip_baselines:
            for method in baseline_methods:
                runs.append(
                    run_baseline_one(
                        config=config,
                        method=method,
                        dataset_name=spec.dataset_name,
                        subset=spec.output_dirname,
                        source_path=str(spec.source_path),
                    )
                )
        if not args.skip_chronoresolve:
            runs.append(
                run_chronoresolve_one(
                    config=config,
                    dataset_name=spec.dataset_name,
                    subset=spec.output_dirname,
                    source_path=str(spec.source_path),
                )
            )

    print(
        json.dumps(
            {
                "config": args.config,
                "ablation": args.ablation,
                "num_specs": len(specs),
                "num_runs": len(runs),
                "runs": runs,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
