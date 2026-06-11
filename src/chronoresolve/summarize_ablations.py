from __future__ import annotations

import argparse
import json

from chronoresolve.eval.ablation import write_ablation_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize ChronoResolve ablation runs")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("run_roots", nargs="+")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = write_ablation_summary(run_roots=args.run_roots, output_dir=args.output_dir)
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
