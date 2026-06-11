from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from chronoresolve.eval.answers import AnswerNormalizer
from chronoresolve.eval.audit import audit_relaxed_matches, render_evaluation_audit_markdown
from chronoresolve.eval.metrics import _selected_evidence_has_gold_overlap
from chronoresolve.utils.io import ensure_dir, write_json, write_jsonl

DIAGNOSTIC_FIELDS = [
    "query_id",
    "query",
    "question_family",
    "answer_kind",
    "slot_type",
    "gold",
    "prediction",
    "normalized_gold",
    "normalized_prediction",
    "selected_evidence",
    "top_candidates",
    "error_type",
    "extractor_reason",
    "evidence_rank_reason",
    "render_reason",
    "render_span",
    "answer_render_reason",
    "candidate_type",
    "evidence_role",
    "relaxed_match_reason",
]

TARGET_FAMILIES = {"assistant_record_lookup", "preference_constraint"}


class FamilyErrorSampler:
    def group_failures(self, predictions: Iterable[dict]) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for item in predictions:
            if item.get("match_normalized"):
                continue
            family = str(item.get("question_family") or "unknown")
            grouped[family].append(self._compact(item))
        return dict(grouped)

    @staticmethod
    def _compact(item: dict) -> dict:
        return {field: item.get(field, "") for field in DIAGNOSTIC_FIELDS}


class DiagnosticExporter:
    def __init__(self, artifact_root: str | Path) -> None:
        self.artifact_root = Path(artifact_root)
        self.normalizer = AnswerNormalizer()

    def export(self, *, run_root: str | Path, predictions: list[dict]) -> Path:
        run_path = Path(run_root)
        output_dir = ensure_dir(self.artifact_root / "diagnostics" / run_path.name)
        grouped = FamilyErrorSampler().group_failures(predictions)
        summary = {
            "run_root": str(run_path),
            "num_predictions": len(predictions),
            "num_failures": sum(len(items) for items in grouped.values()),
            "families": {family: len(items) for family, items in sorted(grouped.items())},
        }
        write_json(output_dir / "summary.json", summary)
        for family, items in grouped.items():
            write_jsonl(output_dir / f"{family}.jsonl", items)

        family_report = self._build_family_report(predictions, grouped)
        write_json(output_dir / "family_report.json", family_report)
        (output_dir / "family_report.md").write_text(
            self._render_family_report_markdown(family_report), encoding="utf-8"
        )
        write_jsonl(
            output_dir / "relaxed_match_audit.jsonl",
            self._relaxed_match_audit(predictions),
        )
        evaluation_audit = audit_relaxed_matches(predictions)
        write_json(output_dir / "evaluation_audit.json", evaluation_audit)
        (output_dir / "evaluation_audit.md").write_text(
            render_evaluation_audit_markdown(evaluation_audit), encoding="utf-8"
        )
        target_dir = ensure_dir(output_dir / "target_family_errors")
        for family in sorted(TARGET_FAMILIES | set(grouped)):
            if family in TARGET_FAMILIES and grouped.get(family):
                write_jsonl(target_dir / f"{family}.jsonl", grouped[family])
        return output_dir

    def _build_family_report(
        self, predictions: list[dict], grouped: dict[str, list[dict]]
    ) -> dict:
        support = Counter(str(item.get("question_family") or "unknown") for item in predictions)
        exact_correct = Counter(
            str(item.get("question_family") or "unknown")
            for item in predictions
            if item.get("match_exact")
        )
        normalized_correct = Counter(
            str(item.get("question_family") or "unknown")
            for item in predictions
            if item.get("match_normalized")
        )
        fallback = Counter(
            str(item.get("question_family") or "unknown")
            for item in predictions
            if item.get("candidate_type") == "fallback_text"
        )
        abstained = Counter(
            str(item.get("question_family") or "unknown")
            for item in predictions
            if item.get("abstain")
        )
        overlap = Counter(
            str(item.get("question_family") or "unknown")
            for item in predictions
            if _selected_evidence_has_gold_overlap(item, self.normalizer)
        )
        error_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for item in predictions:
            error_type = item.get("error_type")
            if error_type:
                family = str(item.get("question_family") or "unknown")
                error_counts[family][str(error_type)] += 1

        families = {}
        for family, count in sorted(support.items()):
            families[family] = {
                "support": count,
                "accuracy_exact": exact_correct[family] / max(count, 1),
                "accuracy_normalized": normalized_correct[family] / max(count, 1),
                "fallback_text_rate": fallback[family] / max(count, 1),
                "abstention_rate": abstained[family] / max(count, 1),
                "selected_evidence_overlap": overlap[family] / max(count, 1),
                "error_counts": dict(error_counts[family]),
                "top_error_examples": grouped.get(family, [])[:20],
            }
        return {
            "num_predictions": len(predictions),
            "num_families": len(families),
            "families": families,
        }

    @staticmethod
    def _relaxed_match_audit(predictions: list[dict], limit: int = 100) -> list[dict]:
        samples = []
        for item in predictions:
            relaxed_match = item.get("match_normalized") or item.get("match_contains")
            if item.get("match_exact") or not relaxed_match:
                continue
            samples.append(FamilyErrorSampler._compact(item))
            if len(samples) >= limit:
                break
        return samples

    @staticmethod
    def _render_family_report_markdown(report: dict) -> str:
        lines = [
            "# Family Report",
            "",
            f"- Num predictions: {report['num_predictions']}",
            f"- Num families: {report['num_families']}",
            "",
            "| Family | N | Exact | Normalized | Fallback | Abstain | Evidence overlap |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for family, payload in report["families"].items():
            lines.append(
                "| {family} | {support} | {exact:.3f} | {norm:.3f} | "
                "{fallback:.3f} | {abstain:.3f} | {overlap:.3f} |".format(
                    family=family,
                    support=payload["support"],
                    exact=payload["accuracy_exact"],
                    norm=payload["accuracy_normalized"],
                    fallback=payload["fallback_text_rate"],
                    abstain=payload["abstention_rate"],
                    overlap=payload["selected_evidence_overlap"],
                )
            )
        lines.append("")
        for family, payload in report["families"].items():
            lines.extend([f"## {family}", "", "Top error examples:", ""])
            examples = payload.get("top_error_examples", [])
            if not examples:
                lines.append("- No errors captured.")
                lines.append("")
                continue
            for example in examples[:20]:
                query = str(example.get("query", "")).replace("\n", " ")
                prediction = str(example.get("prediction", "")).replace("\n", " ")
                gold = str(example.get("gold", "")).replace("\n", " ")
                error_type = example.get("error_type", "")
                lines.append(
                    f"- `{example.get('query_id', '')}` {error_type}: "
                    f"Q={query} | pred={prediction} | gold={gold}"
                )
            lines.append("")
        return "\n".join(lines)
