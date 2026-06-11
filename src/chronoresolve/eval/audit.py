from __future__ import annotations

from dataclasses import dataclass

CONTENT_STOPWORDS = {
    "the",
    "user",
    "would",
    "prefer",
    "prefers",
    "responses",
    "related",
    "suggestions",
    "assigned",
    "currently",
    "with",
    "and",
    "for",
    "that",
}


@dataclass(slots=True)
class AuditSummary:
    audited_relaxed_samples: int
    likely_false_positives: int
    relaxed_false_positive_rate_estimate: float
    trusted_accuracy_lower_bound: float


def audit_relaxed_matches(predictions: list[dict]) -> dict:
    relaxed_samples = [
        item
        for item in predictions
        if not item.get("match_exact")
        and (item.get("match_normalized") or item.get("match_contains"))
    ]
    likely_false_positive_rows = [
        item for item in relaxed_samples if _likely_false_positive(item)
    ]
    total = len(predictions)
    false_positive_count = len(likely_false_positive_rows)
    summary = AuditSummary(
        audited_relaxed_samples=len(relaxed_samples),
        likely_false_positives=false_positive_count,
        relaxed_false_positive_rate_estimate=false_positive_count
        / max(len(relaxed_samples), 1),
        trusted_accuracy_lower_bound=max(
            0.0,
            (
                sum(1 for item in predictions if item.get("match_normalized"))
                - false_positive_count
            )
            / max(total, 1),
        ),
    )
    return {
        "audited_relaxed_samples": summary.audited_relaxed_samples,
        "likely_false_positives": summary.likely_false_positives,
        "relaxed_false_positive_rate_estimate": summary.relaxed_false_positive_rate_estimate,
        "trusted_accuracy_lower_bound": summary.trusted_accuracy_lower_bound,
        "likely_false_positive_examples": [
            _compact_audit_row(item) for item in likely_false_positive_rows[:50]
        ],
    }


def render_evaluation_audit_markdown(audit: dict) -> str:
    lines = [
        "# Evaluation Audit",
        "",
        f"- Audited relaxed samples: {audit['audited_relaxed_samples']}",
        f"- Likely false positives: {audit['likely_false_positives']}",
        "- Relaxed false positive rate estimate: "
        f"{audit['relaxed_false_positive_rate_estimate']:.3f}",
        f"- Trusted accuracy lower bound: {audit['trusted_accuracy_lower_bound']:.3f}",
        "",
        "## Likely False Positive Examples",
        "",
    ]
    examples = audit.get("likely_false_positive_examples", [])
    if not examples:
        lines.append("- No likely false positives detected by the heuristic audit.")
        return "\n".join(lines)
    for item in examples:
        lines.append(
            f"- `{item.get('query_id', '')}` {item.get('question_family', '')}: "
            f"pred={item.get('prediction', '')} | gold={item.get('gold', '')}"
        )
    return "\n".join(lines)


def _likely_false_positive(item: dict) -> bool:
    prediction = str(item.get("normalized_prediction") or item.get("prediction") or "")
    gold = str(item.get("normalized_gold") or item.get("gold") or "")
    if not prediction or not gold:
        return True
    if prediction == gold:
        return False
    prediction_tokens = _content_tokens(prediction)
    gold_tokens = _content_tokens(gold)
    if not prediction_tokens or not gold_tokens:
        return True
    overlap = prediction_tokens & gold_tokens
    if not overlap:
        return True
    overlap_ratio = len(overlap) / max(min(len(prediction_tokens), len(gold_tokens)), 1)
    if item.get("relaxed_match_reason") == "template_overlap" and overlap_ratio < 0.5:
        return True
    if item.get("match_contains") and len(prediction_tokens) == 1 and len(gold_tokens) > 4:
        return True
    return False


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in text.lower().replace("/", " ").split()
        if len(token.strip(".,;:!?()[]{}'\"")) > 2
        and token.strip(".,;:!?()[]{}'\"") not in CONTENT_STOPWORDS
    }


def _compact_audit_row(item: dict) -> dict:
    return {
        "query_id": item.get("query_id", ""),
        "query": item.get("query", ""),
        "question_family": item.get("question_family", ""),
        "prediction": item.get("prediction", ""),
        "gold": item.get("gold", ""),
        "normalized_prediction": item.get("normalized_prediction", ""),
        "normalized_gold": item.get("normalized_gold", ""),
        "relaxed_match_reason": item.get("relaxed_match_reason", ""),
        "selected_evidence": item.get("selected_evidence", ""),
    }
