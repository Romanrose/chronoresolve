from __future__ import annotations

from collections import Counter, defaultdict

from chronoresolve.eval.answers import AnswerNormalizer


def classify_error(
    *,
    normalized_prediction: str,
    normalized_gold: str,
    abstain: bool = False,
    selected_evidence: str = "",
    extractor_reason: str = "",
) -> str | None:
    if normalized_prediction == normalized_gold:
        return None
    if normalized_gold == "i don't know" and normalized_prediction != normalized_gold:
        return "answered_unknown_question"
    if abstain and normalized_gold != "i don't know":
        return "wrong_abstain"
    if not selected_evidence:
        return "retrieval_miss"
    if extractor_reason in {"no_rule_matched", "no_supported_answer_found"}:
        return "extraction_failed"
    if normalized_prediction and normalized_gold and normalized_prediction != normalized_gold:
        return "normalization_mismatch"
    return "temporal_resolution_failed"


def match_exact(raw_prediction: str, gold: str) -> bool:
    return raw_prediction.strip().lower() == gold.strip().lower()


def match_contains(normalized_prediction: str, normalized_gold: str) -> bool:
    if normalized_prediction in {"", "i don't know"} or normalized_gold in {"", "i don't know"}:
        return False
    return normalized_prediction in normalized_gold or normalized_gold in normalized_prediction


def match_template(normalized_prediction: str, normalized_gold: str) -> bool:
    if not normalized_prediction or not normalized_gold:
        return False
    prediction_tokens = _content_tokens(normalized_prediction)
    gold_tokens = _content_tokens(normalized_gold)
    if not prediction_tokens or not gold_tokens:
        return False
    overlap = prediction_tokens & gold_tokens
    return len(overlap) >= max(1, min(3, len(gold_tokens)))


def relaxed_match_reason(normalized_prediction: str, normalized_gold: str) -> str:
    if normalized_prediction == normalized_gold:
        return "normalized_exact"
    if match_contains(normalized_prediction, normalized_gold):
        return "contains"
    if match_template(normalized_prediction, normalized_gold):
        return "template_overlap"
    return "no_match"


def normalized_answers_match(normalized_prediction: str, normalized_gold: str) -> bool:
    return relaxed_match_reason(normalized_prediction, normalized_gold) != "no_match"


def build_metrics(
    *,
    dataset: str,
    subset: str,
    method: str,
    source_path: str,
    predictions: list[dict],
    abstention_rate: float | None = None,
    use_relaxed_normalization: bool = True,
) -> dict:
    num_queries = len(predictions)
    raw_correct = sum(1 for item in predictions if item.get("match_raw"))
    normalized_key = "match_normalized" if use_relaxed_normalization else "match_exact"
    normalized_correct = sum(1 for item in predictions if item.get(normalized_key))
    exact_correct = sum(1 for item in predictions if item.get("match_exact"))
    contains_correct = sum(1 for item in predictions if item.get("match_contains"))
    template_correct = sum(1 for item in predictions if item.get("match_template"))
    error_counts = Counter(item["error_type"] for item in predictions if item.get("error_type"))
    error_counts_by_family: dict[str, dict[str, int]] = defaultdict(dict)
    family_support_counts = Counter(item.get("question_family", "unknown") for item in predictions)
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    family_correct: Counter[str] = Counter()
    family_exact_correct: Counter[str] = Counter()
    top_error_examples_by_family: dict[str, list[dict]] = defaultdict(list)
    fallback_count = 0
    selected_overlap_count = 0
    normalizer = AnswerNormalizer()
    for item in predictions:
        family = item.get("question_family", "unknown")
        error_type = item.get("error_type")
        if item.get(normalized_key):
            family_correct[family] += 1
        if item.get("match_exact"):
            family_exact_correct[family] += 1
        if error_type:
            grouped[family][error_type] += 1
            if len(top_error_examples_by_family[family]) < 3:
                top_error_examples_by_family[family].append(
                    {
                        "query_id": item.get("query_id", ""),
                        "prediction": item.get("prediction", ""),
                        "gold": item.get("gold", ""),
                        "error_type": error_type,
                    }
                )
        if item.get("candidate_type") == "fallback_text":
            fallback_count += 1
        if _selected_evidence_has_gold_overlap(item, normalizer):
            selected_overlap_count += 1
    for family, counter in grouped.items():
        error_counts_by_family[family] = dict(counter)
    accuracy_by_family = {
        family: family_correct[family] / max(count, 1)
        for family, count in family_support_counts.items()
    }
    accuracy_by_family_exact = {
        family: family_exact_correct[family] / max(count, 1)
        for family, count in family_support_counts.items()
    }
    fallback_text_rate_by_family = {
        family: sum(
            1
            for item in predictions
            if item.get("question_family", "unknown") == family
            and item.get("candidate_type") == "fallback_text"
        )
        / max(count, 1)
        for family, count in family_support_counts.items()
    }
    selected_evidence_overlap_by_family = {
        family: sum(
            1
            for item in predictions
            if item.get("question_family", "unknown") == family
            and _selected_evidence_has_gold_overlap(item, normalizer)
        )
        / max(count, 1)
        for family, count in family_support_counts.items()
    }

    payload = {
        "dataset": dataset,
        "subset": subset,
        "method": method,
        "source_path": str(source_path),
        "num_queries": num_queries,
        "accuracy_raw": raw_correct / max(num_queries, 1),
        "accuracy_exact": exact_correct / max(num_queries, 1),
        "accuracy_contains": contains_correct / max(num_queries, 1),
        "accuracy_template": template_correct / max(num_queries, 1),
        "accuracy_normalized": normalized_correct / max(num_queries, 1),
        "accuracy": normalized_correct / max(num_queries, 1),
        "use_relaxed_normalization": use_relaxed_normalization,
        "error_counts": dict(error_counts),
        "error_counts_by_family": dict(error_counts_by_family),
        "family_support_counts": dict(family_support_counts),
        "accuracy_by_family": accuracy_by_family,
        "accuracy_by_family_exact": accuracy_by_family_exact,
        "accuracy_by_family_normalized": accuracy_by_family,
        "fallback_text_rate_by_family": fallback_text_rate_by_family,
        "selected_evidence_overlap_by_family": selected_evidence_overlap_by_family,
        "top_error_examples_by_family": dict(top_error_examples_by_family),
        "fallback_text_rate": fallback_count / max(num_queries, 1),
        "selected_evidence_has_gold_overlap": selected_overlap_count / max(
            num_queries, 1
        ),
    }
    if abstention_rate is not None:
        payload["abstention_rate"] = abstention_rate
    return payload


def _selected_evidence_has_gold_overlap(item: dict, normalizer: AnswerNormalizer) -> bool:
    evidence = str(item.get("selected_evidence", "")).lower()
    normalized_gold = str(
        item.get("normalized_gold") or normalizer.normalize(str(item.get("gold", "")))
    )
    tokens = [
        token
        for token in normalized_gold.split()
        if len(token) > 2
        and token not in {"the", "user", "currently", "and", "with"}
    ]
    return bool(evidence and tokens and any(token in evidence for token in tokens))


def _content_tokens(text: str) -> set[str]:
    stopwords = {
        "the", "user", "would", "prefer", "prefers", "responses", "that",
        "suggest", "suggestions", "related", "to", "and", "or", "of", "a",
        "an", "in", "for", "with", "they", "may", "not", "current",
    }
    return {token for token in text.split() if len(token) > 2 and token not in stopwords}
