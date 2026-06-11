from __future__ import annotations

import argparse
import json

from chronoresolve.baselines import bm25, dense, full_history
from chronoresolve.eval import (
    AnswerExtractor,
    AnswerNormalizer,
    DiagnosticExporter,
    QuestionAnalyzer,
    build_metrics,
    classify_error,
    match_contains,
    match_exact,
    match_template,
    normalized_answers_match,
    relaxed_match_reason,
)
from chronoresolve.runner import add_dataset_args, build_run_specs, create_run_root, load_queries
from chronoresolve.utils.config import load_config
from chronoresolve.utils.io import write_json, write_jsonl
from chronoresolve.utils.logging import setup_logger

METHODS = {
    "full_history": full_history.answer,
    "bm25": bm25.answer,
    "dense": dense.answer,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ChronoResolve baselines")
    parser.add_argument("--config", default="configs/longmemeval.yaml")
    parser.add_argument("--method", default=None)
    add_dataset_args(parser)
    return parser


def _build_prediction_record(
    query,
    analysis,
    prediction_payload: dict,
    normalizer: AnswerNormalizer,
) -> dict:
    raw_prediction = str(prediction_payload["prediction"])
    normalized_prediction = normalizer.normalize(raw_prediction)
    normalized_gold = normalizer.normalize(query.answer)
    match_raw = match_exact(raw_prediction, query.answer)
    match_exact_value = match_raw
    match_contains_value = match_contains(normalized_prediction, normalized_gold)
    match_template_value = match_template(normalized_prediction, normalized_gold)
    relaxed_reason = relaxed_match_reason(normalized_prediction, normalized_gold)
    match_normalized = normalized_answers_match(
        normalized_prediction, normalized_gold
    )
    error_type = classify_error(
        normalized_prediction=normalized_prediction,
        normalized_gold=normalized_gold,
        selected_evidence=str(prediction_payload.get("selected_evidence", "")),
        extractor_reason=str(prediction_payload.get("extractor_reason", "")),
    )
    return {
        "query_id": query.query_id,
        "query": query.query,
        "prediction": raw_prediction,
        "raw_prediction": raw_prediction,
        "normalized_prediction": normalized_prediction,
        "gold": query.answer,
        "normalized_gold": normalized_gold,
        "match_raw": match_raw,
        "match_normalized": match_normalized,
        "match_exact": match_exact_value,
        "match_contains": match_contains_value,
        "match_template": match_template_value,
        "relaxed_match_reason": relaxed_reason,
        "correct": match_normalized,
        "selected_evidence": prediction_payload.get("selected_evidence", ""),
        "retrieved_candidates": prediction_payload.get("retrieved_candidates", []),
        "extractor_name": prediction_payload.get("extractor_name", ""),
        "extractor_reason": prediction_payload.get("extractor_reason", ""),
        "slot_type": prediction_payload.get("slot_type", analysis.slot_type),
        "question_family": prediction_payload.get(
            "question_family", analysis.question_family
        ),
        "answer_kind": prediction_payload.get("answer_kind", analysis.answer_kind),
        "candidate_type": prediction_payload.get("candidate_type", ""),
        "candidate_rank_reason": prediction_payload.get("candidate_rank_reason", ""),
        "evidence_role": prediction_payload.get("evidence_role", ""),
        "rendered_prediction": prediction_payload.get("rendered_prediction", raw_prediction),
        "render_reason": prediction_payload.get("render_reason", ""),
        "render_span": prediction_payload.get("render_span", ""),
        "evidence_rank_reason": prediction_payload.get("evidence_rank_reason", ""),
        "answer_render_reason": prediction_payload.get("answer_render_reason", ""),
        "candidate_source": prediction_payload.get("candidate_source", ""),
        "date_anchors": prediction_payload.get("date_anchors", []),
        "count_evidence": prediction_payload.get("count_evidence", []),
        "error_type": error_type,
    }


def run_one(config: dict, method: str, dataset_name: str, subset: str, source_path: str) -> dict:
    queries = load_queries(source_path)
    run_root = create_run_root(config, dataset_name, subset, method)
    logger = setup_logger(run_root / "run.log")
    logger.info("Running baseline %s on subset %s", method, subset)
    logger.info("Source path: %s", source_path)

    answer_fn = METHODS[method]
    analyzer = QuestionAnalyzer()
    ablations = config.get("ablations", {})
    extractor = AnswerExtractor(
        use_typed_renderer=not bool(ablations.get("no_typed_renderer", False))
    )
    normalizer = AnswerNormalizer()

    predictions = []
    for query in queries:
        analysis = analyzer.analyze(query)
        prediction_payload = answer_fn(query, analysis, extractor)
        prediction_payload.setdefault("slot_type", analysis.slot_type)
        predictions.append(
            _build_prediction_record(query, analysis, prediction_payload, normalizer)
        )

    metrics = build_metrics(
        dataset=dataset_name,
        subset=subset,
        method=method,
        source_path=str(source_path),
        predictions=predictions,
        use_relaxed_normalization=not bool(
            ablations.get("no_relaxed_normalization", False)
        ),
    )
    write_jsonl(run_root / "predictions.jsonl", predictions)
    write_json(run_root / "metrics.json", metrics)
    diagnostics_dir = DiagnosticExporter(config["paths"]["artifact_root"]).export(
        run_root=run_root, predictions=predictions
    )
    logger.info("Diagnostics written to %s", diagnostics_dir)
    logger.info("Completed baseline %s on subset %s", method, subset)
    return {
        "dataset": dataset_name,
        "subset": subset,
        "method": method,
        "source_path": str(source_path),
        "run_root": str(run_root),
        "metrics_path": str(run_root / "metrics.json"),
        "predictions_path": str(run_root / "predictions.jsonl"),
        "log_path": str(run_root / "run.log"),
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    method = args.method or config["baselines"]["default_method"]
    if method not in METHODS:
        raise ValueError(f"Unsupported baseline method: {method}")

    specs = build_run_specs(config, args)
    results = [
        run_one(
            config=config,
            method=method,
            dataset_name=spec.dataset_name,
            subset=spec.output_dirname,
            source_path=str(spec.source_path),
        )
        for spec in specs
    ]

    if len(results) == 1:
        print(results[0]["run_root"])
        return

    print(json.dumps({"method": method, "runs": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
