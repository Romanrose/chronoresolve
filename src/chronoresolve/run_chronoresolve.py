from __future__ import annotations

import argparse
import json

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
from chronoresolve.eval.rerank import EvidenceReranker
from chronoresolve.memory.edge_builder import build_edge
from chronoresolve.memory.graph_store import GraphStore
from chronoresolve.memory.slot_key import make_slot_key
from chronoresolve.resolve.scorer import Resolver
from chronoresolve.runner import add_dataset_args, build_run_specs, create_run_root, load_queries
from chronoresolve.schemas import MemoryAtom, QueryFrame
from chronoresolve.utils.config import load_config
from chronoresolve.utils.io import write_json, write_jsonl
from chronoresolve.utils.logging import setup_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ChronoResolve MVP")
    parser.add_argument("--config", default="configs/longmemeval.yaml")
    add_dataset_args(parser)
    return parser


def _build_atoms(
    dialog_id: str,
    query_id: str,
    evidence: list[str],
    query,
    analysis,
    extractor: AnswerExtractor,
) -> list[MemoryAtom]:
    atoms: list[MemoryAtom] = []
    for index, item in enumerate(evidence):
        subject = "assistant" if item.lower().startswith("assistant:") else "user"
        relation = "memory"
        resolved_candidates = extractor.resolve_candidates(query, analysis, [item])[:3]
        if not resolved_candidates:
            resolved_candidates = [extractor.extract(query, analysis, [item])]
        for candidate_index, resolved in enumerate(resolved_candidates):
            atoms.append(
                MemoryAtom(
                    atom_id=f"{query_id}_atom_{index}_{candidate_index}",
                    dialog_id=dialog_id,
                    turn_id=index,
                    speaker="memory",
                    subject=subject,
                    relation=relation,
                    object=resolved.answer_text,
                    qualifiers={
                        "slot_type": analysis.slot_type,
                        "question_family": analysis.question_family,
                        "answer_kind": analysis.answer_kind,
                        "candidate_type": resolved.candidate_type,
                        "candidate_rank_reason": resolved.candidate_rank_reason,
                        "evidence_role": resolved.evidence_role,
                        "time_anchor": resolved.time_anchor,
                        "temporal_status": resolved.temporal_status,
                        "extractor_name": resolved.extractor_name,
                        "extractor_reason": resolved.extractor_reason,
                        "render_reason": resolved.render_reason,
                        "render_span": resolved.render_span,
                        "extractor_confidence": resolved.confidence,
                        "candidate_rank": candidate_index,
                    },
                    event_time=resolved.temporal_status,
                    write_time=f"turn_{index}",
                    confidence=max(resolved.confidence, 0.1),
                    source_text=item,
                    slot_key=make_slot_key(subject, analysis.slot_type),
                )
            )
    return atoms


def run_one(config: dict, dataset_name: str, subset: str, source_path: str) -> dict:
    queries = load_queries(source_path)
    run_root = create_run_root(config, dataset_name, subset, "chronoresolve")
    logger = setup_logger(run_root / "run.log")
    logger.info("Running ChronoResolve MVP on subset %s", subset)
    logger.info("Source path: %s", source_path)

    resolver = Resolver(
        min_score=float(config["chronoresolve"]["min_score"]),
        abstain_margin=float(config["chronoresolve"]["abstain_margin"]),
        unresolved_threshold=float(
            config["chronoresolve"]["unresolved_conflict_threshold"]
        ),
    )
    analyzer = QuestionAnalyzer()
    ablations = config.get("ablations", {})
    extractor = AnswerExtractor(
        use_typed_renderer=not bool(ablations.get("no_typed_renderer", False))
    )
    normalizer = AnswerNormalizer()
    reranker = EvidenceReranker()

    predictions = []
    abstained = 0
    for item in queries:
        analysis = analyzer.analyze(item)
        graph = GraphStore()
        raw_evidence = item.evidence or item.history_texts
        ranked_evidence = reranker.rank(item, analysis, raw_evidence)
        evidence = [ranked.text for ranked in ranked_evidence]
        evidence_meta = {ranked.text: ranked for ranked in ranked_evidence}
        atoms = _build_atoms(
            item.dialog_id,
            item.query_id,
            evidence,
            item,
            analysis,
            extractor,
        )
        for atom in atoms:
            prior = graph.get_atoms_by_slot(atom.slot_key)
            graph.add_atom(atom)
            for old_atom in prior:
                if not bool(ablations.get("no_graph_conflict", False)):
                    graph.add_edge(build_edge(old_atom, atom))

        query = QueryFrame(
            dialog_id=item.dialog_id,
            query_id=item.query_id,
            text=item.query,
            relation="memory",
            subject=(
                "assistant"
                if analysis.question_family == "assistant_record_lookup"
                else "user"
            ),
            ask_current_value=analysis.needs_current_value,
            slot_type=analysis.slot_type,
            expected_answer_kind=analysis.expected_answer_kind,
            question_family=analysis.question_family,
            answer_kind=analysis.answer_kind,
        )
        candidate_atoms = graph.get_atoms_by_slot(make_slot_key("user", analysis.slot_type))
        candidate_atoms += graph.get_atoms_by_slot(make_slot_key("assistant", analysis.slot_type))
        scored = [
            (atom, resolver.score(query, atom))
            for atom in candidate_atoms
            if atom.object and normalizer.normalize(atom.object)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        conflict_count = sum(1 for edge in graph.edges if edge.edge_type == "contradicts")
        unresolved_ratio = 0.0 if not graph.edges else conflict_count / len(graph.edges)

        if not scored:
            raw_prediction = "ABSTAIN"
            abstain = True
            selected_evidence = ""
            abstain_reason = "no_candidates"
            top_candidates = []
            extractor_reason = "no_candidates"
            candidate_type = "unknown"
            evidence_role = "unknown"
            selected_rank = None
        else:
            best_atom, best_score = scored[0]
            second_score = scored[1][1] if len(scored) > 1 else 0.0
            normalized_best = normalizer.normalize(best_atom.object)
            candidate_type = str(best_atom.qualifiers.get("candidate_type", "unknown"))
            evidence_role = str(best_atom.qualifiers.get("evidence_role", "unknown"))
            has_candidate_value = normalized_best not in {"", "i don't know"}
            abstain = resolver.should_abstain(
                best_score,
                second_score,
                unresolved_ratio,
                has_candidate_value=has_candidate_value,
                question_family=analysis.question_family,
                candidate_type=candidate_type,
            )
            raw_prediction = "ABSTAIN" if abstain else best_atom.object
            abstain_reason = "score_or_conflict_gate" if abstain else ""
            selected_evidence = best_atom.source_text
            selected_rank = evidence_meta.get(selected_evidence)
            top_candidates = [
                {
                    "value": atom.object,
                    "score": score,
                    "temporal_status": atom.qualifiers.get("temporal_status", "unknown"),
                    "candidate_type": atom.qualifiers.get("candidate_type", "unknown"),
                    "evidence_role": atom.qualifiers.get("evidence_role", "unknown"),
                    "time_anchor": atom.qualifiers.get("time_anchor", ""),
                    "evidence_rank_reason": (
                        evidence_meta.get(atom.source_text).reason
                        if evidence_meta.get(atom.source_text)
                        else "not_ranked"
                    ),
                }
                for atom, score in scored[:3]
            ]
            extractor_reason = str(best_atom.qualifiers.get("extractor_reason", ""))

        normalized_prediction = normalizer.normalize(raw_prediction)
        normalized_gold = normalizer.normalize(item.answer)
        match_raw = match_exact(raw_prediction, item.answer)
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
            abstain=abstain,
            selected_evidence=selected_evidence,
            extractor_reason=extractor_reason,
        )
        abstained += int(abstain)
        predictions.append(
            {
                "query_id": item.query_id,
                "query": item.query,
                "prediction": raw_prediction,
                "raw_prediction": raw_prediction,
                "normalized_prediction": normalized_prediction,
                "gold": item.answer,
                "normalized_gold": normalized_gold,
                "match_raw": match_raw,
                "match_normalized": match_normalized,
                "match_exact": match_exact_value,
                "match_contains": match_contains_value,
                "match_template": match_template_value,
                "relaxed_match_reason": relaxed_reason,
                "correct": match_normalized,
                "abstain": abstain,
                "abstain_reason": abstain_reason,
                "selected_evidence": selected_evidence,
                "top_candidates": top_candidates,
                "slot_type": analysis.slot_type,
                "question_family": analysis.question_family,
                "answer_kind": analysis.answer_kind,
                "candidate_type": candidate_type,
                "evidence_role": evidence_role,
                "rendered_prediction": raw_prediction,
                "render_reason": (
                    str(best_atom.qualifiers.get("render_reason", ""))
                    if not abstain
                    else ""
                ),
                "render_span": (
                    str(best_atom.qualifiers.get("render_span", ""))
                    if not abstain
                    else ""
                ),
                "extractor_reason": extractor_reason,
                "evidence_rank_reason": (
                    selected_rank.reason if selected_rank else "not_ranked"
                ),
                "answer_render_reason": extractor_reason,
                "candidate_source": evidence_role,
                "date_anchors": selected_rank.date_anchors if selected_rank else [],
                "count_evidence": selected_rank.count_evidence if selected_rank else [],
                "error_type": error_type,
            }
        )

    metrics = build_metrics(
        dataset=dataset_name,
        subset=subset,
        method="chronoresolve",
        source_path=str(source_path),
        predictions=predictions,
        abstention_rate=abstained / max(len(queries), 1),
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
    logger.info("Completed ChronoResolve MVP on subset %s", subset)
    return {
        "dataset": dataset_name,
        "subset": subset,
        "method": "chronoresolve",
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

    specs = build_run_specs(config, args)
    results = [
        run_one(
            config=config,
            dataset_name=spec.dataset_name,
            subset=spec.output_dirname,
            source_path=str(spec.source_path),
        )
        for spec in specs
    ]

    if len(results) == 1:
        print(results[0]["run_root"])
        return

    print(json.dumps({"method": "chronoresolve", "runs": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
