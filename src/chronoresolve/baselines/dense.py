from __future__ import annotations

from chronoresolve.eval.answers import AnswerExtractor, QuestionAnalysis
from chronoresolve.eval.rerank import EvidenceReranker
from chronoresolve.schemas import PreparedQuery


def answer(query: PreparedQuery, analysis: QuestionAnalysis, extractor: AnswerExtractor) -> dict:
    search_space = query.evidence or query.history_texts
    ranked = EvidenceReranker().rank(query, analysis, search_space, limit=3)
    if not ranked:
        ranked = EvidenceReranker().rank(
            query,
            analysis,
            sorted(search_space, key=len, reverse=True),
            limit=3,
        )
    candidates = [item.text for item in ranked]
    resolved = extractor.extract(query, analysis, candidates)
    selected_rank = next(
        (item for item in ranked if item.text == resolved.evidence_text), None
    )
    return {
        "prediction": resolved.answer_text,
        "selected_evidence": resolved.evidence_text,
        "retrieved_candidates": candidates,
        "extractor_name": resolved.extractor_name,
        "extractor_reason": resolved.extractor_reason,
        "question_family": analysis.question_family,
        "answer_kind": analysis.answer_kind,
        "candidate_type": resolved.candidate_type,
        "candidate_rank_reason": resolved.candidate_rank_reason,
        "evidence_role": resolved.evidence_role,
        "rendered_prediction": resolved.answer_text,
        "render_reason": resolved.render_reason,
        "render_span": resolved.render_span,
        "evidence_rank_reason": selected_rank.reason if selected_rank else "not_ranked",
        "answer_render_reason": resolved.extractor_reason,
        "candidate_source": resolved.evidence_role,
        "date_anchors": selected_rank.date_anchors if selected_rank else [],
        "count_evidence": selected_rank.count_evidence if selected_rank else [],
    }
