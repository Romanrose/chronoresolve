from __future__ import annotations

from chronoresolve.schemas import MemoryAtom, QueryFrame


class Resolver:
    def __init__(
        self,
        min_score: float,
        abstain_margin: float,
        unresolved_threshold: float,
    ) -> None:
        self.min_score = min_score
        self.abstain_margin = abstain_margin
        self.unresolved_threshold = unresolved_threshold

    def score(self, query: QueryFrame, atom: MemoryAtom) -> float:
        score = 0.0
        if query.subject and query.subject.lower() == atom.subject.lower():
            score += 0.10
        if query.relation and query.relation.lower() == atom.relation.lower():
            score += 0.10
        if query.slot_type and atom.qualifiers.get("slot_type") == query.slot_type:
            score += 0.15
        if (
            query.question_family
            and atom.qualifiers.get("question_family") == query.question_family
        ):
            score += 0.20
        if query.answer_kind and atom.qualifiers.get("candidate_type") == query.answer_kind:
            score += 0.10
        if query.ask_current_value and atom.qualifiers.get("temporal_status") == "current":
            score += 0.10
        if (
            atom.qualifiers.get("evidence_role") == "assistant"
            and query.question_family == "assistant_record_lookup"
        ):
            score += 0.15
        if atom.qualifiers.get("time_anchor"):
            score += 0.05
        if atom.write_time:
            score += 0.05
        if atom.qualifiers.get("extractor_confidence"):
            score += min(float(atom.qualifiers["extractor_confidence"]), 1.0) * 0.10
        return min(score, 1.0)

    def should_abstain(
        self,
        best_score: float,
        second_score: float,
        unresolved_ratio: float,
        has_candidate_value: bool = True,
        question_family: str | None = None,
        candidate_type: str | None = None,
    ) -> bool:
        if not has_candidate_value:
            return True
        supported_family = question_family in {
            "entity_lookup",
            "count_lookup",
            "duration_lookup",
            "time_lookup",
            "comparison_first_last",
            "assistant_record_lookup",
            "event_title_lookup",
        }
        strong_candidate = candidate_type not in {"unknown", "fallback_text", None, ""}
        effective_min_score = (
            self.min_score * 0.75
            if supported_family and strong_candidate
            else self.min_score
        )
        if best_score < effective_min_score:
            return True
        if (
            second_score > 0
            and (best_score - second_score) < self.abstain_margin
            and unresolved_ratio > self.unresolved_threshold
        ):
            return True
        return False
