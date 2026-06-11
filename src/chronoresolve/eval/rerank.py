from __future__ import annotations

import re
from dataclasses import dataclass

from chronoresolve.eval.answers import QuestionAnalysis
from chronoresolve.schemas import PreparedQuery

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "did",
    "does",
    "for",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "you",
}


@dataclass(slots=True)
class RankedEvidence:
    text: str
    score: float
    reason: str
    date_anchors: list[str]
    count_evidence: list[str]


class EvidenceReranker:
    def rank(
        self,
        query: PreparedQuery,
        analysis: QuestionAnalysis,
        evidence: list[str],
        limit: int | None = None,
    ) -> list[RankedEvidence]:
        ranked = [self.score(query, analysis, item) for item in evidence]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:limit] if limit else ranked

    def score(
        self,
        query: PreparedQuery,
        analysis: QuestionAnalysis,
        evidence: str,
    ) -> RankedEvidence:
        lowered = evidence.lower()
        query_terms = [token for token in self._tokens(query.query) if token not in STOPWORDS]
        overlap = sum(1 for token in query_terms if token in lowered)
        date_anchors = self.date_anchors(evidence)
        count_evidence = self.count_evidence(evidence)
        reasons: list[str] = []
        score = overlap * 0.20
        if overlap:
            reasons.append(f"query_overlap={overlap}")

        if analysis.question_family == "duration_lookup" and len(date_anchors) >= 2:
            score += 2.0
            reasons.append("duration_has_two_dates")
        elif analysis.question_family == "duration_lookup" and date_anchors:
            score += 0.7
            reasons.append("duration_has_date")

        if analysis.question_family == "count_lookup" and count_evidence:
            score += min(len(count_evidence), 5) * 0.35
            reasons.append(f"count_evidence={len(count_evidence)}")

        if analysis.question_family == "comparison_first_last":
            if any(token in lowered for token in ("first", "last", "earliest", "latest")):
                score += 0.9
                reasons.append("comparison_signal")
            if date_anchors:
                score += 0.5
                reasons.append("comparison_date_anchor")

        if (
            analysis.question_family == "assistant_record_lookup"
            and lowered.startswith("assistant:")
        ):
            score += 1.0
            reasons.append("assistant_role_match")

        if analysis.slot_type == "possession" and any(
            token in lowered for token in ("got", "bought", "purchased", "received", "new")
        ):
            score += 0.8
            reasons.append("possession_acquisition_signal")

        if any(token in lowered for token in ("currently", "now", "lately", "recently")):
            score += 0.3
            reasons.append("recency_signal")

        return RankedEvidence(
            text=evidence,
            score=score,
            reason=";".join(reasons) or "no_rerank_signal",
            date_anchors=date_anchors,
            count_evidence=count_evidence,
        )

    @staticmethod
    def date_anchors(text: str) -> list[str]:
        patterns = [
            r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b",
            (
                r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
                r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
                r"nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b"
            ),
            r"\b(?:today|yesterday|tomorrow|last year|this year)\b",
        ]
        anchors: list[str] = []
        for pattern in patterns:
            anchors.extend(
                match.group(0) for match in re.finditer(pattern, text, flags=re.IGNORECASE)
            )
        return anchors

    @staticmethod
    def count_evidence(text: str) -> list[str]:
        numbers = [match.group(0) for match in re.finditer(r"\b\d+\b", text)]
        bullets = re.findall(r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s+", text)
        number_words = re.findall(
            r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|thirty)\b",
            text,
            flags=re.IGNORECASE,
        )
        return numbers + bullets + number_words

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())
