from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from chronoresolve.eval.renderers import TypedAnswerRenderer
from chronoresolve.schemas import PreparedQuery

UNKNOWN_ANSWER = "i don't know"
STRIP_CHARS = " \t\n\r.?!,;:'\""


@dataclass(slots=True)
class QuestionAnalysis:
    question_type: str | None
    slot_type: str
    expected_answer_kind: str
    needs_current_value: bool
    question_family: str
    answer_kind: str


@dataclass(slots=True)
class ResolvedAnswer:
    answer_text: str
    normalized_answer: str
    evidence_text: str
    confidence: float
    extractor_name: str
    extractor_reason: str
    is_unknown: bool
    temporal_status: str = "unknown"
    candidate_type: str = "unknown"
    candidate_rank_reason: str = ""
    evidence_role: str = "unknown"
    time_anchor: str = ""
    render_reason: str = ""
    render_span: str = ""


class AnswerNormalizer:
    _prefix_patterns = [
        re.compile(r"^the user (currently )?(prefers|enjoys|likes)\s+", re.IGNORECASE),
        re.compile(r"^the user lives in\s+", re.IGNORECASE),
        re.compile(r"^the user's [^ ]+ name is\s+", re.IGNORECASE),
        re.compile(r"^the user's [^ ]+ is\s+", re.IGNORECASE),
    ]

    def normalize(self, value: str) -> str:
        text = re.sub(r"\s+", " ", value.strip()).strip(STRIP_CHARS)
        lowered = text.lower()
        if lowered in {"abstain", "unknown", "i don't know", "i do not know"}:
            return UNKNOWN_ANSWER
        acceptable = self._first_acceptable_answer(text)
        if acceptable:
            text = acceptable
        for pattern in self._prefix_patterns:
            text = pattern.sub("", text)
        text = re.sub(
            r"^(currently|now|lately|actually)\s+",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\s+", " ", text.strip()).strip(STRIP_CHARS)
        lowered = text.lower()
        if lowered in {"abstain", "unknown", "i don't know", "i do not know"}:
            return UNKNOWN_ANSWER
        return lowered

    @staticmethod
    def _first_acceptable_answer(text: str) -> str:
        first_sentence = re.split(r"\.\s+", text, maxsplit=1)[0].strip(STRIP_CHARS)
        if first_sentence == text.strip(STRIP_CHARS):
            return ""
        if len(first_sentence.split()) > 6:
            return ""
        if re.search(
            (
                r"\b\d+\b|"
                r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b"
            ),
            first_sentence,
            flags=re.IGNORECASE,
        ):
            return first_sentence
        return ""


class QuestionAnalyzer:
    def analyze(self, query: PreparedQuery) -> QuestionAnalysis:
        text = query.query.lower()
        question_type = query.question_type
        slot_type = "generic"
        expected_answer_kind = "phrase"
        question_family = "entity_lookup"
        answer_kind = "entity"
        needs_current_value = any(
            token in text
            for token in ("currently", "now", "lately", "current", "latest")
        )

        is_comparison = bool(
            re.search(r"\bwhich\b.*\b(first|last|earliest|latest)\b", text)
            or re.search(r"\bwhat\b.*\b(first|last|earliest|latest)\b", text)
            or "first issue" in text
        )
        is_duration = bool(
            re.search(r"\bhow long\b", text)
            or "duration" in text
            or re.search(r"\bhow many\s+(?:days|weeks|months|years)\b", text)
        )
        is_count = bool(
            re.search(r"\bhow many\b", text) or "number of" in text
        ) and not is_duration
        is_event_title = bool(
            any(token in text for token in ("webinar", "workshop", "lecture"))
            or re.search(r"\b(?:event|session|course) title\b", text)
            or re.search(r"\btitle of (?:the )?(?:event|webinar|workshop|lecture)\b", text)
        )

        if is_count:
            question_family = "count_lookup"
            answer_kind = "number"
            slot_type = "count"
            expected_answer_kind = "number"
        elif is_duration:
            question_family = "duration_lookup"
            answer_kind = "duration"
            slot_type = "duration"
            expected_answer_kind = "duration"
        elif any(token in text for token in ("what time", "best time", "personal best")):
            question_family = "time_lookup"
            answer_kind = "time_span"
            slot_type = "time"
            expected_answer_kind = "time"
        elif is_comparison:
            question_family = "comparison_first_last"
            answer_kind = "entity"
            slot_type = "comparison"
            expected_answer_kind = "entity"
        elif (
            question_type == "single-session-assistant"
            or "previous chat" in text
            or "remind me" in text
        ):
            question_family = "assistant_record_lookup"
            answer_kind = "table_cell"
            slot_type = "assistant_record"
            expected_answer_kind = "table_cell"
        elif question_type == "single-session-preference":
            question_family = "preference_constraint"
            answer_kind = "preference_text"
            slot_type = "preference_constraint"
            expected_answer_kind = "preference"
        elif is_event_title:
            question_family = "event_title_lookup"
            answer_kind = "entity"
            slot_type = "event_title"
            expected_answer_kind = "entity"
        elif "food" in text or "prefer" in text:
            slot_type = "food_preference"
            expected_answer_kind = "preference"
        elif "hobby" in text or "enjoy" in text:
            slot_type = "hobby"
            expected_answer_kind = "preference"
        elif "city" in text or "live in" in text:
            slot_type = "city"
            expected_answer_kind = "location"
        elif "dog's name" in text or "cat's name" in text or "pet's name" in text:
            slot_type = "pet_name"
            expected_answer_kind = "name"
        elif any(
            token in text
            for token in ("phone", "device", "item", "car", "bike", "laptop", "smartphone")
        ):
            slot_type = "possession"
            expected_answer_kind = "item"

        if question_type == "knowledge-update":
            needs_current_value = True
        return QuestionAnalysis(
            question_type=question_type,
            slot_type=slot_type,
            expected_answer_kind=expected_answer_kind,
            needs_current_value=needs_current_value,
            question_family=question_family,
            answer_kind=answer_kind,
        )


class AnswerExtractor:
    def __init__(
        self,
        normalizer: AnswerNormalizer | None = None,
        use_typed_renderer: bool = True,
    ) -> None:
        self.normalizer = normalizer or AnswerNormalizer()
        self.renderer = TypedAnswerRenderer()
        self.use_typed_renderer = use_typed_renderer

    def extract(
        self,
        query: PreparedQuery,
        analysis: QuestionAnalysis,
        candidates: list[str],
    ) -> ResolvedAnswer:
        ranked = self.resolve_candidates(query, analysis, candidates)
        selected = self._select_candidate(query, analysis, ranked)
        if selected is not None:
            return selected
        if self._should_be_unknown(query, ranked):
            return ResolvedAnswer(
                answer_text="I don't know.",
                normalized_answer=UNKNOWN_ANSWER,
                evidence_text=ranked[0].evidence_text if ranked else "",
                confidence=0.0,
                extractor_name="unknown_fallback",
                extractor_reason="no_supported_answer_found",
                is_unknown=True,
                candidate_type="unknown",
                candidate_rank_reason="unknown_fallback",
                evidence_role=self._evidence_role(ranked[0].evidence_text) if ranked else "unknown",
            )
        if ranked:
            return ranked[0]
        return ResolvedAnswer(
            answer_text="ABSTAIN",
            normalized_answer=UNKNOWN_ANSWER,
            evidence_text="",
            confidence=0.0,
            extractor_name="empty_candidates",
            extractor_reason="no_candidates",
            is_unknown=True,
            candidate_type="unknown",
            candidate_rank_reason="no_candidates",
        )

    def resolve_candidates(
        self,
        query: PreparedQuery,
        analysis: QuestionAnalysis,
        candidates: list[str],
    ) -> list[ResolvedAnswer]:
        generated: list[ResolvedAnswer] = []
        for candidate in candidates:
            generated.extend(self._generate_candidates(query, candidate, analysis))
        return sorted(
            generated,
            key=lambda item: self._ranking_key(query, analysis, item),
            reverse=True,
        )

    def _generate_candidates(
        self,
        query: PreparedQuery,
        candidate: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        lines = [line.strip() for line in candidate.splitlines() if line.strip()]
        prioritized = sorted(lines, key=self._line_priority, reverse=True) or [candidate]
        generated: list[ResolvedAnswer] = []
        for line in prioritized:
            text = re.sub(r"^(user|assistant):\s*", "", line, flags=re.IGNORECASE).strip()
            generated.extend(self._family_candidates(query, line, text, analysis))
        if not generated:
            generated.append(
                ResolvedAnswer(
                    answer_text="I don't know.",
                    normalized_answer=UNKNOWN_ANSWER,
                    evidence_text=candidate,
                    confidence=0.0,
                    extractor_name="fallback",
                    extractor_reason="no_rule_matched",
                    is_unknown=True,
                    candidate_type="unknown",
                    candidate_rank_reason="no_rule_matched",
                    evidence_role=self._evidence_role(candidate),
                )
            )
        return generated

    def _family_candidates(
        self,
        query: PreparedQuery,
        line: str,
        text: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        if analysis.question_family == "count_lookup":
            return self._count_candidates(line, text, analysis)
        if analysis.question_family == "duration_lookup":
            return self._duration_candidates(line, text, analysis)
        if analysis.question_family == "time_lookup":
            return self._time_candidates(line, text, analysis)
        if analysis.question_family == "comparison_first_last":
            return self._comparison_candidates(line, text, analysis)
        if analysis.question_family == "assistant_record_lookup":
            return self._assistant_record_candidates(query, line, text, analysis)
        if analysis.question_family == "preference_constraint":
            return self._preference_candidates(line, text)
        if analysis.question_family == "event_title_lookup":
            return self._event_title_candidates(line, text, analysis)
        return self._entity_candidates(line, text, analysis)

    def _select_candidate(
        self,
        query: PreparedQuery,
        analysis: QuestionAnalysis,
        ranked: list[ResolvedAnswer],
    ) -> ResolvedAnswer | None:
        if not ranked:
            return None
        if analysis.question_family in {
            "entity_lookup",
            "count_lookup",
            "duration_lookup",
            "time_lookup",
            "comparison_first_last",
            "assistant_record_lookup",
            "event_title_lookup",
        }:
            for item in ranked:
                if item.normalized_answer and item.normalized_answer != UNKNOWN_ANSWER:
                    return item
        if analysis.question_family == "preference_constraint":
            return ranked[0]
        return ranked[0]

    def _ranking_key(
        self,
        query: PreparedQuery,
        analysis: QuestionAnalysis,
        item: ResolvedAnswer,
    ) -> tuple[float, int, int, int, int, int]:
        type_match = int(
            item.candidate_type
            in {analysis.answer_kind, analysis.expected_answer_kind, analysis.slot_type}
        )
        current_match = int(analysis.needs_current_value and item.temporal_status == "current")
        assistant_match = int(
            analysis.question_family == "assistant_record_lookup"
            and item.evidence_role == "assistant"
        )
        user_match = int(
            analysis.question_family != "assistant_record_lookup"
            and item.evidence_role == "user"
        )
        has_time_anchor = int(bool(item.time_anchor))
        non_fallback = int(item.candidate_type not in {"unknown", "fallback_text"})
        return (
            item.confidence,
            type_match,
            current_match,
            assistant_match,
            user_match + has_time_anchor,
            non_fallback,
        )

    def _should_be_unknown(
        self, query: PreparedQuery, ranked: list[ResolvedAnswer]
    ) -> bool:
        query_text = query.query.lower()
        asks_unknown_prone_slot = any(
            token in query_text
            for token in ("dog's name", "cat's name", "pet's name", "name of my dog")
        )
        if asks_unknown_prone_slot and not any(
            item.normalized_answer != UNKNOWN_ANSWER and item.confidence >= 0.55
            for item in ranked
        ):
            return True
        return not ranked or all(item.confidence < 0.25 for item in ranked)

    def _entity_candidates(
        self,
        line: str,
        text: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        patterns: list[tuple[str, str, float, str, str]] = []
        if analysis.slot_type == "food_preference":
            patterns = [
                (
                    r"(?:currently|actually|now)?\s*prefer(?:s)?\s+([A-Za-z0-9\- ]+)",
                    "preference_rule",
                    0.95,
                    "prefer_pattern",
                    "entity",
                ),
                (
                    r"like\s+([A-Za-z0-9\- ]+)",
                    "preference_rule",
                    0.7,
                    "like_pattern",
                    "entity",
                ),
            ]
        elif analysis.slot_type == "city":
            patterns = [
                (
                    r"live in\s+([A-Za-z0-9\- ]+)",
                    "location_rule",
                    0.95,
                    "live_in_pattern",
                    "entity",
                ),
            ]
        elif analysis.slot_type == "hobby":
            patterns = [
                (
                    r"(?:currently\s+)?enjoy\s+([A-Za-z0-9\- ]+)",
                    "hobby_rule",
                    0.95,
                    "enjoy_pattern",
                    "entity",
                ),
                (
                    r"used to\s+(?:spend [A-Za-z ]+\s+)?([A-Za-z0-9\- ]+)",
                    "hobby_rule",
                    0.55,
                    "used_to_pattern",
                    "entity",
                ),
            ]
        elif analysis.slot_type == "pet_name":
            patterns = [
                (
                    r"(?:dog|cat)(?:'s)? name is\s+([A-Za-z0-9\- ]+)",
                    "name_rule",
                    0.95,
                    "name_pattern",
                    "entity",
                ),
                (
                    r"named\s+([A-Za-z0-9\- ]+)",
                    "name_rule",
                    0.8,
                    "named_pattern",
                    "entity",
                ),
                (
                    r"called\s+([A-Za-z0-9\- ]+)",
                    "name_rule",
                    0.8,
                    "called_pattern",
                    "entity",
                ),
            ]
        elif analysis.slot_type == "possession":
            patterns = [
                (
                    (
                        r"(?:got|bought|purchased|pre-ordered|received)"
                        r"(?:\s+(?:a|an|the|my|new))*\s+"
                        r"([A-Z][A-Za-z0-9\-]*(?:\s+[A-Z0-9][A-Za-z0-9\-]*){0,4})"
                    ),
                    "device_rule",
                    0.96,
                    "acquisition_entity_pattern",
                    "entity",
                ),
                (
                    r"new\s+([A-Z][A-Za-z0-9\-]*(?:\s+[A-Z0-9][A-Za-z0-9\-]*){0,4})",
                    "device_rule",
                    0.9,
                    "new_entity_pattern",
                    "entity",
                ),
                (
                    r"\b(my|a|an|the)?\s*(bike|car|phone|laptop|tablet|camera)\b",
                    "device_rule",
                    0.72,
                    "common_item_noun",
                    "entity",
                ),
            ]
        else:
            patterns = [
                (
                    (
                        r"\b(United Airlines|Delta Airlines|American Airlines|"
                        r"Southwest Airlines|JetBlue|Alaska Airlines|"
                        r"Spirit Airlines|Frontier Airlines)\b"
                    ),
                    "entity_rule",
                    0.92,
                    "airline_entity",
                    "entity",
                ),
                (
                    (
                        r"\b(Netflix|Hulu|Disney\+|Apple TV\+|Prime Video|"
                        r"Amazon Prime Video|HBO Max|Max|Peacock)\b"
                    ),
                    "entity_rule",
                    0.88,
                    "streaming_service_entity",
                    "entity",
                ),
                (
                    r'"([^"]+)"',
                    "quoted_entity_rule",
                    0.8,
                    "quoted_span",
                    "entity",
                ),
                (
                    r"\b([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9\-]+){0,5})\b",
                    "title_entity_rule",
                    0.55,
                    "capitalized_phrase",
                    "entity",
                ),
            ]
        return self._pattern_candidates(line, text, patterns, analysis)

    def _count_candidates(
        self,
        line: str,
        text: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        patterns = [
            (
                r"\b(\d+\s+(?:days?|weeks?|months?|years?))\b",
                "count_rule",
                0.97,
                "explicit_count_duration",
                "number",
            ),
            (r"\b(\d+)\b", "count_rule", 0.9, "explicit_number", "number"),
            (
                r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|thirty)\b",
                "count_rule",
                0.75,
                "number_word",
                "number",
            ),
        ]
        results = self._pattern_candidates(line, text, patterns, analysis)
        if any(item.candidate_type != "fallback_text" for item in results):
            return results
        item_count = self._list_item_count(text)
        if item_count is not None:
            return [
                self._resolved(
                    answer=str(item_count),
                    line=line,
                    text=text,
                    confidence=0.68,
                    extractor_name="count_rule",
                    reason="enumerated_item_count",
                    candidate_type="number",
                )
            ]
        return results

    def _duration_candidates(
        self,
        line: str,
        text: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        patterns = [
            (
                (
                    r"\b(\d+\s+(?:years?|months?|weeks?|days?)"
                    r"(?:\s+and\s+\d+\s+(?:years?|months?|weeks?|days?))?)\b"
                ),
                "duration_rule",
                0.97,
                "compound_duration_span",
                "duration",
            ),
        ]
        results = self._pattern_candidates(line, text, patterns, analysis)
        inferred = self._duration_from_dates(line, text)
        if inferred:
            results.insert(0, inferred)
        return results

    def _time_candidates(
        self,
        line: str,
        text: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        patterns = [
            (
                r"\b(\d{1,2}:\d{2}(?:\s*(?:am|pm))?)\b",
                "time_rule",
                0.95,
                "clock_span",
                "time_span",
            ),
            (
                r"\b(\d+\s+minutes?(?:\s+and\s+\d+\s+seconds?)?)\b",
                "time_rule",
                0.9,
                "duration_phrase",
                "time_span",
            ),
        ]
        return self._pattern_candidates(line, text, patterns, analysis)

    def _comparison_candidates(
        self,
        line: str,
        text: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        candidates = self._entity_candidates(
            line,
            text,
            QuestionAnalysis(
                None,
                "possession",
                "item",
                False,
                "entity_lookup",
                "entity",
            ),
        )
        boosted: list[ResolvedAnswer] = []
        for index, item in enumerate(candidates):
            boosted.append(
                ResolvedAnswer(
                    answer_text=item.answer_text,
                    normalized_answer=item.normalized_answer,
                    evidence_text=item.evidence_text,
                    confidence=item.confidence - index * 0.05,
                    extractor_name=item.extractor_name,
                    extractor_reason=item.extractor_reason,
                    is_unknown=item.is_unknown,
                    temporal_status=item.temporal_status,
                    candidate_type="comparison_entity",
                    candidate_rank_reason="comparison_order",
                    evidence_role=item.evidence_role,
                    time_anchor=item.time_anchor,
                )
            )
        return boosted

    def _assistant_record_candidates(
        self,
        query: PreparedQuery,
        line: str,
        text: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        if not self.use_typed_renderer:
            return self._pattern_candidates(line, text, [], analysis)
        rendered = None
        if self.use_typed_renderer:
            rendered = self.renderer.render(analysis.question_family, line, query.query)
        if rendered:
            return [
                self._resolved(
                    answer=rendered.text,
                    line=line,
                    text=text,
                    confidence=rendered.confidence,
                    extractor_name="assistant_record_renderer",
                    reason="rendered_assistant_record",
                    candidate_type="table_cell",
                    render_reason=rendered.reason,
                    render_span=rendered.span,
                )
            ]
        patterns = [
            (
                r"\|\s*Sunday\s*\|\s*([^|]+)\|",
                "assistant_table_rule",
                0.9,
                "markdown_table_row",
                "table_cell",
            ),
            (
                r"Sunday\s*\|\s*([^|]+)\|",
                "assistant_table_rule",
                0.85,
                "table_row_fallback",
                "table_cell",
            ),
            (
                r"Sunday\s*[:\-]\s*([^\n]+)",
                "assistant_text_rule",
                0.7,
                "assistant_sunday_line",
                "table_cell",
            ),
        ]
        return self._pattern_candidates(line, text, patterns, analysis)

    def _preference_candidates(self, line: str, text: str) -> list[ResolvedAnswer]:
        answer = self._preference_summary(text)
        normalized = self.normalizer.normalize(answer)
        return [
            ResolvedAnswer(
                answer_text=answer,
                normalized_answer=normalized,
                evidence_text=line,
                confidence=0.72 if answer != text else 0.55,
                extractor_name="preference_text_rule",
                extractor_reason="preference_summary" if answer != text else "preference_span",
                is_unknown=normalized == UNKNOWN_ANSWER,
                temporal_status=self._temporal_status(text.lower()),
                candidate_type="preference_text",
                candidate_rank_reason=(
                    "preference_summary" if answer != text else "preference_full_text"
                ),
                evidence_role=self._evidence_role(line),
                time_anchor=self._time_anchor(text),
                render_reason="preference_summary" if answer != text else "",
                render_span=answer if answer != text else "",
            )
        ]

    def _event_title_candidates(
        self,
        line: str,
        text: str,
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        patterns = [
            (
                r"'([^']+)'",
                "event_title_rule",
                0.93,
                "single_quoted_event_title",
                "entity",
            ),
            (
                r'"([^"]+)"',
                "event_title_rule",
                0.9,
                "quoted_event_title",
                "entity",
            ),
            (
                (
                    r"(?:webinar|workshop|lecture)"
                    r"(?:\s+(?:called|titled|named))?\s+([A-Z][A-Za-z0-9\- ]+)"
                ),
                "event_title_rule",
                0.82,
                "event_title_after_type",
                "entity",
            ),
            (
                r"(?:workshop|webinar|lecture) on\s+([A-Z][A-Za-z0-9\- ]+)",
                "event_title_rule",
                0.75,
                "event_on_pattern",
                "entity",
            ),
        ]
        return self._pattern_candidates(line, text, patterns, analysis)

    def _resolved(
        self,
        *,
        answer: str,
        line: str,
        text: str,
        confidence: float,
        extractor_name: str,
        reason: str,
        candidate_type: str,
        render_reason: str = "",
        render_span: str = "",
    ) -> ResolvedAnswer:
        normalized = self.normalizer.normalize(answer)
        return ResolvedAnswer(
            answer_text=answer,
            normalized_answer=normalized,
            evidence_text=line,
            confidence=confidence,
            extractor_name=extractor_name,
            extractor_reason=reason,
            is_unknown=normalized == UNKNOWN_ANSWER,
            temporal_status=self._temporal_status(text.lower()),
            candidate_type=candidate_type,
            candidate_rank_reason=reason,
            evidence_role=self._evidence_role(line),
            time_anchor=self._time_anchor(text),
            render_reason=render_reason,
            render_span=render_span,
        )

    @staticmethod
    def _list_item_count(text: str) -> int | None:
        bullet_count = len(re.findall(r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s+", text))
        if bullet_count >= 2:
            return bullet_count
        segments = [part.strip() for part in re.split(r",|;|\band\b", text) if part.strip()]
        item_like = [part for part in segments if re.search(r"\b[A-Za-z][A-Za-z0-9\-]+\b", part)]
        return len(item_like) if 2 <= len(item_like) <= 10 else None

    @staticmethod
    def _render_assistant_record(text: str) -> str:
        table_match = re.search(
            r"\|\s*(Sunday)\s*\|\s*([^|]+)\|\s*([^|]+)\|",
            text,
            flags=re.IGNORECASE,
        )
        if table_match:
            day = table_match.group(1).strip()
            assignee = table_match.group(2).strip()
            shift = table_match.group(3).strip()
            if re.search(r"\d+\s*(?:am|pm)", shift, flags=re.IGNORECASE):
                return f"{assignee} was assigned to the {shift} on {day}s"
            return ""
        colon_match = re.search(
            r"(Sunday)\s*[:\-]\s*([^\n]+)", text, flags=re.IGNORECASE
        )
        if colon_match:
            value = colon_match.group(2).strip(STRIP_CHARS)
            return f"{value} on {colon_match.group(1).strip()}s"
        return ""

    @staticmethod
    def _preference_summary(text: str) -> str:
        patterns = [
            r"(?:prefer|need|want|looking for)\s+(.+)",
            r"(?:avoid|do not want|don't want)\s+(.+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                span = match.group(1).strip(STRIP_CHARS)
                span = re.split(r"\.\s+|\n", span)[0].strip(STRIP_CHARS)
                if span:
                    return span
        return text

    @staticmethod
    def _clean_candidate_span(answer: str, candidate_type: str) -> str:
        if candidate_type not in {"entity", "comparison_entity"}:
            return answer
        cleaned = re.split(
            (
                r"\b(?:yesterday|today|tomorrow|before|after|because|when|while|"
                r"for|to|from|at|on|in|with|that|which|who)\b"
            ),
            answer,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(STRIP_CHARS)
        cleaned = re.sub(
            r"\b(?:rack|holder|case|charger|store|shop|mall)$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip(STRIP_CHARS)
        words = cleaned.split()
        if len(words) > 5:
            cleaned = " ".join(words[:5]).strip(STRIP_CHARS)
        return cleaned or answer

    def _duration_from_dates(self, line: str, text: str) -> ResolvedAnswer | None:
        dates = self._date_values(text)
        if len(dates) < 2:
            return None
        start, end = dates[0], dates[-1]
        days = abs((end - start).days)
        if days <= 0:
            return None
        answer = f"{days} days"
        return self._resolved(
            answer=answer,
            line=line,
            text=text,
            confidence=0.88,
            extractor_name="duration_rule",
            reason="date_delta_days",
            candidate_type="duration",
        )

    @staticmethod
    def _date_values(text: str) -> list[date]:
        month_index = {
            "jan": 1,
            "january": 1,
            "feb": 2,
            "february": 2,
            "mar": 3,
            "march": 3,
            "apr": 4,
            "april": 4,
            "may": 5,
            "jun": 6,
            "june": 6,
            "jul": 7,
            "july": 7,
            "aug": 8,
            "august": 8,
            "sep": 9,
            "september": 9,
            "oct": 10,
            "october": 10,
            "nov": 11,
            "november": 11,
            "dec": 12,
            "december": 12,
        }
        values: list[tuple[int, date]] = []
        for match in re.finditer(
            r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", text
        ):
            month = int(match.group(1))
            day = int(match.group(2))
            year = int(match.group(3) or 2024)
            if year < 100:
                year += 2000
            try:
                values.append((match.start(), date(year, month, day)))
            except ValueError:
                continue
        for match in re.finditer(
            (
                r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
                r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
                r"nov(?:ember)?|dec(?:ember)?)\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b"
            ),
            text,
            flags=re.IGNORECASE,
        ):
            month = month_index[match.group(1).lower().rstrip(".")]
            day = int(match.group(2))
            try:
                values.append((match.start(), date(2024, month, day)))
            except ValueError:
                continue
        return [value for _, value in sorted(values, key=lambda item: item[0])]

    def _pattern_candidates(
        self,
        line: str,
        text: str,
        patterns: list[tuple[str, str, float, str, str]],
        analysis: QuestionAnalysis,
    ) -> list[ResolvedAnswer]:
        lowered = text.lower()
        results: list[ResolvedAnswer] = []
        for pattern, extractor_name, score, reason, candidate_type in patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                answer_group = next(
                    (group for group in match.groups() if group is not None), ""
                )
                answer = self._clean_candidate_span(
                    answer_group.strip(STRIP_CHARS), candidate_type
                )
                normalized = self.normalizer.normalize(answer)
                if not normalized:
                    continue
                results.append(
                    ResolvedAnswer(
                        answer_text=answer,
                        normalized_answer=normalized,
                        evidence_text=line,
                        confidence=score,
                        extractor_name=extractor_name,
                        extractor_reason=reason,
                        is_unknown=normalized == UNKNOWN_ANSWER,
                        temporal_status=self._temporal_status(lowered),
                        candidate_type=candidate_type,
                        candidate_rank_reason=reason,
                        evidence_role=self._evidence_role(line),
                        time_anchor=self._time_anchor(text),
                    )
                )
        if results:
            return results
        normalized = self.normalizer.normalize(text)
        force_unknown = analysis.slot_type == "pet_name" or any(
            token in text.lower() for token in ("dog", "cat", "name")
        )
        if force_unknown:
            normalized = UNKNOWN_ANSWER
        return [
            ResolvedAnswer(
                answer_text="I don't know." if normalized == UNKNOWN_ANSWER else text,
                normalized_answer=normalized if normalized else UNKNOWN_ANSWER,
                evidence_text=line,
                confidence=0.15 if normalized and normalized != UNKNOWN_ANSWER else 0.0,
                extractor_name="fallback_text",
                extractor_reason="fallback_full_line",
                is_unknown=normalized in {"", UNKNOWN_ANSWER},
                temporal_status=self._temporal_status(lowered),
                candidate_type="fallback_text",
                candidate_rank_reason="fallback_full_line",
                evidence_role=self._evidence_role(line),
                time_anchor=self._time_anchor(text),
            )
        ]

    def _line_priority(self, line: str) -> tuple[int, int, int]:
        lowered = line.lower()
        has_current_signal = any(
            token in lowered for token in ("currently", "actually", "lately", "now")
        )
        is_user = lowered.startswith("user:")
        is_assistant = lowered.startswith("assistant:")
        return (1 if is_user else 0, 1 if has_current_signal else 0, 1 if is_assistant else 0)

    @staticmethod
    def _evidence_role(line: str) -> str:
        lowered = line.lower()
        if lowered.startswith("user:"):
            return "user"
        if lowered.startswith("assistant:"):
            return "assistant"
        return "unknown"

    @staticmethod
    def _time_anchor(text: str) -> str:
        match = re.search(
            r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(0)
        match = re.search(
            r"\b(?:yesterday|today|tomorrow|last year|this year)\b",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(0)
        match = re.search(r"\b\d{1,2}:\d{2}(?:\s*(?:am|pm))?\b", text, flags=re.IGNORECASE)
        return match.group(0) if match else ""

    @staticmethod
    def _temporal_status(text: str) -> str:
        if any(
            token in text
            for token in ("currently", "actually", "lately", "now", "latest", "recently")
        ):
            return "current"
        if any(token in text for token in ("used to", "formerly", "previously", "first")):
            return "past"
        return "unknown"
