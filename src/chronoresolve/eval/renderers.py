from __future__ import annotations

import re
from dataclasses import dataclass

STRIP_CHARS = " \t\n\r.?!,;:'\""


@dataclass(slots=True)
class RenderedAnswer:
    text: str
    reason: str
    span: str
    confidence: float


class AssistantRecordRenderer:
    def render(self, evidence: str, query: str = "") -> RenderedAnswer | None:
        text = self._strip_role(evidence)
        table = self._render_markdown_table(text, query)
        if table:
            return table
        key_value = self._render_key_value(text, query)
        if key_value:
            return key_value
        numbered = self._render_numbered_or_bulleted(text, query)
        if numbered:
            return numbered
        return None

    def _render_markdown_table(self, text: str, query: str = "") -> RenderedAnswer | None:
        rows = [row.strip() for row in text.splitlines() if "|" in row]
        if not rows and "|" in text:
            rows = [text]
        parsed_rows = [self._table_cells(row) for row in rows]
        parsed_rows = [cells for cells in parsed_rows if cells]
        headers = self._table_headers(parsed_rows)
        if query and headers:
            data_rows = [cells for cells in parsed_rows if not self._is_separator_row(cells)]
            if data_rows and data_rows[0] == headers:
                data_rows = data_rows[1:]
            query_tokens = self._query_tokens(query)
            best_cells = self._best_table_row(data_rows, query_tokens)
            if best_cells:
                rendered = self._render_table_cells(best_cells, headers, query_tokens)
                if rendered:
                    return rendered
        for row in rows:
            cells = self._table_cells(row)
            if len(cells) < 2:
                continue
            day = next(
                (cell for cell in cells if re.search(r"\bsunday\b", cell, re.I)), ""
            )
            assignee = next(
                (
                    cell
                    for cell in cells
                    if re.search(r"[A-Za-z]", cell) and cell != day
                ),
                "",
            )
            shift = next(
                (cell for cell in cells if re.search(r"\d+\s*(?:am|pm)", cell, re.I)),
                "",
            )
            if day and assignee and shift:
                answer = f"{assignee} was assigned to the {shift} on {day}s"
                return RenderedAnswer(answer, "assistant_markdown_table_relation", row, 0.97)
            if day and assignee and len(cells) == 2:
                answer = f"{assignee} was assigned on {day}s"
                return RenderedAnswer(answer, "assistant_markdown_table_pair", row, 0.85)
        return None

    def _render_key_value(self, text: str, query: str = "") -> RenderedAnswer | None:
        match = re.search(r"\b([A-Z][A-Za-z]+day)\s*[:\-]\s*([^\n]+)", text)
        if match:
            day = match.group(1).strip()
            value = match.group(2).strip(STRIP_CHARS)
            if value:
                return RenderedAnswer(
                    f"{value} on {day}s",
                    "assistant_key_value_relation",
                    match.group(0),
                    0.82,
                )
        if query and len(text) < 180:
            query_match = self._render_query_key_value(text, query)
            if query_match:
                return query_match
        match = re.search(r"([^:\n]{2,40})\s*[:\-]\s*([^\n]{2,120})", text)
        if match and not text.lower().startswith("user:"):
            key = match.group(1).strip(STRIP_CHARS)
            value = match.group(2).strip(STRIP_CHARS)
            if key and value:
                return RenderedAnswer(
                    f"{key}: {value}",
                    "assistant_key_value_pair",
                    match.group(0),
                    0.72,
                )
        return None

    def _render_query_key_value(self, text: str, query: str) -> RenderedAnswer | None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        query_tokens = self._query_tokens(query)
        scored = []
        for line in lines:
            match = re.search(r"([^:\n]{2,60})\s*[:\-]\s*([^\n]{2,160})", line)
            if not match:
                continue
            key = match.group(1).strip(STRIP_CHARS)
            value = match.group(2).strip(STRIP_CHARS)
            if not key or not value or re.search(r"\d\s*(?:am|pm)?\s*-", value, re.I):
                continue
            score = self._token_overlap(f"{key} {value}", query_tokens)
            scored.append((score, key, value, match.group(0)))
        if not scored:
            return None
        score, key, value, span = max(scored, key=lambda item: item[0])
        if score == 0 and len(scored) > 1:
            return None
        answer = f"{key}: {value}"
        return RenderedAnswer(answer, "assistant_key_value_query_match", span, 0.84)

    def _render_structured_relation(self, text: str, query: str = "") -> RenderedAnswer | None:
        query_tokens = self._query_tokens(query)
        relation_patterns = [
            r"([^.;\n:|]{2,60})\s+(?:is|was|has|gets|uses)\s+([^.;\n]{2,120})",
            r"([^.;\n:|]{2,60})\s*[-–—]\s*([^.;\n]{2,120})",
        ]
        candidates: list[tuple[int, str, str, str]] = []
        for pattern in relation_patterns:
            for match in re.finditer(pattern, text):
                subject = match.group(1).strip(STRIP_CHARS)
                value = match.group(2).strip(STRIP_CHARS)
                if not subject or not value:
                    continue
                score = self._token_overlap(f"{subject} {value}", query_tokens)
                candidates.append((score, subject, value, match.group(0)))
        if not candidates:
            return None
        score, subject, value, span = max(candidates, key=lambda item: item[0])
        if score == 0 and len(candidates) > 1:
            return None
        return RenderedAnswer(
            f"{subject}: {value}",
            "assistant_structured_relation",
            span,
            0.76,
        )

    def _render_numbered_or_bulleted(self, text: str, query: str = "") -> RenderedAnswer | None:
        items = re.findall(r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s+([^\n]+)", text)
        if not items:
            return None
        query_tokens = self._query_tokens(query)
        selected = max(
            (item.strip(STRIP_CHARS) for item in items),
            key=lambda item: self._token_overlap(item, query_tokens),
        )
        if not selected:
            return None
        return RenderedAnswer(selected, "assistant_list_query_item", selected, 0.7)

    def _render_table_cells(
        self,
        cells: list[str],
        headers: list[str],
        query_tokens: set[str],
    ) -> RenderedAnswer | None:
        if len(cells) < 2:
            return None
        day = self._find_cell(
            cells,
            r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        )
        time_or_shift = self._find_cell(
            cells,
            r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b|\b(?:shift|slot|rotation)\b",
        )
        matched_entity = self._best_entity_cell(cells, query_tokens, {day, time_or_shift})
        if day and time_or_shift and matched_entity and not headers:
            return RenderedAnswer(
                f"{matched_entity} was assigned to the {time_or_shift} on {day}s",
                "assistant_table_query_relation",
                " | ".join(cells),
                0.98,
            )
        if headers and len(headers) == len(cells):
            pairs = [
                f"{header}: {cell}"
                for header, cell in zip(headers, cells, strict=False)
                if cell
            ]
            if pairs:
                selected_pairs = self._select_relevant_pairs(pairs, query_tokens)
                return RenderedAnswer(
                    "; ".join(selected_pairs),
                    "assistant_table_header_cells",
                    " | ".join(cells),
                    0.86,
                )
        return None

    @staticmethod
    def _table_cells(row: str) -> list[str]:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        return [cell for cell in cells if cell and not set(cell) <= {"-", ":"}]

    @classmethod
    def _table_headers(cls, rows: list[list[str]]) -> list[str]:
        if not rows:
            return []
        first = rows[0]
        if len(rows) > 1 and cls._is_separator_row(rows[1]):
            return first
        header_words = {"name", "person", "day", "date", "time", "shift", "item", "value"}
        if any(cell.strip().lower() in header_words for cell in first):
            return first
        return []

    @staticmethod
    def _is_separator_row(cells: list[str]) -> bool:
        return bool(cells) and all(set(cell.strip()) <= {"-", ":"} for cell in cells)

    @classmethod
    def _best_table_row(cls, rows: list[list[str]], query_tokens: set[str]) -> list[str]:
        if not rows:
            return []
        return max(rows, key=lambda cells: cls._token_overlap(" ".join(cells), query_tokens))

    @staticmethod
    def _find_cell(cells: list[str], pattern: str) -> str:
        return next((cell for cell in cells if re.search(pattern, cell, re.I)), "")

    @classmethod
    def _best_entity_cell(
        cls,
        cells: list[str],
        query_tokens: set[str],
        excluded: set[str],
    ) -> str:
        candidates = [
            cell
            for cell in cells
            if cell not in excluded and re.search(r"[A-Za-z]", cell)
        ]
        if not candidates:
            return ""
        return max(candidates, key=lambda cell: cls._token_overlap(cell, query_tokens))

    @classmethod
    def _select_relevant_pairs(cls, pairs: list[str], query_tokens: set[str]) -> list[str]:
        scored = [(cls._token_overlap(pair, query_tokens), pair) for pair in pairs]
        selected = [pair for score, pair in scored if score > 0]
        if selected:
            return selected[:3]
        return pairs[:3]

    @staticmethod
    def _query_tokens(query: str) -> set[str]:
        stopwords = {
            "what", "which", "who", "when", "where", "was", "were", "the",
            "for", "on", "in", "a", "an", "my", "me", "did", "do", "does",
            "is", "are", "to", "of", "with", "from", "rotation", "schedule",
        }
        return {
            token
            for token in re.findall(r"[a-z0-9]+", query.lower())
            if len(token) > 1 and token not in stopwords
        }

    @staticmethod
    def _token_overlap(text: str, query_tokens: set[str]) -> int:
        if not query_tokens:
            return 0
        text_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        return len(text_tokens & query_tokens)

    @staticmethod
    def _strip_role(evidence: str) -> str:
        return re.sub(r"^(?:user|assistant):\s*", "", evidence.strip(), flags=re.I)


class PreferenceRenderer:
    def render(self, evidence: str) -> RenderedAnswer | None:
        text = self._strip_role(evidence)
        negative = self._negative_preference(text)
        if negative:
            return negative
        comparative = self._comparative_preference(text)
        if comparative:
            return comparative
        constraint = self._constraint_preference(text)
        if constraint:
            return constraint
        action = self._action_preference(text)
        if action:
            return action
        obj = self._object_preference(text)
        if obj:
            return obj
        return None

    def _object_preference(self, text: str) -> RenderedAnswer | None:
        patterns = [
            r"(?:prefer|like|enjoy)\s+([^.;?]+)",
            r"(?:interested in|focus more on)\s+([^.;?]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.I)
            if match:
                span = self._clean_span(match.group(1))
                if span:
                    return RenderedAnswer(
                        f"The user would prefer responses related to {span}",
                        "preference_object",
                        span,
                        0.78,
                    )
        return None

    def _action_preference(self, text: str) -> RenderedAnswer | None:
        match = re.search(r"(?:want|need|looking|trying) to\s+([^.;?]+)", text, flags=re.I)
        if match:
            span = self._clean_span(match.group(1))
            if span:
                return RenderedAnswer(
                    f"The user would prefer help to {span}",
                    "preference_action",
                    span,
                    0.78,
                )
        return None

    def _constraint_preference(self, text: str) -> RenderedAnswer | None:
        constraints = []
        for pattern in [
            r"compatible with\s+([^.;?]+)",
            r"specifically (?:for|tailored to)\s+([^.;?]+)",
            r"skip\s+([^.;?]+)",
            r"advanced settings? for\s+([^.;?]+)",
        ]:
            for match in re.finditer(pattern, text, flags=re.I):
                span = self._clean_span(match.group(1))
                if span:
                    constraints.append(span)
        if constraints:
            joined = "; ".join(dict.fromkeys(constraints))
            return RenderedAnswer(
                f"The user would prefer suggestions constrained by {joined}",
                "preference_constraint",
                joined,
                0.82,
            )
        return None

    def _negative_preference(self, text: str) -> RenderedAnswer | None:
        match = re.search(
            r"(?:avoid|do not want|don't want|not interested in)\s+([^.;?]+)",
            text,
            flags=re.I,
        )
        if match:
            span = self._clean_span(match.group(1))
            if span:
                return RenderedAnswer(
                    f"The user would not prefer {span}",
                    "preference_negative",
                    span,
                    0.8,
                )
        return None

    def _comparative_preference(self, text: str) -> RenderedAnswer | None:
        match = re.search(r"(?:rather|instead of|more than)\s+([^.;?]+)", text, flags=re.I)
        if match:
            span = self._clean_span(match.group(1))
            if span:
                return RenderedAnswer(
                    f"The user would prefer {span} as a comparative constraint",
                    "preference_comparative",
                    span,
                    0.74,
                )
        return None

    @staticmethod
    def _strip_role(evidence: str) -> str:
        return re.sub(r"^(?:user|assistant):\s*", "", evidence.strip(), flags=re.I)

    @staticmethod
    def _clean_span(span: str) -> str:
        span = re.split(r"\.\s+|\n", span, maxsplit=1)[0]
        span = re.sub(r"\s+", " ", span).strip(STRIP_CHARS)
        if len(span.split()) > 18:
            span = " ".join(span.split()[:18]).strip(STRIP_CHARS)
        return span


class TypedAnswerRenderer:
    def __init__(self) -> None:
        self.assistant = AssistantRecordRenderer()
        self.preference = PreferenceRenderer()

    def render(
        self,
        question_family: str,
        evidence: str,
        query: str = "",
    ) -> RenderedAnswer | None:
        if question_family == "assistant_record_lookup":
            return self.assistant.render(evidence, query)
        if question_family == "preference_constraint":
            return self.preference.render(evidence)
        return None
