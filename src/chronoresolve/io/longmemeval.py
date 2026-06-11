from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from chronoresolve.schemas import PreparedQuery


class LongMemEvalLoader:
    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path)

    def load(self) -> list[PreparedQuery]:
        payload = json.loads(self.source_path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict) and "queries" in payload:
            return [PreparedQuery(**row) for row in payload["queries"]]
        if isinstance(payload, list):
            return [self._normalize_record(row) for row in payload]
        raise ValueError(f"Unsupported LongMemEval format: {self.source_path}")

    def _normalize_record(self, row: dict[str, Any]) -> PreparedQuery:
        haystack_sessions = row.get("haystack_sessions", [])
        answer_session_ids = [str(item) for item in row.get("answer_session_ids", [])]
        haystack_session_ids = [str(item) for item in row.get("haystack_session_ids", [])]
        history_texts = [self._session_to_text(session) for session in haystack_sessions]
        evidence = self._extract_evidence(
            haystack_sessions=haystack_sessions,
            haystack_session_ids=haystack_session_ids,
            answer_session_ids=answer_session_ids,
        )
        query_id = str(row["question_id"])
        return PreparedQuery(
            dialog_id=query_id,
            query_id=query_id,
            query=str(row["question"]),
            answer=str(row["answer"]),
            evidence=evidence,
            history_texts=history_texts,
            question_type=row.get("question_type"),
            question_date=row.get("question_date"),
            haystack_session_ids=haystack_session_ids,
            haystack_dates=[str(item) for item in row.get("haystack_dates", [])],
            haystack_sessions=haystack_sessions,
            answer_session_ids=answer_session_ids,
        )

    @staticmethod
    def _turns_from_session(session: Any) -> list[dict[str, Any]]:
        if isinstance(session, list):
            return [turn for turn in session if isinstance(turn, dict)]
        if isinstance(session, dict):
            if isinstance(session.get("turns"), list):
                return [turn for turn in session["turns"] if isinstance(turn, dict)]
            if isinstance(session.get("session"), list):
                return [turn for turn in session["session"] if isinstance(turn, dict)]
        return []

    @classmethod
    def _session_to_text(cls, session: Any) -> str:
        turns = cls._turns_from_session(session)
        chunks: list[str] = []
        for turn in turns:
            role = str(turn.get("role", "unknown")).strip()
            content = str(turn.get("content", "")).strip()
            if content:
                chunks.append(f"{role}: {content}")
        return "\n".join(chunks)

    @classmethod
    def _extract_evidence(
        cls,
        haystack_sessions: list[Any],
        haystack_session_ids: list[str],
        answer_session_ids: list[str],
    ) -> list[str]:
        evidence: list[str] = []
        for index, session in enumerate(haystack_sessions):
            session_id = (
                haystack_session_ids[index]
                if index < len(haystack_session_ids)
                else str(index)
            )
            turns = cls._turns_from_session(session)
            marked: list[str] = []
            for turn in turns:
                if turn.get("has_answer"):
                    role = str(turn.get("role", "unknown")).strip()
                    content = str(turn.get("content", "")).strip()
                    if content:
                        marked.append(f"{role}: {content}")
            if marked:
                evidence.extend(marked)
                continue
            if session_id in answer_session_ids:
                text = cls._session_to_text(session)
                if text:
                    evidence.append(text)

        deduped: list[str] = []
        seen: set[str] = set()
        for item in evidence:
            if item not in seen:
                deduped.append(item)
                seen.add(item)
        return deduped