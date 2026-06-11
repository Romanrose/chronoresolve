from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class MemoryAtom:
    atom_id: str
    dialog_id: str
    turn_id: int
    speaker: str
    subject: str
    relation: str
    object: str
    qualifiers: dict[str, Any] = field(default_factory=dict)
    event_time: str | None = None
    write_time: str | None = None
    confidence: float = 1.0
    source_text: str = ""
    slot_key: str = ""


@dataclass(slots=True)
class MemoryEdge:
    src: str
    dst: str
    edge_type: str
    confidence: float
    reason: str


@dataclass(slots=True)
class QueryFrame:
    dialog_id: str
    query_id: str
    text: str
    subject: str | None = None
    relation: str | None = None
    target_time: str | None = None
    condition: dict[str, Any] = field(default_factory=dict)
    ask_current_value: bool = True
    slot_type: str | None = None
    expected_answer_kind: str | None = None
    question_family: str | None = None
    answer_kind: str | None = None


@dataclass(slots=True)
class PreparedQuery:
    dialog_id: str
    query_id: str
    query: str
    answer: str
    evidence: list[str] = field(default_factory=list)
    history_texts: list[str] = field(default_factory=list)
    question_type: str | None = None
    question_date: str | None = None
    haystack_session_ids: list[str] = field(default_factory=list)
    haystack_dates: list[str] = field(default_factory=list)
    haystack_sessions: list[list[dict[str, Any]]] = field(default_factory=list)
    answer_session_ids: list[str] = field(default_factory=list)
