from __future__ import annotations


def make_slot_key(subject: str, relation: str) -> str:
    return f"{subject.strip().lower()}.{relation.strip().lower()}"
