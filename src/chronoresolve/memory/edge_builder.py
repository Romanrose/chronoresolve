from __future__ import annotations

from chronoresolve.schemas import MemoryAtom, MemoryEdge


def build_edge(old_atom: MemoryAtom, new_atom: MemoryAtom) -> MemoryEdge | None:
    if old_atom.atom_id == new_atom.atom_id:
        return None
    if old_atom.slot_key != new_atom.slot_key:
        return None
    if old_atom.object == new_atom.object:
        return MemoryEdge(
            old_atom.atom_id,
            new_atom.atom_id,
            "supports",
            0.9,
            "same_fact",
        )
    old_temporal = str(old_atom.qualifiers.get("temporal_status", "unknown"))
    new_temporal = str(new_atom.qualifiers.get("temporal_status", "unknown"))
    if new_temporal == "current" and old_temporal != "current":
        return MemoryEdge(
            old_atom.atom_id,
            new_atom.atom_id,
            "supersedes",
            0.8,
            "current_update",
        )
    if (new_atom.write_time or "") >= (old_atom.write_time or ""):
        return MemoryEdge(
            old_atom.atom_id,
            new_atom.atom_id,
            "supersedes",
            0.7,
            "later_update",
        )
    return MemoryEdge(
        old_atom.atom_id,
        new_atom.atom_id,
        "contradicts",
        0.6,
        "same_slot_diff_value",
    )
