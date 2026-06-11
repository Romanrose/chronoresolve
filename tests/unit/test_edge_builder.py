import pytest

from chronoresolve.memory.edge_builder import build_edge
from chronoresolve.schemas import MemoryAtom


@pytest.mark.unit
def test_edge_builder_marks_supports_for_same_value() -> None:
    old_atom = MemoryAtom("a1", "d1", 0, "user", "user", "city", "Shanghai", slot_key="user.city")
    new_atom = MemoryAtom("a2", "d1", 1, "user", "user", "city", "Shanghai", slot_key="user.city")
    edge = build_edge(old_atom, new_atom)
    assert edge is not None
    assert edge.edge_type == "supports"
