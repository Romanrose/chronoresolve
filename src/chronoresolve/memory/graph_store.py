from __future__ import annotations

from collections import defaultdict

from chronoresolve.schemas import MemoryAtom, MemoryEdge


class GraphStore:
    def __init__(self) -> None:
        self.atoms: dict[str, MemoryAtom] = {}
        self.edges: list[MemoryEdge] = []
        self.by_slot: dict[str, list[MemoryAtom]] = defaultdict(list)

    def add_atom(self, atom: MemoryAtom) -> None:
        self.atoms[atom.atom_id] = atom
        self.by_slot[atom.slot_key].append(atom)

    def add_edge(self, edge: MemoryEdge | None) -> None:
        if edge is not None:
            self.edges.append(edge)

    def get_atoms_by_slot(self, slot_key: str) -> list[MemoryAtom]:
        return list(self.by_slot.get(slot_key, []))

    def get_edges_for(self, atom_id: str) -> list[MemoryEdge]:
        return [edge for edge in self.edges if edge.src == atom_id or edge.dst == atom_id]
