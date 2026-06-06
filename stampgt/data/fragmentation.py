"""Fragmentation utilities for constructing atom-fragment molecular graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from rdkit import Chem

from .molecule_features import FRAGMENT_TYPE_TO_ID


@dataclass(frozen=True)
class Fragment:
    """Fragment descriptor with a type and atom indices."""

    fragment_type: str
    atom_indices: tuple[int, ...]

    @property
    def size(self) -> int:
        """Size."""

        return len(self.atom_indices)


@dataclass(frozen=True)
class FragmentationResult:
    """Fragment graph and atom-fragment membership tensors."""

    fragments: tuple[Fragment, ...]
    fragment_type_ids: torch.Tensor
    fragment_sizes: torch.Tensor
    node_fragment_index: torch.Tensor
    fragment_edge_index: torch.Tensor
    fragment_edge_weight: torch.Tensor


def fragment_molecule(mol: Chem.Mol) -> FragmentationResult:
    """Fragment molecule."""

    num_atoms = mol.GetNumAtoms()
    ring_fragments = _extract_ring_fragments(mol)
    ring_atoms = {atom_idx for fragment in ring_fragments for atom_idx in fragment.atom_indices}
    ring_edge_keys = _extract_ring_edge_keys(mol)
    path_fragments = _extract_path_fragments(mol, ring_atoms, ring_edge_keys)
    articulation_atoms = _find_articulation_points(mol, ring_atoms)
    articulation_fragments = _extract_articulation_fragments(articulation_atoms)

    fragments = _deduplicate_fragments(ring_fragments + path_fragments + articulation_fragments)
    covered_atoms = {atom_idx for fragment in fragments for atom_idx in fragment.atom_indices}
    if covered_atoms != set(range(num_atoms)):
        missing_atoms = sorted(set(range(num_atoms)).difference(covered_atoms))
        raise RuntimeError(
            "Fragmentation failed to cover all atoms, which violates the expected 100% atom coverage."
            f" missing_atoms={missing_atoms}"
        )
    return _build_fragmentation_result(fragments)


def _extract_ring_fragments(mol: Chem.Mol) -> list[Fragment]:
    """Extract ring fragments."""

    return [
        Fragment(fragment_type="ring", atom_indices=tuple(sorted(set(atom_ring))))
        for atom_ring in mol.GetRingInfo().AtomRings()
    ]


def _extract_ring_edge_keys(mol: Chem.Mol) -> set[tuple[int, int]]:
    """Extract ring edge keys."""

    ring_edge_keys: set[tuple[int, int]] = set()
    for bond_ring in mol.GetRingInfo().BondRings():
        for bond_idx in bond_ring:
            bond = mol.GetBondWithIdx(bond_idx)
            ring_edge_keys.add(_edge_key(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    return ring_edge_keys


def _extract_articulation_fragments(articulation_atoms: set[int]) -> list[Fragment]:
    """Extract articulation fragments."""

    return [
        Fragment(fragment_type="articulation", atom_indices=(atom_idx,))
        for atom_idx in sorted(articulation_atoms)
    ]


def _extract_path_fragments(
    mol: Chem.Mol,
    ring_atoms: set[int],
    ring_edge_keys: set[tuple[int, int]],
) -> list[Fragment]:
    """Extract path fragments."""

    all_atoms = {atom.GetIdx() for atom in mol.GetAtoms()}
    remaining_edge_keys = {
        _edge_key(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for bond in mol.GetBonds()
        if _edge_key(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) not in ring_edge_keys
    }
    adjacency = _build_atom_adjacency(mol, all_atoms, remaining_edge_keys)
    path_atoms = {
        atom_idx
        for atom_idx in all_atoms
        if atom_idx not in ring_atoms or adjacency[atom_idx]
    }

    visited_edges: set[tuple[int, int]] = set()
    fragments: list[Fragment] = []

    components = _connected_components(path_atoms, adjacency)
    for component in components:
        if len(component) == 1 and not adjacency[next(iter(component))]:
            atom_idx = next(iter(component))
            fragments.append(Fragment(fragment_type="path", atom_indices=(atom_idx,)))
            continue

        terminals = [
            atom_idx
            for atom_idx in component
            if len(adjacency[atom_idx]) != 2
        ]
        if not terminals:
            terminals = [min(component)]

        for start in terminals:
            for neighbor in adjacency[start]:
                edge_key = _edge_key(start, neighbor)
                if edge_key in visited_edges:
                    continue
                path = _walk_path(start, neighbor, adjacency, visited_edges)
                fragments.append(Fragment(fragment_type="path", atom_indices=tuple(_ordered_unique(path))))

    return fragments


def _build_atom_adjacency(
    mol: Chem.Mol,
    atoms: set[int] | None = None,
    allowed_edges: set[tuple[int, int]] | None = None,
) -> dict[int, list[int]]:
    """Build atom adjacency."""

    if atoms is None:
        atoms = {atom.GetIdx() for atom in mol.GetAtoms()}
    adjacency: dict[int, list[int]] = {atom_idx: [] for atom_idx in atoms}
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        if allowed_edges is not None and _edge_key(begin_idx, end_idx) not in allowed_edges:
            continue
        if begin_idx in atoms and end_idx in atoms:
            adjacency[begin_idx].append(end_idx)
            adjacency[end_idx].append(begin_idx)
    for atom_idx in adjacency:
        adjacency[atom_idx].sort()
    return adjacency


def _find_articulation_points(mol: Chem.Mol, ring_atoms: set[int]) -> set[int]:
    """Find articulation points."""

    return {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetIdx() not in ring_atoms and atom.GetDegree() >= 3
    }


def _connected_components(nodes: Iterable[int], adjacency: dict[int, list[int]]) -> list[set[int]]:
    """Connected components."""

    remaining = set(nodes)
    components: list[set[int]] = []
    while remaining:
        start = remaining.pop()
        component = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    return components


def _walk_path(
    start: int,
    neighbor: int,
    adjacency: dict[int, list[int]],
    visited_edges: set[tuple[int, int]],
) -> list[int]:
    """Walk path."""

    path = [start, neighbor]
    visited_edges.add(_edge_key(start, neighbor))
    previous = start
    current = neighbor

    while len(adjacency[current]) == 2:
        next_nodes = [atom_idx for atom_idx in adjacency[current] if atom_idx != previous]
        if not next_nodes:
            break
        next_atom = next_nodes[0]
        edge_key = _edge_key(current, next_atom)
        if edge_key in visited_edges:
            break
        visited_edges.add(edge_key)
        path.append(next_atom)
        previous, current = current, next_atom

    return path


def _ordered_unique(atom_indices: Iterable[int]) -> list[int]:
    """Ordered unique."""

    seen: set[int] = set()
    ordered: list[int] = []
    for atom_idx in atom_indices:
        if atom_idx not in seen:
            seen.add(atom_idx)
            ordered.append(atom_idx)
    return ordered


def _deduplicate_fragments(fragments: list[Fragment]) -> list[Fragment]:
    """Deduplicate fragments."""

    deduped: list[Fragment] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for fragment in fragments:
        normalized_atoms = tuple(sorted(fragment.atom_indices))
        key = (fragment.fragment_type, normalized_atoms)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(Fragment(fragment.fragment_type, normalized_atoms))
    return deduped


def _build_fragmentation_result(fragments: list[Fragment]) -> FragmentationResult:
    """Build fragmentation result."""

    memberships: list[tuple[int, int]] = []
    fragment_edges: list[tuple[int, int]] = []
    fragment_weights: list[float] = []

    fragment_sets = [set(fragment.atom_indices) for fragment in fragments]
    for fragment_idx, fragment in enumerate(fragments):
        for atom_idx in fragment.atom_indices:
            memberships.append((atom_idx, fragment_idx))

    for source_idx in range(len(fragments)):
        for target_idx in range(source_idx + 1, len(fragments)):
            overlap = fragment_sets[source_idx].intersection(fragment_sets[target_idx])
            if not overlap:
                continue
            weight = float(len(overlap))
            fragment_edges.extend([(source_idx, target_idx), (target_idx, source_idx)])
            fragment_weights.extend([weight, weight])

    node_fragment_index = (
        torch.tensor(memberships, dtype=torch.long).t().contiguous()
        if memberships
        else torch.zeros((2, 0), dtype=torch.long)
    )
    fragment_edge_index = (
        torch.tensor(fragment_edges, dtype=torch.long).t().contiguous()
        if fragment_edges
        else torch.zeros((2, 0), dtype=torch.long)
    )
    fragment_edge_weight = (
        torch.tensor(fragment_weights, dtype=torch.float32)
        if fragment_weights
        else torch.zeros((0,), dtype=torch.float32)
    )
    fragment_type_ids = torch.tensor(
        [FRAGMENT_TYPE_TO_ID[fragment.fragment_type] for fragment in fragments],
        dtype=torch.long,
    )
    fragment_sizes = torch.tensor([fragment.size for fragment in fragments], dtype=torch.float32)

    return FragmentationResult(
        fragments=tuple(fragments),
        fragment_type_ids=fragment_type_ids,
        fragment_sizes=fragment_sizes,
        node_fragment_index=node_fragment_index,
        fragment_edge_index=fragment_edge_index,
        fragment_edge_weight=fragment_edge_weight,
    )


def _edge_key(source_idx: int, target_idx: int) -> tuple[int, int]:
    """Edge key."""

    return (source_idx, target_idx) if source_idx <= target_idx else (target_idx, source_idx)
