"""Dataset and batching utilities for molecular graph inputs."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from .fragmentation import fragment_molecule
from .molecule_features import atom_to_feature_vector, bond_to_feature_vector


def _compact_spatial_pos_dtype(spatial_pos: torch.Tensor) -> torch.dtype:
    """Compact spatial pos dtype."""

    if spatial_pos.numel() == 0:
        return torch.uint8
    max_value = int(spatial_pos.max().item())
    if max_value > 32767:
        raise ValueError(f"shortest-path distance {max_value} exceeds torch.int16 storage range.")
    return torch.uint8 if max_value <= 255 else torch.int16


def compact_spatial_pos(spatial_pos: torch.Tensor) -> torch.Tensor:
    """Compact spatial pos."""

    return spatial_pos.to(dtype=_compact_spatial_pos_dtype(spatial_pos))


def compute_shortest_path_distance_matrix(
    num_nodes: int,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Compute shortest path distance matrix."""

    num_nodes = int(num_nodes)
    if num_nodes <= 0:
        return torch.zeros((0, 0), dtype=torch.uint8)

    adjacency: list[set[int]] = [set() for _ in range(num_nodes)]
    if edge_index.numel() > 0:
        for source, target in edge_index.t().tolist():
            source_idx = int(source)
            target_idx = int(target)
            if source_idx == target_idx:
                continue
            if 0 <= source_idx < num_nodes and 0 <= target_idx < num_nodes:
                adjacency[source_idx].add(target_idx)
                adjacency[target_idx].add(source_idx)

    unreachable_distance = num_nodes
    distances = torch.full((num_nodes, num_nodes), unreachable_distance, dtype=torch.int32)
    for start_idx in range(num_nodes):
        distances[start_idx, start_idx] = 0
        frontier: deque[int] = deque([start_idx])
        while frontier:
            current_idx = frontier.popleft()
            next_distance = int(distances[start_idx, current_idx].item()) + 1
            for neighbor_idx in adjacency[current_idx]:
                if int(distances[start_idx, neighbor_idx].item()) <= next_distance:
                    continue
                distances[start_idx, neighbor_idx] = next_distance
                frontier.append(neighbor_idx)
    return compact_spatial_pos(distances)


@dataclass
class MoleculeGraphData:
    """Single-molecule atom and fragment graph tensors."""

    smiles: str
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    node_spatial_pos: torch.Tensor | None
    fragment_type_ids: torch.Tensor
    fragment_sizes: torch.Tensor
    node_fragment_index: torch.Tensor
    fragment_edge_index: torch.Tensor
    fragment_edge_weight: torch.Tensor
    fragment_spatial_pos: torch.Tensor | None
    sample_id: int | None = None
    target: torch.Tensor | None = None

    @property
    def num_nodes(self) -> int:
        """Number of atom nodes in this molecule."""

        return int(self.node_features.size(0))

    @property
    def num_fragments(self) -> int:
        """Number of fragment nodes in this molecule."""

        return int(self.fragment_type_ids.size(0))


@dataclass
class MoleculeBatch:
    """Disjoint batch of molecular atom and fragment graphs."""

    smiles: list[str]
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    node_spatial_pos: torch.Tensor | None
    node_batch: torch.Tensor
    fragment_type_ids: torch.Tensor
    fragment_sizes: torch.Tensor
    fragment_batch: torch.Tensor
    node_fragment_index: torch.Tensor
    fragment_edge_index: torch.Tensor
    fragment_edge_weight: torch.Tensor
    fragment_spatial_pos: torch.Tensor | None
    sample_ids: torch.Tensor
    target: torch.Tensor | None
    num_graphs: int
    node_degree_buckets: torch.Tensor | None = None
    fragment_degree_buckets: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "MoleculeBatch":
        """Move all tensor fields to the given device."""

        self.node_features = self.node_features.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_features = self.edge_features.to(device)
        if self.node_spatial_pos is not None:
            self.node_spatial_pos = self.node_spatial_pos.to(device)
        self.node_batch = self.node_batch.to(device)
        self.fragment_type_ids = self.fragment_type_ids.to(device)
        self.fragment_sizes = self.fragment_sizes.to(device)
        self.fragment_batch = self.fragment_batch.to(device)
        self.node_fragment_index = self.node_fragment_index.to(device)
        self.fragment_edge_index = self.fragment_edge_index.to(device)
        self.fragment_edge_weight = self.fragment_edge_weight.to(device)
        if self.fragment_spatial_pos is not None:
            self.fragment_spatial_pos = self.fragment_spatial_pos.to(device)
        if self.node_degree_buckets is not None:
            self.node_degree_buckets = self.node_degree_buckets.to(device)
        if self.fragment_degree_buckets is not None:
            self.fragment_degree_buckets = self.fragment_degree_buckets.to(device)
        self.sample_ids = self.sample_ids.to(device)
        if self.target is not None:
            self.target = self.target.to(device)
        return self


class MoleculeGraphDataset(Dataset[MoleculeGraphData]):
    """CSV-backed molecular graph dataset."""

    def __init__(
        self,
        csv_path: str | Path,
        smiles_column: str | None = None,
        target_columns: list[str] | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)
        self.smiles_column = smiles_column or self._infer_smiles_column(self.df.columns)
        self.target_columns = target_columns or [
            column
            for column in self.df.columns
            if column != self.smiles_column and not column.lower().endswith("id")
        ]

        if max_samples is not None:
            self.df = self.df.iloc[:max_samples].reset_index(drop=True)

        self.graphs: list[MoleculeGraphData] = []
        for _, row in self.df.iterrows():
            smiles = str(row[self.smiles_column]).strip()
            if not smiles:
                continue
            graph = build_molecule_graph(
                smiles=smiles,
                target=self._extract_target(row),
            )
            if graph is not None:
                self.graphs.append(graph)

        if not self.graphs:
            raise RuntimeError(f"No valid molecules were parsed from {self.csv_path}")

        self.node_feature_dim = int(self.graphs[0].node_features.size(1))
        self.edge_feature_dim = int(self.graphs[0].edge_features.size(1))
        self.num_tasks = int(self.graphs[0].target.numel()) if self.graphs[0].target is not None else 0

    def __len__(self) -> int:
        """Len."""

        return len(self.graphs)

    def __getitem__(self, index: int) -> MoleculeGraphData:
        """Getitem."""

        return self.graphs[index]

    def smiles_list(self) -> list[str]:
        """Smiles list."""

        return [graph.smiles for graph in self.graphs]

    def _extract_target(self, row: pd.Series) -> torch.Tensor | None:
        """Extract target."""

        if not self.target_columns:
            return None
        values = []
        for column in self.target_columns:
            value = row[column]
            if pd.isna(value):
                values.append(float("nan"))
            else:
                values.append(float(value))
        return torch.tensor(values, dtype=torch.float32)

    @staticmethod
    def _infer_smiles_column(columns: Iterable[str]) -> str:
        """Infer smiles column."""

        for candidate in columns:
            if candidate.lower() in {"smiles", "smile", "canonical_smiles"}:
                return candidate
        raise KeyError("Unable to infer the SMILES column. Please specify it in the config.")


def build_molecule_graph(
    smiles: str,
    target: torch.Tensor | None = None,
    sample_id: int | None = None,
) -> MoleculeGraphData | None:
    """Build molecule graph."""

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    node_features = torch.stack([atom_to_feature_vector(atom) for atom in mol.GetAtoms()], dim=0)

    directed_edges: list[tuple[int, int]] = []
    directed_edge_features: list[torch.Tensor] = []
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        bond_feature = bond_to_feature_vector(bond)
        directed_edges.extend([(begin_idx, end_idx), (end_idx, begin_idx)])
        directed_edge_features.extend([bond_feature, bond_feature.clone()])

    edge_index = (
        torch.tensor(directed_edges, dtype=torch.long).t().contiguous()
        if directed_edges
        else torch.zeros((2, 0), dtype=torch.long)
    )
    if directed_edge_features:
        edge_features = torch.stack(directed_edge_features, dim=0)
    else:
        edge_feature_dim = bond_to_feature_vector(Chem.MolFromSmiles("CC").GetBondWithIdx(0)).numel()
        edge_features = torch.zeros((0, edge_feature_dim), dtype=torch.float32)

    fragmentation = fragment_molecule(mol)
    node_spatial_pos = compute_shortest_path_distance_matrix(
        num_nodes=int(node_features.size(0)),
        edge_index=edge_index,
    )
    fragment_spatial_pos = compute_shortest_path_distance_matrix(
        num_nodes=int(fragmentation.fragment_type_ids.size(0)),
        edge_index=fragmentation.fragment_edge_index,
    )
    return MoleculeGraphData(
        smiles=smiles,
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        node_spatial_pos=node_spatial_pos,
        fragment_type_ids=fragmentation.fragment_type_ids,
        fragment_sizes=fragmentation.fragment_sizes,
        node_fragment_index=fragmentation.node_fragment_index,
        fragment_edge_index=fragmentation.fragment_edge_index,
        fragment_edge_weight=fragmentation.fragment_edge_weight,
        fragment_spatial_pos=fragment_spatial_pos,
        sample_id=sample_id,
        target=target,
    )


def _compute_node_degree_buckets_from_graph(graph: MoleculeGraphData) -> torch.Tensor:
    """Compute node degree buckets from graph."""

    degree = torch.zeros(graph.num_nodes, dtype=torch.long)
    if graph.edge_index.numel():
        source_index = graph.edge_index[0].to(torch.long)
        degree.index_add_(0, source_index, torch.ones_like(source_index, dtype=torch.long))
    return degree


def _compute_fragment_degree_buckets_from_graph(graph: MoleculeGraphData) -> torch.Tensor:
    """Compute fragment degree buckets from graph."""

    degree = torch.zeros(graph.num_fragments, dtype=torch.long)
    if graph.fragment_edge_index.numel() == 0:
        return degree

    source_index, target_index = graph.fragment_edge_index.to(torch.long)
    valid_mask = (
        (source_index != target_index)
        & (source_index >= 0)
        & (source_index < graph.num_fragments)
        & (target_index >= 0)
        & (target_index < graph.num_fragments)
    )
    if not torch.any(valid_mask):
        return degree

    source_index = source_index[valid_mask]
    target_index = target_index[valid_mask]
    undirected_edges = torch.stack(
        [torch.minimum(source_index, target_index), torch.maximum(source_index, target_index)],
        dim=0,
    )
    undirected_edges = torch.unique(undirected_edges, dim=1)
    increments = torch.ones(undirected_edges.size(1), dtype=torch.long)
    degree.index_add_(0, undirected_edges[0], increments)
    degree.index_add_(0, undirected_edges[1], increments)
    return degree


def collate_graphs(
    graphs: list[MoleculeGraphData],
    *,
    include_node_spatial_pos: bool = True,
    include_fragment_spatial_pos: bool = True,
    include_node_degree_buckets: bool = False,
    include_fragment_degree_buckets: bool = False,
) -> MoleculeBatch:
    """Collate graphs."""

    node_features: list[torch.Tensor] = []
    edge_indices: list[torch.Tensor] = []
    edge_features: list[torch.Tensor] = []
    node_spatial_positions: list[torch.Tensor] = []
    node_batch: list[torch.Tensor] = []
    fragment_type_ids: list[torch.Tensor] = []
    fragment_sizes: list[torch.Tensor] = []
    fragment_batch: list[torch.Tensor] = []
    node_fragment_indices: list[torch.Tensor] = []
    fragment_edge_indices: list[torch.Tensor] = []
    fragment_edge_weights: list[torch.Tensor] = []
    fragment_spatial_positions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    node_degree_buckets: list[torch.Tensor] = []
    fragment_degree_buckets: list[torch.Tensor] = []
    sample_ids: list[int] = []
    smiles: list[str] = []

    node_offset = 0
    fragment_offset = 0

    for graph_index, graph in enumerate(graphs):
        smiles.append(graph.smiles)
        sample_ids.append(int(graph.sample_id) if graph.sample_id is not None else -1)
        node_features.append(graph.node_features)
        edge_features.append(graph.edge_features)
        if include_node_spatial_pos:
            node_spatial_positions.append(graph.node_spatial_pos)
        node_batch.append(torch.full((graph.num_nodes,), graph_index, dtype=torch.long))
        fragment_type_ids.append(graph.fragment_type_ids)
        fragment_sizes.append(graph.fragment_sizes)
        if include_fragment_spatial_pos:
            fragment_spatial_positions.append(graph.fragment_spatial_pos)
        if include_node_degree_buckets:
            node_degree_buckets.append(_compute_node_degree_buckets_from_graph(graph))
        if include_fragment_degree_buckets:
            fragment_degree_buckets.append(_compute_fragment_degree_buckets_from_graph(graph))
        fragment_batch.append(torch.full((graph.num_fragments,), graph_index, dtype=torch.long))

        if graph.edge_index.numel():
            edge_indices.append(graph.edge_index + node_offset)
        if graph.node_fragment_index.numel():
            membership = graph.node_fragment_index.clone()
            membership[0] += node_offset
            membership[1] += fragment_offset
            node_fragment_indices.append(membership)
        if graph.fragment_edge_index.numel():
            fragment_edge_indices.append(graph.fragment_edge_index + fragment_offset)
            fragment_edge_weights.append(graph.fragment_edge_weight)

        if graph.target is not None:
            targets.append(graph.target)

        node_offset += graph.num_nodes
        fragment_offset += graph.num_fragments

    edge_feature_dim = graphs[0].edge_features.size(1)
    max_nodes = max(graph.num_nodes for graph in graphs)
    max_fragments = max(graph.num_fragments for graph in graphs)
    node_spatial_pos: torch.Tensor | None = None
    fragment_spatial_pos: torch.Tensor | None = None
    if include_node_spatial_pos:
        node_spatial_dtype = (
            torch.int16
            if any(
                graph.node_spatial_pos is not None and graph.node_spatial_pos.dtype == torch.int16
                for graph in graphs
            )
            else torch.uint8
        )
        node_spatial_pos = torch.zeros((len(graphs), max_nodes, max_nodes), dtype=node_spatial_dtype)
    if include_fragment_spatial_pos:
        fragment_spatial_dtype = (
            torch.int16
            if any(
                graph.fragment_spatial_pos is not None and graph.fragment_spatial_pos.dtype == torch.int16
                for graph in graphs
            )
            else torch.uint8
        )
        fragment_spatial_pos = torch.zeros((len(graphs), max_fragments, max_fragments), dtype=fragment_spatial_dtype)
    for graph_index, graph in enumerate(graphs):
        node_count = graph.num_nodes
        fragment_count = graph.num_fragments
        if include_node_spatial_pos:
            if graph.node_spatial_pos is None:
                raise ValueError("include_node_spatial_pos=True but graph.node_spatial_pos is None.")
            node_spatial_pos[graph_index, :node_count, :node_count] = graph.node_spatial_pos.to(
                node_spatial_pos.dtype
            )
        if include_fragment_spatial_pos:
            if graph.fragment_spatial_pos is None:
                raise ValueError("include_fragment_spatial_pos=True but graph.fragment_spatial_pos is None.")
            fragment_spatial_pos[graph_index, :fragment_count, :fragment_count] = graph.fragment_spatial_pos.to(
                fragment_spatial_pos.dtype
            )
    target_tensor = torch.stack(targets, dim=0) if targets else None

    return MoleculeBatch(
        smiles=smiles,
        node_features=torch.cat(node_features, dim=0),
        edge_index=(
            torch.cat(edge_indices, dim=1)
            if edge_indices
            else torch.zeros((2, 0), dtype=torch.long)
        ),
        edge_features=(
            torch.cat(edge_features, dim=0)
            if edge_features
            else torch.zeros((0, edge_feature_dim), dtype=torch.float32)
        ),
        node_spatial_pos=node_spatial_pos,
        node_batch=torch.cat(node_batch, dim=0),
        fragment_type_ids=torch.cat(fragment_type_ids, dim=0),
        fragment_sizes=torch.cat(fragment_sizes, dim=0),
        fragment_batch=torch.cat(fragment_batch, dim=0),
        node_fragment_index=(
            torch.cat(node_fragment_indices, dim=1)
            if node_fragment_indices
            else torch.zeros((2, 0), dtype=torch.long)
        ),
        fragment_edge_index=(
            torch.cat(fragment_edge_indices, dim=1)
            if fragment_edge_indices
            else torch.zeros((2, 0), dtype=torch.long)
        ),
        fragment_edge_weight=(
            torch.cat(fragment_edge_weights, dim=0)
            if fragment_edge_weights
            else torch.zeros((0,), dtype=torch.float32)
        ),
        fragment_spatial_pos=fragment_spatial_pos,
        sample_ids=torch.tensor(sample_ids, dtype=torch.long),
        target=target_tensor,
        num_graphs=len(graphs),
        node_degree_buckets=(
            torch.cat(node_degree_buckets, dim=0)
            if node_degree_buckets
            else None
        ),
        fragment_degree_buckets=(
            torch.cat(fragment_degree_buckets, dim=0)
            if fragment_degree_buckets
            else None
        ),
    )
