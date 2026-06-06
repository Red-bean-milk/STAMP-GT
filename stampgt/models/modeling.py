"""Hierarchical atom-fragment encoders, masked pretraining, and property prediction models."""

from __future__ import annotations

import contextlib
import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from stampgt.data.molecule_dataset import MoleculeBatch
from stampgt.models.gin import GNNStack, MLP, build_gnn_layer, segment_mean


@dataclass
class EncoderOutput:
    """Node and fragment states with optional attention maps."""

    node_states: torch.Tensor
    fragment_states: torch.Tensor
    node_attention_maps: list | None = None
    fragment_attention_maps: list | None = None
    cross_attention_maps: list | None = None


class FragmentEncoder(nn.Module):
    """Embed fragment type and size features."""

    def __init__(self, num_fragment_types: int, hidden_dim: int) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError("STAMP-GT fragment encoding requires an even hidden_dim for concatenation.")
        half_dim = hidden_dim // 2
        self.type_embedding = nn.Embedding(num_fragment_types, half_dim)
        self.size_embedding = nn.Embedding(num_fragment_types, half_dim)

    def forward(self, fragment_type_ids: torch.Tensor, fragment_sizes: torch.Tensor) -> torch.Tensor:
        """Run the forward pass."""

        base = self.type_embedding(fragment_type_ids)
        scaled = self.size_embedding(fragment_type_ids) * fragment_sizes.unsqueeze(-1)
        return torch.cat([base, scaled], dim=-1)


def _choose_default_cross_attn_num_heads(hidden_dim: int) -> int:
    """Choose default cross attn num heads."""

    for candidate in (8, 6, 5, 4, 3, 2):
        if hidden_dim % candidate == 0:
            return candidate
    return 1


class MembershipCrossAttention(nn.Module):
    """Cross-attention restricted by atom-fragment membership edges."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int | None = None,
        dropout: float = 0.1,
        ffn_hidden_dim: int | None = None,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads or _choose_default_cross_attn_num_heads(hidden_dim)
        if hidden_dim % self.num_heads != 0:
            raise ValueError(
                "Node-fragment cross-attention requires hidden_dim "
                f"({hidden_dim}) to be divisible by cross_attn_num_heads ({self.num_heads})."
            )

        ffn_hidden_dim = ffn_hidden_dim or hidden_dim * 2
        norm_factory = nn.LayerNorm if use_layernorm else nn.Identity
        self.query_norm = norm_factory(hidden_dim)
        self.key_value_norm = norm_factory(hidden_dim)
        self.ffn_norm = norm_factory(hidden_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Large molecular batches can contain tens of thousands of active query
        # groups. Chunking avoids launching an oversized SDPA kernel on V100-class
        # GPUs while preserving the exact membership-restricted attention scope.
        self.attention_chunk_size = 4096
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden_dim, hidden_dim),
        )

    def forward(
        self,
        query_states: torch.Tensor,
        key_value_states: torch.Tensor,
        membership_query_indices: torch.Tensor,
        membership_key_value_indices: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Run the forward pass."""

        num_queries = int(query_states.size(0))
        if (
            num_queries == 0
            or key_value_states.size(0) == 0
            or membership_query_indices.numel() == 0
        ):
            return query_states, []

        counts = torch.bincount(membership_query_indices, minlength=num_queries)
        active_queries = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
        if active_queries.numel() == 0:
            return query_states, []

        sorted_order = torch.argsort(membership_query_indices)
        sorted_keys = membership_key_value_indices[sorted_order]
        active_counts = counts[active_queries]
        max_keys = int(active_counts.max().item())
        num_active_queries = int(active_queries.numel())

        group_ids = torch.repeat_interleave(
            torch.arange(num_active_queries, device=query_states.device),
            active_counts,
        )
        starts = torch.cumsum(active_counts, dim=0) - active_counts
        local_positions = (
            torch.arange(sorted_order.numel(), device=query_states.device)
            - torch.repeat_interleave(starts, active_counts)
        )

        dense_key_values = key_value_states.new_zeros(
            (num_active_queries, max_keys, key_value_states.size(-1))
        )
        dense_key_values[group_ids, local_positions] = key_value_states[sorted_keys]
        padding_positions = torch.arange(max_keys, device=query_states.device).unsqueeze(0)
        key_padding_mask = padding_positions >= active_counts.unsqueeze(1)

        query_inputs = self.query_norm(query_states[active_queries]).unsqueeze(1)
        key_value_inputs = self.key_value_norm(dense_key_values)
        attention_outputs, attention_weights = self._attention_in_chunks(
            query_inputs=query_inputs,
            key_value_inputs=key_value_inputs,
            key_padding_mask=key_padding_mask,
            return_attention=return_attention,
        )

        updated_active = query_states[active_queries] + self.dropout(attention_outputs.squeeze(1))
        updated_active = updated_active + self.dropout(self.ffn(self.ffn_norm(updated_active)))
        updated_query_states = query_states.clone()
        updated_query_states[active_queries] = updated_active

        attention_records: list[dict[str, Any]] = []
        if return_attention:
            attention_records = self._format_attention_records(
                active_queries=active_queries,
                active_counts=active_counts,
                sorted_keys=sorted_keys,
                attention_weights=attention_weights,
            )
        return updated_query_states, attention_records

    def _attention_in_chunks(
        self,
        *,
        query_inputs: torch.Tensor,
        key_value_inputs: torch.Tensor,
        key_padding_mask: torch.Tensor,
        return_attention: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run MultiheadAttention in query chunks to keep CUDA kernels bounded."""

        num_queries = int(query_inputs.size(0))
        if num_queries <= self.attention_chunk_size:
            return self._run_attention(
                query_inputs=query_inputs,
                key_value_inputs=key_value_inputs,
                key_padding_mask=key_padding_mask,
                need_weights=return_attention,
            )

        output_chunks: list[torch.Tensor] = []
        weight_chunks: list[torch.Tensor] = []
        for start in range(0, num_queries, self.attention_chunk_size):
            end = min(start + self.attention_chunk_size, num_queries)
            output_chunk, weight_chunk = self._run_attention(
                query_inputs=query_inputs[start:end],
                key_value_inputs=key_value_inputs[start:end],
                key_padding_mask=key_padding_mask[start:end],
                need_weights=return_attention,
            )
            output_chunks.append(output_chunk)
            if return_attention and weight_chunk is not None:
                weight_chunks.append(weight_chunk)

        outputs = torch.cat(output_chunks, dim=0)
        weights = torch.cat(weight_chunks, dim=0) if weight_chunks else None
        return outputs, weights

    def _run_attention(
        self,
        *,
        query_inputs: torch.Tensor,
        key_value_inputs: torch.Tensor,
        key_padding_mask: torch.Tensor,
        need_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run attention through the conservative math backend for GPU stability."""

        if query_inputs.is_cuda and hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                return self.attention(
                    query_inputs,
                    key_value_inputs,
                    key_value_inputs,
                    key_padding_mask=key_padding_mask,
                    need_weights=need_weights,
                    average_attn_weights=False,
                )
        with contextlib.nullcontext():
            return self.attention(
                query_inputs,
                key_value_inputs,
                key_value_inputs,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                average_attn_weights=False,
            )

    @staticmethod
    def _format_attention_records(
        *,
        active_queries: torch.Tensor,
        active_counts: torch.Tensor,
        sorted_keys: torch.Tensor,
        attention_weights: torch.Tensor,
    ) -> list[dict[str, Any]]:
        """Format attention records."""

        records: list[dict[str, Any]] = []
        active_queries_cpu = active_queries.detach().cpu()
        active_counts_cpu = active_counts.detach().cpu()
        sorted_keys_cpu = sorted_keys.detach().cpu()
        attention_weights_cpu = attention_weights.detach().cpu()
        offset = 0
        for row_index, key_count in enumerate(active_counts_cpu.tolist()):
            next_offset = offset + int(key_count)
            records.append(
                {
                    "query_index": int(active_queries_cpu[row_index].item()),
                    "key_indices": sorted_keys_cpu[offset:next_offset].clone(),
                    "weights": attention_weights_cpu[row_index, :, 0, :key_count].clone(),
                }
            )
            offset = next_offset
        return records


class BidirectionalNodeFragmentCrossAttention(nn.Module):
    """Bidirectional atom-fragment cross-attention module."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int | None = None,
        dropout: float = 0.1,
        ffn_hidden_dim: int | None = None,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.node_to_fragment_attention = MembershipCrossAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            ffn_hidden_dim=ffn_hidden_dim,
            use_layernorm=use_layernorm,
        )
        self.fragment_to_node_attention = MembershipCrossAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            ffn_hidden_dim=ffn_hidden_dim,
            use_layernorm=use_layernorm,
        )

    def node_to_fragment(
        self,
        *,
        node_states: torch.Tensor,
        fragment_states: torch.Tensor,
        node_fragment_index: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Node to fragment."""

        node_indices = node_fragment_index[0]
        fragment_indices = node_fragment_index[1]
        return self.node_to_fragment_attention(
            query_states=fragment_states,
            key_value_states=node_states,
            membership_query_indices=fragment_indices,
            membership_key_value_indices=node_indices,
            return_attention=return_attention,
        )

    def fragment_to_node(
        self,
        *,
        node_states: torch.Tensor,
        fragment_states: torch.Tensor,
        node_fragment_index: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Fragment to node."""

        node_indices = node_fragment_index[0]
        fragment_indices = node_fragment_index[1]
        return self.fragment_to_node_attention(
            query_states=node_states,
            key_value_states=fragment_states,
            membership_query_indices=node_indices,
            membership_key_value_indices=fragment_indices,
            return_attention=return_attention,
        )


class NodeFragmentInteractionBlock(nn.Module):
    """Exchange information between atom and fragment representations."""

    def __init__(
        self,
        hidden_dim: int,
        fragment_gnn_layers: int,
        fragment_gnn_type: str,
        fragment_num_heads: int | None = None,
        fragment_ffn_hidden_dim: int | None = None,
        fragment_dropout: float = 0.1,
        fragment_attention_bias: str = "none",
        fragment_spatial_bias_enabled: bool = False,
        fragment_max_shortest_path_distance: int = 4,
        interaction_type: str = "pooling_mlp",
        cross_attn_num_heads: int | None = None,
        cross_attn_dropout: float | None = None,
        cross_attn_ffn_hidden_dim: int | None = None,
        cross_attn_use_layernorm: bool = True,
        cross_attn_directions: str = "both",
    ) -> None:
        super().__init__()
        self.interaction_type = interaction_type.lower()
        if self.interaction_type not in {"pooling_mlp", "cross_attention"}:
            raise ValueError(
                "Unsupported node-fragment interaction_type: "
                f"{interaction_type}. Expected 'pooling_mlp' or 'cross_attention'."
            )
        self.cross_attn_directions = cross_attn_directions.lower()
        if self.cross_attn_directions not in {"both", "node_to_fragment", "fragment_to_node"}:
            raise ValueError(
                "Unsupported cross_attn_directions: "
                f"{cross_attn_directions}. Expected 'both', 'node_to_fragment', or 'fragment_to_node'."
            )
        self.use_cross_node_to_fragment = self.interaction_type == "cross_attention" and (
            self.cross_attn_directions in {"both", "node_to_fragment"}
        )
        self.use_cross_fragment_to_node = self.interaction_type == "cross_attention" and (
            self.cross_attn_directions in {"both", "fragment_to_node"}
        )
        if not self.use_cross_node_to_fragment:
            self.node_to_fragment = MLP(hidden_dim * 2, [hidden_dim], hidden_dim)
        self.fragment_message_passing = GNNStack(
            fragment_gnn_type,
            hidden_dim,
            fragment_gnn_layers,
            num_heads=fragment_num_heads,
            ffn_hidden_dim=fragment_ffn_hidden_dim,
            dropout=fragment_dropout,
            attention_bias=fragment_attention_bias,
            spatial_bias_enabled=fragment_spatial_bias_enabled,
            max_shortest_path_distance=fragment_max_shortest_path_distance,
        )
        if not self.use_cross_fragment_to_node:
            self.fragment_to_node = MLP(hidden_dim * 2, [hidden_dim], hidden_dim)
        self.cross_attention: BidirectionalNodeFragmentCrossAttention | None = None
        if self.interaction_type == "cross_attention":
            self.cross_attention = BidirectionalNodeFragmentCrossAttention(
                hidden_dim=hidden_dim,
                num_heads=cross_attn_num_heads or fragment_num_heads,
                dropout=fragment_dropout if cross_attn_dropout is None else float(cross_attn_dropout),
                ffn_hidden_dim=cross_attn_ffn_hidden_dim,
                use_layernorm=cross_attn_use_layernorm,
            )

    def forward(
        self,
        node_states: torch.Tensor,
        fragment_states: torch.Tensor,
        node_fragment_index: torch.Tensor,
        fragment_edge_index: torch.Tensor,
        fragment_batch: torch.Tensor | None = None,
        fragment_spatial_pos: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list, dict[str, Any]]:
        """Run the forward pass."""

        if fragment_states.size(0) == 0:
            if return_attention:
                return node_states, fragment_states, [], {}
            return node_states, fragment_states
        self._validate_node_fragment_index(
            node_fragment_index=node_fragment_index,
            num_nodes=node_states.size(0),
            num_fragments=fragment_states.size(0),
        )

        cross_attention_records: dict[str, Any] = {}
        if self.use_cross_node_to_fragment:
            assert self.cross_attention is not None
            fragment_states, node_to_fragment_attention = self.cross_attention.node_to_fragment(
                node_states=node_states,
                fragment_states=fragment_states,
                node_fragment_index=node_fragment_index,
                return_attention=return_attention,
            )
            if return_attention:
                cross_attention_records["node_to_fragment"] = node_to_fragment_attention
        else:
            fragment_states = self._pool_nodes_into_fragments(
                node_states=node_states,
                fragment_states=fragment_states,
                node_fragment_index=node_fragment_index,
            )

        fragment_output = self.fragment_message_passing(
            fragment_states,
            fragment_edge_index,
            batch_index=fragment_batch,
            spatial_pos=fragment_spatial_pos,
            return_attention=return_attention,
        )
        fragment_attention = None
        if return_attention:
            fragment_states, fragment_attention = fragment_output
        else:
            fragment_states = fragment_output

        if self.use_cross_fragment_to_node:
            assert self.cross_attention is not None
            node_states, fragment_to_node_attention = self.cross_attention.fragment_to_node(
                node_states=node_states,
                fragment_states=fragment_states,
                node_fragment_index=node_fragment_index,
                return_attention=return_attention,
            )
            if return_attention:
                cross_attention_records["fragment_to_node"] = fragment_to_node_attention
        else:
            node_states = self._pool_fragments_into_nodes(
                node_states=node_states,
                fragment_states=fragment_states,
                node_fragment_index=node_fragment_index,
            )
        if return_attention:
            return node_states, fragment_states, fragment_attention, cross_attention_records
        return node_states, fragment_states

    def _pool_nodes_into_fragments(
        self,
        *,
        node_states: torch.Tensor,
        fragment_states: torch.Tensor,
        node_fragment_index: torch.Tensor,
    ) -> torch.Tensor:
        """Pool nodes into fragments."""

        pooled_nodes = pool_nodes_to_fragments(node_states, node_fragment_index, fragment_states.size(0))
        fragment_inputs = torch.cat([fragment_states, pooled_nodes], dim=-1)
        return self.node_to_fragment(fragment_inputs)

    def _pool_fragments_into_nodes(
        self,
        *,
        node_states: torch.Tensor,
        fragment_states: torch.Tensor,
        node_fragment_index: torch.Tensor,
    ) -> torch.Tensor:
        """Pool fragments into nodes."""

        pooled_fragments = pool_fragments_to_nodes(fragment_states, node_fragment_index, node_states.size(0))
        node_inputs = torch.cat([node_states, pooled_fragments], dim=-1)
        return self.fragment_to_node(node_inputs)

    @staticmethod
    def _validate_node_fragment_index(
        *,
        node_fragment_index: torch.Tensor,
        num_nodes: int,
        num_fragments: int,
    ) -> None:
        """Validate node fragment index."""

        if node_fragment_index.dim() != 2 or node_fragment_index.size(0) != 2:
            raise ValueError(
                "node_fragment_index must have shape [2, num_memberships], "
                f"got {tuple(node_fragment_index.shape)}."
            )
        if node_fragment_index.numel() == 0:
            return
        node_indices = node_fragment_index[0]
        fragment_indices = node_fragment_index[1]
        if int(node_indices.min().item()) < 0 or int(node_indices.max().item()) >= int(num_nodes):
            raise ValueError("node_fragment_index contains node indices outside the current batch.")
        if int(fragment_indices.min().item()) < 0 or int(fragment_indices.max().item()) >= int(num_fragments):
            raise ValueError("node_fragment_index contains fragment indices outside the current batch.")


class HierarchicalMolecularEncoder(nn.Module):
    """Atom-fragment encoder with optional structural encodings."""

    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int,
        num_layers: int,
        fragment_insert_layers: list[int],
        fragment_gnn_layers: int,
        edge_feature_dim: int,
        backbone_gnn_type: str,
        fragment_gnn_type: str,
        backbone_num_heads: int | None = None,
        backbone_ffn_dim: int | None = None,
        backbone_dropout: float = 0.1,
        backbone_attention_bias: str = "edge",
        node_degree_encoding_enabled: bool = False,
        node_degree_max_bucket: int = 16,
        fragment_degree_encoding_enabled: bool = False,
        fragment_degree_max_bucket: int = 8,
        spatial_pos_encoding_enabled: bool = False,
        max_shortest_path_distance: int = 8,
        fragment_spatial_pos_encoding_enabled: bool = False,
        fragment_max_shortest_path_distance: int = 4,
        atom_only_enabled: bool = False,
        interaction_type: str = "pooling_mlp",
        cross_attn_num_heads: int | None = None,
        cross_attn_dropout: float = 0.1,
        cross_attn_ffn_hidden_dim: int | None = None,
        cross_attn_use_layernorm: bool = True,
        cross_attn_directions: str = "both",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.fragment_insert_layers = sorted(fragment_insert_layers)
        self.backbone_gnn_type = backbone_gnn_type.lower()
        self.atom_only_enabled = bool(atom_only_enabled)
        if self.atom_only_enabled:
            if self.backbone_gnn_type not in {"graph_transformer", "graph-transformer", "gt"}:
                raise ValueError("atom_only_enabled=true requires backbone_gnn_type=graph_transformer/gt.")
            if bool(fragment_degree_encoding_enabled) or bool(fragment_spatial_pos_encoding_enabled):
                raise ValueError("atom_only_enabled=true requires fragment structural encodings to be disabled.")
            if str(interaction_type).lower() == "cross_attention":
                raise ValueError("atom_only_enabled=true must not use node-fragment cross_attention.")
        self.backbone_num_heads = backbone_num_heads
        self.backbone_ffn_dim = backbone_ffn_dim
        self.backbone_dropout = backbone_dropout
        self.backbone_attention_bias = backbone_attention_bias
        self.interaction_type = interaction_type
        self.cross_attn_num_heads = cross_attn_num_heads
        self.cross_attn_dropout = cross_attn_dropout
        self.cross_attn_ffn_hidden_dim = cross_attn_ffn_hidden_dim
        self.cross_attn_use_layernorm = cross_attn_use_layernorm
        self.cross_attn_directions = cross_attn_directions
        self.node_degree_encoding_enabled = bool(node_degree_encoding_enabled)
        self.node_degree_max_bucket = int(node_degree_max_bucket)
        self.fragment_degree_encoding_enabled = bool(fragment_degree_encoding_enabled)
        self.fragment_degree_max_bucket = int(fragment_degree_max_bucket)
        self.spatial_pos_encoding_enabled = bool(spatial_pos_encoding_enabled)
        self.max_shortest_path_distance = int(max_shortest_path_distance)
        self.fragment_spatial_pos_encoding_enabled = bool(fragment_spatial_pos_encoding_enabled)
        self.fragment_max_shortest_path_distance = int(fragment_max_shortest_path_distance)
        self.node_projection = nn.Linear(node_feature_dim, hidden_dim)
        self.node_degree_embedding: nn.Embedding | None = None
        if self.node_degree_encoding_enabled:
            self.node_degree_embedding = nn.Embedding(self.node_degree_max_bucket + 1, hidden_dim)
        self.fragment_degree_embedding: nn.Embedding | None = None
        if self.fragment_degree_encoding_enabled and not self.atom_only_enabled:
            self.fragment_degree_embedding = nn.Embedding(self.fragment_degree_max_bucket + 1, hidden_dim)
        self.node_mask_token = nn.Parameter(torch.zeros(1, hidden_dim))
        if not self.atom_only_enabled:
            self.fragment_mask_token = nn.Parameter(torch.zeros(1, hidden_dim))
            self.fragment_encoder = FragmentEncoder(num_fragment_types=3, hidden_dim=hidden_dim)
        self.node_layers = nn.ModuleList(
            [
                build_gnn_layer(
                    gnn_type=self.backbone_gnn_type,
                    hidden_dim=hidden_dim,
                    edge_feature_dim=(
                        edge_feature_dim
                        if self.backbone_gnn_type in {"gine", "graph_transformer", "graph-transformer", "gt"}
                        else None
                    ),
                    num_heads=self.backbone_num_heads,
                    ffn_hidden_dim=self.backbone_ffn_dim,
                    dropout=self.backbone_dropout,
                    attention_bias=self.backbone_attention_bias,
                    spatial_bias_enabled=self.spatial_pos_encoding_enabled,
                    max_shortest_path_distance=self.max_shortest_path_distance,
                )
                for _ in range(num_layers)
            ]
        )
        self.fragment_blocks = nn.ModuleDict()
        if not self.atom_only_enabled:
            self.fragment_blocks = nn.ModuleDict(
                {
                    str(layer_index): NodeFragmentInteractionBlock(
                        hidden_dim=hidden_dim,
                        fragment_gnn_layers=fragment_gnn_layers,
                        fragment_gnn_type=fragment_gnn_type,
                        fragment_num_heads=backbone_num_heads,
                        fragment_ffn_hidden_dim=backbone_ffn_dim,
                        fragment_dropout=backbone_dropout,
                        fragment_attention_bias="none",
                        fragment_spatial_bias_enabled=self.fragment_spatial_pos_encoding_enabled,
                        fragment_max_shortest_path_distance=self.fragment_max_shortest_path_distance,
                        interaction_type=interaction_type,
                        cross_attn_num_heads=cross_attn_num_heads,
                        cross_attn_dropout=cross_attn_dropout,
                        cross_attn_ffn_hidden_dim=cross_attn_ffn_hidden_dim,
                        cross_attn_use_layernorm=cross_attn_use_layernorm,
                        cross_attn_directions=cross_attn_directions,
                    )
                    for layer_index in self.fragment_insert_layers
                }
            )
        nn.init.normal_(self.node_mask_token, mean=0.0, std=0.02)
        if not self.atom_only_enabled:
            nn.init.normal_(self.fragment_mask_token, mean=0.0, std=0.02)
        if self.node_degree_embedding is not None:
            nn.init.normal_(self.node_degree_embedding.weight, mean=0.0, std=0.02)
        if self.fragment_degree_embedding is not None:
            nn.init.normal_(self.fragment_degree_embedding.weight, mean=0.0, std=0.02)

    def _compute_node_degree_buckets(self, batch: MoleculeBatch) -> torch.Tensor:
        """Compute node degree buckets."""

        num_nodes = int(batch.node_features.size(0))
        degree = torch.zeros(num_nodes, dtype=torch.long, device=batch.node_features.device)
        if batch.edge_index.numel() == 0:
            return degree
        source_index = batch.edge_index[0]
        degree.index_add_(
            0,
            source_index,
            torch.ones_like(source_index, dtype=torch.long),
        )
        return degree.clamp_max(self.node_degree_max_bucket)

    def _compute_fragment_degree_buckets(self, batch: MoleculeBatch) -> torch.Tensor:
        """Compute fragment degree buckets."""

        num_fragments = int(batch.fragment_type_ids.size(0))
        degree = torch.zeros(num_fragments, dtype=torch.long, device=batch.fragment_type_ids.device)
        if batch.fragment_edge_index.numel() == 0:
            return degree

        source_index, target_index = batch.fragment_edge_index
        valid_mask = (
            (source_index != target_index)
            & (source_index >= 0)
            & (source_index < num_fragments)
            & (target_index >= 0)
            & (target_index < num_fragments)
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
        increments = torch.ones(undirected_edges.size(1), dtype=torch.long, device=degree.device)
        degree.index_add_(0, undirected_edges[0], increments)
        degree.index_add_(0, undirected_edges[1], increments)
        return degree.clamp_max(self.fragment_degree_max_bucket)

    def forward(
        self,
        batch: MoleculeBatch,
        node_mask: torch.Tensor | None = None,
        fragment_mask: torch.Tensor | None = None,
        active_layers: int | None = None,
        return_attention: bool = False,
    ) -> EncoderOutput:
        """Run the forward pass."""

        active_layers = active_layers or self.num_layers
        node_states = self.node_projection(batch.node_features)
        if self.node_degree_embedding is not None:
            node_degree_buckets = getattr(batch, "node_degree_buckets", None)
            if node_degree_buckets is None:
                node_degree_buckets = self._compute_node_degree_buckets(batch)
            else:
                node_degree_buckets = node_degree_buckets.clamp_max(self.node_degree_max_bucket)
            node_states = node_states + self.node_degree_embedding(node_degree_buckets)
        if node_mask is not None and node_mask.any():
            node_states = torch.where(
                node_mask.unsqueeze(-1),
                self.node_mask_token.expand(node_states.size(0), -1),
                node_states,
            )
        if self.atom_only_enabled:
            node_attention_maps: list | None = [] if return_attention else None
            for layer_index in range(1, active_layers + 1):
                layer_output = self.node_layers[layer_index - 1](
                    node_states,
                    batch.edge_index,
                    edge_features=batch.edge_features,
                    batch_index=batch.node_batch,
                    spatial_pos=batch.node_spatial_pos if self.spatial_pos_encoding_enabled else None,
                    return_attention=return_attention,
                )
                if return_attention:
                    node_states, layer_attention = layer_output
                    node_attention_maps.append(layer_attention)
                else:
                    node_states = layer_output
            return EncoderOutput(
                node_states=node_states,
                fragment_states=node_states.new_zeros((0, node_states.size(-1))),
                node_attention_maps=node_attention_maps,
                fragment_attention_maps=[] if return_attention else None,
                cross_attention_maps=[] if return_attention else None,
            )

        fragment_states = self.fragment_encoder(batch.fragment_type_ids, batch.fragment_sizes)
        if self.fragment_degree_embedding is not None:
            fragment_degree_buckets = getattr(batch, "fragment_degree_buckets", None)
            if fragment_degree_buckets is None:
                fragment_degree_buckets = self._compute_fragment_degree_buckets(batch)
            else:
                fragment_degree_buckets = fragment_degree_buckets.clamp_max(self.fragment_degree_max_bucket)
            fragment_states = fragment_states + self.fragment_degree_embedding(fragment_degree_buckets)
        if fragment_mask is not None and fragment_mask.any():
            fragment_states = torch.where(
                fragment_mask.unsqueeze(-1),
                self.fragment_mask_token.expand(fragment_states.size(0), -1),
                fragment_states,
            )

        node_attention_maps: list | None = [] if return_attention else None
        fragment_attention_maps: list | None = [] if return_attention else None
        cross_attention_maps: list | None = [] if return_attention else None
        for layer_index in range(1, active_layers + 1):
            layer_output = self.node_layers[layer_index - 1](
                node_states,
                batch.edge_index,
                edge_features=batch.edge_features,
                batch_index=batch.node_batch,
                spatial_pos=batch.node_spatial_pos if self.spatial_pos_encoding_enabled else None,
                return_attention=return_attention,
            )
            if return_attention:
                node_states, layer_attention = layer_output
                node_attention_maps.append(layer_attention)
            else:
                node_states = layer_output
            if layer_index in self.fragment_insert_layers:
                fragment_block = self.fragment_blocks[str(layer_index)]
                fragment_output = fragment_block(
                    node_states=node_states,
                    fragment_states=fragment_states,
                    node_fragment_index=batch.node_fragment_index,
                    fragment_edge_index=batch.fragment_edge_index,
                    fragment_batch=batch.fragment_batch,
                    fragment_spatial_pos=(
                        batch.fragment_spatial_pos
                        if self.fragment_spatial_pos_encoding_enabled
                        else None
                    ),
                    return_attention=return_attention,
                )
                if return_attention:
                    node_states, fragment_states, fragment_layer_attention, cross_layer_attention = fragment_output
                    fragment_attention_maps.append(fragment_layer_attention)
                    cross_attention_maps.append(cross_layer_attention)
                else:
                    node_states, fragment_states = fragment_output

        return EncoderOutput(
            node_states=node_states,
            fragment_states=fragment_states,
            node_attention_maps=node_attention_maps,
            fragment_attention_maps=fragment_attention_maps,
            cross_attention_maps=cross_attention_maps,
        )


class MaskedHierarchicalPretrainer(nn.Module):
    """Masked representation pretraining model with an EMA target encoder."""

    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int,
        context_layers: int,
        target_layers: int,
        fragment_insert_layers: list[int],
        fragment_gnn_layers: int,
        predictor_gnn_layers: int,
        projector_hidden_dims: list[int],
        alpha: float,
        node_mask_ratio: float,
        fragment_mask_ratio: float,
        ema_momentum: float,
        edge_feature_dim: int,
        backbone_gnn_type: str,
        fragment_gnn_type: str,
        predictor_gnn_type: str,
        representation_loss_type: str,
        node_loss_normalize: bool = False,
        fragment_loss_normalize: bool = False,
        loss_normalize_eps: float = 1e-12,
        node_scale_loss_enabled: bool = False,
        node_scale_loss_weight: float = 0.0,
        node_predictor_input_mask_mode: str = "zero",
        backbone_num_heads: int | None = None,
        backbone_ffn_dim: int | None = None,
        backbone_dropout: float = 0.1,
        backbone_attention_bias: str = "edge",
        node_degree_encoding_enabled: bool = False,
        node_degree_max_bucket: int = 16,
        fragment_degree_encoding_enabled: bool = False,
        fragment_degree_max_bucket: int = 8,
        spatial_pos_encoding_enabled: bool = False,
        max_shortest_path_distance: int = 8,
        fragment_spatial_pos_encoding_enabled: bool = False,
        fragment_max_shortest_path_distance: int = 4,
        atom_only_enabled: bool = False,
        interaction_type: str = "pooling_mlp",
        cross_attn_num_heads: int | None = None,
        cross_attn_dropout: float = 0.1,
        cross_attn_ffn_hidden_dim: int | None = None,
        cross_attn_use_layernorm: bool = True,
        cross_attn_directions: str = "both",
    ) -> None:
        super().__init__()
        self.context_layers = context_layers
        self.atom_only_enabled = bool(atom_only_enabled)
        self.target_layers = target_layers
        self.alpha = alpha
        self.node_mask_ratio = node_mask_ratio
        self.fragment_mask_ratio = fragment_mask_ratio
        self.ema_momentum = ema_momentum
        self.representation_loss_type = representation_loss_type
        self.node_loss_normalize = bool(node_loss_normalize)
        self.fragment_loss_normalize = bool(fragment_loss_normalize)
        self.loss_normalize_eps = float(loss_normalize_eps)
        self.node_scale_loss_enabled = bool(node_scale_loss_enabled)
        self.node_scale_loss_weight = float(node_scale_loss_weight)
        self.node_predictor_input_mask_mode = str(node_predictor_input_mask_mode).lower()
        if self.node_predictor_input_mask_mode not in {"zero", "learned_token"}:
            raise ValueError(
                "Unsupported node_predictor_input_mask_mode: "
                f"{node_predictor_input_mask_mode}. Expected 'zero' or 'learned_token'."
            )
        self.fragment_insert_layers = sorted(fragment_insert_layers)

        if self.atom_only_enabled:
            if self.fragment_insert_layers and 1 <= self.target_layers <= len(self.fragment_insert_layers):
                self.target_active_node_layers = self.fragment_insert_layers[self.target_layers - 1]
            elif self.target_layers >= 1:
                self.target_active_node_layers = self.target_layers
            else:
                raise ValueError("target_layers must be positive when atom_only_enabled=true.")
            if self.target_active_node_layers > context_layers:
                raise ValueError(
                    "atom-only target_active_node_layers cannot exceed context_layers: "
                    f"{self.target_active_node_layers} > {context_layers}."
                )
        else:
            if not self.fragment_insert_layers:
                raise ValueError("STAMP-GT pretraining requires at least one fragment interaction layer.")
            if self.target_layers < 1 or self.target_layers > len(self.fragment_insert_layers):
                raise ValueError(
                    "target_layers is counted in complete atom-fragment interaction layers, "
                    f"so it must be in [1, {len(self.fragment_insert_layers)}]."
                )
            self.target_active_node_layers = self.fragment_insert_layers[self.target_layers - 1]

        self.context_encoder = HierarchicalMolecularEncoder(
            node_feature_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            num_layers=context_layers,
            fragment_insert_layers=fragment_insert_layers,
            fragment_gnn_layers=fragment_gnn_layers,
            edge_feature_dim=edge_feature_dim,
            backbone_gnn_type=backbone_gnn_type,
            fragment_gnn_type=fragment_gnn_type,
            backbone_num_heads=backbone_num_heads,
            backbone_ffn_dim=backbone_ffn_dim,
            backbone_dropout=backbone_dropout,
            backbone_attention_bias=backbone_attention_bias,
            node_degree_encoding_enabled=node_degree_encoding_enabled,
            node_degree_max_bucket=node_degree_max_bucket,
            fragment_degree_encoding_enabled=fragment_degree_encoding_enabled,
            fragment_degree_max_bucket=fragment_degree_max_bucket,
            spatial_pos_encoding_enabled=spatial_pos_encoding_enabled,
            max_shortest_path_distance=max_shortest_path_distance,
            fragment_spatial_pos_encoding_enabled=fragment_spatial_pos_encoding_enabled,
            fragment_max_shortest_path_distance=fragment_max_shortest_path_distance,
            atom_only_enabled=self.atom_only_enabled,
            interaction_type=interaction_type,
            cross_attn_num_heads=cross_attn_num_heads,
            cross_attn_dropout=cross_attn_dropout,
            cross_attn_ffn_hidden_dim=cross_attn_ffn_hidden_dim,
            cross_attn_use_layernorm=cross_attn_use_layernorm,
            cross_attn_directions=cross_attn_directions,
        )
        self.target_encoder = deepcopy(self.context_encoder)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)

        predictor_edge_feature_dim = (
            edge_feature_dim
            if predictor_gnn_type.lower() in {"gine", "graph_transformer", "graph-transformer", "gt"}
            else None
        )
        self.node_predictor = GNNStack(
            predictor_gnn_type,
            hidden_dim,
            predictor_gnn_layers,
            edge_feature_dim=predictor_edge_feature_dim,
            num_heads=backbone_num_heads,
            ffn_hidden_dim=backbone_ffn_dim,
            dropout=backbone_dropout,
            attention_bias=backbone_attention_bias,
            spatial_bias_enabled=spatial_pos_encoding_enabled,
            max_shortest_path_distance=max_shortest_path_distance,
        )
        self.node_predictor_mask_token: nn.Parameter | None = None
        if self.node_predictor_input_mask_mode == "learned_token":
            self.node_predictor_mask_token = nn.Parameter(torch.empty(1, hidden_dim))
            nn.init.normal_(self.node_predictor_mask_token, mean=0.0, std=0.02)
        self.fragment_predictor: MLP | None = None
        if not self.atom_only_enabled:
            self.fragment_predictor = MLP(
                input_dim=hidden_dim,
                hidden_dims=projector_hidden_dims[:-1],
                output_dim=hidden_dim,
            )

    def _build_node_predictor_inputs(
        self,
        context_node_states: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Build node predictor inputs."""

        mask = node_mask.bool().unsqueeze(-1)
        if self.node_predictor_input_mask_mode == "zero":
            return context_node_states.masked_fill(mask, 0.0)
        assert self.node_predictor_mask_token is not None
        return torch.where(
            mask,
            self.node_predictor_mask_token.expand_as(context_node_states),
            context_node_states,
        )

    def forward(
        self,
        batch: MoleculeBatch,
        *,
        node_mask: torch.Tensor | None = None,
        fragment_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run the forward pass."""

        if node_mask is None:
            node_mask = sample_mask(batch.node_batch, self.node_mask_ratio)
        if self.atom_only_enabled:
            fragment_mask = None
        elif fragment_mask is None:
            fragment_mask = sample_mask(batch.fragment_batch, self.fragment_mask_ratio)

        context_output = self.context_encoder(
            batch=batch,
            node_mask=node_mask,
            fragment_mask=fragment_mask,
            active_layers=self.context_layers,
        )
        with torch.no_grad():
            target_output = self.target_encoder(
                batch=batch,
                node_mask=None,
                fragment_mask=None,
                active_layers=self.target_active_node_layers,
            )

        node_predictor_inputs = self._build_node_predictor_inputs(
            context_output.node_states,
            node_mask,
        )

        predicted_node_states = self.node_predictor(
            node_predictor_inputs,
            batch.edge_index,
            edge_features=batch.edge_features,
            batch_index=batch.node_batch,
            spatial_pos=batch.node_spatial_pos if self.context_encoder.spatial_pos_encoding_enabled else None,
        )

        if self.atom_only_enabled:
            raw_node_loss_euclidean = masked_representation_loss(
                predicted_node_states,
                target_output.node_states,
                node_mask,
                "euclidean",
            )
            if self.node_loss_normalize:
                predicted_node_states_for_loss = F.normalize(
                    predicted_node_states,
                    p=2,
                    dim=-1,
                    eps=self.loss_normalize_eps,
                )
                target_node_states_for_loss = F.normalize(
                    target_output.node_states,
                    p=2,
                    dim=-1,
                    eps=self.loss_normalize_eps,
                )
            else:
                predicted_node_states_for_loss = predicted_node_states
                target_node_states_for_loss = target_output.node_states
            node_direction_loss = masked_representation_loss(
                predicted_node_states_for_loss,
                target_node_states_for_loss,
                node_mask,
                self.representation_loss_type,
            )
            node_scale_loss = _masked_node_scale_loss(
                predicted_node_states,
                target_output.node_states,
                node_mask,
            )
            node_norm_gap = _masked_node_norm_gap(
                predicted_node_states,
                target_output.node_states,
                node_mask,
            )
            if self.node_scale_loss_enabled:
                node_loss = node_direction_loss + self.node_scale_loss_weight * node_scale_loss
            else:
                node_loss = node_direction_loss
            zero = predicted_node_states.new_tensor(0.0)
            metrics = {
                "loss": node_loss,
                "node_loss": node_loss,
                "fragment_loss": zero,
                "node_mask_fraction": node_mask.float().mean(),
                "fragment_mask_fraction": zero,
                "atom_only_enabled": predicted_node_states.new_tensor(1.0),
            }
            if return_diagnostics:
                metrics.update(
                    {
                        "pred_node_norm_masked": _masked_l2_norm_mean(predicted_node_states, node_mask),
                        "target_node_norm_masked": _masked_l2_norm_mean(target_output.node_states, node_mask),
                        "node_cosine_masked": _masked_cosine_mean(
                            predicted_node_states,
                            target_output.node_states,
                            node_mask,
                        ),
                        "pred_frag_norm_masked": zero,
                        "target_frag_norm_masked": zero,
                        "frag_cosine_masked": zero,
                        "context_node_norm_masked_before_zero": _masked_l2_norm_mean(
                            context_output.node_states,
                            node_mask,
                        ),
                        "context_node_norm_unmasked": _masked_l2_norm_mean(
                            context_output.node_states,
                            ~node_mask.bool(),
                        ),
                        "node_predictor_input_norm": _safe_l2_norm_mean(node_predictor_inputs),
                        "context_frag_norm_masked": zero,
                        "context_frag_norm_unmasked": zero,
                        "raw_node_loss_euclidean": raw_node_loss_euclidean,
                        "raw_fragment_loss_euclidean": zero,
                        "node_direction_loss": node_direction_loss,
                        "node_scale_loss": node_scale_loss,
                        "node_norm_gap": node_norm_gap,
                    }
                )
            return metrics

        if self.fragment_predictor is None:
            raise RuntimeError("fragment_predictor is required when atom_only_enabled=false.")
        predicted_fragment_states = self.fragment_predictor(context_output.fragment_states)

        raw_node_loss_euclidean = masked_representation_loss(
            predicted_node_states,
            target_output.node_states,
            node_mask,
            "euclidean",
        )
        raw_fragment_loss_euclidean = masked_representation_loss(
            predicted_fragment_states,
            target_output.fragment_states,
            fragment_mask,
            "euclidean",
        )

        if self.node_loss_normalize:
            predicted_node_states_for_loss = F.normalize(
                predicted_node_states,
                p=2,
                dim=-1,
                eps=self.loss_normalize_eps,
            )
            target_node_states_for_loss = F.normalize(
                target_output.node_states,
                p=2,
                dim=-1,
                eps=self.loss_normalize_eps,
            )
        else:
            predicted_node_states_for_loss = predicted_node_states
            target_node_states_for_loss = target_output.node_states

        if self.fragment_loss_normalize:
            predicted_fragment_states_for_loss = F.normalize(
                predicted_fragment_states,
                p=2,
                dim=-1,
                eps=self.loss_normalize_eps,
            )
            target_fragment_states_for_loss = F.normalize(
                target_output.fragment_states,
                p=2,
                dim=-1,
                eps=self.loss_normalize_eps,
            )
        else:
            predicted_fragment_states_for_loss = predicted_fragment_states
            target_fragment_states_for_loss = target_output.fragment_states

        node_direction_loss = masked_representation_loss(
            predicted_node_states_for_loss,
            target_node_states_for_loss,
            node_mask,
            self.representation_loss_type,
        )
        node_scale_loss = _masked_node_scale_loss(
            predicted_node_states,
            target_output.node_states,
            node_mask,
        )
        node_norm_gap = _masked_node_norm_gap(
            predicted_node_states,
            target_output.node_states,
            node_mask,
        )
        if self.node_scale_loss_enabled:
            node_loss = node_direction_loss + self.node_scale_loss_weight * node_scale_loss
        else:
            node_loss = node_direction_loss
        fragment_loss = masked_representation_loss(
            predicted_fragment_states_for_loss,
            target_fragment_states_for_loss,
            fragment_mask,
            self.representation_loss_type,
        )
        loss = self.alpha * node_loss + (1.0 - self.alpha) * fragment_loss

        metrics = {
            "loss": loss,
            "node_loss": node_loss,
            "fragment_loss": fragment_loss,
            "node_mask_fraction": node_mask.float().mean(),
            "fragment_mask_fraction": fragment_mask.float().mean(),
        }
        if return_diagnostics:
            metrics.update(
                {
                    "pred_node_norm_masked": _masked_l2_norm_mean(predicted_node_states, node_mask),
                    "target_node_norm_masked": _masked_l2_norm_mean(target_output.node_states, node_mask),
                    "node_cosine_masked": _masked_cosine_mean(
                        predicted_node_states,
                        target_output.node_states,
                        node_mask,
                    ),
                    "pred_frag_norm_masked": _masked_l2_norm_mean(predicted_fragment_states, fragment_mask),
                    "target_frag_norm_masked": _masked_l2_norm_mean(target_output.fragment_states, fragment_mask),
                    "frag_cosine_masked": _masked_cosine_mean(
                        predicted_fragment_states,
                        target_output.fragment_states,
                        fragment_mask,
                    ),
                    "context_node_norm_masked_before_zero": _masked_l2_norm_mean(
                        context_output.node_states,
                        node_mask,
                    ),
                    "context_node_norm_unmasked": _masked_l2_norm_mean(
                        context_output.node_states,
                        ~node_mask.bool(),
                    ),
                    "node_predictor_input_norm": _safe_l2_norm_mean(node_predictor_inputs),
                    "context_frag_norm_masked": _masked_l2_norm_mean(context_output.fragment_states, fragment_mask),
                    "context_frag_norm_unmasked": _masked_l2_norm_mean(
                        context_output.fragment_states,
                        ~fragment_mask.bool(),
                    ),
                    "raw_node_loss_euclidean": raw_node_loss_euclidean,
                    "raw_fragment_loss_euclidean": raw_fragment_loss_euclidean,
                    "node_direction_loss": node_direction_loss,
                    "node_scale_loss": node_scale_loss,
                    "node_norm_gap": node_norm_gap,
                }
            )
        return metrics

    @torch.no_grad()
    def update_target_encoder(self) -> None:
        """Update target encoder."""

        for target_param, context_param in zip(
            self.target_encoder.parameters(),
            self.context_encoder.parameters(),
        ):
            target_param.data.mul_(self.ema_momentum).add_(
                context_param.data,
                alpha=1.0 - self.ema_momentum,
            )
        for target_buffer, context_buffer in zip(
            self.target_encoder.buffers(),
            self.context_encoder.buffers(),
        ):
            target_buffer.copy_(context_buffer)

    def encode(
        self,
        batch: MoleculeBatch,
        return_attention: bool = False,
    ) -> EncoderOutput:
        """Encode."""

        return self.context_encoder(
            batch=batch,
            active_layers=self.context_layers,
            return_attention=return_attention,
        )


def segment_softmax(scores: torch.Tensor, segment_ids: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Segment softmax."""

    if scores.numel() == 0:
        return scores.new_zeros(scores.shape)
    output = torch.zeros_like(scores)
    for segment_index in range(num_segments):
        segment_mask = segment_ids == segment_index
        if torch.any(segment_mask):
            output[segment_mask] = torch.softmax(scores[segment_mask], dim=0)
    return output


class AttentiveReadout(nn.Module):
    """Segment-wise attentive graph readout."""

    def __init__(
        self,
        hidden_dim: int,
        attn_hidden_dim: int = 128,
        attn_heads: int = 4,
    ) -> None:
        super().__init__()
        if attn_heads <= 0:
            raise ValueError(f"attn_heads must be positive, got {attn_heads}")
        if attn_hidden_dim <= 0:
            raise ValueError(f"attn_hidden_dim must be positive, got {attn_hidden_dim}")
        self.hidden_dim = hidden_dim
        self.attn_hidden_dim = attn_hidden_dim
        self.attn_heads = attn_heads
        self.score_mlp = nn.Sequential(
            nn.Linear(hidden_dim, attn_hidden_dim),
            nn.Tanh(),
            nn.Linear(attn_hidden_dim, attn_heads),
        )

    @property
    def output_dim(self) -> int:
        """Output dim."""

        return self.attn_heads * self.hidden_dim

    def forward(
        self,
        x: torch.Tensor,
        batch_index: torch.Tensor,
        num_graphs: int,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the forward pass."""

        if x.numel() == 0 or x.size(0) == 0:
            graph_repr = x.new_zeros((num_graphs, self.output_dim))
            attention = x.new_zeros((x.size(0), self.attn_heads))
            return (graph_repr, attention) if return_attention else graph_repr

        scores = self.score_mlp(x)
        attention = segment_softmax(scores, batch_index, num_graphs)
        weighted_tokens = x.unsqueeze(1) * attention.unsqueeze(-1)
        graph_repr = x.new_zeros((num_graphs, self.attn_heads, self.hidden_dim))
        graph_repr.index_add_(0, batch_index, weighted_tokens)
        graph_repr = graph_repr.reshape(num_graphs, self.output_dim)
        return (graph_repr, attention) if return_attention else graph_repr


def _build_readout_fusion_mlp(
    input_dim: int,
    hidden_dim: int,
    fusion_hidden_dim: int,
    fusion_num_layers: int,
    dropout: float,
) -> nn.Sequential:
    """Build readout fusion mlp."""

    if fusion_num_layers <= 0:
        raise ValueError(f"fusion_num_layers must be positive, got {fusion_num_layers}")
    layers: list[nn.Module] = []
    current_dim = input_dim
    for layer_index in range(fusion_num_layers - 1):
        layers.append(nn.Linear(current_dim, fusion_hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current_dim = fusion_hidden_dim
    layers.append(nn.Linear(current_dim, hidden_dim))
    return nn.Sequential(*layers)


def _build_readout_projection_mlp(
    input_dim: int,
    hidden_dim: int,
    proj_hidden_dim: int,
    proj_num_layers: int,
) -> nn.Sequential:
    """Build readout projection mlp."""

    if proj_num_layers <= 0:
        raise ValueError(f"proj_num_layers must be positive, got {proj_num_layers}")
    layers: list[nn.Module] = []
    current_dim = input_dim
    for layer_index in range(proj_num_layers - 1):
        layers.append(nn.Linear(current_dim, proj_hidden_dim))
        layers.append(nn.ReLU())
        current_dim = proj_hidden_dim
    layers.append(nn.Linear(current_dim, hidden_dim))
    return nn.Sequential(*layers)


def _initial_gate_logit(initial_value: float, gate_name: str) -> float:
    """Initial gate logit."""

    if not 0.0 < initial_value < 1.0:
        raise ValueError(f"{gate_name} must be between 0 and 1, got {initial_value}")
    return math.log(initial_value / (1.0 - initial_value))


class AtomMeanGatedAtomConditionedFragmentAttentionReadout(nn.Module):
    """Atom mean readout with a gated fragment residual branch."""

    def __init__(
        self,
        hidden_dim: int,
        attn_hidden_dim: int = 64,
        attn_heads: int = 1,
        dropout: float = 0.2,
        gate_init: float = 0.05,
        gate_type: str = "global_scalar",
        fragment_detach: bool = False,
        use_layernorm: bool = True,
        head_pool: str = "mean",
    ) -> None:
        super().__init__()
        if attn_hidden_dim <= 0:
            raise ValueError(f"attn_hidden_dim must be positive, got {attn_hidden_dim}")
        if attn_heads not in {1, 2}:
            raise ValueError(f"attn_heads must be 1 or 2 for condfrag readout, got {attn_heads}")
        if head_pool != "mean":
            raise ValueError(f"head_pool must be 'mean' for condfrag readout, got {head_pool!r}")
        if gate_type not in {"global_scalar", "molecule_scalar"}:
            raise ValueError(
                "gate_type must be 'global_scalar' or 'molecule_scalar' for condfrag readout, "
                f"got {gate_type!r}"
            )
        self.hidden_dim = hidden_dim
        self.attn_hidden_dim = attn_hidden_dim
        self.attn_heads = attn_heads
        self.head_pool = head_pool
        self.gate_type = gate_type
        self.fragment_detach = bool(fragment_detach)
        self.gate_init = float(gate_init)
        self.fragment_norm = nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity()
        self.atom_context_norm = nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity()
        self.frag_graph_norm = nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity()
        self.fragment_projection = nn.Linear(hidden_dim, attn_hidden_dim)
        self.atom_context_projection = nn.Linear(hidden_dim, attn_hidden_dim)
        self.score_projection = nn.Linear(attn_hidden_dim, attn_heads)
        self.residual_projection = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.last_gate_values: torch.Tensor | None = None
        gate_logit = _initial_gate_logit(gate_init, "gate_init")
        if self.gate_type == "global_scalar":
            self.gate_logit = nn.Parameter(torch.tensor(gate_logit))
            self.gate_mlp = None
        else:
            self.gate_logit = None
            self.gate_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            final_layer = self.gate_mlp[-1]
            if not isinstance(final_layer, nn.Linear):
                raise TypeError("Expected final molecule gate layer to be nn.Linear")
            nn.init.zeros_(final_layer.weight)
            nn.init.constant_(final_layer.bias, gate_logit)

    def _store_gate_values(self, gate: torch.Tensor) -> None:
        """Store gate values."""

        self.last_gate_values = gate.detach().reshape(-1).cpu()

    def get_gate_stats(self) -> dict[str, float]:
        """Get gate stats."""

        if self.gate_type == "global_scalar":
            if self.gate_logit is None:
                value = self.gate_init
            else:
                value = float(torch.sigmoid(self.gate_logit.detach()).cpu().item())
            return {"mean": value, "std": 0.0, "min": value, "max": value}

        values = self.last_gate_values
        if values is None or values.numel() == 0:
            if self.gate_mlp is not None and isinstance(self.gate_mlp[-1], nn.Linear):
                value = float(torch.sigmoid(self.gate_mlp[-1].bias.detach()).mean().cpu().item())
            else:
                value = self.gate_init
            return {"mean": value, "std": 0.0, "min": value, "max": value}
        values = values.float()
        return {
            "mean": float(values.mean().item()),
            "std": float(values.std(unbiased=False).item()) if values.numel() > 1 else 0.0,
            "min": float(values.min().item()),
            "max": float(values.max().item()),
        }

    def _compute_gate(self, g_atom: torch.Tensor, frag_residual: torch.Tensor) -> torch.Tensor:
        """Compute gate."""

        if self.gate_type == "global_scalar":
            if self.gate_logit is None:
                raise RuntimeError("global_scalar gate requires gate_logit")
            gate = torch.sigmoid(self.gate_logit)
            self._store_gate_values(gate.reshape(1))
            return gate
        if self.gate_mlp is None:
            raise RuntimeError("molecule_scalar gate requires gate_mlp")
        gate_input = torch.cat([g_atom, frag_residual, torch.abs(g_atom - frag_residual)], dim=-1)
        gate = torch.sigmoid(self.gate_mlp(gate_input))
        self._store_gate_values(gate)
        return gate

    def forward(
        self,
        node_states: torch.Tensor,
        node_batch: torch.Tensor,
        fragment_states: torch.Tensor,
        fragment_batch: torch.Tensor,
        num_graphs: int,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the forward pass."""

        g_atom = segment_mean(node_states, node_batch, num_graphs)
        if fragment_states.numel() == 0 or fragment_states.size(0) == 0:
            attention_shape = (fragment_states.size(0),) if self.attn_heads == 1 else (fragment_states.size(0), self.attn_heads)
            attention = fragment_states.new_zeros(attention_shape)
            frag_residual = g_atom.new_zeros((num_graphs, self.hidden_dim))
            _ = self._compute_gate(g_atom, frag_residual)
            return (g_atom, attention) if return_attention else g_atom

        fragment_states_for_readout = fragment_states.detach() if self.fragment_detach else fragment_states
        atom_context = g_atom[fragment_batch]
        score_hidden = torch.tanh(
            self.fragment_projection(self.fragment_norm(fragment_states_for_readout))
            + self.atom_context_projection(self.atom_context_norm(atom_context))
        )
        scores = self.score_projection(score_hidden)
        if self.attn_heads == 1:
            scores = scores.squeeze(-1)
            attention = segment_softmax(scores, fragment_batch, num_graphs)
            weighted_fragments = fragment_states_for_readout * attention.unsqueeze(-1)
            frag_graph = fragment_states_for_readout.new_zeros((num_graphs, self.hidden_dim))
            frag_graph.index_add_(0, fragment_batch, weighted_fragments)
        else:
            attention = segment_softmax(scores, fragment_batch, num_graphs)
            weighted_fragments = fragment_states_for_readout.unsqueeze(1) * attention.unsqueeze(-1)
            frag_graph_heads = fragment_states_for_readout.new_zeros((num_graphs, self.attn_heads, self.hidden_dim))
            frag_graph_heads.index_add_(0, fragment_batch, weighted_fragments)
            frag_graph = frag_graph_heads.mean(dim=1)
        frag_residual = self.residual_projection(self.frag_graph_norm(frag_graph))
        fragment_counts = torch.bincount(fragment_batch, minlength=num_graphs).unsqueeze(-1)
        frag_residual = frag_residual.masked_fill(fragment_counts == 0, 0.0)
        gate = self._compute_gate(g_atom, frag_residual)
        graph_repr = g_atom + gate * self.dropout(frag_residual)
        return (graph_repr, attention) if return_attention else graph_repr


class MolecularPropertyPredictor(nn.Module):
    """Downstream molecular property predictor."""

    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int,
        context_layers: int,
        fragment_insert_layers: list[int],
        fragment_gnn_layers: int,
        num_tasks: int,
        edge_feature_dim: int,
        backbone_gnn_type: str,
        fragment_gnn_type: str,
        backbone_num_heads: int | None = None,
        backbone_ffn_dim: int | None = None,
        backbone_dropout: float = 0.1,
        backbone_attention_bias: str = "edge",
        node_degree_encoding_enabled: bool = False,
        node_degree_max_bucket: int = 16,
        fragment_degree_encoding_enabled: bool = False,
        fragment_degree_max_bucket: int = 8,
        spatial_pos_encoding_enabled: bool = False,
        max_shortest_path_distance: int = 8,
        fragment_spatial_pos_encoding_enabled: bool = False,
        fragment_max_shortest_path_distance: int = 4,
        atom_only_enabled: bool = False,
        interaction_type: str = "pooling_mlp",
        cross_attn_num_heads: int | None = None,
        cross_attn_dropout: float = 0.1,
        cross_attn_ffn_hidden_dim: int | None = None,
        cross_attn_use_layernorm: bool = True,
        cross_attn_directions: str = "both",
        readout_type: str = "mean",
        readout_attn_hidden_dim: int = 128,
        readout_attn_heads: int = 4,
        readout_fusion_hidden_dim: int = 512,
        readout_fusion_num_layers: int = 2,
        readout_dropout: float = 0.1,
        readout_proj_hidden_dim: int = 300,
        readout_proj_num_layers: int = 1,
        readout_gate_type: str = "scalar_sigmoid",
        readout_atom_gate_init: float = 0.1,
        readout_frag_gate_init: float = 0.05,
        readout_residual_branch_layernorm: bool = False,
        condfrag_attn_hidden_dim: int = 64,
        condfrag_attn_heads: int = 1,
        condfrag_dropout: float = 0.2,
        condfrag_gate_init: float = 0.05,
        condfrag_gate_type: str = "global_scalar",
        condfrag_fragment_detach: bool = False,
        condfrag_use_layernorm: bool = True,
        condfrag_head_pool: str = "mean",
    ) -> None:
        super().__init__()
        supported_readout_types = {
            "mean",
            "atom_attn",
            "atom_frag_attn",
            "atom_attn_residual",
            "atom_frag_attn_residual",
            "atom_mean_gated_atom_conditioned_fragment_attn",
        }
        if readout_type not in supported_readout_types:
            raise ValueError(
                "Unsupported readout_type. Expected one of "
                f"{sorted(supported_readout_types)}, got {readout_type!r}."
            )
        self.atom_only_enabled = bool(atom_only_enabled)
        if self.atom_only_enabled and readout_type != "mean":
            raise ValueError("atom_only_enabled=true currently supports only readout_type='mean'.")
        residual_readout_types = {"atom_attn_residual", "atom_frag_attn_residual"}
        if readout_type in residual_readout_types and readout_gate_type != "scalar_sigmoid":
            raise ValueError(
                "Unsupported readout gate_type. Expected 'scalar_sigmoid', "
                f"got {readout_gate_type!r}."
            )
        self.readout_type = readout_type
        self.hidden_dim = hidden_dim
        self.encoder = HierarchicalMolecularEncoder(
            node_feature_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            num_layers=context_layers,
            fragment_insert_layers=fragment_insert_layers,
            fragment_gnn_layers=fragment_gnn_layers,
            edge_feature_dim=edge_feature_dim,
            backbone_gnn_type=backbone_gnn_type,
            fragment_gnn_type=fragment_gnn_type,
            backbone_num_heads=backbone_num_heads,
            backbone_ffn_dim=backbone_ffn_dim,
            backbone_dropout=backbone_dropout,
            backbone_attention_bias=backbone_attention_bias,
            node_degree_encoding_enabled=node_degree_encoding_enabled,
            node_degree_max_bucket=node_degree_max_bucket,
            fragment_degree_encoding_enabled=fragment_degree_encoding_enabled,
            fragment_degree_max_bucket=fragment_degree_max_bucket,
            spatial_pos_encoding_enabled=spatial_pos_encoding_enabled,
            max_shortest_path_distance=max_shortest_path_distance,
            fragment_spatial_pos_encoding_enabled=fragment_spatial_pos_encoding_enabled,
            fragment_max_shortest_path_distance=fragment_max_shortest_path_distance,
            atom_only_enabled=self.atom_only_enabled,
            interaction_type=interaction_type,
            cross_attn_num_heads=cross_attn_num_heads,
            cross_attn_dropout=cross_attn_dropout,
            cross_attn_ffn_hidden_dim=cross_attn_ffn_hidden_dim,
            cross_attn_use_layernorm=cross_attn_use_layernorm,
            cross_attn_directions=cross_attn_directions,
        )
        if self.readout_type == "atom_attn":
            self.atom_readout = AttentiveReadout(
                hidden_dim=hidden_dim,
                attn_hidden_dim=readout_attn_hidden_dim,
                attn_heads=readout_attn_heads,
            )
            self.readout_fusion = _build_readout_fusion_mlp(
                input_dim=self.atom_readout.output_dim,
                hidden_dim=hidden_dim,
                fusion_hidden_dim=readout_fusion_hidden_dim,
                fusion_num_layers=readout_fusion_num_layers,
                dropout=readout_dropout,
            )
        elif self.readout_type == "atom_frag_attn":
            self.atom_readout = AttentiveReadout(
                hidden_dim=hidden_dim,
                attn_hidden_dim=readout_attn_hidden_dim,
                attn_heads=readout_attn_heads,
            )
            self.fragment_readout = AttentiveReadout(
                hidden_dim=hidden_dim,
                attn_hidden_dim=readout_attn_hidden_dim,
                attn_heads=readout_attn_heads,
            )
            self.readout_fusion = _build_readout_fusion_mlp(
                input_dim=self.atom_readout.output_dim + self.fragment_readout.output_dim,
                hidden_dim=hidden_dim,
                fusion_hidden_dim=readout_fusion_hidden_dim,
                fusion_num_layers=readout_fusion_num_layers,
                dropout=readout_dropout,
            )
        elif self.readout_type in residual_readout_types:
            self.atom_readout = AttentiveReadout(
                hidden_dim=hidden_dim,
                attn_hidden_dim=readout_attn_hidden_dim,
                attn_heads=readout_attn_heads,
            )
            self.atom_residual_proj = _build_readout_projection_mlp(
                input_dim=self.atom_readout.output_dim,
                hidden_dim=hidden_dim,
                proj_hidden_dim=readout_proj_hidden_dim,
                proj_num_layers=readout_proj_num_layers,
            )
            self.atom_residual_norm = (
                nn.LayerNorm(hidden_dim) if readout_residual_branch_layernorm else nn.Identity()
            )
            self.readout_residual_dropout = nn.Dropout(readout_dropout) if readout_dropout > 0.0 else nn.Identity()
            self.atom_gate_logit = nn.Parameter(
                torch.tensor(_initial_gate_logit(readout_atom_gate_init, "atom_gate_init"))
            )
            if self.readout_type == "atom_frag_attn_residual":
                self.fragment_readout = AttentiveReadout(
                    hidden_dim=hidden_dim,
                    attn_hidden_dim=readout_attn_hidden_dim,
                    attn_heads=readout_attn_heads,
                )
                self.fragment_residual_proj = _build_readout_projection_mlp(
                    input_dim=self.fragment_readout.output_dim,
                    hidden_dim=hidden_dim,
                    proj_hidden_dim=readout_proj_hidden_dim,
                    proj_num_layers=readout_proj_num_layers,
                )
                self.fragment_residual_norm = (
                    nn.LayerNorm(hidden_dim) if readout_residual_branch_layernorm else nn.Identity()
                )
                self.fragment_gate_logit = nn.Parameter(
                    torch.tensor(_initial_gate_logit(readout_frag_gate_init, "frag_gate_init"))
                )
        elif self.readout_type == "atom_mean_gated_atom_conditioned_fragment_attn":
            self.condfrag_readout = AtomMeanGatedAtomConditionedFragmentAttentionReadout(
                hidden_dim=hidden_dim,
                attn_hidden_dim=condfrag_attn_hidden_dim,
                attn_heads=condfrag_attn_heads,
                dropout=condfrag_dropout,
                gate_init=condfrag_gate_init,
                gate_type=condfrag_gate_type,
                fragment_detach=condfrag_fragment_detach,
                use_layernorm=condfrag_use_layernorm,
                head_pool=condfrag_head_pool,
            )
        self.head = nn.Linear(hidden_dim, num_tasks)

    def encode(
        self,
        batch: MoleculeBatch,
        return_attention: bool = False,
    ) -> EncoderOutput:
        """Encode."""

        return self.encoder(
            batch=batch,
            active_layers=self.encoder.num_layers,
            return_attention=return_attention,
        )

    def forward(self, batch: MoleculeBatch) -> torch.Tensor:
        """Run the forward pass."""

        encoded = self.encode(batch=batch, return_attention=False)
        graph_states = self._readout(encoded=encoded, batch=batch)
        return self.head(graph_states)

    def _readout(self, encoded: EncoderOutput, batch: MoleculeBatch) -> torch.Tensor:
        """Readout."""

        if self.readout_type == "mean":
            return segment_mean(encoded.node_states, batch.node_batch, batch.num_graphs)
        if self.readout_type == "atom_attn":
            atom_repr = self.atom_readout(encoded.node_states, batch.node_batch, batch.num_graphs)
            return self.readout_fusion(atom_repr)
        if self.readout_type == "atom_frag_attn":
            atom_repr = self.atom_readout(encoded.node_states, batch.node_batch, batch.num_graphs)
            fragment_repr = self.fragment_readout(
                encoded.fragment_states,
                batch.fragment_batch,
                batch.num_graphs,
            )
            return self.readout_fusion(torch.cat([atom_repr, fragment_repr], dim=-1))
        if self.readout_type == "atom_attn_residual":
            graph_mean = segment_mean(encoded.node_states, batch.node_batch, batch.num_graphs)
            atom_repr = self.atom_readout(encoded.node_states, batch.node_batch, batch.num_graphs)
            atom_residual = self.atom_residual_norm(self.atom_residual_proj(atom_repr))
            atom_gate = torch.sigmoid(self.atom_gate_logit)
            return graph_mean + atom_gate * self.readout_residual_dropout(atom_residual)
        if self.readout_type == "atom_frag_attn_residual":
            graph_mean = segment_mean(encoded.node_states, batch.node_batch, batch.num_graphs)
            atom_repr = self.atom_readout(encoded.node_states, batch.node_batch, batch.num_graphs)
            atom_residual = self.atom_residual_norm(self.atom_residual_proj(atom_repr))
            fragment_repr = self.fragment_readout(
                encoded.fragment_states,
                batch.fragment_batch,
                batch.num_graphs,
            )
            fragment_residual = self.fragment_residual_norm(self.fragment_residual_proj(fragment_repr))
            fragment_counts = torch.bincount(batch.fragment_batch, minlength=batch.num_graphs).unsqueeze(-1)
            fragment_residual = fragment_residual.masked_fill(fragment_counts == 0, 0.0)
            atom_gate = torch.sigmoid(self.atom_gate_logit)
            fragment_gate = torch.sigmoid(self.fragment_gate_logit)
            return (
                graph_mean
                + atom_gate * self.readout_residual_dropout(atom_residual)
                + fragment_gate * self.readout_residual_dropout(fragment_residual)
            )
        if self.readout_type == "atom_mean_gated_atom_conditioned_fragment_attn":
            return self.condfrag_readout(
                node_states=encoded.node_states,
                node_batch=batch.node_batch,
                fragment_states=encoded.fragment_states,
                fragment_batch=batch.fragment_batch,
                num_graphs=batch.num_graphs,
            )
        raise RuntimeError(f"Unexpected readout_type={self.readout_type!r}")


def pool_nodes_to_fragments(
    node_states: torch.Tensor,
    node_fragment_index: torch.Tensor,
    num_fragments: int,
) -> torch.Tensor:
    """Pool nodes to fragments."""

    if node_fragment_index.numel() == 0:
        return node_states.new_zeros((num_fragments, node_states.size(-1)))
    node_indices = node_fragment_index[0]
    fragment_indices = node_fragment_index[1]
    return segment_mean(node_states[node_indices], fragment_indices, num_fragments)


def pool_fragments_to_nodes(
    fragment_states: torch.Tensor,
    node_fragment_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Pool fragments to nodes."""

    if node_fragment_index.numel() == 0:
        return fragment_states.new_zeros((num_nodes, fragment_states.size(-1)))
    node_indices = node_fragment_index[0]
    fragment_indices = node_fragment_index[1]
    return segment_mean(fragment_states[fragment_indices], node_indices, num_nodes)


def _nan_scalar_like(values: torch.Tensor) -> torch.Tensor:
    """Nan scalar like."""

    return values.new_tensor(float("nan"))


def _safe_l2_norm_mean(values: torch.Tensor) -> torch.Tensor:
    """Safe l2 norm mean."""

    if values.numel() == 0 or values.size(0) == 0:
        return _nan_scalar_like(values)
    return values.norm(p=2, dim=-1).mean()


def _masked_l2_norm_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked l2 norm mean."""

    selected = values[mask.bool()]
    if selected.numel() == 0:
        return _nan_scalar_like(values)
    return selected.norm(p=2, dim=-1).mean()


def _masked_cosine_mean(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked cosine mean."""

    mask = mask.bool()
    selected_predicted = predicted[mask]
    selected_target = target[mask]
    if selected_predicted.numel() == 0:
        return _nan_scalar_like(predicted)
    return F.cosine_similarity(selected_predicted, selected_target, dim=-1).mean()


def _masked_node_scale_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked node scale loss."""

    mask = mask.bool()
    selected_predicted = predicted[mask]
    selected_target = target[mask]
    if selected_predicted.numel() == 0:
        return predicted.new_tensor(0.0)
    predicted_scale = selected_predicted.norm(p=2, dim=-1)
    target_scale = selected_target.detach().norm(p=2, dim=-1)
    return torch.mean(torch.abs(predicted_scale - target_scale))


def _masked_node_norm_gap(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked node norm gap."""

    mask = mask.bool()
    selected_predicted = predicted[mask]
    selected_target = target[mask]
    if selected_predicted.numel() == 0:
        return _nan_scalar_like(predicted)
    predicted_scale = selected_predicted.norm(p=2, dim=-1)
    target_scale = selected_target.detach().norm(p=2, dim=-1)
    return torch.mean(target_scale - predicted_scale)


def sample_mask(batch_index: torch.Tensor, mask_ratio: float) -> torch.Tensor:
    """Sample mask."""

    if batch_index.numel() == 0:
        return torch.zeros_like(batch_index, dtype=torch.bool)
    if mask_ratio <= 0.0:
        return torch.zeros_like(batch_index, dtype=torch.bool)
    if mask_ratio >= 1.0:
        return torch.ones_like(batch_index, dtype=torch.bool)

    mask = torch.zeros_like(batch_index, dtype=torch.bool)
    num_graphs = int(batch_index.max().item()) + 1
    for graph_index in range(num_graphs):
        element_indices = torch.nonzero(batch_index == graph_index, as_tuple=False).squeeze(-1)
        num_elements = int(element_indices.numel())
        if num_elements == 0:
            continue
        target_mask_count = int(round(num_elements * mask_ratio))
        if num_elements >= 2:
            target_mask_count = max(1, min(num_elements - 1, target_mask_count))
        else:
            target_mask_count = min(num_elements, target_mask_count)
        if target_mask_count <= 0:
            continue
        selected_order = torch.randperm(num_elements, device=batch_index.device)[:target_mask_count]
        mask[element_indices[selected_order]] = True
    return mask


def sample_mask_with_generator(
    batch_index: torch.Tensor,
    mask_ratio: float,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample mask with generator."""

    if batch_index.numel() == 0:
        return torch.zeros_like(batch_index, dtype=torch.bool)
    if mask_ratio <= 0.0:
        return torch.zeros_like(batch_index, dtype=torch.bool)
    if mask_ratio >= 1.0:
        return torch.ones_like(batch_index, dtype=torch.bool)

    mask = torch.zeros_like(batch_index, dtype=torch.bool)
    num_graphs = int(batch_index.max().item()) + 1
    for graph_index in range(num_graphs):
        element_indices = torch.nonzero(batch_index == graph_index, as_tuple=False).squeeze(-1)
        num_elements = int(element_indices.numel())
        if num_elements == 0:
            continue
        target_mask_count = int(round(num_elements * mask_ratio))
        if num_elements >= 2:
            target_mask_count = max(1, min(num_elements - 1, target_mask_count))
        else:
            target_mask_count = min(num_elements, target_mask_count)
        if target_mask_count <= 0:
            continue
        selected_order = torch.randperm(
            num_elements,
            generator=generator,
            device=batch_index.device,
        )[:target_mask_count]
        mask[element_indices[selected_order]] = True
    return mask


def masked_representation_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    """Masked representation loss."""

    if mask.numel() == 0 or not mask.any():
        return predictions.new_tensor(0.0)
    differences = predictions[mask] - targets[mask]
    normalized_loss_type = loss_type.lower()
    if normalized_loss_type == "euclidean":
        distances = torch.linalg.norm(differences, dim=-1)
        return distances.mean()
    if normalized_loss_type == "mse":
        return torch.mean(differences.pow(2))
    raise ValueError(f"Unsupported representation loss type: {loss_type}")
