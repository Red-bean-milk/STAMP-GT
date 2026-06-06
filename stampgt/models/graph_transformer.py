"""Graph Transformer layers with edge and structural attention biases."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


def _choose_default_num_heads(hidden_dim: int) -> int:
    """Choose default num heads."""

    for candidate in (8, 6, 5, 4, 3, 2):
        if hidden_dim % candidate == 0:
            return candidate
    return 1


@dataclass
class PackedGraphBatch:
    """Dense graph batch with masks and index mappings."""

    dense_states: torch.Tensor
    padding_mask: torch.Tensor
    node_graph_index: torch.Tensor
    node_dense_index: torch.Tensor
    graph_node_counts: torch.Tensor


def pack_nodes_by_graph(node_states: torch.Tensor, batch_index: torch.Tensor) -> PackedGraphBatch:
    """Pack nodes by graph."""

    if batch_index is None:
        raise ValueError("GraphTransformerLayer requires batch_index for padded attention.")
    if batch_index.numel() == 0:
        raise ValueError("GraphTransformerLayer received an empty batch_index; zero-node batches are not supported.")

    num_graphs = int(batch_index.max().item()) + 1
    graph_node_counts = torch.bincount(batch_index, minlength=num_graphs)
    max_nodes = int(graph_node_counts.max().item())
    hidden_dim = int(node_states.size(-1))

    dense_states = node_states.new_zeros((num_graphs, max_nodes, hidden_dim))
    padding_mask = node_states.new_full((num_graphs, max_nodes), float("-inf"))

    node_graph_index = batch_index.clone()
    node_dense_index = torch.empty_like(batch_index)

    for graph_index in range(num_graphs):
        node_indices = torch.nonzero(batch_index == graph_index, as_tuple=False).squeeze(-1)
        node_count = int(node_indices.numel())
        if node_count == 0:
            continue
        dense_states[graph_index, :node_count] = node_states[node_indices]
        padding_mask[graph_index, :node_count] = 0.0
        node_dense_index[node_indices] = torch.arange(node_count, device=node_states.device)

    return PackedGraphBatch(
        dense_states=dense_states,
        padding_mask=padding_mask,
        node_graph_index=node_graph_index,
        node_dense_index=node_dense_index,
        graph_node_counts=graph_node_counts,
    )


def unpack_nodes_from_graph(dense_states: torch.Tensor, packed_batch: PackedGraphBatch) -> torch.Tensor:
    """Unpack nodes from graph."""

    node_states = dense_states.new_empty(
        (packed_batch.node_graph_index.size(0), dense_states.size(-1)),
    )
    node_states[:] = dense_states[
        packed_batch.node_graph_index,
        packed_batch.node_dense_index,
    ]
    return node_states


class GraphTransformerLayer(nn.Module):
    """Graph Transformer block with optional edge and SPD attention bias."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int | None = None,
        edge_feature_dim: int | None = None,
        ffn_hidden_dim: int | None = None,
        dropout: float = 0.1,
        attention_bias: str = "edge",
        spatial_bias_enabled: bool = False,
        max_shortest_path_distance: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads or _choose_default_num_heads(hidden_dim)
        if hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"GraphTransformerLayer requires hidden_dim ({hidden_dim}) to be divisible by "
                f"num_heads ({self.num_heads})."
            )

        self.attention_bias = attention_bias.lower()
        if self.attention_bias not in {"none", "edge"}:
            raise ValueError(
                f"Unsupported Graph Transformer attention_bias: {attention_bias}"
            )
        self.spatial_bias_enabled = bool(spatial_bias_enabled)
        self.max_shortest_path_distance = int(max_shortest_path_distance)
        if self.max_shortest_path_distance < 0:
            raise ValueError("max_shortest_path_distance must be non-negative.")

        ffn_hidden_dim = ffn_hidden_dim or (hidden_dim * 2)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden_dim, hidden_dim),
        )

        self.edge_bias_encoder: nn.Linear | None = None
        if self.attention_bias == "edge" and edge_feature_dim is not None:
            self.edge_bias_encoder = nn.Linear(edge_feature_dim, self.num_heads, bias=False)
        self.spatial_bias_embedding: nn.Embedding | None = None
        if self.spatial_bias_enabled:
            self.spatial_bias_embedding = nn.Embedding(
                self.max_shortest_path_distance + 2,
                self.num_heads,
            )

    def _build_attention_bias(
        self,
        packed_batch: PackedGraphBatch,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Build attention bias."""

        if self.edge_bias_encoder is None or edge_index.numel() == 0 or edge_features is None:
            return None

        num_graphs, max_nodes, _ = packed_batch.dense_states.shape
        edge_bias = packed_batch.dense_states.new_zeros(
            (num_graphs, max_nodes, max_nodes, self.num_heads),
        )

        source_index, target_index = edge_index
        source_graph = packed_batch.node_graph_index[source_index]
        target_graph = packed_batch.node_graph_index[target_index]
        if not torch.equal(source_graph, target_graph):
            raise ValueError("GraphTransformerLayer detected cross-graph edges, which violates the batch convention.")

        key_index = packed_batch.node_dense_index[source_index]
        query_index = packed_batch.node_dense_index[target_index]
        encoded_bias = self.edge_bias_encoder(edge_features)
        edge_bias[target_graph, query_index, key_index] = encoded_bias
        # Shape: [batch_size * num_heads, target_len, source_len].
        return edge_bias.permute(0, 3, 1, 2).reshape(num_graphs * self.num_heads, max_nodes, max_nodes)

    def _build_spatial_bias(
        self,
        packed_batch: PackedGraphBatch,
        spatial_pos: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Build spatial bias."""

        if self.spatial_bias_embedding is None:
            return None
        if spatial_pos is None:
            raise ValueError("spatial_pos must be provided when spatial_bias_enabled=True.")

        num_graphs, max_nodes, _ = packed_batch.dense_states.shape
        if spatial_pos.dim() != 3:
            raise ValueError(f"spatial_pos must have shape [B, L, L], got {tuple(spatial_pos.shape)}.")
        if int(spatial_pos.size(0)) < num_graphs:
            raise ValueError(
                f"spatial_pos batch size {int(spatial_pos.size(0))} is smaller than packed graphs {num_graphs}."
            )
        if int(spatial_pos.size(1)) < max_nodes or int(spatial_pos.size(2)) < max_nodes:
            raise ValueError(
                "spatial_pos padded dimensions are smaller than packed graph size: "
                f"spatial_pos={tuple(spatial_pos.shape)}, packed_max_nodes={max_nodes}."
            )

        spatial_pos = spatial_pos[:num_graphs, :max_nodes, :max_nodes]
        spatial_pos = spatial_pos.to(torch.long).clamp_max(self.max_shortest_path_distance + 1)
        spatial_bias = self.spatial_bias_embedding(spatial_pos)
        return spatial_bias.permute(0, 3, 1, 2).reshape(num_graphs * self.num_heads, max_nodes, max_nodes)

    def _trim_attention_weights(
        self,
        attention_weights: torch.Tensor,
        graph_node_counts: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Trim attention weights."""

        trimmed_attention: list[torch.Tensor] = []
        for graph_index, node_count in enumerate(graph_node_counts.tolist()):
            trimmed_attention.append(
                attention_weights[graph_index, :, :node_count, :node_count]
            )
        return trimmed_attention

    def forward(
        self,
        node_states: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor | None = None,
        batch_index: torch.Tensor | None = None,
        spatial_pos: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the forward pass."""

        packed_batch = pack_nodes_by_graph(node_states=node_states, batch_index=batch_index)
        dense_states = packed_batch.dense_states

        attention_inputs = self.attn_norm(dense_states)
        edge_bias = self._build_attention_bias(
            packed_batch=packed_batch,
            edge_index=edge_index,
            edge_features=edge_features,
        )
        spatial_bias = self._build_spatial_bias(
            packed_batch=packed_batch,
            spatial_pos=spatial_pos,
        )
        attention_bias = edge_bias
        if spatial_bias is not None:
            attention_bias = spatial_bias if attention_bias is None else attention_bias + spatial_bias

        attention_outputs, attention_weights = self.attention(
            attention_inputs,
            attention_inputs,
            attention_inputs,
            key_padding_mask=packed_batch.padding_mask,
            attn_mask=attention_bias,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        dense_states = dense_states + self.dropout(attention_outputs)

        ffn_inputs = self.ffn_norm(dense_states)
        dense_states = dense_states + self.dropout(self.ffn(ffn_inputs))

        updated_node_states = unpack_nodes_from_graph(
            dense_states=dense_states,
            packed_batch=packed_batch,
        )

        if not return_attention:
            return updated_node_states
        return updated_node_states, self._trim_attention_weights(
            attention_weights=attention_weights,
            graph_node_counts=packed_batch.graph_node_counts,
        )
