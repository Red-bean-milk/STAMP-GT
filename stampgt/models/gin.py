"""GIN layers and graph-level aggregation utilities used by STAMP-GT."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from stampgt.models.graph_transformer import GraphTransformerLayer


def segment_sum(values: torch.Tensor, segment_ids: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Segment sum."""

    output = values.new_zeros((num_segments, values.size(-1)))
    output.index_add_(0, segment_ids, values)
    return output


def segment_mean(values: torch.Tensor, segment_ids: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Segment mean."""

    if values.numel() == 0:
        return values.new_zeros((num_segments, values.size(-1)))
    summed = segment_sum(values, segment_ids, num_segments)
    counts = values.new_zeros((num_segments, 1))
    ones = values.new_ones((values.size(0), 1))
    counts.index_add_(0, segment_ids, ones)
    counts = counts.clamp_min_(1.0)
    return summed / counts


class MLP(nn.Module):
    """Small feed-forward network."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        apply_final_relu: bool = False,
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden_dims, output_dim]
        layers: list[nn.Module] = []
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            is_last = index == len(dims) - 2
            if not is_last or apply_final_relu:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run the forward pass."""

        return self.network(inputs)


class GINLayer(nn.Module):
    """GIN message passing layer."""

    def __init__(self, hidden_dim: int, mlp_hidden_dim: int | None = None) -> None:
        super().__init__()
        mlp_hidden_dim = mlp_hidden_dim or hidden_dim
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, hidden_dim),
        )
        self.batch_norm = nn.BatchNorm1d(hidden_dim)

    def forward(
        self,
        node_states: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor | None = None,
        batch_index: torch.Tensor | None = None,
        spatial_pos: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """Run the forward pass."""

        if edge_index.numel() == 0:
            aggregated = node_states.new_zeros(node_states.shape)
        else:
            source_idx, target_idx = edge_index
            aggregated = node_states.new_zeros(node_states.shape)
            aggregated.index_add_(0, target_idx, node_states[source_idx])

        updated = (1.0 + self.eps) * node_states + aggregated
        updated = self.mlp(updated)
        updated = self.batch_norm(updated)
        output = F.relu(updated)
        if return_attention:
            return output, []
        return output


class GINELayer(nn.Module):
    """GINE message passing layer with edge features."""

    def __init__(
        self,
        hidden_dim: int,
        edge_feature_dim: int,
        mlp_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        mlp_hidden_dim = mlp_hidden_dim or hidden_dim
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_encoder = nn.Linear(edge_feature_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, hidden_dim),
        )
        self.batch_norm = nn.BatchNorm1d(hidden_dim)

    def forward(
        self,
        node_states: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor | None = None,
        batch_index: torch.Tensor | None = None,
        spatial_pos: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """Run the forward pass."""

        if edge_index.numel() == 0:
            aggregated = node_states.new_zeros(node_states.shape)
        else:
            if edge_features is None:
                raise ValueError("GINELayer requires edge_features, but none were provided.")
            source_idx, target_idx = edge_index
            aggregated = node_states.new_zeros(node_states.shape)
            edge_messages = node_states[source_idx] + self.edge_encoder(edge_features)
            aggregated.index_add_(0, target_idx, edge_messages)

        updated = (1.0 + self.eps) * node_states + aggregated
        updated = self.mlp(updated)
        updated = self.batch_norm(updated)
        output = F.relu(updated)
        if return_attention:
            return output, []
        return output


def build_gnn_layer(
    gnn_type: str,
    hidden_dim: int,
    edge_feature_dim: int | None = None,
    num_heads: int | None = None,
    ffn_hidden_dim: int | None = None,
    dropout: float = 0.1,
    attention_bias: str = "edge",
    spatial_bias_enabled: bool = False,
    max_shortest_path_distance: int = 8,
) -> nn.Module:
    """Build gnn layer."""

    gnn_type = gnn_type.lower()
    if gnn_type == "gin":
        return GINLayer(hidden_dim)
    if gnn_type == "gine":
        if edge_feature_dim is None:
            raise ValueError("edge_feature_dim must be provided when using GINE.")
        return GINELayer(hidden_dim, edge_feature_dim=edge_feature_dim)
    if gnn_type in {"graph_transformer", "graph-transformer", "gt"}:
        return GraphTransformerLayer(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            edge_feature_dim=edge_feature_dim,
            ffn_hidden_dim=ffn_hidden_dim,
            dropout=dropout,
            attention_bias=attention_bias,
            spatial_bias_enabled=spatial_bias_enabled,
            max_shortest_path_distance=max_shortest_path_distance,
        )
    raise ValueError(f"Unsupported GNN type: {gnn_type}")


class GNNStack(nn.Module):
    """Stack of homogeneous GNN or Graph Transformer layers."""

    def __init__(
        self,
        gnn_type: str,
        hidden_dim: int,
        num_layers: int,
        edge_feature_dim: int | None = None,
        num_heads: int | None = None,
        ffn_hidden_dim: int | None = None,
        dropout: float = 0.1,
        attention_bias: str = "edge",
        spatial_bias_enabled: bool = False,
        max_shortest_path_distance: int = 8,
    ) -> None:
        super().__init__()
        self.gnn_type = gnn_type.lower()
        self.layers = nn.ModuleList(
            [
                build_gnn_layer(
                    gnn_type=self.gnn_type,
                    hidden_dim=hidden_dim,
                    edge_feature_dim=edge_feature_dim,
                    num_heads=num_heads,
                    ffn_hidden_dim=ffn_hidden_dim,
                    dropout=dropout,
                    attention_bias=attention_bias,
                    spatial_bias_enabled=spatial_bias_enabled,
                    max_shortest_path_distance=max_shortest_path_distance,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        inputs: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor | None = None,
        batch_index: torch.Tensor | None = None,
        spatial_pos: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """Run the forward pass."""

        outputs = inputs
        attention_maps: list = []
        for layer in self.layers:
            layer_output = layer(
                outputs,
                edge_index,
                edge_features=edge_features,
                batch_index=batch_index,
                spatial_pos=spatial_pos,
                return_attention=return_attention,
            )
            if return_attention:
                outputs, layer_attention = layer_output
                attention_maps.append(layer_attention)
            else:
                outputs = layer_output
        if return_attention:
            return outputs, attention_maps
        return outputs


class GINStack(GNNStack):
    """Convenience stack of GIN layers."""

    def __init__(self, hidden_dim: int, num_layers: int) -> None:
        super().__init__(gnn_type="gin", hidden_dim=hidden_dim, num_layers=num_layers)
