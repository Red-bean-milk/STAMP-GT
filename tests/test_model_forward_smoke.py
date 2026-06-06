import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stampgt.data.molecule_dataset import build_molecule_graph, collate_graphs
from stampgt.models import MolecularPropertyPredictor
from stampgt.utils import load_config


def make_model(cfg, num_tasks=2):
    return MolecularPropertyPredictor(
        node_feature_dim=58,
        hidden_dim=cfg["hidden_dim"],
        context_layers=cfg["context_layers"],
        fragment_insert_layers=cfg["fragment_insert_layers"],
        fragment_gnn_layers=cfg["fragment_gnn_layers"],
        num_tasks=num_tasks,
        edge_feature_dim=12,
        backbone_gnn_type=cfg.get("backbone_gnn_type", "gin"),
        fragment_gnn_type=cfg.get("fragment_gnn_type", "gin"),
        backbone_num_heads=cfg.get("backbone_num_heads"),
        backbone_ffn_dim=cfg.get("backbone_ffn_dim"),
        backbone_dropout=cfg.get("backbone_dropout", 0.1),
        backbone_attention_bias=cfg.get("backbone_attention_bias", "edge"),
        node_degree_encoding_enabled=cfg.get("node_degree_encoding_enabled", False),
        node_degree_max_bucket=cfg.get("node_degree_max_bucket", 8),
        fragment_degree_encoding_enabled=cfg.get("fragment_degree_encoding_enabled", False),
        fragment_degree_max_bucket=cfg.get("fragment_degree_max_bucket", 8),
        spatial_pos_encoding_enabled=cfg.get("spatial_pos_encoding_enabled", False),
        max_shortest_path_distance=cfg.get("max_shortest_path_distance", 8),
        fragment_spatial_pos_encoding_enabled=cfg.get("fragment_spatial_pos_encoding_enabled", False),
        fragment_max_shortest_path_distance=cfg.get("fragment_max_shortest_path_distance", 4),
        atom_only_enabled=cfg.get("atom_only_enabled", False),
        interaction_type=cfg.get("interaction_type", "pooling_mlp"),
        cross_attn_num_heads=cfg.get("cross_attn_num_heads"),
        cross_attn_dropout=cfg.get("cross_attn_dropout", 0.1),
        cross_attn_ffn_hidden_dim=cfg.get("cross_attn_ffn_hidden_dim"),
        cross_attn_use_layernorm=cfg.get("cross_attn_use_layernorm", True),
        cross_attn_directions=cfg.get("cross_attn_directions", "both"),
        readout_type="mean",
    )


def test_all_registered_models_forward_on_small_batch():
    graphs = [
        build_molecule_graph("CCO", target=torch.tensor([0.0, 1.0])),
        build_molecule_graph("c1ccccc1", target=torch.tensor([1.0, 0.0])),
        build_molecule_graph("CC(=O)O", target=torch.tensor([0.0, 0.0])),
    ]
    batch = collate_graphs(
        [graph for graph in graphs if graph is not None],
        include_node_spatial_pos=True,
        include_fragment_spatial_pos=True,
        include_node_degree_buckets=True,
        include_fragment_degree_buckets=True,
    )
    registry = load_config("configs/model_registry.yaml")
    for item in registry["models"]:
        model = make_model(item["model_config"], num_tasks=2)
        model.eval()
        with torch.no_grad():
            logits = model(batch)
        assert logits.shape == (batch.num_graphs, 2)
        assert torch.isfinite(logits).all()


if __name__ == "__main__":
    test_all_registered_models_forward_on_small_batch()
    print("test_model_forward_smoke_passed")
