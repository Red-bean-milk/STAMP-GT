import sys
import os
import subprocess
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stampgt.models import MolecularPropertyPredictor
from stampgt.utils import load_config


def make_model(cfg, num_tasks=1):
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


def test_registry_has_16_models_and_example_configs():
    model_registry = load_config("configs/model_registry.yaml")
    dataset_registry = load_config("configs/dataset_registry.yaml")
    assert len(model_registry["models"]) == 16
    assert len(dataset_registry["datasets"]) == 6
    examples = sorted(Path("configs/finetune_standard_mean").glob("example_*.yaml"))
    assert len(examples) == 2


def test_example_finetune_configs_load_and_models_instantiate():
    dataset_registry = load_config("configs/dataset_registry.yaml")
    dataset_tasks = {
        item["dataset_id"]: len(item["target_columns"])
        for item in dataset_registry["datasets"]
    }
    for path in sorted(Path("configs/finetune_standard_mean").glob("example_*.yaml")):
        config = load_config(path)
        assert config["mode"] == "finetune"
        assert config["model"]["readout_type"] == "mean"
        assert config["split"]["type"] == "standard_scaffold_balanced"
        assert config["evaluation"]["protocol"] == "standard"
        assert Path(config["data"]["csv_path"]).exists()
        dataset_id = "lipophilicity" if "lipophilicity" in path.stem else "bace"
        model = make_model(config["model"], num_tasks=dataset_tasks[dataset_id])
        assert sum(p.numel() for p in model.parameters()) > 0


def test_generate_finetune_configs_can_create_full_matrix():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "generated"
        env = dict(os.environ)
        env["PYTHONPATH"] = "." + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(
            [
                sys.executable,
                "scripts/generate_finetune_configs.py",
                "--output-dir",
                str(output_dir),
            ],
            check=True,
            env=env,
        )
        assert len(list(output_dir.glob("*.yaml"))) == 16 * 6 * 5


def test_all_registered_models_instantiate():
    model_registry = load_config("configs/model_registry.yaml")
    for item in model_registry["models"]:
        model = make_model(item["model_config"])
        assert sum(p.numel() for p in model.parameters()) > 0


def test_structural_ablations_match_full_model():
    models = load_config("configs/model_registry.yaml")["models"]
    full = next(m["model_config"] for m in models if m["model_id"] == "structural_gt_learned_cross")
    changes = {
        "structural_gt_wo_atom_se_learned_cross": {
            "node_degree_encoding_enabled": False,
            "spatial_pos_encoding_enabled": False,
        },
        "structural_gt_wo_fragment_se_learned_cross": {
            "fragment_degree_encoding_enabled": False,
            "fragment_spatial_pos_encoding_enabled": False,
        },
        "structural_gt_learned_pooling": {"interaction_type": "pooling_mlp"},
    }
    assert [item["model_id"] for item in models[13:]] == list(changes)
    for item in models[13:]:
        expected = {**full, **changes[item["model_id"]]}
        if expected["interaction_type"] == "pooling_mlp":
            expected = {k: v for k, v in expected.items() if not k.startswith("cross_attn_")}
        config = load_config(item["pretrain_config_path"])
        assert config["model"] == item["model_config"] == expected
        assert all(expected[k] == v for k, v in item["structural_encoding"].items())


def test_formal_pretrain_learning_rate_protocols():
    gin_models = {
        "gin_zero_mean",
        "gin_zero_cross",
        "gin_learned_mean",
        "gin_learned_cross",
        "gin_degree_learned_cross",
    }
    gt_models = {
        "gt_zero_mean",
        "gt_zero_cross",
        "gt_learned_mean",
        "gt_learned_cross",
        "structural_gt_learned_cross",
        "structural_gt_spd_only_learned_cross",
        "structural_gt_degree_only_learned_cross",
        "structural_gt_wo_atom_se_learned_cross",
        "structural_gt_wo_fragment_se_learned_cross",
        "structural_gt_learned_pooling",
    }
    atom_only_models = {"atom_only_structural_gt_learned"}
    model_registry = load_config("configs/model_registry.yaml")
    for item in model_registry["models"]:
        config = load_config(item["pretrain_config_path"])
        training = config["training"]
        model_id = item["model_id"]
        if model_id in gin_models:
            assert training["learning_rate"] == 0.0001
            assert "param_group_lrs" not in training
        elif model_id in gt_models:
            assert training["learning_rate"] == 0.00008
            assert training["param_group_lrs"] == {
                "context_encoder": 0.00004,
                "fragment_blocks": 0.00004,
                "node_predictor": 0.00008,
                "fragment_predictor": 0.00008,
            }
        elif model_id in atom_only_models:
            assert training["learning_rate"] == 0.00008
            assert training["param_group_lrs"] == {
                "context_encoder": 0.00004,
                "node_predictor": 0.00008,
            }
        else:
            raise AssertionError(f"Unexpected model id: {model_id}")


if __name__ == "__main__":
    test_registry_has_16_models_and_example_configs()
    test_example_finetune_configs_load_and_models_instantiate()
    test_generate_finetune_configs_can_create_full_matrix()
    test_all_registered_models_instantiate()
    test_formal_pretrain_learning_rate_protocols()
    test_structural_ablations_match_full_model()
    print("test_registry_passed")
