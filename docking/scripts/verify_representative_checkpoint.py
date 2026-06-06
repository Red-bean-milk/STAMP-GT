#!/usr/bin/env python3
"""Verify the BACE representative molecule with the packaged checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from rdkit import Chem


DOCKING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stampgt.data import MoleculeGraphDataset, collate_graphs  # noqa: E402
from stampgt.models import MolecularPropertyPredictor  # noqa: E402
from stampgt.utils import resolve_model_structural_config  # noqa: E402


DEFAULT_CHECKPOINT = DOCKING_ROOT / "checkpoints/bace_representative_structural_gt_downstream_best.pt"
DEFAULT_METADATA = DOCKING_ROOT / "inputs/bace_representative_metadata.json"
DEFAULT_BACE_CSV = REPO_ROOT / "data/moleculenet/bace.csv"
DEFAULT_REPORT = DOCKING_ROOT / "outputs/checkpoint_verification.json"


def canonicalize(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse representative SMILES: {smiles}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def collate_options_from_model_config(model_config: dict[str, Any]) -> dict[str, bool]:
    structural_config = resolve_model_structural_config(model_config)
    atom_only = bool(model_config.get("atom_only_enabled", False))
    return {
        "include_node_spatial_pos": bool(structural_config["spatial_pos_encoding_enabled"]),
        "include_fragment_spatial_pos": (
            False if atom_only else bool(structural_config["fragment_spatial_pos_encoding_enabled"])
        ),
        "include_node_degree_buckets": bool(structural_config["node_degree_encoding_enabled"]),
        "include_fragment_degree_buckets": (
            False if atom_only else bool(structural_config["fragment_degree_encoding_enabled"])
        ),
    }


def build_model(
    *,
    checkpoint: dict[str, Any],
    dataset: MoleculeGraphDataset,
    device: torch.device,
) -> MolecularPropertyPredictor:
    model_config = checkpoint["config"]["model"]
    structural_config = resolve_model_structural_config(model_config)
    model = MolecularPropertyPredictor(
        node_feature_dim=dataset.node_feature_dim,
        hidden_dim=model_config["hidden_dim"],
        context_layers=model_config["context_layers"],
        fragment_insert_layers=model_config["fragment_insert_layers"],
        fragment_gnn_layers=model_config["fragment_gnn_layers"],
        num_tasks=dataset.num_tasks,
        edge_feature_dim=dataset.edge_feature_dim,
        backbone_gnn_type=model_config.get("backbone_gnn_type", "gin"),
        fragment_gnn_type=model_config.get("fragment_gnn_type", "gin"),
        backbone_num_heads=model_config.get("backbone_num_heads"),
        backbone_ffn_dim=model_config.get("backbone_ffn_dim"),
        backbone_dropout=model_config.get("backbone_dropout", 0.1),
        backbone_attention_bias=model_config.get("backbone_attention_bias", "edge"),
        node_degree_encoding_enabled=structural_config["node_degree_encoding_enabled"],
        node_degree_max_bucket=structural_config["node_degree_max_bucket"],
        fragment_degree_encoding_enabled=structural_config["fragment_degree_encoding_enabled"],
        fragment_degree_max_bucket=structural_config["fragment_degree_max_bucket"],
        spatial_pos_encoding_enabled=structural_config["spatial_pos_encoding_enabled"],
        max_shortest_path_distance=structural_config["max_shortest_path_distance"],
        fragment_spatial_pos_encoding_enabled=structural_config["fragment_spatial_pos_encoding_enabled"],
        fragment_max_shortest_path_distance=structural_config["fragment_max_shortest_path_distance"],
        atom_only_enabled=bool(model_config.get("atom_only_enabled", False)),
        interaction_type=model_config.get("interaction_type", "pooling_mlp"),
        cross_attn_num_heads=model_config.get("cross_attn_num_heads"),
        cross_attn_dropout=model_config.get("cross_attn_dropout", 0.1),
        cross_attn_ffn_hidden_dim=model_config.get("cross_attn_ffn_hidden_dim"),
        cross_attn_use_layernorm=model_config.get("cross_attn_use_layernorm", True),
        cross_attn_directions=model_config.get("cross_attn_directions", "both"),
        readout_type=model_config.get("readout_type", "mean"),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--bace-csv", type=Path, default=DEFAULT_BACE_CSV)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--probability-atol", type=float, default=1e-5)
    parser.add_argument("--logit-atol", type=float, default=1e-5)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    row_index = int(metadata["bace_row_index"])
    expected_probability = float(metadata["predicted_probability"])
    expected_logit = float(metadata["prediction_logit"])
    expected_smiles = str(metadata["canonical_smiles"])

    device = torch.device(args.device)
    dataset = MoleculeGraphDataset(
        csv_path=args.bace_csv,
        smiles_column="mol",
        target_columns=["Class"],
    )
    if row_index < 0 or row_index >= len(dataset):
        raise IndexError(f"Representative row index {row_index} is outside dataset size {len(dataset)}.")
    graph = dataset[row_index]
    canonical = canonicalize(graph.smiles)
    if canonical != expected_smiles:
        raise AssertionError(
            "Representative SMILES mismatch: "
            f"dataset={canonical!r}, metadata={expected_smiles!r}."
        )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    test_indices = {int(index) for index in checkpoint.get("test_indices", [])}
    if test_indices and row_index not in test_indices:
        raise AssertionError(f"Representative row index {row_index} is not in the checkpoint test split.")

    model = build_model(checkpoint=checkpoint, dataset=dataset, device=device)
    batch = collate_graphs(
        [graph],
        **collate_options_from_model_config(checkpoint["config"]["model"]),
    ).to(device)
    with torch.no_grad():
        logit = float(model(batch).detach().cpu().view(-1)[0].item())
    probability = float(torch.sigmoid(torch.tensor(logit)).item())

    logit_ok = math.isclose(logit, expected_logit, rel_tol=0.0, abs_tol=args.logit_atol)
    probability_ok = math.isclose(
        probability,
        expected_probability,
        rel_tol=0.0,
        abs_tol=args.probability_atol,
    )
    report = {
        "status": "passed" if logit_ok and probability_ok else "failed",
        "representative_id": metadata["representative_id"],
        "bace_row_index": row_index,
        "canonical_smiles": canonical,
        "checkpoint": str(args.checkpoint.relative_to(DOCKING_ROOT)),
        "expected_logit": expected_logit,
        "observed_logit": logit,
        "expected_probability": expected_probability,
        "observed_probability": probability,
        "in_checkpoint_test_split": bool(row_index in test_indices) if test_indices else None,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise AssertionError(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
