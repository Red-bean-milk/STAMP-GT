"""Downstream fine-tuning loop, split handling, and metrics."""

from __future__ import annotations

from random import Random
import json
from functools import partial
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import roc_auc_score
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from stampgt.data import MoleculeGraphDataset, collate_graphs
from stampgt.models import MolecularPropertyPredictor
from stampgt.utils import (
    MetricTracker,
    compare_structural_config_summaries,
    ensure_dir,
    standard_scaffold_balanced_split_indices,
    load_state_dict_with_structural_checks,
    resolve_model_structural_config,
    scaffold_split_indices,
    structural_encoding_enabled,
)
from stampgt.utils.scaffold import generate_scaffold

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    try:
        from tensorboardX import SummaryWriter  # type: ignore[assignment]
    except ImportError:
        SummaryWriter = None


def _collate_options_from_model_config(model_config: dict[str, Any]) -> dict[str, bool]:
    """Collate options from model config."""

    structural_config = resolve_model_structural_config(model_config)
    atom_only_enabled = bool(model_config.get("atom_only_enabled", False))
    return {
        "include_node_spatial_pos": bool(structural_config["spatial_pos_encoding_enabled"]),
        "include_fragment_spatial_pos": (
            False
            if atom_only_enabled
            else bool(structural_config["fragment_spatial_pos_encoding_enabled"])
        ),
        "include_node_degree_buckets": bool(structural_config["node_degree_encoding_enabled"]),
        "include_fragment_degree_buckets": (
            False
            if atom_only_enabled
            else bool(structural_config["fragment_degree_encoding_enabled"])
        ),
    }


def _apply_dataloader_runtime_kwargs(
    loader_kwargs: dict[str, Any],
    training_config: dict[str, Any],
) -> None:
    """Apply dataloader runtime kwargs."""

    if "pin_memory" in training_config:
        loader_kwargs["pin_memory"] = bool(training_config["pin_memory"])
    num_workers = int(training_config.get("num_workers", 0))
    if num_workers > 0 and "persistent_workers" in training_config:
        loader_kwargs["persistent_workers"] = bool(training_config["persistent_workers"])
    if num_workers > 0 and "prefetch_factor" in training_config:
        loader_kwargs["prefetch_factor"] = int(training_config["prefetch_factor"])


def _build_finetune_dataloader(
    dataset: Subset,
    training_config: dict[str, Any],
    shuffle: bool,
    drop_last: bool = False,
    collate_options: dict[str, bool] | None = None,
) -> DataLoader:
    """Build finetune dataloader."""

    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": training_config["batch_size"],
        "shuffle": shuffle,
        "num_workers": training_config.get("num_workers", 0),
        "collate_fn": partial(collate_graphs, **(collate_options or {})),
        "drop_last": bool(drop_last),
    }
    _apply_dataloader_runtime_kwargs(loader_kwargs=loader_kwargs, training_config=training_config)
    return DataLoader(**loader_kwargs)


GateValue = float | dict[str, float]


def get_readout_gate_value(model: torch.nn.Module) -> GateValue | None:
    """Get readout gate value."""

    module = getattr(model, "module", model)
    if getattr(module, "readout_type", None) != "atom_mean_gated_atom_conditioned_fragment_attn":
        return None
    readout = getattr(module, "condfrag_readout", None)
    if readout is None:
        return None
    gate_type = getattr(readout, "gate_type", "global_scalar")
    gate_logit = getattr(readout, "gate_logit", None)
    if gate_type == "global_scalar":
        if gate_logit is None:
            return None
        with torch.no_grad():
            return float(torch.sigmoid(gate_logit.detach()).cpu().item())
    gate_stats_fn = getattr(readout, "get_gate_stats", None)
    if callable(gate_stats_fn):
        return gate_stats_fn()
    if gate_logit is None:
        return None
    with torch.no_grad():
        return float(torch.sigmoid(gate_logit.detach()).cpu().item())


def _gate_stats_from_value(value: GateValue | None) -> dict[str, float] | None:
    """Gate stats from value."""

    if value is None:
        return None
    if isinstance(value, dict):
        mean_value = float(value.get("mean", value.get("gate", 0.0)))
        return {
            "mean": mean_value,
            "std": float(value.get("std", 0.0)),
            "min": float(value.get("min", mean_value)),
            "max": float(value.get("max", mean_value)),
        }
    scalar = float(value)
    return {"mean": scalar, "std": 0.0, "min": scalar, "max": scalar}


def _gate_summary_fields(prefix: str, value: GateValue | dict[str, float] | None) -> dict[str, float]:
    """Gate summary fields."""

    stats = _gate_stats_from_value(value)
    if stats is None:
        return {}
    return {
        f"{prefix}_mean": float(stats["mean"]),
        f"{prefix}_std": float(stats["std"]),
        f"{prefix}_min": float(stats["min"]),
        f"{prefix}_max": float(stats["max"]),
    }


def _get_last_readout_gate_values(model: torch.nn.Module) -> torch.Tensor | None:
    """Get last readout gate values."""

    module = getattr(model, "module", model)
    if getattr(module, "readout_type", None) != "atom_mean_gated_atom_conditioned_fragment_attn":
        return None
    readout = getattr(module, "condfrag_readout", None)
    if readout is None:
        return None
    values = getattr(readout, "last_gate_values", None)
    if values is None:
        gate_value = get_readout_gate_value(model)
        stats = _gate_stats_from_value(gate_value)
        if stats is None:
            return None
        return torch.tensor([float(stats["mean"])])
    return values.detach().reshape(-1).cpu().float()


def _summarize_gate_values(values: list[torch.Tensor]) -> dict[str, float] | None:
    """Summarize gate values."""

    clean = [value.reshape(-1).float() for value in values if value is not None and value.numel() > 0]
    if not clean:
        return None
    merged = torch.cat(clean, dim=0)
    return {
        "mean": float(merged.mean().item()),
        "std": float(merged.std(unbiased=False).item()) if merged.numel() > 1 else 0.0,
        "min": float(merged.min().item()),
        "max": float(merged.max().item()),
    }


def _subsample_train_indices(
    train_indices: list[int],
    *,
    subset_ratio: float,
    random_seed: int | None,
) -> list[int]:
    """Subsample train indices."""

    if subset_ratio <= 0.0 or subset_ratio > 1.0:
        raise ValueError(f"train_subset_ratio must be in (0, 1], got {subset_ratio}")
    if subset_ratio >= 1.0:
        return list(train_indices)

    target_size = max(1, int(round(len(train_indices) * subset_ratio)))
    rng = Random(None if random_seed is None else int(random_seed))
    shuffled_indices = list(train_indices)
    rng.shuffle(shuffled_indices)
    return sorted(shuffled_indices[:target_size])


def _move_scaffold_groups(
    *,
    smiles_list: list[str],
    source_indices: list[int],
    target_indices: list[int],
    target_min_size: int,
) -> tuple[list[int], list[int], list[dict[str, int | str]]]:
    """Move scaffold groups."""

    if len(target_indices) >= target_min_size:
        return source_indices, target_indices, []

    scaffold_to_indices: dict[str, list[int]] = {}
    for index in source_indices:
        scaffold = generate_scaffold(smiles_list[index])
        scaffold_to_indices.setdefault(scaffold, []).append(index)

    moved: list[dict[str, int | str]] = []
    remaining = set(source_indices)
    target = list(target_indices)
    candidate_groups = sorted(
        (sorted(indices) for indices in scaffold_to_indices.values()),
        key=lambda indices: (len(indices), min(indices)),
    )
    for group in candidate_groups:
        if len(target) >= target_min_size:
            break
        if len(remaining) <= len(group):
            continue
        for index in group:
            remaining.remove(index)
        target.extend(group)
        moved.append(
            {
                "scaffold": generate_scaffold(smiles_list[group[0]]),
                "num_samples": len(group),
                "min_index": min(group),
            }
        )

    return sorted(remaining), sorted(target), moved


def _ensure_nonempty_scaffold_split(
    *,
    smiles_list: list[str],
    train_idx: list[int],
    valid_idx: list[int],
    test_idx: list[int],
    frac_valid: float,
    frac_test: float,
) -> tuple[list[int], list[int], list[int], list[dict[str, Any]]]:
    """Ensure nonempty scaffold split."""

    adjustments: list[dict[str, Any]] = []
    num_samples = len(smiles_list)
    min_valid_size = max(1, int(round(frac_valid * num_samples)))
    min_test_size = max(1, int(round(frac_test * num_samples)))

    if not valid_idx:
        before = {"train": len(train_idx), "valid": len(valid_idx), "test": len(test_idx)}
        train_idx, valid_idx, moved = _move_scaffold_groups(
            smiles_list=smiles_list,
            source_indices=train_idx,
            target_indices=valid_idx,
            target_min_size=min_valid_size,
        )
        adjustments.append(
            {
                "target_split": "valid",
                "before": before,
                "after": {"train": len(train_idx), "valid": len(valid_idx), "test": len(test_idx)},
                "moved_from": "train",
                "moved_scaffold_groups": moved,
            }
        )

    if not test_idx:
        before = {"train": len(train_idx), "valid": len(valid_idx), "test": len(test_idx)}
        train_idx, test_idx, moved = _move_scaffold_groups(
            smiles_list=smiles_list,
            source_indices=train_idx,
            target_indices=test_idx,
            target_min_size=min_test_size,
        )
        adjustments.append(
            {
                "target_split": "test",
                "before": before,
                "after": {"train": len(train_idx), "valid": len(valid_idx), "test": len(test_idx)},
                "moved_from": "train",
                "moved_scaffold_groups": moved,
            }
        )

    return train_idx, valid_idx, test_idx, adjustments


def _resolve_finetune_split(
    *,
    dataset: MoleculeGraphDataset,
    config: dict[str, Any],
) -> tuple[list[int], list[int], list[int], dict[str, Any], list[dict[str, Any]]]:
    """Resolve finetune split."""

    split_config = config["split"]
    split_type = str(split_config.get("type", "random_scaffold")).lower()
    frac_train = float(split_config["train"])
    frac_valid = float(split_config["valid"])
    frac_test = float(split_config["test"])
    smiles = dataset.smiles_list()
    split_adjustments: list[dict[str, Any]] = []

    if split_type in {"random_scaffold", "scaffold"}:
        random_seed = split_config.get("seed") if split_type == "random_scaffold" else None
        train_idx, valid_idx, test_idx = scaffold_split_indices(
            smiles,
            frac_train=frac_train,
            frac_valid=frac_valid,
            frac_test=frac_test,
            random_seed=random_seed,
        )
        split_metadata: dict[str, Any] = {
            "split_type": split_type,
            "seed": None if random_seed is None else int(random_seed),
            "sizes": [frac_train, frac_valid, frac_test],
            "protocol": "project_scaffold_split",
        }
    elif split_type == "standard_scaffold_balanced":
        num_folds = int(split_config.get("num_folds", 5))
        fold_index = int(split_config.get("fold_index", 0))
        if fold_index < 0 or fold_index >= num_folds:
            raise ValueError(f"fold_index must be in [0, {num_folds}), got {fold_index}")
        seed_base = int(split_config.get("seed", 0))
        standard_seed = seed_base + fold_index
        train_idx, valid_idx, test_idx, split_metadata = standard_scaffold_balanced_split_indices(
            smiles,
            sizes=(frac_train, frac_valid, frac_test),
            seed=standard_seed,
        )
        split_metadata.update(
            {
                "protocol": "standard",
                "standard_split_type": "scaffold_balanced",
                "num_folds": num_folds,
                "fold_index": fold_index,
                "seed_base": seed_base,
                "standard_seed": standard_seed,
                "fold_seeds": [seed_base + index for index in range(num_folds)],
            }
        )
    else:
        raise ValueError(f"Unsupported finetune split type: {split_type}")

    if bool(split_config.get("ensure_nonempty", False)) and (
        not train_idx or not valid_idx or not test_idx
    ):
        train_idx, valid_idx, test_idx, split_adjustments = _ensure_nonempty_scaffold_split(
            smiles_list=smiles,
            train_idx=train_idx,
            valid_idx=valid_idx,
            test_idx=test_idx,
            frac_valid=frac_valid,
            frac_test=frac_test,
        )
        split_metadata["ensure_nonempty_adjusted"] = bool(split_adjustments)
    return train_idx, valid_idx, test_idx, split_metadata, split_adjustments


def _metric_protocol(config: dict[str, Any]) -> str:
    """Metric protocol."""

    return str(
        config.get("evaluation", {}).get(
            "protocol",
            config.get("metric", {}).get("protocol", "project"),
        )
    ).lower()


def _primary_metric_name(task_type: str, metric_protocol: str) -> str:
    if metric_protocol == "standard":
        return "rmse" if task_type == "regression" else "auc"
    return "rmse" if task_type == "regression" else "roc_auc"


def run_finetuning(config: dict[str, Any]) -> Path:
    """Run finetuning."""

    output_dir = ensure_dir(config["output_dir"])
    dataset = MoleculeGraphDataset(
        csv_path=config["data"]["csv_path"],
        smiles_column=config["data"].get("smiles_column"),
        target_columns=config["data"].get("target_columns"),
        max_samples=config["data"].get("max_samples"),
    )
    train_idx, valid_idx, test_idx, split_metadata, split_adjustments = _resolve_finetune_split(
        dataset=dataset,
        config=config,
    )
    if not train_idx or not valid_idx or not test_idx:
        raise ValueError(
            "Scaffold split produced an empty subset: "
            f"train={len(train_idx)}, valid={len(valid_idx)}, test={len(test_idx)}. "
            "Please increase dataset size, adjust split ratios, or use a different split seed."
        )
    if split_adjustments:
        print(
            "[finetune] scaffold split adjusted to keep train/valid/test non-empty "
            f"adjustments={json.dumps(split_adjustments, ensure_ascii=False)}"
        )
    split_summary = {
        **split_metadata,
        "train_size": int(len(train_idx)),
        "valid_size": int(len(valid_idx)),
        "test_size": int(len(test_idx)),
        "train_indices": [int(index) for index in train_idx],
        "valid_indices": [int(index) for index in valid_idx],
        "test_indices": [int(index) for index in test_idx],
        "adjustments": split_adjustments,
    }
    (output_dir / "split_summary.json").write_text(
        json.dumps(split_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    full_train_idx = list(train_idx)
    train_subset_ratio = float(config["split"].get("train_subset_ratio", 1.0))
    train_subset_seed = config["split"].get("train_subset_seed", config["split"].get("seed"))
    train_idx = _subsample_train_indices(
        train_indices=train_idx,
        subset_ratio=train_subset_ratio,
        random_seed=None if train_subset_seed is None else int(train_subset_seed),
    )
    if not train_idx:
        raise ValueError(
            "Train subset sampling produced an empty training set. "
            f"full_train={len(full_train_idx)}, ratio={train_subset_ratio}"
        )
    print(
        "[finetune] split "
        f"train_full={len(full_train_idx)} train_effective={len(train_idx)} "
        f"valid={len(valid_idx)} test={len(test_idx)} "
            f"train_subset_ratio={train_subset_ratio:.4f}"
    )

    collate_options = _collate_options_from_model_config(config.get("model", {}))
    train_drop_last = bool(
        config["training"].get("drop_last", config["training"].get("train_drop_last", False))
    )
    train_loader = _build_finetune_dataloader(
        dataset=Subset(dataset, train_idx),
        training_config=config["training"],
        shuffle=True,
        drop_last=train_drop_last,
        collate_options=collate_options,
    )
    valid_loader = _build_finetune_dataloader(
        dataset=Subset(dataset, valid_idx),
        training_config=config["training"],
        shuffle=False,
        collate_options=collate_options,
    )
    test_loader = _build_finetune_dataloader(
        dataset=Subset(dataset, test_idx),
        training_config=config["training"],
        shuffle=False,
        collate_options=collate_options,
    )

    device = torch.device(config.get("device", "cpu"))
    readout_config = config["model"].get("atom_frag_attn", {})
    condfrag_readout_config = config["model"].get("atom_mean_gated_atom_conditioned_fragment_attn", {})
    readout_residual_branch_layernorm = readout_config.get(
        "residual_branch_layernorm",
        readout_config.get("use_layernorm", False),
    )
    structural_config = resolve_model_structural_config(config.get("model", {}))
    model = MolecularPropertyPredictor(
        node_feature_dim=dataset.node_feature_dim,
        hidden_dim=config["model"]["hidden_dim"],
        context_layers=config["model"]["context_layers"],
        fragment_insert_layers=config["model"]["fragment_insert_layers"],
        fragment_gnn_layers=config["model"]["fragment_gnn_layers"],
        num_tasks=dataset.num_tasks,
        edge_feature_dim=dataset.edge_feature_dim,
        backbone_gnn_type=config["model"].get("backbone_gnn_type", "gin"),
        fragment_gnn_type=config["model"].get("fragment_gnn_type", "gin"),
        backbone_num_heads=config["model"].get("backbone_num_heads"),
        backbone_ffn_dim=config["model"].get("backbone_ffn_dim"),
        backbone_dropout=config["model"].get("backbone_dropout", 0.1),
        backbone_attention_bias=config["model"].get("backbone_attention_bias", "edge"),
        node_degree_encoding_enabled=structural_config["node_degree_encoding_enabled"],
        node_degree_max_bucket=structural_config["node_degree_max_bucket"],
        fragment_degree_encoding_enabled=structural_config["fragment_degree_encoding_enabled"],
        fragment_degree_max_bucket=structural_config["fragment_degree_max_bucket"],
        spatial_pos_encoding_enabled=structural_config["spatial_pos_encoding_enabled"],
        max_shortest_path_distance=structural_config["max_shortest_path_distance"],
        fragment_spatial_pos_encoding_enabled=structural_config["fragment_spatial_pos_encoding_enabled"],
        fragment_max_shortest_path_distance=structural_config["fragment_max_shortest_path_distance"],
        atom_only_enabled=bool(config["model"].get("atom_only_enabled", False)),
        interaction_type=config["model"].get("interaction_type", "pooling_mlp"),
        cross_attn_num_heads=config["model"].get("cross_attn_num_heads"),
        cross_attn_dropout=config["model"].get("cross_attn_dropout", 0.1),
        cross_attn_ffn_hidden_dim=config["model"].get("cross_attn_ffn_hidden_dim"),
        cross_attn_use_layernorm=config["model"].get("cross_attn_use_layernorm", True),
        cross_attn_directions=config["model"].get("cross_attn_directions", "both"),
        readout_type=config["model"].get("readout_type", "mean"),
        readout_attn_hidden_dim=readout_config.get("attn_hidden_dim", 128),
        readout_attn_heads=readout_config.get("attn_heads", 4),
        readout_fusion_hidden_dim=readout_config.get("fusion_hidden_dim", 512),
        readout_fusion_num_layers=readout_config.get("fusion_num_layers", 2),
        readout_dropout=readout_config.get("dropout", 0.1),
        readout_proj_hidden_dim=readout_config.get("proj_hidden_dim", 300),
        readout_proj_num_layers=readout_config.get("proj_num_layers", 1),
        readout_gate_type=readout_config.get("gate_type", "scalar_sigmoid"),
        readout_atom_gate_init=readout_config.get("atom_gate_init", 0.1),
        readout_frag_gate_init=readout_config.get("frag_gate_init", 0.05),
        readout_residual_branch_layernorm=readout_residual_branch_layernorm,
        condfrag_attn_hidden_dim=condfrag_readout_config.get("attn_hidden_dim", 64),
        condfrag_attn_heads=condfrag_readout_config.get("attn_heads", 1),
        condfrag_dropout=condfrag_readout_config.get("dropout", 0.2),
        condfrag_gate_init=condfrag_readout_config.get("gate_init", 0.05),
        condfrag_gate_type=condfrag_readout_config.get("gate_type", "global_scalar"),
        condfrag_fragment_detach=condfrag_readout_config.get("fragment_detach", False),
        condfrag_use_layernorm=condfrag_readout_config.get("use_layernorm", True),
        condfrag_head_pool=condfrag_readout_config.get("head_pool", "mean"),
    ).to(device)

    pretrained_checkpoint = config.get("pretrained_checkpoint")
    if pretrained_checkpoint:
        checkpoint = torch.load(pretrained_checkpoint, map_location="cpu", weights_only=False)
        checkpoint_structural_config = checkpoint.get("model_structural_config_summary")
        if checkpoint_structural_config is None and "config" in checkpoint:
            checkpoint_structural_config = resolve_model_structural_config(
                checkpoint.get("config", {}).get("model", {})
            )
        allow_mismatch = bool(config.get("allow_mismatch_checkpoint", False))
        compare_structural_config_summaries(
            checkpoint_summary=checkpoint_structural_config,
            current_summary=structural_config,
            allow_mismatch=allow_mismatch,
        )
        incompatible = load_state_dict_with_structural_checks(
            module=model.encoder,
            state_dict=checkpoint["context_encoder_state_dict"],
            strict=False,
            allow_mismatch=allow_mismatch,
            structural_enabled=structural_encoding_enabled(structural_config),
            module_label="finetune_encoder",
        )
        if incompatible.missing_keys or incompatible.unexpected_keys:
            print(
                "[finetune] pretrained checkpoint loaded with "
                f"missing_keys={list(incompatible.missing_keys)} "
                f"unexpected_keys={list(incompatible.unexpected_keys)}"
            )

    initial_readout_gate = (
        float(condfrag_readout_config.get("gate_init", 0.05))
        if config["model"].get("readout_type", "mean") == "atom_mean_gated_atom_conditioned_fragment_attn"
        else get_readout_gate_value(model)
    )
    initial_gate_stats = _gate_stats_from_value(initial_readout_gate)
    if initial_gate_stats is not None:
        actual_initial_gate = get_readout_gate_value(model)
        actual_initial_gate_stats = _gate_stats_from_value(actual_initial_gate)
        print(
            "[finetune] readout_gate "
            f"initial_gate={initial_readout_gate:.6f} "
            f"actual_initial_gate_mean={actual_initial_gate_stats['mean']:.6f}"
        )

    optimizer = Adam(model.parameters(), lr=config["training"]["learning_rate"])
    task_type = config["task"]["type"]
    metric_protocol = _metric_protocol(config)
    primary_metric_name = _primary_metric_name(task_type, metric_protocol)

    history: list[dict[str, float]] = []
    best_valid_metric = float("inf") if task_type == "regression" else float("-inf")
    best_epoch: int | None = None
    best_epoch_gate: dict[str, float] | None = None
    final_epoch_gate: dict[str, float] | None = None
    best_checkpoint_path = output_dir / "stampgt_finetune_best.pt"
    save_best_checkpoint = bool(config["training"].get("save_best_checkpoint", True))
    best_state_payload: dict[str, Any] | None = None
    writer = _create_summary_writer(config=config, output_dir=output_dir)

    try:
        for epoch in range(1, config["training"]["epochs"] + 1):
            train_metrics = _run_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                device=device,
                task_type=task_type,
                training=True,
                metric_protocol=metric_protocol,
            )
            valid_metrics = _run_epoch(
                model=model,
                dataloader=valid_loader,
                optimizer=None,
                device=device,
                task_type=task_type,
                training=False,
                metric_protocol=metric_protocol,
            )

            current_readout_gate = (
                {
                    "mean": float(valid_metrics["fragment_gate_mean"]),
                    "std": float(valid_metrics["fragment_gate_std"]),
                    "min": float(valid_metrics["fragment_gate_min"]),
                    "max": float(valid_metrics["fragment_gate_max"]),
                }
                if "fragment_gate_mean" in valid_metrics
                else _gate_stats_from_value(get_readout_gate_value(model))
            )
            summary = {
                "epoch": float(epoch),
                **{f"train_{name}": value for name, value in train_metrics.items()},
                **{f"valid_{name}": value for name, value in valid_metrics.items()},
            }
            if current_readout_gate is not None:
                final_epoch_gate = current_readout_gate
                summary["initial_gate"] = float(initial_readout_gate)
                summary["fragment_gate"] = float(current_readout_gate["mean"])
                summary.update(_gate_summary_fields("fragment_gate", current_readout_gate))
            history.append(summary)
            _log_epoch_to_tensorboard(
                writer=writer,
                epoch=epoch,
                train_metrics=train_metrics,
                valid_metrics=valid_metrics,
                learning_rate=float(optimizer.param_groups[0]["lr"]),
                readout_gate=current_readout_gate,
            )
            print(
                f"[finetune] epoch={epoch} "
                + " ".join(f"{name}={value:.4f}" for name, value in summary.items() if name != "epoch")
            )

            current_valid = valid_metrics[primary_metric_name]
            improved = (
                current_valid < best_valid_metric
                if task_type == "regression"
                else current_valid > best_valid_metric
            )
            if improved:
                best_valid_metric = current_valid
                best_epoch = int(epoch)
                best_epoch_gate = current_readout_gate
                checkpoint_payload: dict[str, Any] = {
                    "config": config,
                    "model_structural_config_summary": structural_config,
                    "representation_loss_scope": structural_config.get("representation_loss_scope", "node_and_fragment"),
                    "model_state_dict": (
                        model.state_dict()
                        if save_best_checkpoint
                        else {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        }
                    ),
                    "history": history,
                    "full_train_indices": full_train_idx,
                    "train_indices": train_idx,
                    "valid_indices": valid_idx,
                    "test_indices": test_idx,
                    "split_summary": split_summary,
                    "metric_protocol": metric_protocol,
                    "primary_metric_name": primary_metric_name,
                }
                if initial_readout_gate is not None:
                    checkpoint_payload["readout_gate_summary"] = {
                        "initial_gate": float(initial_readout_gate),
                        "best_epoch": int(best_epoch),
                        **_gate_summary_fields("best_epoch_gate", best_epoch_gate),
                        "best_epoch_gate": None if best_epoch_gate is None else float(best_epoch_gate["mean"]),
                        "final_epoch_gate": None,
                    }
                if save_best_checkpoint:
                    torch.save(checkpoint_payload, best_checkpoint_path)
                else:
                    best_state_payload = checkpoint_payload

        if final_epoch_gate is None:
            final_epoch_gate = _gate_stats_from_value(get_readout_gate_value(model))
        if save_best_checkpoint:
            best_state = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
        elif best_state_payload is not None:
            best_state = best_state_payload
        else:
            raise RuntimeError("No best validation checkpoint/state was recorded during finetuning.")
        if initial_readout_gate is not None:
            best_state["readout_gate_summary"] = {
                "initial_gate": float(initial_readout_gate),
                "best_epoch": None if best_epoch is None else int(best_epoch),
                **_gate_summary_fields("best_epoch_gate", best_epoch_gate),
                **_gate_summary_fields("final_epoch_gate", final_epoch_gate),
                "best_epoch_gate": None if best_epoch_gate is None else float(best_epoch_gate["mean"]),
                "final_epoch_gate": None if final_epoch_gate is None else float(final_epoch_gate["mean"]),
            }
            best_state["history"] = history
            if save_best_checkpoint:
                torch.save(best_state, best_checkpoint_path)
        model.load_state_dict(best_state["model_state_dict"])
        test_metrics = _run_epoch(
            model=model,
            dataloader=test_loader,
            optimizer=None,
            device=device,
            task_type=task_type,
            training=False,
            metric_protocol=metric_protocol,
        )
        test_summary = {f"test_{name}": value for name, value in test_metrics.items()}
        if initial_readout_gate is not None:
            test_summary.update(
                {
                    "initial_gate": float(initial_readout_gate),
                    **_gate_summary_fields("best_epoch_gate", best_epoch_gate),
                    **_gate_summary_fields("final_epoch_gate", final_epoch_gate),
                    "best_epoch_gate": None if best_epoch_gate is None else float(best_epoch_gate["mean"]),
                    "final_epoch_gate": None if final_epoch_gate is None else float(final_epoch_gate["mean"]),
                }
            )
        history.append(test_summary)
        if initial_readout_gate is not None:
            best_state["history"] = history
            best_state["test_metrics"] = test_metrics
            best_state["readout_gate_summary"] = {
                "initial_gate": float(initial_readout_gate),
                "best_epoch": None if best_epoch is None else int(best_epoch),
                **_gate_summary_fields("best_epoch_gate", best_epoch_gate),
                **_gate_summary_fields("final_epoch_gate", final_epoch_gate),
                "best_epoch_gate": None if best_epoch_gate is None else float(best_epoch_gate["mean"]),
                "final_epoch_gate": None if final_epoch_gate is None else float(final_epoch_gate["mean"]),
            }
            if save_best_checkpoint:
                torch.save(best_state, best_checkpoint_path)
        _log_test_to_tensorboard(writer=writer, test_metrics=test_metrics)
        (output_dir / "finetune_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            "[finetune] test "
            + " ".join(f"{name}={value:.4f}" for name, value in test_metrics.items())
        )
        return best_checkpoint_path
    finally:
        if writer is not None:
            writer.close()


def _run_epoch(
    model: MolecularPropertyPredictor,
    dataloader: DataLoader,
    optimizer: Adam | None,
    device: torch.device,
    task_type: str,
    training: bool,
    metric_protocol: str = "project",
) -> dict[str, float]:
    """Run epoch."""

    tracker = MetricTracker()
    all_targets: list[torch.Tensor] = []
    all_predictions: list[torch.Tensor] = []
    all_gate_values: list[torch.Tensor] = []

    model.train(mode=training)
    progress = tqdm(dataloader, desc="train" if training else "eval", leave=False)
    for batch in progress:
        batch = batch.to(device)
        predictions = model(batch)
        gate_values = _get_last_readout_gate_values(model)
        if gate_values is not None:
            all_gate_values.append(gate_values)
        loss = compute_property_loss(predictions, batch.target, task_type)

        if training and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        tracker.update("loss", float(loss.item()), batch.num_graphs)
        all_targets.append(batch.target.detach().cpu())
        all_predictions.append(predictions.detach().cpu())

    metrics = tracker.summary()
    targets = torch.cat(all_targets, dim=0)
    predictions = torch.cat(all_predictions, dim=0)
    if task_type == "regression":
        if metric_protocol == "standard":
            metrics.update(compute_standard_regression_metrics(targets=targets, predictions=predictions))
        else:
            metrics.update(compute_regression_metrics(targets=targets, predictions=predictions))
    else:
        if metric_protocol == "standard":
            standard_auc = compute_standard_multitask_auc(targets, predictions)
            metrics["auc"] = float(standard_auc["auc"])
            metrics["roc_auc"] = float(standard_auc["auc"])
            metrics["auc_num_tasks"] = float(standard_auc["auc_num_tasks"])
            metrics["auc_nan_tasks"] = float(standard_auc["auc_nan_tasks"])
            for task_idx, score in enumerate(standard_auc["per_task_auc"]):
                if score is not None:
                    metrics[f"auc_task_{task_idx}"] = float(score)
        else:
            metrics["roc_auc"] = compute_multitask_roc_auc(targets, predictions)
    gate_stats = _summarize_gate_values(all_gate_values)
    if gate_stats is not None:
        metrics.update(_gate_summary_fields("fragment_gate", gate_stats))
    return metrics


def _create_summary_writer(
    config: dict[str, Any],
    output_dir: Path,
) -> SummaryWriter | None:
    """Create summary writer."""

    training_config = config.get("training", {})
    if not bool(training_config.get("tensorboard", False)):
        return None
    if SummaryWriter is None:
        raise ImportError(
            "TensorBoard logging requested, but neither torch.utils.tensorboard nor tensorboardX is available."
        )
    tensorboard_dir = training_config.get("tensorboard_dir")
    if tensorboard_dir is None:
        tensorboard_dir = output_dir / "tensorboard"
    return SummaryWriter(log_dir=str(tensorboard_dir))


def _log_epoch_to_tensorboard(
    *,
    writer: SummaryWriter | None,
    epoch: int,
    train_metrics: dict[str, float],
    valid_metrics: dict[str, float],
    learning_rate: float,
    readout_gate: GateValue | dict[str, float] | None = None,
) -> None:
    """Log epoch to tensorboard."""

    if writer is None:
        return
    writer.add_scalar("train/loss", float(train_metrics["loss"]), epoch)
    writer.add_scalar("valid/loss", float(valid_metrics["loss"]), epoch)
    writer.add_scalar("learning_rate", float(learning_rate), epoch)
    for metric_name in ("rmse", "mae", "r2", "roc_auc"):
        if metric_name in train_metrics:
            writer.add_scalar(f"train/{metric_name}", float(train_metrics[metric_name]), epoch)
        if metric_name in valid_metrics:
            writer.add_scalar(f"valid/{metric_name}", float(valid_metrics[metric_name]), epoch)
    gate_stats = _gate_stats_from_value(readout_gate)
    if gate_stats is not None:
        writer.add_scalar("readout/fragment_gate", float(gate_stats["mean"]), epoch)
        writer.add_scalar("readout/fragment_gate_mean", float(gate_stats["mean"]), epoch)
        writer.add_scalar("readout/fragment_gate_std", float(gate_stats["std"]), epoch)
        writer.add_scalar("readout/fragment_gate_min", float(gate_stats["min"]), epoch)
        writer.add_scalar("readout/fragment_gate_max", float(gate_stats["max"]), epoch)


def _log_test_to_tensorboard(
    *,
    writer: SummaryWriter | None,
    test_metrics: dict[str, float],
) -> None:
    """Log test to tensorboard."""

    if writer is None:
        return
    for metric_name, metric_value in test_metrics.items():
        writer.add_scalar(f"test/{metric_name}", float(metric_value), 1)


def compute_property_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    task_type: str,
) -> torch.Tensor:
    """Compute property loss."""

    mask = ~torch.isnan(targets)
    if task_type == "regression":
        squared_error = (predictions - targets) ** 2
        return torch.nanmean(squared_error[mask])
    logits = predictions[mask]
    labels = targets[mask]
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)


def compute_multitask_roc_auc(targets: torch.Tensor, predictions: torch.Tensor) -> float:
    """Compute multitask roc auc."""

    aucs: list[float] = []
    for task_idx in range(targets.size(1)):
        task_targets = targets[:, task_idx]
        task_predictions = predictions[:, task_idx]
        valid_mask = ~torch.isnan(task_targets)
        if valid_mask.sum() < 2:
            continue
        unique_labels = torch.unique(task_targets[valid_mask])
        if unique_labels.numel() < 2:
            continue
        aucs.append(
            roc_auc_score(
                task_targets[valid_mask].numpy(),
                task_predictions[valid_mask].numpy(),
            )
        )
    if not aucs:
        return 0.0
    return float(sum(aucs) / len(aucs))


def compute_standard_multitask_auc(
    targets: torch.Tensor,
    predictions: torch.Tensor,
) -> dict[str, Any]:
    """Compute standard multitask auc."""

    probabilities = torch.sigmoid(predictions).detach().cpu()
    targets = targets.detach().cpu()
    per_task_auc: list[float | None] = []
    valid_counts: list[int] = []
    positive_counts: list[int] = []
    negative_counts: list[int] = []

    for task_idx in range(targets.size(1)):
        task_targets = targets[:, task_idx]
        task_predictions = probabilities[:, task_idx]
        valid_mask = ~torch.isnan(task_targets)
        valid_targets = task_targets[valid_mask].numpy().tolist()
        valid_predictions = task_predictions[valid_mask].numpy().tolist()
        valid_counts.append(int(len(valid_targets)))
        positive_counts.append(int(sum(1 for value in valid_targets if int(value) == 1)))
        negative_counts.append(int(sum(1 for value in valid_targets if int(value) == 0)))

        if len(valid_targets) == 0:
            per_task_auc.append(None)
            continue
        if all(target == 0 for target in valid_targets) or all(target == 1 for target in valid_targets):
            per_task_auc.append(None)
            continue
        if all(pred == 0 for pred in valid_predictions) or all(pred == 1 for pred in valid_predictions):
            per_task_auc.append(None)
            continue
        per_task_auc.append(float(roc_auc_score(valid_targets, valid_predictions)))

    valid_scores = [score for score in per_task_auc if score is not None]
    return {
        "auc": float(sum(valid_scores) / len(valid_scores)) if valid_scores else float("nan"),
        "auc_num_tasks": int(len(valid_scores)),
        "auc_nan_tasks": int(len(per_task_auc) - len(valid_scores)),
        "per_task_auc": per_task_auc,
        "per_task_valid_counts": valid_counts,
        "per_task_positive_counts": positive_counts,
        "per_task_negative_counts": negative_counts,
    }


def compute_standard_regression_metrics(
    targets: torch.Tensor,
    predictions: torch.Tensor,
) -> dict[str, float]:
    """Compute standard regression metrics."""

    targets = targets.detach().cpu()
    predictions = predictions.detach().cpu()
    task_rmse: list[float] = []
    task_mae: list[float] = []
    task_r2: list[float] = []
    for task_idx in range(targets.size(1)):
        task_targets = targets[:, task_idx]
        task_predictions = predictions[:, task_idx]
        valid_mask = ~torch.isnan(task_targets)
        if int(valid_mask.sum().item()) == 0:
            continue
        valid_targets = task_targets[valid_mask].numpy().tolist()
        valid_predictions = task_predictions[valid_mask].numpy().tolist()
        task_rmse.append(float(mean_squared_error(valid_targets, valid_predictions) ** 0.5))
        task_mae.append(float(mean_absolute_error(valid_targets, valid_predictions)))
        task_r2.append(float(r2_score(valid_targets, valid_predictions)))
    if not task_rmse:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}
    return {
        "rmse": float(sum(task_rmse) / len(task_rmse)),
        "mae": float(sum(task_mae) / len(task_mae)),
        "r2": float(sum(task_r2) / len(task_r2)),
        "rmse_num_tasks": float(len(task_rmse)),
    }


def compute_regression_metrics(
    targets: torch.Tensor,
    predictions: torch.Tensor,
) -> dict[str, float]:
    """Compute regression metrics."""

    task_rmses: list[float] = []
    task_maes: list[float] = []
    task_r2s: list[float] = []

    for task_idx in range(targets.size(1)):
        task_targets = targets[:, task_idx]
        task_predictions = predictions[:, task_idx]
        valid_mask = ~torch.isnan(task_targets)
        if valid_mask.sum() == 0:
            continue

        valid_targets = task_targets[valid_mask]
        valid_predictions = task_predictions[valid_mask]
        errors = valid_predictions - valid_targets
        rmse = torch.sqrt(torch.mean(errors**2)).item()
        mae = torch.mean(torch.abs(errors)).item()

        target_mean = torch.mean(valid_targets)
        ss_res = torch.sum(errors**2)
        ss_tot = torch.sum((valid_targets - target_mean) ** 2)
        if float(ss_tot.item()) <= 0.0:
            r2 = 0.0
        else:
            r2 = float((1.0 - ss_res / ss_tot).item())

        task_rmses.append(float(rmse))
        task_maes.append(float(mae))
        task_r2s.append(float(r2))

    if not task_rmses:
        return {
            "rmse": 0.0,
            "mae": 0.0,
            "r2": 0.0,
        }

    return {
        "rmse": float(sum(task_rmses) / len(task_rmses)),
        "mae": float(sum(task_maes) / len(task_maes)),
        "r2": float(sum(task_r2s) / len(task_r2s)),
    }
