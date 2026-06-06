"""Pretraining loop and checkpointing utilities."""

from __future__ import annotations

import copy
import json
import math
import os
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

from stampgt.data import MoleculeGraphDataset, collate_graphs
from stampgt.data.graph_cache import GraphLMDBDataset, load_graph_cache_selected_indices
from stampgt.data.pretraining_lmdb import (
    LMDBPretrainingDataset,
    DEFAULT_LMDB_DATASETS,
    load_pretraining_split_record_to_graph_lookup,
    load_pretraining_split_selected_indices,
    prepare_pretraining_split_manifest,
)
from stampgt.data.pretraining_split import load_pretraining_split_manifest
from stampgt.models import MaskedHierarchicalPretrainer
from stampgt.models.modeling import sample_mask, sample_mask_with_generator
from stampgt.utils import (
    MetricTracker,
    compare_structural_config_summaries,
    ensure_dir,
    load_state_dict_with_structural_checks,
    resolve_model_structural_config,
    structural_encoding_enabled,
)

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


def _now_iso() -> str:
    """Now iso."""

    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _elapsed_seconds(started_at: float) -> float:
    """Elapsed seconds."""

    return round(max(0.0, time.perf_counter() - started_at), 3)


def _write_pretrain_run_metadata(output_dir: Path, metadata: dict[str, Any]) -> None:
    """Write pretrain run metadata."""

    (output_dir / "pretrain_run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _apply_precision_runtime_config(training_config: dict[str, Any]) -> dict[str, Any]:
    """Apply precision runtime config."""

    requested_precision = training_config.get("precision")
    if requested_precision is not None:
        requested_precision = str(requested_precision).lower()
        if requested_precision != "fp32":
            raise ValueError(
                "Unsupported training.precision: "
                f"{requested_precision}. Only explicit fp32 is currently supported."
            )

    float32_matmul_precision = training_config.get("float32_matmul_precision")
    if float32_matmul_precision is not None and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(str(float32_matmul_precision))

    allow_tf32 = training_config.get("allow_tf32")
    if allow_tf32 is not None and hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        allow_tf32_flag = bool(allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32_flag
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = allow_tf32_flag

    resolved_matmul_precision = None
    if hasattr(torch, "get_float32_matmul_precision"):
        resolved_matmul_precision = torch.get_float32_matmul_precision()

    return {
        "requested_precision": requested_precision or "default",
        "allow_tf32": (
            bool(torch.backends.cuda.matmul.allow_tf32)
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
            else None
        ),
        "cudnn_allow_tf32": (
            bool(torch.backends.cudnn.allow_tf32) if hasattr(torch.backends, "cudnn") else None
        ),
        "float32_matmul_precision": resolved_matmul_precision,
    }


def _get_ddp_context(config: dict[str, Any]) -> dict[str, Any]:
    """Get ddp context."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    requested = bool(config.get("training", {}).get("distributed", False))
    enabled = world_size > 1 or requested
    return {
        "enabled": enabled,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "is_main_process": rank == 0,
    }


def _setup_ddp(config: dict[str, Any]) -> dict[str, Any]:
    """Setup ddp."""

    ddp_context = _get_ddp_context(config)
    training_config = config.setdefault("training", {})
    global_batch_size = int(training_config["batch_size"])
    if ddp_context["enabled"]:
        world_size = int(ddp_context["world_size"])
        if world_size <= 1:
            raise RuntimeError("training.distributed=true requires launching with torchrun WORLD_SIZE > 1.")
        if global_batch_size % world_size != 0:
            raise ValueError(
                f"Global batch_size={global_batch_size} must be divisible by DDP world_size={world_size}."
            )
        if not torch.cuda.is_available():
            raise RuntimeError("DDP pretraining requires CUDA devices.")
        local_rank = int(ddp_context["local_rank"])
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend=str(training_config.get("ddp_backend", "nccl")))
        per_rank_batch_size = global_batch_size // world_size
        config["device"] = f"cuda:{local_rank}"
    else:
        per_rank_batch_size = global_batch_size
    training_config["global_batch_size"] = global_batch_size
    training_config["per_rank_batch_size"] = per_rank_batch_size
    config["ddp"] = ddp_context
    return ddp_context


def _cleanup_ddp(ddp_context: dict[str, Any]) -> None:
    """Cleanup ddp."""

    if ddp_context.get("enabled") and dist.is_initialized():
        dist.destroy_process_group()


def _is_main_process(config: dict[str, Any] | None = None) -> bool:
    """Is main process."""

    if config is None:
        return int(os.environ.get("RANK", "0")) == 0
    return bool(config.get("ddp", {}).get("is_main_process", True))


def _unwrap_pretrainer(model: MaskedHierarchicalPretrainer | DistributedDataParallel) -> MaskedHierarchicalPretrainer:
    """Unwrap pretrainer."""

    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


def _module(model: MaskedHierarchicalPretrainer | DistributedDataParallel) -> MaskedHierarchicalPretrainer:
    """Module."""

    return _unwrap_pretrainer(model)


def _ddp_barrier(ddp_context: dict[str, Any]) -> None:
    """Ddp barrier."""

    if ddp_context.get("enabled") and dist.is_initialized():
        if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl":
            dist.barrier(device_ids=[int(ddp_context.get("local_rank", 0))])
        else:
            dist.barrier()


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


def _resolve_pretraining_split(
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve pretraining split."""

    data_config = config["data"]
    split_config = dict(data_config.get("split", {}))
    if not split_config:
        return None

    split_type = str(split_config.get("type", "")).lower()
    if not split_type:
        return None
    if split_type != "scaffold":
        raise ValueError(f"Unsupported pretraining split type: {split_type}")

    source_type = str(data_config.get("source_type", "csv")).lower()
    if source_type not in {"lmdb", "graph_lmdb"}:
        raise ValueError(f"Pretraining split currently only supports lmdb/graph_lmdb, got {source_type}")

    split_seed = int(split_config.get("seed", config.get("seed", 42)))
    val_ratio = float(split_config["val_ratio"])
    manifest_path = split_config.get("manifest_path")
    dataset_names = data_config.get("lmdb_datasets")
    extract_root = split_config.get("extract_root", data_config.get("extract_root", "datasets/cache"))
    raw_source_path = (
        data_config["source_path"]
        if source_type == "lmdb"
        else split_config.get("source_path", data_config.get("raw_source_path"))
    )
    if source_type == "graph_lmdb" and manifest_path is not None and Path(manifest_path).exists():
        resolved_manifest_path = Path(manifest_path).expanduser().resolve()
        manifest = load_pretraining_split_manifest(resolved_manifest_path)
        dataset_names = list(manifest.dataset_names)
        split_seed = int(manifest.split_seed)
        val_ratio = float(manifest.val_ratio)
        raw_source_path = str(raw_source_path) if raw_source_path is not None else None
    else:
        if raw_source_path is None:
            raise ValueError("graph_lmdb split requires `data.raw_source_path` or `data.split.source_path`.")
        resolved_manifest_path = prepare_pretraining_split_manifest(
            source_path=raw_source_path,
            dataset_names=dataset_names,
            extract_root=extract_root,
            split_seed=split_seed,
            val_ratio=val_ratio,
            max_samples=data_config.get("max_samples"),
            manifest_path=manifest_path,
        )

    if source_type == "lmdb":
        train_indices = load_pretraining_split_selected_indices(
            manifest_path=resolved_manifest_path,
            split_name="train",
        )
        val_indices = load_pretraining_split_selected_indices(
            manifest_path=resolved_manifest_path,
            split_name="val",
        )
        train_sample_id_lookup = load_pretraining_split_record_to_graph_lookup(
            manifest_path=resolved_manifest_path,
            split_name="train",
        )
        val_sample_id_lookup = load_pretraining_split_record_to_graph_lookup(
            manifest_path=resolved_manifest_path,
            split_name="val",
        )
    else:
        train_indices = load_graph_cache_selected_indices(
            manifest_path=resolved_manifest_path,
            split_name="train",
        )
        val_indices = load_graph_cache_selected_indices(
            manifest_path=resolved_manifest_path,
            split_name="val",
        )
        train_sample_id_lookup = None
        val_sample_id_lookup = None

    split_metadata = {
        "type": split_type,
        "seed": split_seed,
        "val_ratio": val_ratio,
        "manifest_path": str(resolved_manifest_path),
        "train_selected_count": len(train_indices),
        "val_selected_count": len(val_indices),
        "raw_source_path": str(raw_source_path) if raw_source_path is not None else None,
        "dataset_names": list(dataset_names or DEFAULT_LMDB_DATASETS),
    }
    config.setdefault("data", {}).setdefault("split", {}).update(split_metadata)
    return {
        "manifest_path": str(resolved_manifest_path),
        "train_indices": train_indices,
        "val_indices": val_indices,
        "train_sample_id_lookup": train_sample_id_lookup,
        "val_sample_id_lookup": val_sample_id_lookup,
        "metadata": split_metadata,
    }


def _build_single_pretraining_dataset(
    config: dict[str, Any],
    *,
    selected_indices: list[int] | None = None,
    sample_id_lookup: dict[int, int] | None = None,
    shuffle_buffer_size: int | None = None,
) -> MoleculeGraphDataset | LMDBPretrainingDataset | GraphLMDBDataset:
    """Build single pretraining dataset."""

    data_config = config["data"]
    source_type = str(data_config.get("source_type", "csv")).lower()
    resolved_shuffle_buffer_size = (
        int(shuffle_buffer_size)
        if shuffle_buffer_size is not None
        else int(config["training"].get("shuffle_buffer_size", 10_000))
    )

    if source_type == "csv":
        if selected_indices is not None:
            raise ValueError("CSV pretraining dataset does not support split-selected indices.")
        csv_path = data_config.get("source_path") or data_config.get("csv_path")
        if csv_path is None:
            raise KeyError("CSV pretraining data requires data.source_path or data.csv_path.")
        return MoleculeGraphDataset(
            csv_path=csv_path,
            smiles_column=data_config.get("smiles_column"),
            target_columns=data_config.get("target_columns"),
            max_samples=data_config.get("max_samples"),
        )

    if source_type == "lmdb":
        return LMDBPretrainingDataset(
            source_path=data_config["source_path"],
            lmdb_datasets=data_config.get("lmdb_datasets"),
            extract_root=data_config.get("extract_root", "datasets/cache"),
            max_samples=data_config.get("max_samples"),
            shuffle_buffer_size=resolved_shuffle_buffer_size,
            seed=int(config.get("seed", 42)),
            selected_indices=selected_indices,
            sample_id_lookup=sample_id_lookup,
        )

    if source_type == "graph_lmdb":
        collate_options = _collate_options_from_model_config(config.get("model", {}))
        return GraphLMDBDataset(
            source_path=data_config["source_path"],
            max_samples=data_config.get("max_samples"),
            shuffle_buffer_size=resolved_shuffle_buffer_size,
            seed=int(config.get("seed", 42)),
            selected_indices=selected_indices,
            include_node_spatial_pos=collate_options["include_node_spatial_pos"],
            include_fragment_spatial_pos=collate_options["include_fragment_spatial_pos"],
            ddp_rank=int(config.get("ddp", {}).get("rank", 0)),
            ddp_world_size=int(config.get("ddp", {}).get("world_size", 1)),
            ddp_global_batch_size=int(config["training"].get("global_batch_size", config["training"]["batch_size"])),
            ddp_per_rank_batch_size=int(
                config["training"].get(
                    "per_rank_batch_size",
                    config["training"].get("global_batch_size", config["training"]["batch_size"]),
                )
            ),
        )

    raise ValueError(f"Unsupported pretraining data source_type: {source_type}")


def _build_pretraining_datasets(
    config: dict[str, Any],
) -> tuple[
    MoleculeGraphDataset | LMDBPretrainingDataset | GraphLMDBDataset,
    MoleculeGraphDataset | LMDBPretrainingDataset | GraphLMDBDataset | None,
    dict[str, Any] | None,
]:
    """Build pretraining datasets."""

    split_bundle = _resolve_pretraining_split(config)
    if split_bundle is None:
        train_dataset = _build_single_pretraining_dataset(config)
        return train_dataset, None, None

    train_dataset = _build_single_pretraining_dataset(
        config,
        selected_indices=split_bundle["train_indices"],
        sample_id_lookup=split_bundle["train_sample_id_lookup"],
    )
    val_dataset = _build_single_pretraining_dataset(
        config,
        selected_indices=split_bundle["val_indices"],
        sample_id_lookup=split_bundle["val_sample_id_lookup"],
        shuffle_buffer_size=1,
    )
    return train_dataset, val_dataset, split_bundle


def _build_pretraining_dataloader(
    dataset: MoleculeGraphDataset | LMDBPretrainingDataset | GraphLMDBDataset,
    config: dict[str, Any],
    *,
    is_train: bool,
) -> DataLoader:
    """Build pretraining dataloader."""

    training_config = config["training"]
    global_batch_size = int(training_config["batch_size"])
    per_rank_batch_size = int(training_config.get("per_rank_batch_size", global_batch_size))
    collate_options = _collate_options_from_model_config(config.get("model", {}))
    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": per_rank_batch_size,
        "num_workers": int(training_config.get("num_workers", 0)),
        "collate_fn": partial(collate_graphs, **collate_options),
    }
    if "drop_last" in training_config:
        loader_kwargs["drop_last"] = bool(training_config["drop_last"])
    if not isinstance(dataset, IterableDataset):
        loader_kwargs["shuffle"] = bool(is_train)
    _apply_dataloader_runtime_kwargs(loader_kwargs=loader_kwargs, training_config=training_config)
    return DataLoader(**loader_kwargs)


def _estimate_num_batches(
    dataset: MoleculeGraphDataset | LMDBPretrainingDataset | GraphLMDBDataset,
    batch_size: int,
) -> int | None:
    """Estimate num batches."""

    try:
        num_records = len(dataset)
    except TypeError:
        return None
    if num_records <= 0:
        return None
    return math.ceil(num_records / batch_size)


def _resume_pretraining_state(
    *,
    model: MaskedHierarchicalPretrainer,
    optimizer: Adam | AdamW,
    scheduler: LambdaLR | None,
    config: dict[str, Any],
) -> tuple[int, int, list[dict[str, Any]]]:
    """Resume pretraining state."""

    start_epoch = 1
    global_step = 0
    history: list[dict[str, Any]] = []
    resume_checkpoint = config.get("resume_checkpoint")
    if not resume_checkpoint:
        return start_epoch, global_step, history

    checkpoint = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
    current_structural_summary = resolve_model_structural_config(config.get("model", {}))
    current_structural_enabled = structural_encoding_enabled(current_structural_summary)
    allow_mismatch = bool(config.get("allow_mismatch_checkpoint", False))
    checkpoint_structural_summary = checkpoint.get("model_structural_config_summary")
    if checkpoint_structural_summary is None and "config" in checkpoint:
        checkpoint_structural_summary = resolve_model_structural_config(
            checkpoint.get("config", {}).get("model", {})
        )
    compare_structural_config_summaries(
        checkpoint_summary=checkpoint_structural_summary,
        current_summary=current_structural_summary,
        allow_mismatch=allow_mismatch,
    )
    if "model_state_dict" in checkpoint:
        load_state_dict_with_structural_checks(
            module=model,
            state_dict=checkpoint["model_state_dict"],
            strict=True,
            allow_mismatch=allow_mismatch,
            structural_enabled=current_structural_enabled,
            module_label="resume_pretrainer",
        )
    if "context_encoder_state_dict" in checkpoint:
        load_state_dict_with_structural_checks(
            module=model.context_encoder,
            state_dict=checkpoint["context_encoder_state_dict"],
            strict=False,
            allow_mismatch=allow_mismatch,
            structural_enabled=current_structural_enabled,
            module_label="resume_context_encoder",
        )
    if "target_encoder_state_dict" in checkpoint:
        load_state_dict_with_structural_checks(
            module=model.target_encoder,
            state_dict=checkpoint["target_encoder_state_dict"],
            strict=False,
            allow_mismatch=allow_mismatch,
            structural_enabled=current_structural_enabled,
            module_label="resume_target_encoder",
        )
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    history = list(checkpoint.get("history", []))
    completed_epoch = checkpoint.get("completed_epoch")
    if completed_epoch is None:
        completed_epoch = max((int(item["epoch"]) for item in history if "epoch" in item), default=0)
    global_step = int(
        checkpoint.get(
            "global_step",
            max((int(float(item.get("global_step", 0))) for item in history if "epoch" in item), default=0),
        )
    )
    start_epoch = int(completed_epoch) + 1
    print(f"[pretrain] resume_checkpoint={resume_checkpoint} start_epoch={start_epoch}")
    return start_epoch, global_step, history


def _save_pretraining_checkpoint(
    *,
    checkpoint_path: Path,
    model: MaskedHierarchicalPretrainer | DistributedDataParallel,
    optimizer: Adam | AdamW,
    scheduler: LambdaLR | None,
    config: dict[str, Any],
    completed_epoch: int,
    global_step: int,
    history: list[dict[str, Any]],
) -> None:
    """Save pretraining checkpoint."""

    base_model = _module(model)
    structural_summary = resolve_model_structural_config(config.get("model", {}))
    payload: dict[str, Any] = {
        "config": config,
        "model_config": config.get("model", {}),
        "model_structural_config_summary": structural_summary,
        "completed_epoch": int(completed_epoch),
        "global_step": int(global_step),
        "context_encoder_state_dict": base_model.context_encoder.state_dict(),
        "target_encoder_state_dict": base_model.target_encoder.state_dict(),
        "model_state_dict": base_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "representation_loss_scope": structural_summary.get("representation_loss_scope", "node_and_fragment"),
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, checkpoint_path)


def _format_pretrain_epoch_checkpoint_name(epoch: int) -> str:
    """Format pretrain epoch checkpoint name."""

    return f"stampgt_pretrain_epoch_{int(epoch):03d}.pt"


def _make_deterministic_generator(
    *,
    validation_mask_seed: int,
    sample_id: int,
    mask_kind: str,
    device: torch.device,
) -> torch.Generator:
    """Make deterministic generator."""

    kind_offset = 0 if mask_kind == "node" else 1_000_003
    derived_seed = int(validation_mask_seed) * 1_000_003 + int(sample_id) * 9_973 + kind_offset
    generator = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
    generator.manual_seed(int(derived_seed))
    return generator


def _build_deterministic_validation_mask(
    *,
    batch_index: torch.Tensor,
    sample_ids: torch.Tensor,
    mask_ratio: float,
    validation_mask_seed: int,
    mask_kind: str,
) -> torch.Tensor:
    """Build deterministic validation mask."""

    if batch_index.numel() == 0:
        return torch.zeros_like(batch_index, dtype=torch.bool)
    if sample_ids.numel() == 0:
        return sample_mask(batch_index, mask_ratio)

    mask = torch.zeros_like(batch_index, dtype=torch.bool)
    num_graphs = int(batch_index.max().item()) + 1
    for graph_index in range(num_graphs):
        element_indices = torch.nonzero(batch_index == graph_index, as_tuple=False).squeeze(-1)
        if element_indices.numel() == 0:
            continue
        sample_id = int(sample_ids[graph_index].item())
        if sample_id < 0:
            local_batch_index = torch.zeros_like(element_indices)
            mask[element_indices] = sample_mask(local_batch_index, mask_ratio)
            continue
        generator = _make_deterministic_generator(
            validation_mask_seed=validation_mask_seed,
            sample_id=sample_id,
            mask_kind=mask_kind,
            device=batch_index.device,
        )
        local_batch_index = torch.zeros_like(batch_index[element_indices])
        local_mask = sample_mask_with_generator(
            local_batch_index,
            mask_ratio,
            generator=generator,
        )
        mask[element_indices] = local_mask
    return mask


def _build_pretraining_masks(
    *,
    batch,
    phase_name: str,
    training_config: dict[str, Any],
    node_mask_ratio: float,
    fragment_mask_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build pretraining masks."""

    atom_only_enabled = bool(training_config.get("atom_only_enabled", False))
    if phase_name == "val":
        val_mask_policy = str(training_config.get("val_mask_policy", "deterministic")).lower()
        if val_mask_policy == "deterministic":
            validation_mask_seed = int(training_config.get("validation_mask_seed", 42))
            node_mask = _build_deterministic_validation_mask(
                batch_index=batch.node_batch,
                sample_ids=batch.sample_ids,
                mask_ratio=node_mask_ratio,
                validation_mask_seed=validation_mask_seed,
                mask_kind="node",
            )
            fragment_mask = None
            if not atom_only_enabled:
                fragment_mask = _build_deterministic_validation_mask(
                    batch_index=batch.fragment_batch,
                    sample_ids=batch.sample_ids,
                    mask_ratio=fragment_mask_ratio,
                    validation_mask_seed=validation_mask_seed,
                    mask_kind="fragment",
                )
            return node_mask, fragment_mask
        if val_mask_policy != "random":
            raise ValueError(f"Unsupported val_mask_policy: {val_mask_policy}")

    train_mask_policy = str(training_config.get("train_mask_policy", "random")).lower()
    if train_mask_policy != "random":
        raise ValueError(f"Unsupported train_mask_policy: {train_mask_policy}")
    node_mask = sample_mask(batch.node_batch, node_mask_ratio)
    fragment_mask = None if atom_only_enabled else sample_mask(batch.fragment_batch, fragment_mask_ratio)
    return node_mask, fragment_mask


def _load_pretraining_init_checkpoint(
    *,
    model: MaskedHierarchicalPretrainer,
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any] | None:
    """Load pretraining init checkpoint."""

    init_checkpoint = config.get("init_checkpoint")
    if not init_checkpoint or config.get("resume_checkpoint"):
        return None

    checkpoint = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
    report: dict[str, Any] = {
        "init_checkpoint": str(init_checkpoint),
        "loaded_context_encoder": False,
        "loaded_target_encoder": False,
        "context_missing_keys": [],
        "context_unexpected_keys": [],
        "target_missing_keys": [],
        "target_unexpected_keys": [],
    }
    current_structural_summary = resolve_model_structural_config(config.get("model", {}))
    current_structural_enabled = structural_encoding_enabled(current_structural_summary)
    allow_mismatch = bool(config.get("allow_mismatch_checkpoint", False))
    if "context_encoder_state_dict" in checkpoint:
        incompatible = load_state_dict_with_structural_checks(
            module=model.context_encoder,
            state_dict=checkpoint["context_encoder_state_dict"],
            strict=False,
            allow_mismatch=allow_mismatch,
            structural_enabled=current_structural_enabled,
            module_label="init_context_encoder",
        )
        report["loaded_context_encoder"] = True
        report["context_missing_keys"] = list(incompatible.missing_keys)
        report["context_unexpected_keys"] = list(incompatible.unexpected_keys)
    if "target_encoder_state_dict" in checkpoint:
        incompatible = load_state_dict_with_structural_checks(
            module=model.target_encoder,
            state_dict=checkpoint["target_encoder_state_dict"],
            strict=False,
            allow_mismatch=allow_mismatch,
            structural_enabled=current_structural_enabled,
            module_label="init_target_encoder",
        )
        report["loaded_target_encoder"] = True
        report["target_missing_keys"] = list(incompatible.missing_keys)
        report["target_unexpected_keys"] = list(incompatible.unexpected_keys)

    report["skipped_due_to_architecture_change"] = bool(
        report["context_missing_keys"]
        or report["context_unexpected_keys"]
        or report["target_missing_keys"]
        or report["target_unexpected_keys"]
    )
    report["loaded_context_key_count"] = len(checkpoint.get("context_encoder_state_dict", {}))
    report["loaded_target_key_count"] = len(checkpoint.get("target_encoder_state_dict", {}))
    warm_start_report_path = output_dir / "warm_start_report.json"
    warm_start_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _find_best_loss_from_history(
    history: list[dict[str, Any]],
    *,
    candidate_keys: list[str],
) -> tuple[float, int]:
    """Find best loss from history."""

    best_loss = float("inf")
    best_epoch = 0
    for item in history:
        if "epoch" not in item:
            continue
        target_key = next((key for key in candidate_keys if key in item and item[key] is not None), None)
        if target_key is None:
            continue
        loss_value = float(item[target_key])
        epoch = int(float(item["epoch"]))
        if loss_value < best_loss:
            best_loss = loss_value
            best_epoch = epoch
    return best_loss, best_epoch


def _resolve_mask_ratios(training_config: dict[str, Any]) -> tuple[float, float]:
    """Resolve mask ratios."""

    legacy_mask_ratio = float(training_config.get("mask_ratio", 0.35))
    node_mask_ratio = float(training_config.get("node_mask_ratio", legacy_mask_ratio))
    fragment_mask_ratio = float(training_config.get("fragment_mask_ratio", legacy_mask_ratio))
    return node_mask_ratio, fragment_mask_ratio


def _diagnostics_enabled(training_config: dict[str, Any] | None) -> bool:
    """Diagnostics enabled."""

    if not training_config:
        return False
    return bool(training_config.get("record_diagnostics", training_config.get("diagnostic_metrics", False)))


def _safe_tensor_to_float(value: torch.Tensor | float | int) -> float:
    """Safe tensor to float."""

    if isinstance(value, torch.Tensor):
        return float(value.detach().item())
    return float(value)


def _alpha_totals(node_loss: float, fragment_loss: float, *, prefix: str) -> dict[str, float]:
    """Alpha totals."""

    return {
        f"{prefix}_total_alpha_0.2": 0.2 * node_loss + 0.8 * fragment_loss,
        f"{prefix}_total_alpha_0.5": 0.5 * node_loss + 0.5 * fragment_loss,
        f"{prefix}_total_alpha_0.8": 0.8 * node_loss + 0.2 * fragment_loss,
    }


DIAGNOSTIC_MODEL_METRIC_KEYS = [
    "pred_node_norm_masked",
    "target_node_norm_masked",
    "node_cosine_masked",
    "pred_frag_norm_masked",
    "target_frag_norm_masked",
    "frag_cosine_masked",
    "context_node_norm_masked_before_zero",
    "context_node_norm_unmasked",
    "node_predictor_input_norm",
    "context_frag_norm_masked",
    "context_frag_norm_unmasked",
    "raw_node_loss_euclidean",
    "raw_fragment_loss_euclidean",
    "node_direction_loss",
    "node_scale_loss",
    "node_norm_gap",
]


def _prefix_metric_dict(metrics: dict[str, torch.Tensor], *, prefix: str) -> dict[str, float]:
    """Prefix metric dict."""

    node_loss = _safe_tensor_to_float(metrics["node_loss"])
    fragment_loss = _safe_tensor_to_float(metrics["fragment_loss"])
    prefixed = {
        f"{prefix}_loss": _safe_tensor_to_float(metrics["loss"]),
        f"{prefix}_node_loss": node_loss,
        f"{prefix}_fragment_loss": fragment_loss,
        f"{prefix}_node_mask_fraction": _safe_tensor_to_float(metrics["node_mask_fraction"]),
        f"{prefix}_fragment_mask_fraction": _safe_tensor_to_float(metrics["fragment_mask_fraction"]),
    }
    if "atom_only_enabled" in metrics:
        prefixed[f"{prefix}_atom_only_enabled"] = _safe_tensor_to_float(metrics["atom_only_enabled"])
    if float(prefixed.get(f"{prefix}_atom_only_enabled", 0.0)) >= 0.5:
        prefixed.update(
            {
                f"{prefix}_total_alpha_0.2": node_loss,
                f"{prefix}_total_alpha_0.5": node_loss,
                f"{prefix}_total_alpha_0.8": node_loss,
            }
        )
    else:
        prefixed.update(_alpha_totals(node_loss, fragment_loss, prefix=prefix))
    for key in DIAGNOSTIC_MODEL_METRIC_KEYS:
        if key in metrics:
            prefixed[f"{prefix}_{key}"] = _safe_tensor_to_float(metrics[key])
    return prefixed


def _build_pretrain_optimizer(
    model: MaskedHierarchicalPretrainer,
    training_config: dict[str, Any],
) -> Adam | AdamW:
    """Build pretrain optimizer."""

    optimizer_config = training_config.get("optimizer", {})
    optimizer_type = str(optimizer_config.get("type", "adam")).lower()
    learning_rate = float(training_config["learning_rate"])
    weight_decay = float(optimizer_config.get("weight_decay", 0.0))
    param_group_lrs = training_config.get("param_group_lrs")
    if param_group_lrs is not None:
        param_groups = _build_pretrain_param_groups(
            model=model,
            learning_rate=learning_rate,
            param_group_lrs=param_group_lrs,
            weight_decay=weight_decay,
        )
        if optimizer_type == "adam":
            return Adam(param_groups)
        if optimizer_type == "adamw":
            return AdamW(param_groups)
        raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
    if optimizer_type == "adam":
        return Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if optimizer_type == "adamw":
        return AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer type: {optimizer_type}")


def _build_pretrain_param_groups(
    *,
    model: MaskedHierarchicalPretrainer,
    learning_rate: float,
    param_group_lrs: dict[str, Any],
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build pretrain param groups."""

    allowed_group_names = {
        "context_encoder",
        "fragment_blocks",
        "node_predictor",
        "fragment_predictor",
    }
    unknown_group_names = sorted(set(param_group_lrs) - allowed_group_names)
    if unknown_group_names:
        raise ValueError(
            "training.param_group_lrs contains unsupported groups: "
            + ", ".join(unknown_group_names)
            + ". Supported groups: "
            + ", ".join(sorted(allowed_group_names))
        )

    grouped: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
        "context_encoder": [],
        "fragment_blocks": [],
        "node_predictor": [],
        "fragment_predictor": [],
    }
    seen_param_ids: dict[int, str] = {}

    def add_parameter(group_name: str, parameter_name: str, parameter: torch.nn.Parameter) -> None:
        if not parameter.requires_grad:
            return
        parameter_id = id(parameter)
        if parameter_id in seen_param_ids:
            raise ValueError(
                "Parameter appears in multiple optimizer groups: "
                f"{parameter_name} in {group_name}, already in {seen_param_ids[parameter_id]}"
            )
        seen_param_ids[parameter_id] = group_name
        grouped[group_name].append((parameter_name, parameter))

    for parameter_name, parameter in model.context_encoder.named_parameters():
        full_name = f"context_encoder.{parameter_name}"
        if parameter_name.startswith("fragment_blocks."):
            add_parameter("fragment_blocks", full_name, parameter)
        else:
            add_parameter("context_encoder", full_name, parameter)

    for parameter_name, parameter in model.node_predictor.named_parameters():
        add_parameter("node_predictor", f"node_predictor.{parameter_name}", parameter)
    node_predictor_mask_token = getattr(model, "node_predictor_mask_token", None)
    if isinstance(node_predictor_mask_token, torch.nn.Parameter):
        add_parameter("node_predictor", "node_predictor_mask_token", node_predictor_mask_token)

    fragment_predictor = getattr(model, "fragment_predictor", None)
    if isinstance(fragment_predictor, torch.nn.Module):
        for parameter_name, parameter in fragment_predictor.named_parameters():
            add_parameter("fragment_predictor", f"fragment_predictor.{parameter_name}", parameter)

    trainable_parameters = {
        id(parameter): parameter_name
        for parameter_name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    uncovered_parameter_names = sorted(
        parameter_name
        for parameter_id, parameter_name in trainable_parameters.items()
        if parameter_id not in seen_param_ids
    )
    if uncovered_parameter_names:
        raise ValueError(
            "Trainable parameters were not assigned to any optimizer group: "
            + ", ".join(uncovered_parameter_names)
        )

    param_groups: list[dict[str, Any]] = []
    for group_name in ("context_encoder", "fragment_blocks", "node_predictor", "fragment_predictor"):
        parameters = [parameter for _, parameter in grouped[group_name]]
        if not parameters:
            if group_name in param_group_lrs:
                raise ValueError(f"Optimizer group {group_name} was configured but has no trainable parameters.")
            continue
        group_lr = float(param_group_lrs.get(group_name, learning_rate))
        param_groups.append(
            {
                "name": group_name,
                "params": parameters,
                "lr": group_lr,
                "weight_decay": weight_decay,
            }
        )
    if not param_groups:
        raise ValueError("No trainable parameters were assigned to optimizer groups.")
    return param_groups


def _build_pretrain_scheduler(
    optimizer: Adam | AdamW,
    *,
    training_config: dict[str, Any],
    total_steps: int,
) -> LambdaLR | None:
    """Build pretrain scheduler."""

    scheduler_config = training_config.get("scheduler", {})
    scheduler_type = str(scheduler_config.get("type", "none")).lower()
    if scheduler_type in {"none", ""}:
        return None
    if total_steps <= 0:
        return None
    if scheduler_type != "warmup_cosine":
        raise ValueError(f"Unsupported pretrain scheduler type: {scheduler_type}")

    warmup_ratio = float(scheduler_config.get("warmup_ratio", 0.1))
    min_lr_ratio = float(scheduler_config.get("min_lr_ratio", 0.1))
    warmup_steps = min(total_steps - 1, max(0, int(round(total_steps * warmup_ratio)))) if total_steps > 1 else 0

    def lr_lambda(current_step: int) -> float:
        if total_steps <= 1:
            return 1.0
        if warmup_steps > 0 and current_step < warmup_steps:
            return max(1e-8, float(current_step + 1) / float(warmup_steps))
        decay_steps = max(1, total_steps - warmup_steps)
        decay_progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(decay_steps)))
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_factor

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _compute_grad_norm(model: MaskedHierarchicalPretrainer) -> float:
    """Compute grad norm."""

    total_norm_sq = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        parameter_norm = float(parameter.grad.detach().data.norm(2).item())
        total_norm_sq += parameter_norm * parameter_norm
    return math.sqrt(total_norm_sq)


def _compute_module_grad_norm(module: torch.nn.Module | None) -> float:
    """Compute module grad norm."""

    if module is None:
        return 0.0
    total_norm_sq = 0.0
    for parameter in module.parameters():
        if parameter.grad is None:
            continue
        parameter_norm = float(parameter.grad.detach().data.norm(2).item())
        total_norm_sq += parameter_norm * parameter_norm
    return math.sqrt(total_norm_sq)


def _distributed_sum_dict(values: dict[str, float], device: torch.device) -> dict[str, float]:
    """Distributed sum dict."""

    if not (dist.is_available() and dist.is_initialized()):
        return values
    keys = sorted(values)
    if not keys:
        return values
    tensor = torch.tensor([float(values[key]) for key in keys], dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return {key: float(tensor[index].item()) for index, key in enumerate(keys)}


def _distributed_max_float(value: float, device: torch.device) -> float:
    """Distributed max float."""

    if not (dist.is_available() and dist.is_initialized()):
        return float(value)
    tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.item())


def _collect_cuda_peak_memory_summary(device: torch.device) -> dict[str, float]:
    """Collect cuda peak memory summary."""

    if device.type == "cuda" and torch.cuda.is_available():
        local_allocated_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2))
        local_reserved_mb = float(torch.cuda.max_memory_reserved(device) / (1024**2))
        local_capacity_mb = float(torch.cuda.get_device_properties(device).total_memory / (1024**2))
    else:
        local_allocated_mb = 0.0
        local_reserved_mb = 0.0
        local_capacity_mb = 0.0

    total_memory = _distributed_sum_dict(
        {
            "gpu_memory_allocated_total_mb": local_allocated_mb,
            "gpu_memory_reserved_total_mb": local_reserved_mb,
            "gpu_memory_capacity_total_mb": local_capacity_mb,
        },
        device,
    )
    max_allocated_mb = _distributed_max_float(local_allocated_mb, device)
    max_reserved_mb = _distributed_max_float(local_reserved_mb, device)
    max_capacity_mb = _distributed_max_float(local_capacity_mb, device)
    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

    return {
        # Backward-compatible aliases now intentionally mean "max per rank".
        "gpu_memory_allocated_mb": max_allocated_mb,
        "gpu_memory_reserved_mb": max_reserved_mb,
        "gpu_memory_allocated_max_per_rank_mb": max_allocated_mb,
        "gpu_memory_reserved_max_per_rank_mb": max_reserved_mb,
        "gpu_memory_allocated_total_mb": float(total_memory["gpu_memory_allocated_total_mb"]),
        "gpu_memory_reserved_total_mb": float(total_memory["gpu_memory_reserved_total_mb"]),
        "gpu_memory_capacity_max_per_rank_mb": max_capacity_mb,
        "gpu_memory_capacity_total_mb": float(total_memory["gpu_memory_capacity_total_mb"]),
        "gpu_memory_world_size": float(world_size),
    }


def _scale_loss_for_ddp_mean(loss: torch.Tensor, local_batch_size: int, device: torch.device) -> torch.Tensor:
    """Scale loss for ddp mean."""

    if not (dist.is_available() and dist.is_initialized()):
        return loss
    local_count = torch.tensor(float(local_batch_size), dtype=loss.dtype, device=device)
    global_count = local_count.clone()
    dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
    if float(global_count.item()) <= 0.0:
        return loss
    world_size = float(dist.get_world_size())
    return loss * (local_count / global_count) * world_size


def _synchronize_if_needed(device: torch.device) -> None:
    """Synchronize if needed."""

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _run_pretraining_epoch(
    *,
    model: MaskedHierarchicalPretrainer | DistributedDataParallel,
    dataloader: DataLoader,
    device: torch.device,
    epoch: int,
    phase_name: str,
    estimated_num_batches: int | None,
    optimizer: Adam | AdamW | None = None,
    scheduler: LambdaLR | None = None,
    grad_clip_norm: float | None = None,
    training_config: dict[str, Any] | None = None,
    node_mask_ratio: float = 0.35,
    fragment_mask_ratio: float = 0.35,
    global_step: int = 0,
) -> tuple[dict[str, float], int]:
    """Run pretraining epoch."""

    raw_model = _unwrap_pretrainer(model)
    ddp_context = (training_config or {}).get("ddp", {})
    is_main_process = bool(ddp_context.get("is_main_process", True))
    is_train = optimizer is not None
    if is_train:
        model.train()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
    else:
        model.eval()

    loss_tracker = MetricTracker()
    total_batches = 0
    total_molecules = 0
    total_step_seconds = 0.0
    total_masked_atoms = 0.0
    total_masked_fragments = 0.0
    grad_norm_sum = 0.0
    clip_ratio_sum = 0.0
    grad_context_encoder_sum = 0.0
    grad_fragment_blocks_sum = 0.0
    grad_node_predictor_sum = 0.0
    grad_fragment_predictor_sum = 0.0
    last_learning_rate = float(optimizer.param_groups[0]["lr"]) if optimizer is not None else 0.0
    diagnostic_rows: list[dict[str, float]] = []

    progress = tqdm(
        dataloader,
        desc=f"pretrain {phase_name} epoch {epoch}",
        leave=False,
        total=estimated_num_batches,
        disable=not is_main_process,
    )

    for batch in progress:
        total_batches += 1
        _synchronize_if_needed(device)
        step_started_at = time.perf_counter()
        batch = batch.to(device)
        node_mask, fragment_mask = _build_pretraining_masks(
            batch=batch,
            phase_name=phase_name,
            training_config=training_config or {},
            node_mask_ratio=node_mask_ratio,
            fragment_mask_ratio=fragment_mask_ratio,
        )

        with torch.set_grad_enabled(is_train):
            metrics = model(
                batch,
                node_mask=node_mask,
                fragment_mask=fragment_mask,
                return_diagnostics=_diagnostics_enabled(training_config),
            )
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                ddp_scaled_loss = _scale_loss_for_ddp_mean(metrics["loss"], int(batch.num_graphs), device)
                ddp_scaled_loss.backward()
                grad_context_encoder = _compute_module_grad_norm(raw_model.context_encoder)
                grad_fragment_blocks = _compute_module_grad_norm(getattr(raw_model.context_encoder, "fragment_blocks", None))
                grad_node_predictor = _compute_module_grad_norm(raw_model.node_predictor)
                grad_fragment_predictor = _compute_module_grad_norm(getattr(raw_model, "fragment_predictor", None))
                if grad_clip_norm is not None:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=float(grad_clip_norm),
                        ).item()
                    )
                    clip_ratio = min(1.0, grad_norm / float(grad_clip_norm)) if grad_clip_norm > 0 else 0.0
                else:
                    grad_norm = _compute_grad_norm(model)
                    clip_ratio = 0.0
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                raw_model.update_target_encoder()
                global_step += 1
                last_learning_rate = float(optimizer.param_groups[0]["lr"])
                grad_norm_sum += grad_norm
                clip_ratio_sum += clip_ratio
                grad_context_encoder_sum += grad_context_encoder
                grad_fragment_blocks_sum += grad_fragment_blocks
                grad_node_predictor_sum += grad_node_predictor
                grad_fragment_predictor_sum += grad_fragment_predictor

        _synchronize_if_needed(device)
        step_elapsed_seconds = time.perf_counter() - step_started_at
        total_step_seconds += step_elapsed_seconds

        batch_graphs = int(batch.num_graphs)
        total_molecules += batch_graphs
        node_mask_fraction = float(metrics["node_mask_fraction"].item())
        fragment_mask_fraction = float(metrics["fragment_mask_fraction"].item())
        masked_atom_count = float(round(node_mask_fraction * int(batch.node_features.size(0))))
        masked_fragment_count = (
            0.0
            if bool(getattr(_module(model), "atom_only_enabled", False))
            else float(round(fragment_mask_fraction * int(batch.fragment_type_ids.size(0))))
        )
        total_masked_atoms += masked_atom_count
        total_masked_fragments += masked_fragment_count

        loss_tracker.update("total_loss", float(metrics["loss"].item()), batch_graphs)
        loss_tracker.update("atom_loss", float(metrics["node_loss"].item()), batch_graphs)
        loss_tracker.update("fragment_loss", float(metrics["fragment_loss"].item()), batch_graphs)
        loss_tracker.update("node_mask_fraction", node_mask_fraction, batch_graphs)
        loss_tracker.update("fragment_mask_fraction", fragment_mask_fraction, batch_graphs)
        if _diagnostics_enabled(training_config):
            diagnostic_rows.append(_prefix_metric_dict(metrics, prefix=phase_name))

        postfix = {
            "loss": f"{loss_tracker.average('total_loss'):.4f}",
            "node_loss": f"{loss_tracker.average('atom_loss'):.4f}",
            "fragment_loss": f"{loss_tracker.average('fragment_loss'):.4f}",
        }
        if is_train:
            postfix["lr"] = f"{last_learning_rate:.6f}"
        if is_main_process:
            progress.set_postfix(postfix)

    totals = {
        "total_batches": float(total_batches),
        "total_molecules": float(total_molecules),
        "total_step_seconds": float(total_step_seconds),
        "total_masked_atoms": float(total_masked_atoms),
        "total_masked_fragments": float(total_masked_fragments),
        "grad_norm_sum": float(grad_norm_sum),
        "clip_ratio_sum": float(clip_ratio_sum),
        "grad_context_encoder_sum": float(grad_context_encoder_sum),
        "grad_fragment_blocks_sum": float(grad_fragment_blocks_sum),
        "grad_node_predictor_sum": float(grad_node_predictor_sum),
        "grad_fragment_predictor_sum": float(grad_fragment_predictor_sum),
    }
    for metric_name in list(loss_tracker.total):
        totals[f"loss_total__{metric_name}"] = float(loss_tracker.total[metric_name])
        totals[f"loss_count__{metric_name}"] = float(loss_tracker.count[metric_name])
    if _diagnostics_enabled(training_config):
        diagnostic_totals: dict[str, float] = {}
        for row in diagnostic_rows:
            for key, value in row.items():
                diagnostic_totals[f"diagnostic_sum__{key}"] = (
                    diagnostic_totals.get(f"diagnostic_sum__{key}", 0.0) + float(value)
                )
        diagnostic_totals["diagnostic_count"] = float(len(diagnostic_rows))
        totals.update(diagnostic_totals)
    totals = _distributed_sum_dict(totals, device)

    total_batches = int(totals["total_batches"])
    total_molecules = int(totals["total_molecules"])
    total_step_seconds = float(totals["total_step_seconds"])
    total_masked_atoms = float(totals["total_masked_atoms"])
    total_masked_fragments = float(totals["total_masked_fragments"])
    grad_norm_sum = float(totals["grad_norm_sum"])
    clip_ratio_sum = float(totals["clip_ratio_sum"])
    grad_context_encoder_sum = float(totals["grad_context_encoder_sum"])
    grad_fragment_blocks_sum = float(totals["grad_fragment_blocks_sum"])
    grad_node_predictor_sum = float(totals["grad_node_predictor_sum"])
    grad_fragment_predictor_sum = float(totals["grad_fragment_predictor_sum"])

    def global_average(metric_name: str) -> float:
        metric_total = float(totals.get(f"loss_total__{metric_name}", 0.0))
        metric_count = float(totals.get(f"loss_count__{metric_name}", 0.0))
        return metric_total / metric_count if metric_count > 0.0 else 0.0

    summary = {
        f"{phase_name}_total_loss": float(global_average("total_loss")),
        f"{phase_name}_atom_loss": float(global_average("atom_loss")),
        f"{phase_name}_fragment_loss": float(global_average("fragment_loss")),
        f"{phase_name}_node_mask_fraction": float(global_average("node_mask_fraction")),
        f"{phase_name}_fragment_mask_fraction": float(global_average("fragment_mask_fraction")),
        f"{phase_name}_masked_atom_count": float(total_masked_atoms / total_batches) if total_batches else 0.0,
        f"{phase_name}_masked_fragment_count": float(total_masked_fragments / total_batches)
        if total_batches
        else 0.0,
        f"{phase_name}_throughput_molecules_per_sec": float(total_molecules / total_step_seconds)
        if total_step_seconds > 0.0
        else 0.0,
    }
    if is_train:
        summary["learning_rate"] = float(last_learning_rate)
        summary["grad_norm"] = float(grad_norm_sum / total_batches) if total_batches else 0.0
        summary["clip_ratio"] = float(clip_ratio_sum / total_batches) if total_batches else 0.0
        summary["grad_context_encoder"] = float(grad_context_encoder_sum / total_batches) if total_batches else 0.0
        summary["grad_fragment_blocks"] = float(grad_fragment_blocks_sum / total_batches) if total_batches else 0.0
        summary["grad_node_predictor"] = float(grad_node_predictor_sum / total_batches) if total_batches else 0.0
        summary["grad_fragment_predictor"] = (
            float(grad_fragment_predictor_sum / total_batches) if total_batches else 0.0
        )
        summary.update(_collect_cuda_peak_memory_summary(device))
    if _diagnostics_enabled(training_config):
        diagnostic_count = float(totals.get("diagnostic_count", 0.0))
        if diagnostic_count > 0.0:
            diagnostic_summary = {
                key.removeprefix("diagnostic_sum__"): float(value) / diagnostic_count
                for key, value in totals.items()
                if key.startswith("diagnostic_sum__")
            }
            summary.update(diagnostic_summary)
    return summary, global_step


def _write_tensorboard_epoch(
    writer: SummaryWriter | None,
    *,
    epoch_summary: dict[str, Any],
    epoch: int,
) -> None:
    """Write tensorboard epoch."""

    if writer is None:
        return

    scalar_mappings = {
        "train/total_loss": "train_total_loss",
        "train/atom_loss": "train_atom_loss",
        "train/fragment_loss": "train_fragment_loss",
        "train/masked_atom_count": "train_masked_atom_count",
        "train/masked_fragment_count": "train_masked_fragment_count",
        "train/node_mask_fraction": "train_node_mask_fraction",
        "train/fragment_mask_fraction": "train_fragment_mask_fraction",
        "train/throughput_molecules_per_sec": "train_throughput_molecules_per_sec",
        "val/total_loss": "val_total_loss",
        "val/atom_loss": "val_atom_loss",
        "val/fragment_loss": "val_fragment_loss",
        "val/masked_atom_count": "val_masked_atom_count",
        "val/masked_fragment_count": "val_masked_fragment_count",
        "val/node_mask_fraction": "val_node_mask_fraction",
        "val/fragment_mask_fraction": "val_fragment_mask_fraction",
        "val/throughput_molecules_per_sec": "val_throughput_molecules_per_sec",
        "optim/learning_rate": "learning_rate",
        "optim/grad_norm": "grad_norm",
        "optim/clip_ratio": "clip_ratio",
        "optim/grad_context_encoder": "grad_context_encoder",
        "optim/grad_fragment_blocks": "grad_fragment_blocks",
        "optim/grad_node_predictor": "grad_node_predictor",
        "optim/grad_fragment_predictor": "grad_fragment_predictor",
        "system/gpu_memory_allocated_mb": "gpu_memory_allocated_mb",
        "system/gpu_memory_reserved_mb": "gpu_memory_reserved_mb",
        "system/gpu_memory_allocated_max_per_rank_mb": "gpu_memory_allocated_max_per_rank_mb",
        "system/gpu_memory_reserved_max_per_rank_mb": "gpu_memory_reserved_max_per_rank_mb",
        "system/gpu_memory_allocated_total_mb": "gpu_memory_allocated_total_mb",
        "system/gpu_memory_reserved_total_mb": "gpu_memory_reserved_total_mb",
        "system/gpu_memory_capacity_max_per_rank_mb": "gpu_memory_capacity_max_per_rank_mb",
        "system/gpu_memory_capacity_total_mb": "gpu_memory_capacity_total_mb",
        "system/gpu_memory_world_size": "gpu_memory_world_size",
    }
    written_keys: set[str] = set()
    for tensorboard_name, summary_key in scalar_mappings.items():
        value = epoch_summary.get(summary_key)
        if value is None:
            continue
        writer.add_scalar(tensorboard_name, float(value), global_step=epoch)
        written_keys.add(summary_key)

    for summary_key, value in epoch_summary.items():
        if summary_key in written_keys or summary_key in {"epoch", "global_step"}:
            continue
        if value is None:
            continue
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(scalar):
            continue
        writer.add_scalar(summary_key.replace("_", "/"), scalar, global_step=epoch)


def run_pretraining(config: dict[str, Any]) -> Path:
    """Run pretraining."""

    effective_config = copy.deepcopy(config)
    ddp_context = _setup_ddp(effective_config)
    is_main_process = bool(ddp_context.get("is_main_process", True))
    output_dir = ensure_dir(effective_config["output_dir"]) if is_main_process else Path(effective_config["output_dir"])
    run_started_at = time.perf_counter()
    run_start_time = _now_iso()
    run_metadata: dict[str, Any] = {
        "run_start_time": run_start_time,
        "run_end_time": None,
        "run_duration_seconds": None,
        "status": "running",
        "mode": "pretrain",
        "output_dir": str(output_dir),
        "ddp": ddp_context,
    }
    if is_main_process:
        _write_pretrain_run_metadata(output_dir, run_metadata)
        print(f"[pretrain] run_start_time={run_start_time} output_dir={output_dir}")
    effective_config.setdefault("training", {})["run_start_time"] = run_start_time
    effective_config["training"]["run_status"] = "running"
    effective_config["training"]["ddp"] = ddp_context
    precision_runtime = _apply_precision_runtime_config(effective_config["training"])
    effective_config["training"]["precision_runtime"] = precision_runtime
    if is_main_process:
        print(
            "[pretrain] runtime_precision="
            f"{precision_runtime['requested_precision']} "
            f"allow_tf32={precision_runtime['allow_tf32']} "
            f"cudnn_allow_tf32={precision_runtime['cudnn_allow_tf32']} "
            f"float32_matmul_precision={precision_runtime['float32_matmul_precision']}"
        )
        print(
            "[pretrain] ddp="
            f"enabled={ddp_context['enabled']} world_size={ddp_context['world_size']} "
            f"rank0_writes=true global_batch_size={effective_config['training']['global_batch_size']} "
            f"per_rank_batch_size={effective_config['training']['per_rank_batch_size']}"
        )
    train_dataset, val_dataset, split_bundle = _build_pretraining_datasets(effective_config)
    train_dataloader = _build_pretraining_dataloader(train_dataset, effective_config, is_train=True)
    val_dataloader = (
        _build_pretraining_dataloader(val_dataset, effective_config, is_train=False)
        if val_dataset is not None
        else None
    )
    estimated_train_batches = _estimate_num_batches(train_dataset, int(effective_config["training"]["batch_size"]))
    estimated_val_batches = (
        _estimate_num_batches(val_dataset, int(effective_config["training"]["batch_size"]))
        if val_dataset is not None
        else None
    )
    effective_config.setdefault("training", {}).setdefault("train_mask_policy", "random")
    effective_config.setdefault("training", {}).setdefault("val_mask_policy", "deterministic")
    effective_config.setdefault("training", {}).setdefault("validation_mask_seed", 42)
    effective_config["training"]["atom_only_enabled"] = bool(
        effective_config.get("model", {}).get("atom_only_enabled", False)
    )
    node_mask_ratio, fragment_mask_ratio = _resolve_mask_ratios(effective_config["training"])

    device = torch.device(effective_config.get("device", "cpu"))
    structural_config = resolve_model_structural_config(effective_config.get("model", {}))
    model = MaskedHierarchicalPretrainer(
        node_feature_dim=train_dataset.node_feature_dim,
        hidden_dim=effective_config["model"]["hidden_dim"],
        context_layers=effective_config["model"]["context_layers"],
        target_layers=effective_config["model"]["target_layers"],
        fragment_insert_layers=effective_config["model"]["fragment_insert_layers"],
        fragment_gnn_layers=effective_config["model"]["fragment_gnn_layers"],
        predictor_gnn_layers=effective_config["model"]["predictor_gnn_layers"],
        projector_hidden_dims=effective_config["model"]["projector_hidden_dims"],
        alpha=effective_config["model"]["alpha"],
        node_mask_ratio=node_mask_ratio,
        fragment_mask_ratio=fragment_mask_ratio,
        ema_momentum=effective_config["training"]["ema"],
        edge_feature_dim=train_dataset.edge_feature_dim,
        backbone_gnn_type=effective_config["model"].get("backbone_gnn_type", "gin"),
        fragment_gnn_type=effective_config["model"].get("fragment_gnn_type", "gin"),
        predictor_gnn_type=effective_config["model"].get("predictor_gnn_type", "gin"),
        representation_loss_type=effective_config["model"].get("representation_loss_type", "euclidean"),
        node_loss_normalize=effective_config["model"].get("node_loss_normalize", False),
        fragment_loss_normalize=effective_config["model"].get("fragment_loss_normalize", False),
        loss_normalize_eps=effective_config["model"].get("loss_normalize_eps", 1e-12),
        node_scale_loss_enabled=effective_config["model"].get("node_scale_loss_enabled", False),
        node_scale_loss_weight=effective_config["model"].get("node_scale_loss_weight", 0.0),
        node_predictor_input_mask_mode=effective_config["model"].get("node_predictor_input_mask_mode", "zero"),
        backbone_num_heads=effective_config["model"].get("backbone_num_heads"),
        backbone_ffn_dim=effective_config["model"].get("backbone_ffn_dim"),
        backbone_dropout=effective_config["model"].get("backbone_dropout", 0.1),
        backbone_attention_bias=effective_config["model"].get("backbone_attention_bias", "edge"),
        node_degree_encoding_enabled=structural_config["node_degree_encoding_enabled"],
        node_degree_max_bucket=structural_config["node_degree_max_bucket"],
        fragment_degree_encoding_enabled=structural_config["fragment_degree_encoding_enabled"],
        fragment_degree_max_bucket=structural_config["fragment_degree_max_bucket"],
        spatial_pos_encoding_enabled=structural_config["spatial_pos_encoding_enabled"],
        max_shortest_path_distance=structural_config["max_shortest_path_distance"],
        fragment_spatial_pos_encoding_enabled=structural_config["fragment_spatial_pos_encoding_enabled"],
        fragment_max_shortest_path_distance=structural_config["fragment_max_shortest_path_distance"],
        atom_only_enabled=bool(effective_config["model"].get("atom_only_enabled", False)),
        interaction_type=effective_config["model"].get("interaction_type", "pooling_mlp"),
        cross_attn_num_heads=effective_config["model"].get("cross_attn_num_heads"),
        cross_attn_dropout=effective_config["model"].get("cross_attn_dropout", 0.1),
        cross_attn_ffn_hidden_dim=effective_config["model"].get("cross_attn_ffn_hidden_dim"),
        cross_attn_use_layernorm=effective_config["model"].get("cross_attn_use_layernorm", True),
        cross_attn_directions=effective_config["model"].get("cross_attn_directions", "both"),
    ).to(device)
    warm_start_report = (
        _load_pretraining_init_checkpoint(
            model=model,
            config=effective_config,
            output_dir=output_dir,
        )
        if is_main_process
        else None
    )
    _ddp_barrier(ddp_context)
    optimizer = _build_pretrain_optimizer(model=model, training_config=effective_config["training"])

    total_steps = (
        max(0, int(effective_config["training"]["epochs"]) * estimated_train_batches)
        if estimated_train_batches is not None
        else 0
    )
    scheduler = _build_pretrain_scheduler(
        optimizer=optimizer,
        training_config=effective_config["training"],
        total_steps=total_steps,
    )

    start_epoch, global_step, history = _resume_pretraining_state(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        config=effective_config,
    )
    if start_epoch > int(effective_config["training"]["epochs"]):
        raise ValueError(
            f"Resume start_epoch={start_epoch} exceeds configured epochs={effective_config['training']['epochs']}."
        )
    if ddp_context["enabled"]:
        model = DistributedDataParallel(
            model,
            device_ids=[int(ddp_context["local_rank"])],
            output_device=int(ddp_context["local_rank"]),
        )

    grad_clip_norm = (
        float(effective_config["training"]["grad_clip_norm"])
        if effective_config["training"].get("grad_clip_norm") is not None
        else None
    )
    save_every_epochs = max(int(effective_config["training"].get("save_every_epochs", 1)), 1)
    save_epoch_checkpoints = bool(effective_config["training"].get("save_epoch_checkpoints", False))
    save_best_train_total_loss_checkpoint = bool(
        effective_config["training"].get(
            "save_best_train_total_loss_checkpoint",
            effective_config["training"].get("save_best_total_loss_checkpoint", False),
        )
    )
    save_best_val_total_loss_checkpoint = bool(
        effective_config["training"].get(
            "save_best_val_total_loss_checkpoint",
            val_dataloader is not None,
        )
    )
    best_train_total_loss, best_train_total_loss_epoch = _find_best_loss_from_history(
        history,
        candidate_keys=["train_total_loss", "loss"],
    )
    best_val_total_loss, best_val_total_loss_epoch = _find_best_loss_from_history(
        history,
        candidate_keys=["val_total_loss"],
    )

    enable_tensorboard = bool(effective_config["training"].get("tensorboard", False))
    writer: SummaryWriter | None = None
    if enable_tensorboard:
        if SummaryWriter is None:
            effective_config["training"]["tensorboard_requested"] = True
            effective_config["training"]["tensorboard_enabled"] = False
            effective_config["training"]["tensorboard_disabled_reason"] = (
                "torch.utils.tensorboard unavailable"
            )
            if is_main_process:
                print(
                    "[pretrain] tensorboard requested but unavailable; "
                    "continuing without tensorboard logging."
                )
        else:
            tensorboard_dir = Path(
                effective_config["training"].get("tensorboard_dir", output_dir / "tensorboard")
            )
            if is_main_process:
                tensorboard_dir = ensure_dir(tensorboard_dir)
                writer = SummaryWriter(log_dir=str(tensorboard_dir))
            effective_config["training"]["tensorboard_dir"] = str(tensorboard_dir)
            effective_config["training"]["tensorboard_requested"] = True
            effective_config["training"]["tensorboard_enabled"] = bool(is_main_process)

    if split_bundle is not None:
        effective_config["data"]["split"] = dict(split_bundle["metadata"])

    try:
        for epoch in range(start_epoch, int(effective_config["training"]["epochs"]) + 1):
            epoch_started_at = time.perf_counter()
            epoch_start_time = _now_iso()
            if hasattr(train_dataset, "set_epoch"):
                train_dataset.set_epoch(epoch)
            train_summary, global_step = _run_pretraining_epoch(
                model=model,
                dataloader=train_dataloader,
                device=device,
                epoch=epoch,
                phase_name="train",
                estimated_num_batches=estimated_train_batches,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_clip_norm=grad_clip_norm,
                training_config=effective_config["training"],
                node_mask_ratio=node_mask_ratio,
                fragment_mask_ratio=fragment_mask_ratio,
                global_step=global_step,
            )

            val_summary: dict[str, float] = {}
            if val_dataloader is not None and val_dataset is not None:
                if hasattr(val_dataset, "set_epoch"):
                    val_dataset.set_epoch(epoch)
                val_summary, _ = _run_pretraining_epoch(
                    model=model,
                    dataloader=val_dataloader,
                    device=device,
                    epoch=epoch,
                    phase_name="val",
                    estimated_num_batches=estimated_val_batches,
                    optimizer=None,
                    scheduler=None,
                    grad_clip_norm=None,
                    training_config=effective_config["training"],
                    node_mask_ratio=node_mask_ratio,
                    fragment_mask_ratio=fragment_mask_ratio,
                    global_step=global_step,
                )

            epoch_summary: dict[str, Any] = {
                "epoch": float(epoch),
                "global_step": float(global_step),
                "run_start_time": run_start_time,
                "epoch_start_time": epoch_start_time,
                "epoch_end_time": _now_iso(),
                "epoch_duration_seconds": _elapsed_seconds(epoch_started_at),
                "run_elapsed_seconds": _elapsed_seconds(run_started_at),
                **train_summary,
                **val_summary,
            }
            epoch_summary["loss"] = float(train_summary["train_total_loss"])
            epoch_summary["node_loss"] = float(train_summary["train_atom_loss"])
            epoch_summary["fragment_loss"] = float(train_summary["train_fragment_loss"])
            epoch_summary["node_mask_fraction"] = float(train_summary["train_node_mask_fraction"])
            epoch_summary["fragment_mask_fraction"] = float(train_summary["train_fragment_mask_fraction"])
            if is_main_process:
                history.append(epoch_summary)

            if is_main_process:
                print(
                    f"[pretrain] epoch={epoch} "
                    f"epoch_start_time={epoch_summary['epoch_start_time']} "
                    f"epoch_end_time={epoch_summary['epoch_end_time']} "
                    f"train_total_loss={epoch_summary['train_total_loss']:.4f} "
                    f"train_atom_loss={epoch_summary['train_atom_loss']:.4f} "
                    f"train_fragment_loss={epoch_summary['train_fragment_loss']:.4f}"
                    + (
                        f" val_total_loss={epoch_summary['val_total_loss']:.4f} "
                        f"val_atom_loss={epoch_summary['val_atom_loss']:.4f} "
                        f"val_fragment_loss={epoch_summary['val_fragment_loss']:.4f}"
                        if "val_total_loss" in epoch_summary
                        else ""
                    )
                    + (
                        f" epoch_duration_seconds={epoch_summary['epoch_duration_seconds']:.3f} "
                        f"run_elapsed_seconds={epoch_summary['run_elapsed_seconds']:.3f} "
                        f"train_throughput_molecules_per_sec="
                        f"{epoch_summary.get('train_throughput_molecules_per_sec', 0.0):.2f} "
                        f"gpu_memory_allocated_total_mb="
                        f"{epoch_summary.get('gpu_memory_allocated_total_mb', 0.0):.1f} "
                        f"gpu_memory_reserved_total_mb="
                        f"{epoch_summary.get('gpu_memory_reserved_total_mb', 0.0):.1f} "
                        f"gpu_memory_allocated_max_per_rank_mb="
                        f"{epoch_summary.get('gpu_memory_allocated_max_per_rank_mb', 0.0):.1f} "
                        f"gpu_memory_reserved_max_per_rank_mb="
                        f"{epoch_summary.get('gpu_memory_reserved_max_per_rank_mb', 0.0):.1f} "
                        f"gpu_memory_capacity_total_mb="
                        f"{epoch_summary.get('gpu_memory_capacity_total_mb', 0.0):.1f}"
                    )
                )

            _write_tensorboard_epoch(writer, epoch_summary=epoch_summary, epoch=epoch)

            if is_main_process and epoch % save_every_epochs == 0:
                _save_pretraining_checkpoint(
                    checkpoint_path=output_dir / "stampgt_pretrain_latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=effective_config,
                    completed_epoch=epoch,
                    global_step=global_step,
                    history=history,
                )
            if is_main_process and save_epoch_checkpoints:
                _save_pretraining_checkpoint(
                    checkpoint_path=output_dir / _format_pretrain_epoch_checkpoint_name(epoch),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=effective_config,
                    completed_epoch=epoch,
                    global_step=global_step,
                    history=history,
                )

            current_train_total_loss = float(epoch_summary["train_total_loss"])
            if is_main_process and save_best_train_total_loss_checkpoint and current_train_total_loss < best_train_total_loss:
                best_train_total_loss = current_train_total_loss
                best_train_total_loss_epoch = int(epoch)
                for checkpoint_name in [
                    "stampgt_pretrain_best_train_total_loss.pt",
                    "stampgt_pretrain_best_total_loss.pt",
                ]:
                    _save_pretraining_checkpoint(
                        checkpoint_path=output_dir / checkpoint_name,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config=effective_config,
                        completed_epoch=epoch,
                        global_step=global_step,
                        history=history,
                    )

            if is_main_process and save_best_val_total_loss_checkpoint and "val_total_loss" in epoch_summary:
                current_val_total_loss = float(epoch_summary["val_total_loss"])
                if current_val_total_loss < best_val_total_loss:
                    best_val_total_loss = current_val_total_loss
                    best_val_total_loss_epoch = int(epoch)
                    _save_pretraining_checkpoint(
                        checkpoint_path=output_dir / "stampgt_pretrain_best_val_total_loss.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config=effective_config,
                        completed_epoch=epoch,
                        global_step=global_step,
                        history=history,
                    )

        checkpoint_path = output_dir / "stampgt_pretrain.pt"
        final_epoch = int(effective_config["training"]["epochs"])
        run_end_time = _now_iso()
        run_duration_seconds = _elapsed_seconds(run_started_at)
        run_metadata.update(
            {
                "run_end_time": run_end_time,
                "run_duration_seconds": run_duration_seconds,
                "status": "completed",
                "completed_epoch": int(final_epoch),
                "global_step": int(global_step),
            }
        )
        if is_main_process:
            _write_pretrain_run_metadata(output_dir, run_metadata)
        effective_config["training"]["run_end_time"] = run_end_time
        effective_config["training"]["run_duration_seconds"] = run_duration_seconds
        effective_config["training"]["run_status"] = "completed"
        if is_main_process:
            _save_pretraining_checkpoint(
                checkpoint_path=output_dir / "stampgt_pretrain_latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=effective_config,
                completed_epoch=final_epoch,
                global_step=global_step,
                history=history,
            )
            _save_pretraining_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=effective_config,
                completed_epoch=final_epoch,
                global_step=global_step,
                history=history,
            )
            (output_dir / "pretrain_history.json").write_text(
                json.dumps(history, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        structural_summary = resolve_model_structural_config(effective_config.get("model", {}))
        checkpoint_summary = {
            "run_start_time": run_start_time,
            "run_end_time": run_end_time,
            "run_duration_seconds": run_duration_seconds,
            "final_checkpoint": str(checkpoint_path),
            "latest_checkpoint": str(output_dir / "stampgt_pretrain_latest.pt"),
            "best_train_total_loss_checkpoint": (
                str(output_dir / "stampgt_pretrain_best_train_total_loss.pt")
                if save_best_train_total_loss_checkpoint
                else None
            ),
            "best_total_loss_checkpoint_legacy": (
                str(output_dir / "stampgt_pretrain_best_total_loss.pt")
                if save_best_train_total_loss_checkpoint
                else None
            ),
            "best_train_total_loss_epoch": int(best_train_total_loss_epoch),
            "best_train_total_loss_value": None
            if best_train_total_loss_epoch == 0
            else float(best_train_total_loss),
            "best_val_total_loss_checkpoint": (
                str(output_dir / "stampgt_pretrain_best_val_total_loss.pt")
                if save_best_val_total_loss_checkpoint and best_val_total_loss_epoch > 0
                else None
            ),
            "best_val_total_loss_epoch": int(best_val_total_loss_epoch),
            "best_val_total_loss_value": None if best_val_total_loss_epoch == 0 else float(best_val_total_loss),
            "split_manifest_path": (
                effective_config.get("data", {}).get("split", {}).get("manifest_path")
                if effective_config.get("data", {}).get("split")
                else None
            ),
            "tensorboard_dir": effective_config["training"].get("tensorboard_dir"),
            "train_mask_policy": str(effective_config["training"].get("train_mask_policy", "random")),
            "val_mask_policy": str(effective_config["training"].get("val_mask_policy", "deterministic")),
            "validation_mask_seed": int(effective_config["training"].get("validation_mask_seed", 42)),
            "model_structural_config_summary": structural_summary,
            "atom_only_enabled": bool(structural_summary.get("atom_only_enabled", False)),
            "representation_loss_scope": structural_summary.get("representation_loss_scope", "node_and_fragment"),
            "target_active_node_layers": structural_summary.get("target_active_node_layers"),
            "warm_start_report_path": (
                str(output_dir / "warm_start_report.json")
                if warm_start_report is not None
                else None
            ),
            "warm_start_source_checkpoint": (
                str(effective_config.get("init_checkpoint"))
                if effective_config.get("init_checkpoint")
                else None
            ),
        }
        if is_main_process:
            (output_dir / "pretrain_checkpoint_summary.json").write_text(
                json.dumps(checkpoint_summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"[pretrain] run_end_time={run_end_time} run_duration_seconds={run_duration_seconds:.3f}")
        _ddp_barrier(ddp_context)
        return checkpoint_path
    except Exception as exc:
        run_end_time = _now_iso()
        run_duration_seconds = _elapsed_seconds(run_started_at)
        run_metadata.update(
            {
                "run_end_time": run_end_time,
                "run_duration_seconds": run_duration_seconds,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "global_step": int(global_step),
            }
        )
        if is_main_process:
            _write_pretrain_run_metadata(output_dir, run_metadata)
        effective_config["training"]["run_end_time"] = run_end_time
        effective_config["training"]["run_duration_seconds"] = run_duration_seconds
        effective_config["training"]["run_status"] = "failed"
        if is_main_process:
            print(
                f"[pretrain] run_failed_time={run_end_time} "
                f"run_duration_seconds={run_duration_seconds:.3f} "
                f"error={type(exc).__name__}: {exc}"
            )
        raise
    finally:
        if writer is not None:
            writer.flush()
            writer.close()
        _cleanup_ddp(ddp_context)
