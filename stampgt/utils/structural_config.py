"""Structural encoding configuration helpers."""

from __future__ import annotations

import warnings
from typing import Any

import torch
from torch import nn


STRUCTURAL_CONFIG_KEYS = (
    "atom_only_enabled",
    "node_degree_encoding_enabled",
    "node_degree_max_bucket",
    "fragment_degree_encoding_enabled",
    "fragment_degree_max_bucket",
    "spatial_pos_encoding_enabled",
    "max_shortest_path_distance",
    "fragment_spatial_pos_encoding_enabled",
    "fragment_max_shortest_path_distance",
)


STRUCTURAL_PARAMETER_MARKERS = (
    "node_degree_embedding",
    "fragment_degree_embedding",
    "spatial_bias_embedding",
)


def resolve_model_structural_config(model_config: dict[str, Any] | None) -> dict[str, Any]:
    """Resolve model structural config."""

    model_config = model_config or {}
    legacy_node_degree = model_config.get("node_degree_encoding", {}) or {}
    atom_only_enabled = bool(model_config.get("atom_only_enabled", False))
    summary = {
        "node_degree_encoding_enabled": bool(
            model_config.get(
                "node_degree_encoding_enabled",
                legacy_node_degree.get("enabled", False),
            )
        ),
        "node_degree_max_bucket": int(
            model_config.get(
                "node_degree_max_bucket",
                legacy_node_degree.get("max_degree_bucket", 16),
            )
        ),
        "fragment_degree_encoding_enabled": bool(
            model_config.get("fragment_degree_encoding_enabled", False)
        ),
        "fragment_degree_max_bucket": int(model_config.get("fragment_degree_max_bucket", 8)),
        "spatial_pos_encoding_enabled": bool(model_config.get("spatial_pos_encoding_enabled", False)),
        "max_shortest_path_distance": int(model_config.get("max_shortest_path_distance", 8)),
        "fragment_spatial_pos_encoding_enabled": bool(
            model_config.get("fragment_spatial_pos_encoding_enabled", False)
        ),
        "fragment_max_shortest_path_distance": int(
            model_config.get("fragment_max_shortest_path_distance", 4)
        ),
    }
    if atom_only_enabled:
        fragment_insert_layers = list(model_config.get("fragment_insert_layers", []) or [])
        target_layers = int(model_config.get("target_layers", 0) or 0)
        target_active_node_layers = None
        if fragment_insert_layers and 1 <= target_layers <= len(fragment_insert_layers):
            target_active_node_layers = int(sorted(int(layer) for layer in fragment_insert_layers)[target_layers - 1])
        elif target_layers > 0:
            target_active_node_layers = target_layers
        summary.update(
            {
                "atom_only_enabled": True,
                "backbone_gnn_type": str(model_config.get("backbone_gnn_type", "")).lower(),
                "fragment_degree_encoding_enabled": False,
                "fragment_spatial_pos_encoding_enabled": False,
                "node_fragment_interaction_enabled": False,
                "representation_loss_scope": "node_only",
                "target_active_node_layers": target_active_node_layers,
            }
        )
    return summary


def structural_encoding_enabled(summary: dict[str, Any]) -> bool:
    """Structural encoding enabled."""

    return any(
        bool(summary.get(key, False))
        for key in (
            "atom_only_enabled",
            "node_degree_encoding_enabled",
            "fragment_degree_encoding_enabled",
            "spatial_pos_encoding_enabled",
            "fragment_spatial_pos_encoding_enabled",
        )
    )


def compare_structural_config_summaries(
    *,
    checkpoint_summary: dict[str, Any] | None,
    current_summary: dict[str, Any],
    allow_mismatch: bool = False,
) -> list[str]:
    """Compare structural config summaries."""

    if checkpoint_summary is None:
        message = "Checkpoint does not contain model_structural_config_summary."
        if allow_mismatch:
            warnings.warn(message, RuntimeWarning)
            return [message]
        if structural_encoding_enabled(current_summary):
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning)
        return [message]

    def _value(summary: dict[str, Any], key: str) -> Any:
        if key == "atom_only_enabled":
            return bool(summary.get(key, False))
        return summary.get(key)

    mismatches = [
        f"{key}: checkpoint={_value(checkpoint_summary, key)!r}, current={_value(current_summary, key)!r}"
        for key in STRUCTURAL_CONFIG_KEYS
        if _value(checkpoint_summary, key) != _value(current_summary, key)
    ]
    if not mismatches:
        return []

    message = "Structural config mismatch:\n" + "\n".join(mismatches)
    shape_key_to_switch = {
        "node_degree_max_bucket": "node_degree_encoding_enabled",
        "fragment_degree_max_bucket": "fragment_degree_encoding_enabled",
        "max_shortest_path_distance": "spatial_pos_encoding_enabled",
        "fragment_max_shortest_path_distance": "fragment_spatial_pos_encoding_enabled",
    }
    has_shape_mismatch = False
    has_architecture_mismatch = False
    for line in mismatches:
        key = line.split(":", 1)[0]
        if key == "atom_only_enabled":
            has_architecture_mismatch = True
        switch_key = shape_key_to_switch.get(key)
        if switch_key is None:
            continue
        if bool(checkpoint_summary.get(switch_key, False)) or bool(current_summary.get(switch_key, False)):
            has_shape_mismatch = True
            break
    if (has_shape_mismatch or has_architecture_mismatch) and not allow_mismatch:
        raise RuntimeError(message)
    warnings.warn(message, RuntimeWarning)
    return mismatches


def _is_structural_parameter(name: str) -> bool:
    return any(marker in name for marker in STRUCTURAL_PARAMETER_MARKERS)


def load_state_dict_with_structural_checks(
    *,
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    strict: bool,
    allow_mismatch: bool = False,
    structural_enabled: bool = False,
    module_label: str = "model",
) -> torch.nn.modules.module._IncompatibleKeys:
    """Load state dict with structural checks."""

    current_state = module.state_dict()
    structural_problems: list[str] = []
    for key, current_value in current_state.items():
        if not _is_structural_parameter(key):
            continue
        if key not in state_dict:
            structural_problems.append(f"missing structural parameter: {key}")
            continue
        loaded_value = state_dict[key]
        if tuple(loaded_value.shape) != tuple(current_value.shape):
            structural_problems.append(
                f"shape mismatch for structural parameter {key}: "
                f"checkpoint={tuple(loaded_value.shape)}, current={tuple(current_value.shape)}"
            )

    for key in state_dict:
        if _is_structural_parameter(key) and key not in current_state:
            structural_problems.append(f"unexpected structural parameter: {key}")

    if structural_problems and structural_enabled and not allow_mismatch:
        raise RuntimeError(
            f"{module_label} structural parameters were not safely loadable:\n"
            + "\n".join(structural_problems)
        )
    if structural_problems:
        warnings.warn(
            f"{module_label} structural parameter mismatches allowed:\n"
            + "\n".join(structural_problems),
            RuntimeWarning,
        )

    loadable_state_dict = state_dict
    if allow_mismatch:
        loadable_state_dict = {
            key: value
            for key, value in state_dict.items()
            if key in current_state and tuple(value.shape) == tuple(current_state[key].shape)
        }

    incompatible = module.load_state_dict(loadable_state_dict, strict=strict and not allow_mismatch)
    skipped_structural = [
        key
        for key in list(incompatible.missing_keys) + list(incompatible.unexpected_keys)
        if _is_structural_parameter(key)
    ]
    if skipped_structural and structural_enabled and not allow_mismatch:
        raise RuntimeError(
            f"{module_label} structural parameters were skipped by load_state_dict:\n"
            + "\n".join(skipped_structural)
        )
    if skipped_structural:
        warnings.warn(
            f"{module_label} structural parameters skipped with allow_mismatch_checkpoint=true:\n"
            + "\n".join(skipped_structural),
            RuntimeWarning,
        )
    return incompatible
