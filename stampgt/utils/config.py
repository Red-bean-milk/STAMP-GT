"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load config."""

    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def apply_runtime_overrides(
    config: dict[str, Any],
    epochs: int | None = None,
    max_samples: int | None = None,
    pretrained_checkpoint: str | None = None,
    output_dir: str | None = None,
    data_path: str | None = None,
    resume_checkpoint: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Apply runtime overrides."""

    updated = dict(config)
    updated.setdefault("data", {})
    updated.setdefault("training", {})

    if epochs is not None:
        updated["training"]["epochs"] = epochs
    if max_samples is not None:
        updated["data"]["max_samples"] = max_samples
    if pretrained_checkpoint is not None:
        updated["pretrained_checkpoint"] = pretrained_checkpoint
    if output_dir is not None:
        updated["output_dir"] = output_dir
    if data_path is not None:
        updated["data"]["source_path"] = data_path
        if updated["data"].get("source_type", "csv") == "csv" or "csv_path" in updated["data"]:
            updated["data"]["csv_path"] = data_path
    if resume_checkpoint is not None:
        updated["resume_checkpoint"] = resume_checkpoint
    if device is not None:
        updated["device"] = device
    return updated
