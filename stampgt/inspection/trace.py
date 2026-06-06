"""Small helpers for tracing model configuration and tensor shapes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def summarize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a compact, serializable summary for logs and metadata."""
    model = dict(config.get("model", {})) if isinstance(config, Mapping) else {}
    return {
        "backbone_gnn_type": model.get("backbone_gnn_type"),
        "fragment_gnn_type": model.get("fragment_gnn_type"),
        "interaction_type": model.get("interaction_type"),
        "readout_type": model.get("readout_type", "mean"),
        "atom_only_enabled": bool(model.get("atom_only_enabled", False)),
    }
