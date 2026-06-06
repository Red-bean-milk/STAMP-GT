"""Checkpoint compatibility helpers."""

from __future__ import annotations

import torch


def migrate_legacy_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a key-compatible copy of an external checkpoint state dict.

    The current checkpoint tensor names for encoders are intentionally kept stable
    (`context_encoder`, `target_encoder`, predictor names), so most state dicts need
    no transformation. The function exists as a single audited compatibility hook.
    """
    return {str(key): value for key, value in state_dict.items()}


def assert_migration_preserves_values(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> None:
    if set(before) != set(after):
        raise AssertionError("Migrated checkpoint keys differ from source keys.")
    for key, value in before.items():
        if not torch.equal(value, after[key]):
            raise AssertionError(f"Checkpoint tensor changed during migration: {key}")
