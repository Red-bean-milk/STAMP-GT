"""Pretraining split manifest helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from stampgt.utils.scaffold import scaffold_split_indices


@dataclass(frozen=True)
class PretrainingSplitManifest:
    """Metadata for deterministic pretraining splits."""

    split_type: str
    split_seed: int
    val_ratio: float
    max_samples: int | None
    dataset_names: list[str]
    source_summary: list[dict[str, Any]]
    total_raw_records: int
    total_valid_graphs: int
    train_record_indices: list[int]
    val_record_indices: list[int]
    train_graph_indices: list[int]
    val_graph_indices: list[int]


@dataclass(frozen=True)
class PretrainingSplitRecord:
    """Per-record entry in a pretraining split manifest."""

    raw_record_index: int
    graph_index: int
    smiles: str


def _resolve_path(path: str | Path) -> Path:
    """Resolve path."""

    return Path(path).expanduser().resolve()


def _normalize_records(records: Iterable[PretrainingSplitRecord | dict[str, Any]]) -> list[PretrainingSplitRecord]:
    """Normalize records."""

    normalized: list[PretrainingSplitRecord] = []
    for record in records:
        if isinstance(record, PretrainingSplitRecord):
            normalized.append(record)
            continue
        normalized.append(
            PretrainingSplitRecord(
                raw_record_index=int(record["raw_record_index"]),
                graph_index=int(record["graph_index"]),
                smiles=str(record["smiles"]),
            )
        )
    return normalized


def build_pretraining_split_manifest(
    *,
    split_records: Sequence[PretrainingSplitRecord | dict[str, Any]],
    split_seed: int,
    val_ratio: float,
    max_samples: int | None,
    dataset_names: Sequence[str],
    source_summary: Sequence[dict[str, Any]],
    total_raw_records: int,
) -> PretrainingSplitManifest:
    """Build pretraining split manifest."""

    if val_ratio <= 0.0 or val_ratio >= 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    normalized_records = _normalize_records(split_records)
    smiles_records = [record.smiles for record in normalized_records]
    train_dense_indices, val_dense_indices, leftover_test_indices = scaffold_split_indices(
        list(smiles_records),
        frac_train=1.0 - float(val_ratio),
        frac_valid=float(val_ratio),
        frac_test=0.0,
        random_seed=int(split_seed),
    )
    if leftover_test_indices:
        raise RuntimeError(
            "Pretraining split unexpectedly produced non-empty test indices. "
            f"train={len(train_dense_indices)} val={len(val_dense_indices)} test={len(leftover_test_indices)}"
        )
    if not train_dense_indices or not val_dense_indices:
        raise RuntimeError(
            "Pretraining split produced empty subset. "
            f"train={len(train_dense_indices)} val={len(val_dense_indices)} total={len(normalized_records)}"
        )

    train_records = [normalized_records[index] for index in sorted(train_dense_indices)]
    val_records = [normalized_records[index] for index in sorted(val_dense_indices)]
    return PretrainingSplitManifest(
        split_type="scaffold",
        split_seed=int(split_seed),
        val_ratio=float(val_ratio),
        max_samples=int(max_samples) if max_samples is not None else None,
        dataset_names=[str(name) for name in dataset_names],
        source_summary=[dict(item) for item in source_summary],
        total_raw_records=int(total_raw_records),
        total_valid_graphs=int(len(normalized_records)),
        train_record_indices=[int(record.raw_record_index) for record in train_records],
        val_record_indices=[int(record.raw_record_index) for record in val_records],
        train_graph_indices=[int(record.graph_index) for record in train_records],
        val_graph_indices=[int(record.graph_index) for record in val_records],
    )


def save_pretraining_split_manifest(
    manifest: PretrainingSplitManifest,
    path: str | Path,
) -> Path:
    """Save pretraining split manifest."""

    resolved_path = _resolve_path(path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(json.dumps(asdict(manifest), indent=2, ensure_ascii=False), encoding="utf-8")
    return resolved_path


def load_pretraining_split_manifest(path: str | Path) -> PretrainingSplitManifest:
    """Load pretraining split manifest."""

    payload = json.loads(_resolve_path(path).read_text(encoding="utf-8"))
    return PretrainingSplitManifest(
        split_type=str(payload["split_type"]),
        split_seed=int(payload["split_seed"]),
        val_ratio=float(payload["val_ratio"]),
        max_samples=(
            int(payload["max_samples"])
            if payload.get("max_samples") is not None
            else None
        ),
        dataset_names=[str(name) for name in payload["dataset_names"]],
        source_summary=[dict(item) for item in payload["source_summary"]],
        total_raw_records=int(payload["total_raw_records"]),
        total_valid_graphs=int(payload["total_valid_graphs"]),
        train_record_indices=[int(index) for index in payload["train_record_indices"]],
        val_record_indices=[int(index) for index in payload["val_record_indices"]],
        train_graph_indices=[int(index) for index in payload["train_graph_indices"]],
        val_graph_indices=[int(index) for index in payload["val_graph_indices"]],
    )


def manifest_matches_source(
    manifest: PretrainingSplitManifest,
    *,
    split_seed: int,
    val_ratio: float,
    max_samples: int | None,
    dataset_names: Sequence[str],
    source_summary: Sequence[dict[str, Any]],
) -> bool:
    """Manifest matches source."""

    return (
        manifest.split_type == "scaffold"
        and int(manifest.split_seed) == int(split_seed)
        and abs(float(manifest.val_ratio) - float(val_ratio)) <= 1e-12
        and manifest.max_samples == (int(max_samples) if max_samples is not None else None)
        and list(manifest.dataset_names) == [str(name) for name in dataset_names]
        and list(manifest.source_summary) == [dict(item) for item in source_summary]
    )


def load_manifest_selected_indices(
    manifest: PretrainingSplitManifest,
    *,
    split_name: str,
    index_space: str,
) -> list[int]:
    """Load manifest selected indices."""

    normalized_split_name = str(split_name).lower()
    normalized_index_space = str(index_space).lower()

    if normalized_index_space == "record":
        if normalized_split_name == "train":
            return [int(index) for index in manifest.train_record_indices]
        if normalized_split_name == "val":
            return [int(index) for index in manifest.val_record_indices]
    elif normalized_index_space == "graph":
        if normalized_split_name == "train":
            return [int(index) for index in manifest.train_graph_indices]
        if normalized_split_name == "val":
            return [int(index) for index in manifest.val_graph_indices]

    raise ValueError(
        f"Unsupported manifest selection request: split_name={split_name!r}, index_space={index_space!r}"
    )


def load_manifest_record_graph_pairs(
    manifest: PretrainingSplitManifest,
    *,
    split_name: str | None = None,
) -> list[tuple[int, int]]:
    """Load manifest record graph pairs."""

    if split_name is None:
        return [
            *zip(manifest.train_record_indices, manifest.train_graph_indices, strict=True),
            *zip(manifest.val_record_indices, manifest.val_graph_indices, strict=True),
        ]

    normalized_split_name = str(split_name).lower()
    if normalized_split_name == "train":
        return list(zip(manifest.train_record_indices, manifest.train_graph_indices, strict=True))
    if normalized_split_name == "val":
        return list(zip(manifest.val_record_indices, manifest.val_graph_indices, strict=True))
    raise ValueError(f"Unsupported manifest split_name for record/graph pairs: {split_name!r}")
