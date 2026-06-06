"""LMDB graph-cache utilities for precomputed molecular graphs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
import random
import shutil
import time
import zlib
from dataclasses import asdict, dataclass
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import lmdb
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .molecule_dataset import MoleculeGraphData, compute_shortest_path_distance_matrix
from .pretraining_lmdb import (
    DEFAULT_LMDB_DATASETS,
    LMDBPretrainingDataset,
    _inspect_lmdb,
    load_pretraining_split_record_to_graph_lookup,
    resolve_pretraining_lmdb_paths,
)
from .pretraining_split import load_manifest_selected_indices, load_pretraining_split_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRAPH_CACHE_FORMAT_VERSION = 2
GRAPH_CACHE_SPD_ALGORITHM_VERSION = 1
GRAPH_CACHE_KEY_WIDTH = 12
GRAPH_CACHE_SHARD_TEMPLATE = "shard_{shard_index:05d}.lmdb"
GRAPH_CACHE_COMPLETE_MARKER = "BUILD_COMPLETE"
GRAPH_CACHE_ESTIMATE_SAMPLE_SIZE = 256
GRAPH_CACHE_MIN_MAP_SIZE = 1 * 1024**3
GRAPH_CACHE_SAFETY_MARGIN_BYTES = 2 * 1024**3
GRAPH_CACHE_ESTIMATE_MULTIPLIER = 1.25


@dataclass(frozen=True)
class GraphCacheShardInfo:
    """Metadata for one graph-cache shard."""

    name: str
    num_records: int


@dataclass(frozen=True)
class GraphCacheBuildTask:
    """Inputs for building a graph-cache shard."""

    source_path: str
    dataset_names: tuple[str, ...]
    extract_root: str
    max_samples: int | None
    shard_index: int
    start_index: int
    end_index: int
    output_dir: str
    map_size: int
    compression_level: int
    seed: int


@dataclass(frozen=True)
class GraphCacheDecision:
    """Selected graph-cache location and fallback metadata."""

    source_path: str
    selected_datasets: list[str]
    fingerprint: str
    fingerprint_payload: dict[str, Any]
    cache_root: str
    cache_dir: str
    storage_kind: str
    estimated_bytes: int
    free_bytes: int
    safety_margin_bytes: int
    estimate_sample_count: int
    average_compressed_graph_bytes: float
    reused_existing: bool
    rebuilt: bool
    fallback_reason: str | None
    build_workers: int
    compression_level: int
    num_records: int
    num_shards: int
    node_feature_dim: int
    edge_feature_dim: int
    actual_cache_bytes: int
    max_samples: int | None


def _resolve_path(path: str | Path) -> Path:
    """Resolve path."""

    return Path(path).expanduser().resolve()


def _graph_cache_key(index: int) -> bytes:
    """Graph cache key."""

    return f"{index:0{GRAPH_CACHE_KEY_WIDTH}d}".encode("utf-8")


def _payload_from_graph(graph: MoleculeGraphData) -> dict[str, Any]:
    """Payload from graph."""

    return {
        "smiles": graph.smiles,
        "node_features": graph.node_features,
        "edge_index": graph.edge_index,
        "edge_features": graph.edge_features,
        "node_spatial_pos": graph.node_spatial_pos,
        "fragment_type_ids": graph.fragment_type_ids,
        "fragment_sizes": graph.fragment_sizes,
        "node_fragment_index": graph.node_fragment_index,
        "fragment_edge_index": graph.fragment_edge_index,
        "fragment_edge_weight": graph.fragment_edge_weight,
        "fragment_spatial_pos": graph.fragment_spatial_pos,
        "sample_id": graph.sample_id,
    }


def _graph_from_payload(
    payload: dict[str, Any],
    *,
    include_node_spatial_pos: bool = True,
    include_fragment_spatial_pos: bool = True,
) -> MoleculeGraphData:
    """Graph from payload."""

    node_features = payload["node_features"]
    edge_index = payload["edge_index"]
    fragment_type_ids = payload["fragment_type_ids"]
    fragment_edge_index = payload["fragment_edge_index"]
    node_spatial_pos = payload.get("node_spatial_pos") if include_node_spatial_pos else None
    if include_node_spatial_pos and node_spatial_pos is None:
        node_spatial_pos = compute_shortest_path_distance_matrix(
            num_nodes=int(node_features.size(0)),
            edge_index=edge_index,
        )
    fragment_spatial_pos = payload.get("fragment_spatial_pos") if include_fragment_spatial_pos else None
    if include_fragment_spatial_pos and fragment_spatial_pos is None:
        fragment_spatial_pos = compute_shortest_path_distance_matrix(
            num_nodes=int(fragment_type_ids.size(0)),
            edge_index=fragment_edge_index,
        )

    return MoleculeGraphData(
        smiles=str(payload["smiles"]),
        node_features=node_features,
        edge_index=edge_index,
        edge_features=payload["edge_features"],
        node_spatial_pos=node_spatial_pos,
        fragment_type_ids=fragment_type_ids,
        fragment_sizes=payload["fragment_sizes"],
        node_fragment_index=payload["node_fragment_index"],
        fragment_edge_index=fragment_edge_index,
        fragment_edge_weight=payload["fragment_edge_weight"],
        fragment_spatial_pos=fragment_spatial_pos,
        sample_id=(
            int(payload["sample_id"])
            if payload.get("sample_id") is not None
            else None
        ),
        target=None,
    )


def _serialize_graph_payload(graph: MoleculeGraphData, compression_level: int) -> bytes:
    """Serialize graph payload."""

    payload = _payload_from_graph(graph)
    buffer = io.BytesIO()
    torch.save(payload, buffer, _use_new_zipfile_serialization=False)
    return zlib.compress(buffer.getvalue(), level=int(compression_level))


def _deserialize_graph_payload(
    payload_bytes: bytes,
    *,
    include_node_spatial_pos: bool = True,
    include_fragment_spatial_pos: bool = True,
) -> MoleculeGraphData:
    """Deserialize graph payload."""

    decompressed = zlib.decompress(payload_bytes)
    payload = torch.load(io.BytesIO(decompressed), map_location="cpu", weights_only=False)
    return _graph_from_payload(
        payload,
        include_node_spatial_pos=include_node_spatial_pos,
        include_fragment_spatial_pos=include_fragment_spatial_pos,
    )


def _file_sha256(path: Path) -> str:
    """File sha256."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _directory_size_bytes(path: Path) -> int:
    """Directory size bytes."""

    total_size = 0
    for file_path in path.rglob("*"):
        if file_path.is_file():
            total_size += int(file_path.stat().st_size)
    return total_size


def _build_fingerprint_payload(
    source_path: str | Path,
    dataset_names: Sequence[str],
    extract_root: str | Path,
    max_samples: int | None,
) -> dict[str, Any]:
    """Build fingerprint payload."""

    resolved_paths = resolve_pretraining_lmdb_paths(
        source_path=source_path,
        extract_root=extract_root,
        dataset_names=dataset_names,
    )
    semantic_files = [
        PROJECT_ROOT / "datasets" / "molecule_features.py",
        PROJECT_ROOT / "datasets" / "fragmentation.py",
        PROJECT_ROOT / "datasets" / "molecule_dataset.py",
    ]
    source_summary = []
    for path in resolved_paths:
        info = _inspect_lmdb(path)
        source_summary.append(
            {
                "dataset_name": path.name,
                "num_records": int(info.num_records),
                "data_mdb_size": int((path / "data.mdb").stat().st_size),
            }
        )
    return {
        "cache_format_version": GRAPH_CACHE_FORMAT_VERSION,
        "spatial_schema": {
            "node_spatial_pos": "raw_shortest_path_distance",
            "fragment_spatial_pos": "raw_shortest_path_distance",
            "storage_dtype": "uint8_or_int16",
            "spd_algorithm_version": GRAPH_CACHE_SPD_ALGORITHM_VERSION,
            "model_layer_clamps_max_distance": True,
        },
        "selected_datasets": list(dataset_names),
        "max_samples": max_samples,
        "semantic_files": {
            str(file_path.relative_to(PROJECT_ROOT)): _file_sha256(file_path)
            for file_path in semantic_files
        },
        "source_summary": source_summary,
    }


def compute_graph_cache_fingerprint(
    source_path: str | Path,
    dataset_names: Sequence[str] | None = None,
    extract_root: str | Path = "datasets/cache",
    max_samples: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Compute graph cache fingerprint."""

    selected_datasets = tuple(dataset_names or DEFAULT_LMDB_DATASETS)
    fingerprint_payload = _build_fingerprint_payload(
        source_path=source_path,
        dataset_names=selected_datasets,
        extract_root=extract_root,
        max_samples=max_samples,
    )
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:24]
    return fingerprint, fingerprint_payload


def _load_graph_cache_meta(cache_dir: Path) -> dict[str, Any]:
    """Load graph cache meta."""

    return json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))


def _is_valid_graph_cache_dir(cache_dir: str | Path, expected_fingerprint: str | None = None) -> bool:
    """Is valid graph cache dir."""

    resolved_cache_dir = _resolve_path(cache_dir)
    meta_path = resolved_cache_dir / "meta.json"
    complete_marker = resolved_cache_dir / GRAPH_CACHE_COMPLETE_MARKER
    if not resolved_cache_dir.is_dir() or not meta_path.exists() or not complete_marker.exists():
        return False

    try:
        meta = _load_graph_cache_meta(resolved_cache_dir)
    except Exception:
        return False

    cache_format_version = int(meta.get("cache_format_version", -1))
    if expected_fingerprint is not None and cache_format_version != GRAPH_CACHE_FORMAT_VERSION:
        return False
    if expected_fingerprint is None and cache_format_version < 1:
        return False
    if expected_fingerprint is not None and meta.get("fingerprint") != expected_fingerprint:
        return False

    shard_rows = list(meta.get("shards", []))
    if not shard_rows:
        return False

    total_records = 0
    for shard_row in shard_rows:
        shard_dir = resolved_cache_dir / shard_row["name"]
        if not shard_dir.is_dir() or not (shard_dir / "data.mdb").exists():
            return False
        env = lmdb.open(str(shard_dir), readonly=True, lock=False, subdir=True)
        try:
            entries = int(env.stat()["entries"])
        finally:
            env.close()
        if entries != int(shard_row["num_records"]):
            return False
        total_records += int(shard_row["num_records"])

    return total_records == int(meta.get("num_records", -1))


def _estimate_graph_cache_bytes(
    source_path: str | Path,
    dataset_names: Sequence[str],
    extract_root: str | Path,
    max_samples: int | None,
    compression_level: int,
    manifest_path: str | Path | None,
    seed: int = 42,
) -> tuple[int, int, float, int, int]:
    """Estimate graph cache bytes."""

    sample_budget = GRAPH_CACHE_ESTIMATE_SAMPLE_SIZE
    if max_samples is not None:
        sample_budget = min(sample_budget, int(max_samples))
    sample_id_lookup = (
        load_pretraining_split_record_to_graph_lookup(manifest_path=manifest_path, split_name=None)
        if manifest_path is not None
        else None
    )
    dataset = LMDBPretrainingDataset(
        source_path=source_path,
        lmdb_datasets=dataset_names,
        extract_root=extract_root,
        max_samples=sample_budget,
        shuffle_buffer_size=1,
        seed=seed,
        sample_id_lookup=sample_id_lookup,
    )
    compressed_sizes = [
        len(_serialize_graph_payload(graph, compression_level))
        for graph in islice(iter(dataset), sample_budget)
    ]
    if not compressed_sizes:
        raise RuntimeError("Unable to estimate graph cache size because no graphs were sampled.")

    full_dataset = LMDBPretrainingDataset(
        source_path=source_path,
        lmdb_datasets=dataset_names,
        extract_root=extract_root,
        max_samples=max_samples,
        shuffle_buffer_size=1,
        seed=seed,
        sample_id_lookup=sample_id_lookup,
    )
    average_compressed_size = float(sum(compressed_sizes) / len(compressed_sizes))
    estimated_total_bytes = int(
        math.ceil(average_compressed_size * len(full_dataset) * GRAPH_CACHE_ESTIMATE_MULTIPLIER)
    )
    return (
        estimated_total_bytes,
        len(compressed_sizes),
        average_compressed_size,
        int(full_dataset.node_feature_dim),
        int(full_dataset.edge_feature_dim),
    )


def _shard_output_dir(parent_dir: Path, shard_index: int) -> Path:
    """Shard output dir."""

    return parent_dir / GRAPH_CACHE_SHARD_TEMPLATE.format(shard_index=shard_index)


def _build_graph_cache_shard(task: GraphCacheBuildTask) -> dict[str, Any]:
    """Build graph cache shard."""

    dataset = LMDBPretrainingDataset(
        source_path=task.source_path,
        lmdb_datasets=task.dataset_names,
        extract_root=task.extract_root,
        max_samples=task.max_samples,
        shuffle_buffer_size=1,
        seed=task.seed,
    )
    shard_dir = Path(task.output_dir)
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    env = lmdb.open(
        str(shard_dir),
        map_size=int(task.map_size),
        subdir=True,
        readonly=False,
        lock=True,
        meminit=False,
        map_async=True,
    )
    started_at = time.time()
    try:
        txn = env.begin(write=True)
        local_index = 0
        written_bytes = 0
        for graph in dataset._iter_assigned_graphs(start_index=task.start_index, end_index=task.end_index):
            payload_bytes = _serialize_graph_payload(graph, compression_level=task.compression_level)
            txn.put(_graph_cache_key(local_index), payload_bytes)
            local_index += 1
            written_bytes += len(payload_bytes)
            if local_index % 1024 == 0:
                txn.commit()
                txn = env.begin(write=True)
        txn.commit()
        env.sync()
    finally:
        env.close()

    return {
        "name": shard_dir.name,
        "num_records": int(local_index),
        "written_bytes": int(written_bytes),
        "range_start": int(task.start_index),
        "range_end": int(task.end_index),
        "elapsed_seconds": float(time.time() - started_at),
    }


def _build_graph_cache(
    source_path: str | Path,
    cache_dir: str | Path,
    dataset_names: Sequence[str],
    extract_root: str | Path,
    max_samples: int | None,
    manifest_path: str | Path | None,
    build_workers: int,
    compression_level: int,
    expected_map_size: int,
    fingerprint: str,
    fingerprint_payload: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Build graph cache."""

    sample_id_lookup = (
        load_pretraining_split_record_to_graph_lookup(manifest_path=manifest_path, split_name=None)
        if manifest_path is not None
        else None
    )
    source_dataset = LMDBPretrainingDataset(
        source_path=source_path,
        lmdb_datasets=dataset_names,
        extract_root=extract_root,
        max_samples=max_samples,
        shuffle_buffer_size=1,
        seed=seed,
        sample_id_lookup=sample_id_lookup,
    )
    num_records = len(source_dataset)
    num_shards = max(1, min(int(build_workers), num_records))
    records_per_shard = math.ceil(num_records / num_shards)

    final_cache_dir = _resolve_path(cache_dir)
    final_cache_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_cache_dir = final_cache_dir.parent / (
        f"{final_cache_dir.name}.building.{int(time.time() * 1000)}.{random.randint(0, 1_000_000):06d}"
    )
    if temp_cache_dir.exists():
        shutil.rmtree(temp_cache_dir)
    temp_cache_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[GraphCacheBuildTask] = []
    per_shard_map_size = max(
        int(math.ceil(expected_map_size / num_shards * 2.0)),
        GRAPH_CACHE_MIN_MAP_SIZE,
    )
    for shard_index in range(num_shards):
        start_index = shard_index * records_per_shard
        end_index = min(start_index + records_per_shard, num_records)
        if start_index >= end_index:
            continue
        tasks.append(
            GraphCacheBuildTask(
                source_path=str(source_path),
                dataset_names=tuple(dataset_names),
                extract_root=str(extract_root),
                max_samples=max_samples,
                shard_index=shard_index,
                start_index=start_index,
                end_index=end_index,
                output_dir=str(_shard_output_dir(temp_cache_dir, shard_index)),
                map_size=per_shard_map_size,
                compression_level=int(compression_level),
                seed=int(seed),
            )
        )

    build_started_at = time.time()
    try:
        if len(tasks) == 1:
            shard_summaries = [_build_graph_cache_shard(tasks[0])]
        else:
            context = get_context("spawn")
            with ProcessPoolExecutor(max_workers=len(tasks), mp_context=context) as executor:
                shard_summaries = list(executor.map(_build_graph_cache_shard, tasks))

        actual_num_records = int(sum(int(row["num_records"]) for row in shard_summaries))
        meta = {
            "cache_format_version": GRAPH_CACHE_FORMAT_VERSION,
            "fingerprint": fingerprint,
            "fingerprint_payload": fingerprint_payload,
            "selected_datasets": list(dataset_names),
            "max_samples": max_samples,
            "compression_level": int(compression_level),
            "compression_codec": "zlib",
            "spatial_schema": fingerprint_payload.get("spatial_schema"),
            "key_width": GRAPH_CACHE_KEY_WIDTH,
            "num_records": actual_num_records,
            "num_shards": len(shard_summaries),
            "node_feature_dim": int(source_dataset.node_feature_dim),
            "edge_feature_dim": int(source_dataset.edge_feature_dim),
            "shards": [
                {
                    "name": row["name"],
                    "num_records": int(row["num_records"]),
                }
                for row in shard_summaries
            ],
            "build_summary": {
                "elapsed_seconds": float(time.time() - build_started_at),
                "worker_count": len(tasks),
                "written_bytes": int(sum(int(row["written_bytes"]) for row in shard_summaries)),
            },
        }
        (temp_cache_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        (temp_cache_dir / GRAPH_CACHE_COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")

        if _is_valid_graph_cache_dir(final_cache_dir, expected_fingerprint=fingerprint):
            shutil.rmtree(temp_cache_dir)
        else:
            if final_cache_dir.exists():
                shutil.rmtree(final_cache_dir)
            temp_cache_dir.rename(final_cache_dir)
    except Exception:
        if temp_cache_dir.exists():
            shutil.rmtree(temp_cache_dir)
        raise

    final_meta = _load_graph_cache_meta(final_cache_dir)
    return {
        "cache_dir": str(final_cache_dir),
        "num_records": int(final_meta["num_records"]),
        "num_shards": int(final_meta["num_shards"]),
        "node_feature_dim": int(final_meta["node_feature_dim"]),
        "edge_feature_dim": int(final_meta["edge_feature_dim"]),
        "build_elapsed_seconds": float(final_meta["build_summary"]["elapsed_seconds"]),
        "actual_cache_bytes": int(_directory_size_bytes(final_cache_dir)),
    }


def prepare_graph_cache(
    source_path: str | Path,
    *,
    dataset_names: Sequence[str] | None = None,
    extract_root: str | Path = "datasets/cache",
    max_samples: int | None = None,
    manifest_path: str | Path | None = None,
    preferred_root: str | Path = "outputs/graph_cache",
    fallback_root: str | Path = "outputs/graph_cache",
    build_workers: int = 8,
    compression_level: int = 1,
    seed: int = 42,
) -> GraphCacheDecision:
    """Prepare graph cache."""

    selected_datasets = tuple(dataset_names or DEFAULT_LMDB_DATASETS)
    fingerprint, fingerprint_payload = compute_graph_cache_fingerprint(
        source_path=source_path,
        dataset_names=selected_datasets,
        extract_root=extract_root,
        max_samples=max_samples,
    )
    preferred_root_path = _resolve_path(preferred_root)
    fallback_root_path = _resolve_path(fallback_root)
    preferred_cache_dir = preferred_root_path / fingerprint
    fallback_cache_dir = fallback_root_path / fingerprint

    if _is_valid_graph_cache_dir(preferred_cache_dir, expected_fingerprint=fingerprint):
        preferred_meta = _load_graph_cache_meta(preferred_cache_dir)
        return GraphCacheDecision(
            source_path=str(_resolve_path(source_path)),
            selected_datasets=list(selected_datasets),
            fingerprint=fingerprint,
            fingerprint_payload=fingerprint_payload,
            cache_root=str(preferred_root_path),
            cache_dir=str(preferred_cache_dir),
            storage_kind="ramdisk",
            estimated_bytes=0,
            free_bytes=int(shutil.disk_usage(preferred_root_path).free),
            safety_margin_bytes=GRAPH_CACHE_SAFETY_MARGIN_BYTES,
            estimate_sample_count=0,
            average_compressed_graph_bytes=0.0,
            reused_existing=True,
            rebuilt=False,
            fallback_reason=None,
            build_workers=max(1, int(build_workers)),
            compression_level=int(compression_level),
            num_records=int(preferred_meta["num_records"]),
            num_shards=int(preferred_meta["num_shards"]),
            node_feature_dim=int(preferred_meta["node_feature_dim"]),
            edge_feature_dim=int(preferred_meta["edge_feature_dim"]),
            actual_cache_bytes=int(_directory_size_bytes(preferred_cache_dir)),
            max_samples=max_samples,
        )

    (
        estimated_bytes,
        estimate_sample_count,
        average_compressed_graph_bytes,
        node_feature_dim,
        edge_feature_dim,
    ) = _estimate_graph_cache_bytes(
        source_path=source_path,
        dataset_names=selected_datasets,
        extract_root=extract_root,
        max_samples=max_samples,
        compression_level=compression_level,
        manifest_path=manifest_path,
        seed=seed,
    )
    preferred_root_path.mkdir(parents=True, exist_ok=True)
    preferred_free_bytes = int(shutil.disk_usage(preferred_root_path).free)
    if preferred_free_bytes >= estimated_bytes + GRAPH_CACHE_SAFETY_MARGIN_BYTES:
        selected_root = preferred_root_path
        selected_cache_dir = preferred_cache_dir
        storage_kind = "ramdisk"
        fallback_reason = None
        free_bytes = preferred_free_bytes
    else:
        fallback_root_path.mkdir(parents=True, exist_ok=True)
        selected_root = fallback_root_path
        selected_cache_dir = fallback_cache_dir
        storage_kind = "fallback"
        fallback_reason = (
            f"{preferred_root_path} does not have enough free space. "
            f"Need at least {estimated_bytes + GRAPH_CACHE_SAFETY_MARGIN_BYTES} bytes, "
            f"but only {preferred_free_bytes} bytes are available."
        )
        free_bytes = int(shutil.disk_usage(fallback_root_path).free)

    if _is_valid_graph_cache_dir(selected_cache_dir, expected_fingerprint=fingerprint):
        selected_meta = _load_graph_cache_meta(selected_cache_dir)
        return GraphCacheDecision(
            source_path=str(_resolve_path(source_path)),
            selected_datasets=list(selected_datasets),
            fingerprint=fingerprint,
            fingerprint_payload=fingerprint_payload,
            cache_root=str(selected_root),
            cache_dir=str(selected_cache_dir),
            storage_kind=storage_kind,
            estimated_bytes=int(estimated_bytes),
            free_bytes=int(free_bytes),
            safety_margin_bytes=GRAPH_CACHE_SAFETY_MARGIN_BYTES,
            estimate_sample_count=int(estimate_sample_count),
            average_compressed_graph_bytes=float(average_compressed_graph_bytes),
            reused_existing=True,
            rebuilt=False,
            fallback_reason=fallback_reason,
            build_workers=max(1, int(build_workers)),
            compression_level=int(compression_level),
            num_records=int(selected_meta["num_records"]),
            num_shards=int(selected_meta["num_shards"]),
            node_feature_dim=int(selected_meta["node_feature_dim"]),
            edge_feature_dim=int(selected_meta["edge_feature_dim"]),
            actual_cache_bytes=int(_directory_size_bytes(selected_cache_dir)),
            max_samples=max_samples,
        )

    build_summary = _build_graph_cache(
        source_path=source_path,
        cache_dir=selected_cache_dir,
        dataset_names=selected_datasets,
        extract_root=extract_root,
        max_samples=max_samples,
        manifest_path=manifest_path,
        build_workers=max(1, int(build_workers)),
        compression_level=int(compression_level),
        expected_map_size=max(int(estimated_bytes), GRAPH_CACHE_MIN_MAP_SIZE),
        fingerprint=fingerprint,
        fingerprint_payload=fingerprint_payload,
        seed=seed,
    )
    return GraphCacheDecision(
        source_path=str(_resolve_path(source_path)),
        selected_datasets=list(selected_datasets),
        fingerprint=fingerprint,
        fingerprint_payload=fingerprint_payload,
        cache_root=str(selected_root),
        cache_dir=str(selected_cache_dir),
        storage_kind=storage_kind,
        estimated_bytes=int(estimated_bytes),
        free_bytes=int(free_bytes),
        safety_margin_bytes=GRAPH_CACHE_SAFETY_MARGIN_BYTES,
        estimate_sample_count=int(estimate_sample_count),
        average_compressed_graph_bytes=float(average_compressed_graph_bytes),
        reused_existing=False,
        rebuilt=True,
        fallback_reason=fallback_reason,
        build_workers=max(1, int(build_workers)),
        compression_level=int(compression_level),
        num_records=int(build_summary["num_records"]),
        num_shards=int(build_summary["num_shards"]),
        node_feature_dim=int(build_summary["node_feature_dim"]),
        edge_feature_dim=int(build_summary["edge_feature_dim"]),
        actual_cache_bytes=int(build_summary["actual_cache_bytes"]),
        max_samples=max_samples,
    )


class GraphLMDBDataset(IterableDataset[MoleculeGraphData]):
    """Stream cached molecular graphs from an LMDB graph cache."""

    def __init__(
        self,
        source_path: str | Path,
        max_samples: int | None = None,
        shuffle_buffer_size: int = 10_000,
        seed: int = 42,
        selected_indices: Sequence[int] | None = None,
        include_node_spatial_pos: bool = True,
        include_fragment_spatial_pos: bool = True,
        ddp_rank: int = 0,
        ddp_world_size: int = 1,
        ddp_global_batch_size: int | None = None,
        ddp_per_rank_batch_size: int | None = None,
    ) -> None:
        super().__init__()
        self.source_path = _resolve_path(source_path)
        if not _is_valid_graph_cache_dir(self.source_path):
            raise FileNotFoundError(f"Invalid graph cache directory: {self.source_path}")
        self.meta = _load_graph_cache_meta(self.source_path)
        self.total_records = int(self.meta["num_records"])
        self.selected_indices = (
            [int(index) for index in selected_indices]
            if selected_indices is not None
            else None
        )
        if self.selected_indices is not None:
            selected_count = len(self.selected_indices)
            self.num_records = min(selected_count, max_samples) if max_samples is not None else selected_count
        else:
            self.num_records = min(self.total_records, max_samples) if max_samples is not None else self.total_records
        self.node_feature_dim = int(self.meta["node_feature_dim"])
        self.edge_feature_dim = int(self.meta["edge_feature_dim"])
        self.shuffle_buffer_size = max(int(shuffle_buffer_size), 1)
        self.seed = int(seed)
        self.include_node_spatial_pos = bool(include_node_spatial_pos)
        self.include_fragment_spatial_pos = bool(include_fragment_spatial_pos)
        self.ddp_rank = int(ddp_rank)
        self.ddp_world_size = int(ddp_world_size)
        if self.ddp_world_size <= 0:
            raise ValueError(f"ddp_world_size must be positive, got {self.ddp_world_size}")
        if not 0 <= self.ddp_rank < self.ddp_world_size:
            raise ValueError(
                f"ddp_rank must satisfy 0 <= rank < world_size, got rank={self.ddp_rank}, "
                f"world_size={self.ddp_world_size}"
            )
        self.ddp_global_batch_size = int(ddp_global_batch_size) if ddp_global_batch_size is not None else None
        self.ddp_per_rank_batch_size = int(ddp_per_rank_batch_size) if ddp_per_rank_batch_size is not None else None
        self._epoch = 0
        self.shards = [
            GraphCacheShardInfo(name=row["name"], num_records=int(row["num_records"]))
            for row in self.meta["shards"]
        ]

    def __len__(self) -> int:
        """Len."""

        return int(self.num_records)

    def set_epoch(self, epoch: int) -> None:
        """Set epoch."""

        self._epoch = int(epoch)

    def _rank_record_range(self, num_records: int) -> tuple[int, int]:
        """Rank record range."""

        records_per_rank = math.ceil(num_records / self.ddp_world_size)
        rank_start = self.ddp_rank * records_per_rank
        rank_end = min(rank_start + records_per_rank, num_records)
        if rank_start >= rank_end:
            return 0, 0
        return rank_start, rank_end

    def _local_record_range(self, num_records: int) -> tuple[int, int]:
        """Local record range."""

        rank_start, rank_end = self._rank_record_range(num_records)
        if rank_start >= rank_end:
            return 0, 0

        worker_info = get_worker_info()
        if worker_info is None:
            return rank_start, rank_end
        rank_record_count = rank_end - rank_start
        records_per_worker = math.ceil(rank_record_count / worker_info.num_workers)
        start_index = rank_start + worker_info.id * records_per_worker
        end_index = min(start_index + records_per_worker, rank_end)
        return start_index, end_index

    def _worker_selected_indices(self) -> list[int] | None:
        """Worker selected indices."""

        if self.selected_indices is None:
            return None
        effective_indices = self.selected_indices[: self.num_records]
        assigned_positions = self._ddp_assigned_positions(len(effective_indices))
        rank_indices = [effective_indices[position] for position in assigned_positions]
        return self._worker_slice_sequence(rank_indices)

    def _ddp_assigned_positions(self, num_records: int) -> list[int]:
        """Ddp assigned positions."""

        if self.ddp_world_size == 1:
            return list(range(num_records))
        if self.ddp_global_batch_size is None or self.ddp_per_rank_batch_size is None:
            rank_start, rank_end = self._rank_record_range(num_records)
            return list(range(rank_start, rank_end))

        assigned_positions: list[int] = []
        for global_batch_start in range(0, num_records, self.ddp_global_batch_size):
            global_batch_end = min(global_batch_start + self.ddp_global_batch_size, num_records)
            global_batch_count = global_batch_end - global_batch_start
            if global_batch_count >= self.ddp_global_batch_size:
                local_start = global_batch_start + self.ddp_rank * self.ddp_per_rank_batch_size
                local_count = self.ddp_per_rank_batch_size
            else:
                # The final partial global batch must still be split across ranks.
                # Otherwise rank0 can receive an extra batch while rank1 has none,
                # which hangs DDP during gradient synchronization.
                base_count = global_batch_count // self.ddp_world_size
                extra_count = global_batch_count % self.ddp_world_size
                local_count = base_count + (1 if self.ddp_rank < extra_count else 0)
                local_offset = self.ddp_rank * base_count + min(self.ddp_rank, extra_count)
                local_start = global_batch_start + local_offset
            if local_count <= 0:
                continue
            assigned_positions.extend(range(local_start, min(local_start + local_count, global_batch_end)))
        return assigned_positions

    def _worker_slice_sequence(self, values: Sequence[int]) -> list[int]:
        """Worker slice sequence."""

        worker_info = get_worker_info()
        if worker_info is None:
            return list(values)
        records_per_worker = math.ceil(len(values) / worker_info.num_workers) if values else 0
        start_index = worker_info.id * records_per_worker
        end_index = min(start_index + records_per_worker, len(values))
        return list(values[start_index:end_index])

    def _worker_seed(self) -> int:
        """Worker seed."""

        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else int(worker_info.id)
        return self.seed + self._epoch * 10_003 + self.ddp_rank * 1_000_003 + worker_id * 1_009

    def _iter_graphs_in_shard(
        self,
        shard_info: GraphCacheShardInfo,
        start_index: int,
        end_index: int,
        global_offset: int,
    ) -> Iterator[MoleculeGraphData]:
        """Iter graphs in shard."""

        if start_index >= end_index:
            return
        shard_dir = self.source_path / shard_info.name
        env = lmdb.open(
            str(shard_dir),
            readonly=True,
            lock=False,
            subdir=True,
            readahead=False,
        )
        try:
            with env.begin(write=False) as txn:
                cursor = txn.cursor()
                if not cursor.set_range(_graph_cache_key(start_index)):
                    return
                current_index = start_index
                while current_index < end_index:
                    graph = _deserialize_graph_payload(
                        bytes(cursor.value()),
                        include_node_spatial_pos=self.include_node_spatial_pos,
                        include_fragment_spatial_pos=self.include_fragment_spatial_pos,
                    )
                    if graph.sample_id is None:
                        graph.sample_id = int(global_offset + current_index)
                    yield graph
                    current_index += 1
                    if current_index >= end_index:
                        break
                    if not cursor.next():
                        break
        finally:
            env.close()

    def _iter_assigned_graphs(self, start_index: int, end_index: int) -> Iterator[MoleculeGraphData]:
        """Iter assigned graphs."""

        global_offset = 0
        for shard_info in self.shards:
            shard_end = global_offset + shard_info.num_records
            if end_index <= global_offset or start_index >= shard_end:
                global_offset = shard_end
                continue
            local_start = max(0, start_index - global_offset)
            local_end = min(shard_info.num_records, end_index - global_offset)
            yield from self._iter_graphs_in_shard(
                shard_info=shard_info,
                start_index=local_start,
                end_index=local_end,
                global_offset=global_offset,
            )
            global_offset = shard_end
            if global_offset >= end_index:
                break

    def _iter_graphs_by_global_indices(self, global_indices: Sequence[int]) -> Iterator[MoleculeGraphData]:
        """Iter graphs by global indices."""

        if not global_indices:
            return
        sorted_indices = sorted(int(index) for index in global_indices)
        grouped_ranges: list[tuple[int, int]] = []
        range_start = sorted_indices[0]
        previous_index = sorted_indices[0]
        for current_index in sorted_indices[1:]:
            if current_index == previous_index + 1:
                previous_index = current_index
                continue
            grouped_ranges.append((range_start, previous_index + 1))
            range_start = current_index
            previous_index = current_index
        grouped_ranges.append((range_start, previous_index + 1))
        for start_index, end_index in grouped_ranges:
            yield from self._iter_assigned_graphs(start_index=start_index, end_index=end_index)

    def _iter_shuffled(self, graphs: Iterable[MoleculeGraphData]) -> Iterator[MoleculeGraphData]:
        """Iter shuffled."""

        if self.shuffle_buffer_size <= 1:
            yield from graphs
            return

        rng = random.Random(self._worker_seed())
        buffer: list[MoleculeGraphData] = []
        for graph in graphs:
            buffer.append(graph)
            if len(buffer) >= self.shuffle_buffer_size:
                yield buffer.pop(rng.randrange(len(buffer)))
        while buffer:
            yield buffer.pop(rng.randrange(len(buffer)))

    def __iter__(self) -> Iterator[MoleculeGraphData]:
        """Iter."""

        selected_indices = self._worker_selected_indices()
        if selected_indices is not None:
            if not selected_indices:
                return iter(())
            assigned_graphs = self._iter_graphs_by_global_indices(start_index for start_index in selected_indices)
            return self._iter_shuffled(assigned_graphs)

        assigned_positions = self._worker_slice_sequence(self._ddp_assigned_positions(self.num_records))
        if not assigned_positions:
            return iter(())
        assigned_graphs = self._iter_graphs_by_global_indices(assigned_positions)
        return self._iter_shuffled(assigned_graphs)


def graph_cache_decision_to_json(decision: GraphCacheDecision) -> dict[str, Any]:
    """Graph cache decision to json."""

    return asdict(decision)


def load_graph_cache_selected_indices(
    *,
    manifest_path: str | Path,
    split_name: str,
) -> list[int]:
    """Load graph cache selected indices."""

    manifest = load_pretraining_split_manifest(manifest_path)
    return load_manifest_selected_indices(
        manifest,
        split_name=split_name,
        index_space="graph",
    )
