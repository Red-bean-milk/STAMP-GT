"""LMDB dataset utilities for pretraining data access."""

from __future__ import annotations

import hashlib
import json
import math
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import lmdb
from torch.utils.data import IterableDataset, get_worker_info

from .molecule_dataset import MoleculeGraphData, build_molecule_graph
from .pretraining_split import (
    load_manifest_selected_indices,
    load_manifest_record_graph_pairs,
    PretrainingSplitManifest,
    PretrainingSplitRecord,
    build_pretraining_split_manifest,
    load_pretraining_split_manifest,
    manifest_matches_source,
    save_pretraining_split_manifest,
)

LMDB_PACKAGE_ROOT = "pretraining_lmdb"
DEFAULT_LMDB_DATASETS = ("pretraining_main_5m_hac_le_36.lmdb",)


def _resolve_path(path: str | Path) -> Path:
    """Resolve path."""

    return Path(path).expanduser().resolve()


@dataclass(frozen=True)
class LMDBInfo:
    """Metadata for an LMDB shard."""

    path: Path
    num_records: int
    key_width: int | None


def _archive_stem(path: Path) -> str:
    """Archive stem."""

    if path.name.endswith(".tar.gz"):
        return path.name[: -len(".tar.gz")]
    return path.stem


def _source_summary_from_infos(infos: Sequence["LMDBInfo"]) -> list[dict[str, int | str]]:
    """Source summary from infos."""

    return [
        {
            "dataset_name": info.path.name,
            "num_records": int(info.num_records),
            "data_mdb_size": int((info.path / "data.mdb").stat().st_size),
        }
        for info in infos
    ]


def _default_manifest_path(
    *,
    dataset_paths: Sequence[Path],
    dataset_names: Sequence[str],
    split_seed: int,
    val_ratio: float,
    max_samples: int | None,
) -> Path:
    """Default manifest path."""

    root_dir = dataset_paths[0].parent
    fingerprint_payload = {
        "dataset_names": [str(name) for name in dataset_names],
        "split_seed": int(split_seed),
        "val_ratio": float(val_ratio),
        "max_samples": int(max_samples) if max_samples is not None else None,
        "root_dir": str(root_dir),
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    return root_dir / f"pretraining_scaffold_split_{fingerprint}.json"


def _is_valid_lmdb_dir(path: Path) -> bool:
    """Is valid lmdb dir."""

    return path.is_dir() and (path / "data.mdb").exists()


def _safe_extract_members(archive_path: Path, destination: Path, members: Sequence[tarfile.TarInfo]) -> None:
    """Safe extract members."""

    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in members:
            resolved_path = (destination / member.name).resolve()
            if destination_root not in resolved_path.parents and resolved_path != destination_root:
                raise RuntimeError(f"Unsafe tar member path detected: {member.name}")
        archive.extractall(path=destination, members=members)


def _select_archive_members(
    archive_path: Path,
    dataset_names: Sequence[str],
) -> list[tarfile.TarInfo]:
    """Select archive members."""

    wanted_exact = {
        LMDB_PACKAGE_ROOT,
        f"{LMDB_PACKAGE_ROOT}/README.md",
        f"{LMDB_PACKAGE_ROOT}/generation_log.json",
    }
    wanted_prefixes = [f"{LMDB_PACKAGE_ROOT}/{dataset_name}" for dataset_name in dataset_names]
    selected_members: list[tarfile.TarInfo] = []
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            name = member.name
            if name in wanted_exact:
                selected_members.append(member)
                continue
            if any(name == prefix or name.startswith(f"{prefix}/") for prefix in wanted_prefixes):
                selected_members.append(member)
    if not selected_members:
        raise FileNotFoundError(f"No matching LMDB members found in archive: {archive_path}")
    return selected_members


def resolve_pretraining_lmdb_root(
    source_path: str | Path,
    extract_root: str | Path = "datasets/cache",
    dataset_names: Sequence[str] | None = None,
) -> Path:
    """Resolve pretraining lmdb root."""

    source = Path(source_path)
    selected_names = tuple(dataset_names or DEFAULT_LMDB_DATASETS)

    if source.name.endswith(".tar.gz"):
        cache_dir = Path(extract_root) / _archive_stem(source)
        extracted_root = cache_dir / LMDB_PACKAGE_ROOT
        if not all(_is_valid_lmdb_dir(extracted_root / dataset_name) for dataset_name in selected_names):
            selected_members = _select_archive_members(source, selected_names)
            _safe_extract_members(source, cache_dir, selected_members)
        return extracted_root

    if _is_valid_lmdb_dir(source):
        return source.parent

    if source.is_dir():
        if all(_is_valid_lmdb_dir(source / dataset_name) for dataset_name in selected_names):
            return source
        nested_root = source / LMDB_PACKAGE_ROOT
        if all(_is_valid_lmdb_dir(nested_root / dataset_name) for dataset_name in selected_names):
            return nested_root

    raise FileNotFoundError(
        f"Unable to resolve LMDB root from source_path={source}. "
        f"Expected a .tar.gz archive or a directory containing {selected_names}."
    )


def resolve_pretraining_lmdb_paths(
    source_path: str | Path,
    extract_root: str | Path = "datasets/cache",
    dataset_names: Sequence[str] | None = None,
) -> list[Path]:
    """Resolve pretraining lmdb paths."""

    root = resolve_pretraining_lmdb_root(
        source_path=source_path,
        extract_root=extract_root,
        dataset_names=dataset_names,
    )
    selected_names = tuple(dataset_names or DEFAULT_LMDB_DATASETS)
    paths = [root / dataset_name for dataset_name in selected_names]
    missing_paths = [str(path) for path in paths if not _is_valid_lmdb_dir(path)]
    if missing_paths:
        raise FileNotFoundError(f"Missing resolved LMDB directories: {missing_paths}")
    return paths


def _inspect_lmdb(path: Path) -> LMDBInfo:
    """Inspect lmdb."""

    env = lmdb.open(str(path), readonly=True, lock=False, subdir=True)
    try:
        total_entries = int(env.stat()["entries"])
        meta_entries = 0
        key_width: int | None = None
        with env.begin(write=False) as txn:
            if txn.get(b"__meta__") is not None:
                meta_entries = 1
            cursor = txn.cursor()
            if cursor.first():
                first_key = bytes(cursor.key()).decode("utf-8", errors="ignore")
                if first_key.isdigit():
                    key_width = len(first_key)
        return LMDBInfo(
            path=path,
            num_records=max(total_entries - meta_entries, 0),
            key_width=key_width,
        )
    finally:
        env.close()


def _iter_valid_split_records_from_lmdb(
    info: LMDBInfo,
    *,
    global_offset: int,
    starting_graph_index: int,
    max_raw_records: int | None = None,
) -> Iterator[PretrainingSplitRecord]:
    """Iter valid split records from lmdb."""

    env = lmdb.open(
        str(info.path),
        readonly=True,
        lock=False,
        subdir=True,
        readahead=False,
    )
    try:
        with env.begin(write=False) as txn:
            cursor = txn.cursor()
            if not cursor.first():
                return
            local_index = 0
            current_graph_index = int(starting_graph_index)
            effective_num_records = int(info.num_records)
            if max_raw_records is not None:
                remaining_records = max(0, int(max_raw_records) - int(global_offset))
                effective_num_records = min(effective_num_records, remaining_records)
            while local_index < effective_num_records:
                key_bytes = bytes(cursor.key())
                if key_bytes.startswith(b"__"):
                    break
                value_bytes = bytes(cursor.value())
                try:
                    record = json.loads(value_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    record = None
                if isinstance(record, dict):
                    smiles = str(record.get("smiles", "")).strip()
                    if smiles:
                        graph = build_molecule_graph(
                            smiles=smiles,
                            target=None,
                            sample_id=int(current_graph_index),
                        )
                        if graph is not None:
                            yield PretrainingSplitRecord(
                                raw_record_index=int(global_offset + local_index),
                                graph_index=int(current_graph_index),
                                smiles=smiles,
                            )
                            current_graph_index += 1
                local_index += 1
                if local_index >= effective_num_records:
                    break
                if not cursor.next():
                    break
    finally:
        env.close()


def collect_pretraining_split_records(
    *,
    source_path: str | Path,
    dataset_names: Sequence[str] | None = None,
    extract_root: str | Path = "datasets/cache",
    max_samples: int | None = None,
) -> tuple[list[PretrainingSplitRecord], list[dict[str, int | str]], int]:
    """Collect pretraining split records."""

    selected_dataset_names = tuple(dataset_names or DEFAULT_LMDB_DATASETS)
    dataset_paths = resolve_pretraining_lmdb_paths(
        source_path=source_path,
        extract_root=extract_root,
        dataset_names=selected_dataset_names,
    )
    lmdb_infos = [_inspect_lmdb(path) for path in dataset_paths]
    source_summary = _source_summary_from_infos(lmdb_infos)
    split_records: list[PretrainingSplitRecord] = []
    global_offset = 0
    current_graph_index = 0
    for info in lmdb_infos:
        if max_samples is not None and global_offset >= int(max_samples):
            break
        current_records = list(
            _iter_valid_split_records_from_lmdb(
                info,
                global_offset=global_offset,
                starting_graph_index=current_graph_index,
                max_raw_records=max_samples,
            )
        )
        split_records.extend(current_records)
        if max_samples is not None:
            remaining_records = max(0, int(max_samples) - global_offset)
            consumed_records = min(int(info.num_records), remaining_records)
        else:
            consumed_records = int(info.num_records)
        global_offset += consumed_records
        current_graph_index += len(current_records)
    return split_records, source_summary, global_offset


class LMDBPretrainingDataset(IterableDataset[MoleculeGraphData]):
    """Iterable dataset over LMDB pretraining records."""

    def __init__(
        self,
        source_path: str | Path,
        lmdb_datasets: Sequence[str] | None = None,
        extract_root: str | Path = "datasets/cache",
        max_samples: int | None = None,
        shuffle_buffer_size: int = 10_000,
        seed: int = 42,
        selected_indices: Sequence[int] | None = None,
        sample_id_lookup: dict[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.source_path = Path(source_path)
        self.lmdb_datasets = tuple(lmdb_datasets or DEFAULT_LMDB_DATASETS)
        self.extract_root = Path(extract_root)
        self.max_samples = max_samples
        self.shuffle_buffer_size = max(int(shuffle_buffer_size), 1)
        self.seed = int(seed)
        self._epoch = 0

        self.dataset_paths = resolve_pretraining_lmdb_paths(
            source_path=self.source_path,
            extract_root=self.extract_root,
            dataset_names=self.lmdb_datasets,
        )
        self.lmdb_infos = [_inspect_lmdb(path) for path in self.dataset_paths]
        self.source_summary = _source_summary_from_infos(self.lmdb_infos)
        self.total_records = sum(info.num_records for info in self.lmdb_infos)
        self.selected_indices = (
            [int(index) for index in selected_indices]
            if selected_indices is not None
            else None
        )
        self.sample_id_lookup = (
            {int(raw_index): int(sample_id) for raw_index, sample_id in sample_id_lookup.items()}
            if sample_id_lookup is not None
            else None
        )
        if self.selected_indices is not None:
            selected_count = len(self.selected_indices)
            self.num_records = min(selected_count, max_samples) if max_samples is not None else selected_count
        else:
            self.num_records = min(self.total_records, max_samples) if max_samples is not None else self.total_records

        if self.num_records <= 0:
            raise RuntimeError(f"No valid pretraining records available from {self.source_path}")

        example_graph = self._first_valid_graph()
        self.node_feature_dim = int(example_graph.node_features.size(1))
        self.edge_feature_dim = int(example_graph.edge_features.size(1))

    def __len__(self) -> int:
        """Len."""

        return int(self.num_records)

    def set_epoch(self, epoch: int) -> None:
        """Set epoch."""

        self._epoch = int(epoch)

    def _first_valid_graph(self) -> MoleculeGraphData:
        """First valid graph."""

        for info in self.lmdb_infos:
            for graph in self._iter_graphs_in_lmdb(
                info,
                start_index=0,
                end_index=info.num_records,
                global_offset=0,
            ):
                return graph
        raise RuntimeError(f"Unable to build any molecule graph from LMDB source: {self.source_path}")

    def _worker_record_range(self) -> tuple[int, int]:
        """Worker record range."""

        worker_info = get_worker_info()
        if worker_info is None:
            return 0, self.num_records
        records_per_worker = math.ceil(self.num_records / worker_info.num_workers)
        start_index = worker_info.id * records_per_worker
        end_index = min(start_index + records_per_worker, self.num_records)
        return start_index, end_index

    def _worker_selected_indices(self) -> list[int] | None:
        """Worker selected indices."""

        if self.selected_indices is None:
            return None
        worker_info = get_worker_info()
        effective_indices = self.selected_indices[: self.num_records]
        if worker_info is None:
            return effective_indices
        records_per_worker = math.ceil(len(effective_indices) / worker_info.num_workers)
        start_index = worker_info.id * records_per_worker
        end_index = min(start_index + records_per_worker, len(effective_indices))
        return effective_indices[start_index:end_index]

    def _worker_seed(self) -> int:
        """Worker seed."""

        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else int(worker_info.id)
        return self.seed + self._epoch * 10_003 + worker_id * 1_009

    def _iter_assigned_graphs(self, start_index: int, end_index: int) -> Iterator[MoleculeGraphData]:
        """Iter assigned graphs."""

        global_offset = 0
        for info in self.lmdb_infos:
            dataset_end = global_offset + info.num_records
            if end_index <= global_offset or start_index >= dataset_end:
                global_offset = dataset_end
                continue
            local_start = max(0, start_index - global_offset)
            local_end = min(info.num_records, end_index - global_offset)
            yield from self._iter_graphs_in_lmdb(
                info,
                start_index=local_start,
                end_index=local_end,
                global_offset=global_offset,
            )
            global_offset = dataset_end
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

    def _iter_graphs_in_lmdb(
        self,
        info: LMDBInfo,
        start_index: int,
        end_index: int,
        global_offset: int,
    ) -> Iterator[MoleculeGraphData]:
        """Iter graphs in lmdb."""

        if start_index >= end_index:
            return
        env = lmdb.open(
            str(info.path),
            readonly=True,
            lock=False,
            subdir=True,
            readahead=False,
        )
        try:
            with env.begin(write=False) as txn:
                cursor = txn.cursor()
                if info.key_width is not None:
                    start_key = f"{start_index:0{info.key_width}d}".encode("utf-8")
                    if not cursor.set_range(start_key):
                        return
                else:
                    if not cursor.first():
                        return
                    current_offset = 0
                    while current_offset < start_index:
                        if not cursor.next():
                            return
                        current_offset += 1

                current_index = start_index
                while current_index < end_index:
                    key_bytes = bytes(cursor.key())
                    if key_bytes.startswith(b"__"):
                        break
                    value_bytes = bytes(cursor.value())
                    try:
                        record = json.loads(value_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        record = None
                    if isinstance(record, dict):
                        smiles = str(record.get("smiles", "")).strip()
                        if smiles:
                            raw_record_index = int(global_offset + current_index)
                            sample_id = (
                                int(self.sample_id_lookup[raw_record_index])
                                if self.sample_id_lookup is not None and raw_record_index in self.sample_id_lookup
                                else raw_record_index
                            )
                            graph = build_molecule_graph(smiles=smiles, target=None, sample_id=sample_id)
                            if graph is not None:
                                yield graph
                    current_index += 1
                    if current_index >= end_index:
                        break
                    if not cursor.next():
                        break
        finally:
            env.close()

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
                random_index = rng.randrange(len(buffer))
                yield buffer.pop(random_index)
        while buffer:
            random_index = rng.randrange(len(buffer))
            yield buffer.pop(random_index)

    def __iter__(self) -> Iterator[MoleculeGraphData]:
        """Iter."""

        selected_indices = self._worker_selected_indices()
        if selected_indices is not None:
            if not selected_indices:
                return iter(())
            assigned_graphs = self._iter_graphs_by_global_indices(global_indices=selected_indices)
            return self._iter_shuffled(assigned_graphs)

        start_index, end_index = self._worker_record_range()
        if start_index >= end_index:
            return iter(())
        assigned_graphs = self._iter_assigned_graphs(start_index=start_index, end_index=end_index)
        return self._iter_shuffled(assigned_graphs)


def prepare_pretraining_split_manifest(
    *,
    source_path: str | Path,
    dataset_names: Sequence[str] | None = None,
    extract_root: str | Path = "datasets/cache",
    split_seed: int = 42,
    val_ratio: float = 0.01,
    max_samples: int | None = None,
    manifest_path: str | Path | None = None,
) -> Path:
    """Prepare pretraining split manifest."""

    selected_dataset_names = tuple(dataset_names or DEFAULT_LMDB_DATASETS)
    dataset_paths = resolve_pretraining_lmdb_paths(
        source_path=source_path,
        extract_root=extract_root,
        dataset_names=selected_dataset_names,
    )
    lmdb_infos = [_inspect_lmdb(path) for path in dataset_paths]
    source_summary = _source_summary_from_infos(lmdb_infos)
    resolved_manifest_path = (
        _resolve_path(manifest_path)
        if manifest_path is not None
        else _default_manifest_path(
            dataset_paths=dataset_paths,
            dataset_names=selected_dataset_names,
            split_seed=split_seed,
            val_ratio=val_ratio,
            max_samples=max_samples,
        )
    )

    if resolved_manifest_path.exists():
        existing_manifest = load_pretraining_split_manifest(resolved_manifest_path)
        if manifest_matches_source(
            existing_manifest,
            split_seed=split_seed,
            val_ratio=val_ratio,
            max_samples=max_samples,
            dataset_names=selected_dataset_names,
            source_summary=source_summary,
        ):
            return resolved_manifest_path

    split_records, _, total_raw_records = collect_pretraining_split_records(
        source_path=source_path,
        dataset_names=selected_dataset_names,
        extract_root=extract_root,
        max_samples=max_samples,
    )
    manifest = build_pretraining_split_manifest(
        split_records=split_records,
        split_seed=split_seed,
        val_ratio=val_ratio,
        max_samples=max_samples,
        dataset_names=selected_dataset_names,
        source_summary=source_summary,
        total_raw_records=total_raw_records,
    )
    save_pretraining_split_manifest(manifest, resolved_manifest_path)
    return resolved_manifest_path


def load_pretraining_split_selected_indices(
    *,
    manifest_path: str | Path,
    split_name: str,
) -> list[int]:
    """Load pretraining split selected indices."""

    manifest = load_pretraining_split_manifest(manifest_path)
    return load_manifest_selected_indices(
        manifest,
        split_name=split_name,
        index_space="record",
    )


def load_pretraining_split_record_to_graph_lookup(
    *,
    manifest_path: str | Path,
    split_name: str | None = None,
) -> dict[int, int]:
    """Load pretraining split record to graph lookup."""

    manifest = load_pretraining_split_manifest(manifest_path)
    return {
        int(raw_record_index): int(graph_index)
        for raw_record_index, graph_index in load_manifest_record_graph_pairs(
            manifest,
            split_name=split_name,
        )
    }
