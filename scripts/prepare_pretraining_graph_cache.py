#!/usr/bin/env python3
"""Build the graph cache required by a graph_lmdb pretraining config."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from stampgt.data.graph_cache import prepare_graph_cache
from stampgt.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Pretraining config YAML/JSON")
    parser.add_argument("--source-path", help="Override data.raw_source_path")
    parser.add_argument("--manifest-path", help="Override data.split.manifest_path")
    parser.add_argument("--cache-root", help="Override data.graph_cache_root")
    parser.add_argument("--extract-root", help="Override data.extract_root")
    parser.add_argument(
        "--output-config",
        help="Write a local config with the resolved cache and data paths",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data = config["data"]
    split = data["split"]
    source_path = args.source_path or data["raw_source_path"]
    manifest_path = args.manifest_path or split["manifest_path"]
    extract_root = args.extract_root or data.get("extract_root", "outputs/pretraining_staging")
    cache_root = args.cache_root or data.get("graph_cache_root", "outputs/graph_cache")

    if not Path(manifest_path).is_file():
        raise FileNotFoundError(f"Pretraining split manifest not found: {manifest_path}")
    decision = prepare_graph_cache(
        source_path=source_path,
        dataset_names=data.get("lmdb_datasets"),
        extract_root=extract_root,
        max_samples=data.get("max_samples"),
        manifest_path=manifest_path,
        preferred_root=cache_root,
        fallback_root=data.get("graph_cache_fallback_root", cache_root),
        build_workers=int(data.get("graph_cache_build_workers", 8)),
        compression_level=int(data.get("graph_cache_compression_level", 1)),
        seed=int(config.get("seed", split.get("seed", 42))),
    )
    print(f"cache_dir={decision.cache_dir}")
    print(f"fingerprint={decision.fingerprint}")
    print(f"num_records={decision.num_records}")
    print(f"reused_existing={decision.reused_existing}")
    if args.output_config:
        data["source_path"] = decision.cache_dir
        data["raw_source_path"] = str(Path(source_path).resolve())
        data["extract_root"] = str(Path(extract_root).resolve())
        split["source_path"] = str(Path(source_path).resolve())
        split["manifest_path"] = str(Path(manifest_path).resolve())
        split["extract_root"] = str(Path(extract_root).resolve())
        output_config = Path(args.output_config)
        output_config.parent.mkdir(parents=True, exist_ok=True)
        with output_config.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
        print(f"output_config={output_config.resolve()}")


if __name__ == "__main__":
    main()
