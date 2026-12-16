#!/usr/bin/env python3
"""Regenerate all registered model x dataset x fold downstream configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stampgt.utils import load_config


def write_config(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-registry", default="configs/model_registry.yaml")
    parser.add_argument("--dataset-registry", default="configs/dataset_registry.yaml")
    parser.add_argument("--output-dir", default="configs/finetune_standard_mean")
    args = parser.parse_args()
    model_registry = load_config(args.model_registry)
    dataset_registry = load_config(args.dataset_registry)
    out = Path(args.output_dir)
    count = 0
    for model in model_registry["models"]:
        for dataset in dataset_registry["datasets"]:
            for fold in dataset_registry["seeds"]:
                config = {
                    "mode": "finetune",
                    "seed": int(fold),
                    "device": "cuda",
                    "output_dir": f"outputs/finetune_standard_mean/{model['model_id']}/{dataset['dataset_id']}/fold_{fold}",
                    "pretrained_checkpoint": "${PRETRAINED_CHECKPOINT}",
                    "data": {
                        "csv_path": dataset["csv_path"],
                        "smiles_column": dataset["smiles_column"],
                        "target_columns": dataset["target_columns"],
                        "max_samples": None,
                    },
                    "model": dict(model["model_config"], readout_type="mean"),
                    "split": {"type": "standard_scaffold_balanced", "seed": 0, "fold_index": int(fold), "num_folds": 5, "train": 0.8, "valid": 0.1, "test": 0.1, "ensure_nonempty": False},
                    "evaluation": {"protocol": "standard"},
                    "task": {"type": dataset["task_type"]},
                    "training": {"batch_size": 32, "epochs": 25, "learning_rate": 0.0001, "num_workers": 2, "pin_memory": False, "persistent_workers": False, "tensorboard": True},
                }
                write_config(out / f"{model['model_id']}__{dataset['dataset_id']}__fold{fold}.yaml", config)
                count += 1
    print(f"generated={count}")


if __name__ == "__main__":
    main()
