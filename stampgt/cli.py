"""Command-line entrypoint for STAMP-GT."""

from __future__ import annotations

import argparse

from stampgt.training import run_finetuning, run_pretraining
from stampgt.utils import apply_runtime_overrides, load_config, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STAMP-GT training entrypoint")
    parser.add_argument("--config", required=True, help="Path to a YAML/JSON config file.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--pretrained-checkpoint", default=None)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_runtime_overrides(
        config=config,
        epochs=args.epochs,
        max_samples=args.max_samples,
        pretrained_checkpoint=args.pretrained_checkpoint,
        output_dir=args.output_dir,
        data_path=args.data_path,
        resume_checkpoint=args.resume_checkpoint,
        device=args.device,
    )
    set_global_seed(int(config.get("seed", 42)))
    mode = config["mode"]
    if mode == "pretrain":
        checkpoint_path = run_pretraining(config)
        print(f"saved_pretrain_checkpoint={checkpoint_path}")
    elif mode == "finetune":
        checkpoint_path = run_finetuning(config)
        print(f"saved_finetune_checkpoint={checkpoint_path}")
    else:
        raise ValueError(f"Unsupported mode: {mode}")


if __name__ == "__main__":
    main()
