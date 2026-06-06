#!/usr/bin/env python3
"""Run lightweight open-source repository smoke tests."""

from __future__ import annotations

import subprocess
import sys
import os


COMMANDS = [
    [
        sys.executable,
        "-m",
        "py_compile",
        "stampgt/cli.py",
        "stampgt/models/modeling.py",
        "stampgt/training/pretrain.py",
        "stampgt/training/finetune.py",
        "stampgt/training/checkpoint.py",
        "scripts/generate_finetune_configs.py",
        "docking/scripts/verify_representative_checkpoint.py",
        "docking/scripts/run_bace_representative_docking.py",
        "tests/test_model_forward_smoke.py",
    ],
    [sys.executable, "tests/test_imports.py"],
    [sys.executable, "tests/test_registry.py"],
    [sys.executable, "tests/test_model_forward_smoke.py"],
    [sys.executable, "tests/test_split_metric_smoke.py"],
]


def main() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = "." + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for command in COMMANDS:
        print("running", " ".join(command), flush=True)
        subprocess.run(command, check=True, env=env)
    print("smoke_tests_passed")


if __name__ == "__main__":
    main()
