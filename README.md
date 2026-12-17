# STAMP-GT

STAMP-GT is an open, reproducible implementation of a hierarchical atom-fragment molecular pretraining framework with GIN, Graph Transformer, structural degree/SPD encodings, masked representation prediction, and standard-protocol downstream evaluation.

## Installation

```bash
conda create -n stampgt python=3.10 -y
conda activate stampgt
pip install -r requirements.txt
pip install -e .
```

## Data

The six downstream datasets are included under `data/moleculenet/`. The Git repository includes a fine-tuned BACE checkpoint for docking. The 16 pretrained checkpoints are distributed as one release asset; see [Pretrained Model Checkpoints](#pretrained-model-checkpoints).

For downstream reproduction, no additional data preparation is required beyond keeping the included files in place. For large-scale pretraining, download the released 5M LMDB and historical split manifest, then build the required graph cache. See [docs/pretraining_data.md](docs/pretraining_data.md) for download, checksum, cache preparation, and training commands.

Graph cache support is implemented in `stampgt/data/graph_cache.py`. The released large-scale pretraining configs use a graph cache; follow the preparation steps in [docs/pretraining_data.md](docs/pretraining_data.md) to build it from the LMDB and historical split manifest.

## Pretrained Model Checkpoints

All 16 models in [configs/model_registry.yaml](configs/model_registry.yaml) are released together as one checkpoint suite. The pretrained weights are not tracked in Git. The only weight file in Git is the fine-tuned BACE checkpoint used by the docking workflow, `docking/checkpoints/bace_representative_structural_gt_downstream_best.pt`.

Download the unified archive `stampgt_pretrained_checkpoints_16models.zip` from the GitHub Release tagged `pretrained-checkpoints-v1`:

```bash
mkdir -p checkpoints
gh release download pretrained-checkpoints-v1 \
  --pattern stampgt_pretrained_checkpoints_16models.zip \
  --dir checkpoints
```

Verify the archive, extract it, and check every checkpoint against `manifest.json`:

```bash
echo "8b11a55ccbf61b642b1d43825a8691ba9738e7ee5f51fdd8c19965cc81953967  checkpoints/stampgt_pretrained_checkpoints_16models.zip" | sha256sum -c -
unzip -t checkpoints/stampgt_pretrained_checkpoints_16models.zip
unzip -q checkpoints/stampgt_pretrained_checkpoints_16models.zip -d checkpoints/pretrained-checkpoints-v1
python - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("checkpoints/pretrained-checkpoints-v1")
manifest = json.loads((root / "manifest.json").read_text())
assert len(manifest["models"]) == 16
for model in manifest["models"]:
    checkpoint = root / model["checkpoint_filename"]
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == model["sha256"], checkpoint
print("verified", len(manifest["models"]), "pretrained checkpoints")
PY
```

The archive root contains exactly the 16 checkpoint files and `manifest.json`. Each checkpoint is the best pretraining-validation checkpoint for its model, selected by lowest validation total loss. The manifest records the model number, public `model_id`, checkpoint filename, best validation loss, SHA-256, checkpoint type, and state dict names.

Each checkpoint is a PyTorch checkpoint dictionary containing `context_encoder_state_dict` and the model structural summary used for compatibility checks. It contains no target encoder, optimizer state, scheduler state, or training history. The checkpoints are downstream initialization weights for `--pretrained-checkpoint`; they are not resumable pretraining checkpoints.

The pretraining corpus is distributed separately from the checkpoint archive under the release tag `pretraining-data-v1`; see [docs/pretraining_data.md](docs/pretraining_data.md). Do not substitute the dataset archive for the model checkpoint archive.

The 16 manifest entries follow the registry order. Each `model_id` links to its pretraining configuration in `configs/pretrain/` through `pretrain_config_path` and to the generated downstream configs through `finetune_config_template`:

```bash
python - <<'PY'
import yaml
from pathlib import Path

registry = yaml.safe_load(Path("configs/model_registry.yaml").read_text())
for number, model in enumerate(registry["models"], start=1):
    print(number, model["model_id"], model["pretrain_config_path"], model["finetune_config_template"])
PY
```

Generate all 480 standard downstream configs, choose a model, dataset, and fold, then pass the matching checkpoint from the extracted archive:

```bash
python scripts/generate_finetune_configs.py
python scripts/run_finetune_standard_mean.py \
  --config configs/finetune_standard_mean/structural_gt_learned_cross__esol__fold0.yaml \
  --pretrained-checkpoint checkpoints/pretrained-checkpoints-v1/09_structural_gt_learned_cross.pt
```

Replace `structural_gt_learned_cross`, `esol`, and `fold0` with any other registry `model_id`, dataset, and fold, and use the checkpoint filename for that `model_id` from the manifest. All 16 models use the same command, checkpoint format, and downstream protocol.

## Smoke Test

```bash
python scripts/run_smoke_tests.py
```

## Pretraining

```bash
python scripts/run_pretrain.py --config outputs/pretrain_structural_gt_learned_cross.local.yaml
```

The [model registry](configs/model_registry.yaml) lists all 16 models and links each to its [pretraining configuration](configs/pretrain/). The example above uses the local configuration generated during [data preparation](docs/pretraining_data.md).

## Standard Mean Downstream Fine-Tuning

```bash
python scripts/run_finetune_standard_mean.py \
  --config configs/finetune_standard_mean/example_lipophilicity.yaml \
  --pretrained-checkpoint checkpoints/pretrained-checkpoints-v1/01_gin_zero_mean.pt
```

The downstream split and metric implementation is named `standard` throughout code and configs. Protocol provenance is documented separately in [docs/reference_protocol.md](docs/reference_protocol.md).

## Generate All Downstream Configs

```bash
python scripts/generate_finetune_configs.py
```

The Git repository stores only example downstream configs. The generation script creates the full `16 x 6 x 5 = 480` standard balanced-scaffold mean-readout configs on demand.

To run a full 6-dataset, 5-fold suite for a model, iterate over the generated configs matching that model id and pass the corresponding best-validation pretraining checkpoint with `--pretrained-checkpoint`. The configs keep downstream hyperparameters fixed at 25 epochs, batch size 32, learning rate `1e-4`, fold seeds `0..4`, and mean readout.

## Checkpoint Loading

All 16 released checkpoints accept the same `--pretrained-checkpoint` flag. The loader expects checkpoints to contain a `context_encoder_state_dict`. Key compatibility is centralized in `stampgt/training/checkpoint.py`; the migration hook preserves tensor values.

## Docking Workflow

The BACE representative molecule docking workflow is included under [docking](docking). It contains the docking scripts, 2QP8 receptor files, a packaged BACE downstream checkpoint, and Discovery Studio-ready reference PDB/SDF outputs.

```bash
python docking/scripts/verify_representative_checkpoint.py
python docking/scripts/run_bace_representative_docking.py --mode reference
```

Use `--mode vina` in the second command to rerun Meeko/Vina/Open Babel docking in a docking-capable conda environment. See [docking/README.md](docking/README.md) for details.

## Methodological Provenance

STAMP-GT is an independent implementation and extension of hierarchical atom-fragment molecular pretraining ideas. The original fragment-based self-supervised embedding prediction formulation is described in Wu et al. (2026), "Hierarchical Molecular Representation Learning via Fragment-Based Self-Supervised Embedding Prediction", arXiv:2602.20344. See [docs/method_provenance.md](docs/method_provenance.md) for details.

## Reproducibility

- Split protocol: standard-protocol balanced scaffold split.
- Fold seeds: `0, 1, 2, 3, 4`.
- Downstream training: 25 epochs, batch size 32, learning rate `1e-4`.
- Model selection: best downstream validation metric; test metrics are reported only after selection.
- The same downstream protocol applies to all 16 models.
- Downstream config coverage: two repository examples are stored; the full 480-config matrix is generated on demand.

To reproduce a result table, run the relevant pretraining config, select the checkpoint with the lowest pretraining validation loss, run the matching standard mean downstream configs across all six datasets and five folds, then aggregate test metrics only after validation-based model selection.

## Release Tests

```bash
python scripts/run_smoke_tests.py
pytest tests
```
