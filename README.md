# STAMP-GT

STAMP-GT is an open, reproducible implementation of a hierarchical atom-fragment molecular pretraining framework with GIN, Graph Transformer, structural degree/SPD encodings, masked representation prediction, and standard-protocol downstream evaluation.

## Installation

```bash
conda create -n stampgt python=3.10 -y
conda activate stampgt
pip install -r requirements.txt
pip install -e .
```

The six downstream MoleculeNet-style datasets used by the released experiments are included under `data/moleculenet/`. Large pretraining LMDB files, graph caches, checkpoints, and result archives are intentionally not bundled.

For downstream reproduction, no additional data preparation is required beyond keeping the included files in place. For large-scale pretraining, download the released 5M LMDB and historical split manifest, then build the required graph cache. See [docs/pretraining_data.md](docs/pretraining_data.md) for download, checksum, cache preparation, and training commands.

Graph cache support is implemented in `stampgt/data/graph_cache.py`. The released large-scale pretraining configs use a graph cache; follow the preparation steps in [docs/pretraining_data.md](docs/pretraining_data.md) to build it from the LMDB and historical split manifest.

## Smoke Test

```bash
python scripts/run_smoke_tests.py
```

## Pretraining

```bash
python scripts/run_pretrain.py --config configs/pretrain/structural_gt_learned_cross.yaml
```

The formal pretraining configs are stored in `configs/pretrain/` and indexed by `configs/model_registry.yaml`. The registry includes the original 13 models and three structural/interaction ablations.

Details, five-fold results, and checkpoint download instructions for the three added ablations are in [docs/structural_ablations.md](docs/structural_ablations.md).

## Standard Mean Downstream Fine-Tuning

```bash
python scripts/run_finetune_standard_mean.py \
  --config configs/finetune_standard_mean/example_lipophilicity.yaml \
  --pretrained-checkpoint /path/to/checkpoint.pt
```

The downstream split and metric implementation is named `standard` throughout code and configs. Protocol provenance is documented separately in [docs/reference_protocol.md](docs/reference_protocol.md).

## Generate All Downstream Configs

```bash
python scripts/generate_finetune_configs.py
```

The release stores only example downstream configs. The generation script creates the full `16 x 6 x 5 = 480` standard balanced-scaffold mean-readout configs on demand.

To run a full 6-dataset, 5-fold suite for a model, iterate over the generated configs matching that model id and pass the corresponding best-validation pretraining checkpoint with `--pretrained-checkpoint`. The configs keep downstream hyperparameters fixed at 25 epochs, batch size 32, learning rate `1e-4`, fold seeds `0..4`, and mean readout.

## Checkpoint Loading

Downstream configs accept `--pretrained-checkpoint /path/to/checkpoint.pt`. The loader expects checkpoints to contain a `context_encoder_state_dict`. Key compatibility is centralized in `stampgt/training/checkpoint.py`; the migration hook preserves tensor values.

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
- Formal model coverage: 16 models in `configs/model_registry.yaml`, including three ablations of the full structural Graph Transformer.
- Downstream config coverage: two release examples are stored; the full 480-config matrix is generated on demand.

To reproduce a result table, run the relevant pretraining config, select the checkpoint with the lowest pretraining validation loss, run the matching standard mean downstream configs across all six datasets and five folds, then aggregate test metrics only after validation-based model selection.

## Release Tests

```bash
python scripts/run_smoke_tests.py
pytest tests
```

These tests are self-contained and do not require access to the original development project.
