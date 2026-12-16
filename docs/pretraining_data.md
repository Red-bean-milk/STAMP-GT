# Pretraining Data

## Dataset and split

The released pretraining source is the 5,000,000 molecule subset
`pretraining_main_5m_hac_le_36.lmdb` (heavy atom count at most 36). Its
scaffold split uses seed 42 and a 1% validation fraction: 4,950,000 training
records and 50,000 validation records.

Download the data archive and the exact split manifest from the GitHub Release
`pretraining-data-v1`. The manifest records the indices used by the completed
experiments, so use it to reproduce their split rather than regenerating it.

```bash
mkdir -p data
gh release download pretraining-data-v1 \
  --repo Red-bean-milk/STAMP-GT \
  --dir data
(cd data && sha256sum -c SHA256SUMS)
```

The repository is currently private. GitHub CLI must be authenticated and the
account must have repository access to download release assets.

## Prepare the graph cache

The graph-cache preparation command extracts the selected LMDB from the
archive into the configured staging directory and builds the graph cache.
Build the cache from the released split manifest:

```bash
python scripts/prepare_pretraining_graph_cache.py \
  --config configs/pretrain/structural_gt_learned_cross.yaml \
  --source-path data/pretraining_lmdb_5m_hac_le_36.tar.gz \
  --manifest-path data/pretraining_main_5m_hac_le_36_scaffold_seed42_val001.json \
  --cache-root outputs/graph_cache \
  --extract-root outputs/pretraining_staging \
  --output-config outputs/pretrain_structural_gt_learned_cross.local.yaml
```

The command builds the graph cache and writes the resolved cache and data
paths into a separate local config, leaving the tracked config unchanged. It may take substantial time and disk space
for all five million records. Run it once, then start training:

```bash
python scripts/run_pretrain.py \
  --config outputs/pretrain_structural_gt_learned_cross.local.yaml
```

## Published files

The release includes:

- `pretraining_lmdb_5m_hac_le_36.tar.gz`: only the selected 5M LMDB.
- `pretraining_main_5m_hac_le_36_scaffold_seed42_val001.json`: exact historical scaffold split.
- `SHA256SUMS`: checksums for both assets.
