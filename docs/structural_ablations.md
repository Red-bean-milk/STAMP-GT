# Structural Ablation Release

This release adds three ablations to the original 13-model registry. The original models and their configs remain unchanged. All three checkpoints were selected by minimum pretraining validation loss, and downstream results use the standard balanced scaffold protocol, mean readout, five folds (seeds 0-4), and validation-selected epochs. Test metrics are reported only for the selected epoch.

## Models and checkpoints

The downloadable archive contains only the best-validation context encoders required for downstream fine-tuning. These are fine-tuning initialization weights, not resumable pretraining checkpoints. Checkpoints use the project-native state format and were verified tensor-by-tensor against the corresponding source checkpoints.

| Model | Best pretraining epoch | Validation loss | Checkpoint | SHA-256 |
|---|---:|---:|---|---|
| 14. Structural GT without atom structural encoding + learned token + cross attention | 10 | 2.1049513504981996 | `14_structural_gt_wo_atom_se_learned_cross_epoch010.pt` | `0dbcbfd33bc73bafc3de9d48b64772c905c6b6ca8f090a14524a8d4679c00a4c` |
| 15. Structural GT without fragment structural encoding + learned token + cross attention | 10 | 2.0532176312208175 | `15_structural_gt_wo_fragment_se_learned_cross_epoch010.pt` | `e2663fb98cc728accf12c3584b24a0311c815d259204a44fe531b2605f8395fc` |
| 16. Structural GT + learned token + mean pool | 4 | 1.291806010198593 | `16_structural_gt_learned_pooling_epoch004.pt` | `8781585349979f9e9b8fe9bbdc8f70735c3df2d86fc54dd0c5142c88a00fed55` |

## Five-fold downstream results

Values are test metric mean ± population standard deviation across five folds. RMSE is used for ESOL, FreeSolv, and Lipophilicity; ROC-AUC is used for BACE, BBBP, and Tox21.

| Model | ESOL RMSE | FreeSolv RMSE | BACE ROC-AUC | BBBP ROC-AUC | Lipophilicity RMSE | Tox21 ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 14. Structural GT without atom structural encoding + learned token + cross attention | 1.0244 ± 0.0774 | 2.3425 ± 0.3000 | 0.8182 ± 0.0373 | 0.9133 ± 0.0268 | 0.7171 ± 0.0513 | 0.8011 ± 0.0164 |
| 15. Structural GT without fragment structural encoding + learned token + cross attention | 0.8795 ± 0.1201 | 1.8662 ± 0.3100 | 0.8359 ± 0.0381 | 0.9206 ± 0.0331 | 0.6711 ± 0.0290 | 0.8085 ± 0.0198 |
| 16. Structural GT + learned token + mean pool | 1.0494 ± 0.1521 | 2.6854 ± 0.6967 | 0.8026 ± 0.0519 | 0.9233 ± 0.0220 | 0.7392 ± 0.0276 | 0.7998 ± 0.0200 |

## Download and use

Download `stampgt_structural_ablations_checkpoints.zip` from the GitHub Release tagged `structural-ablations-v1`, then verify and extract it:

```bash
unzip -t stampgt_structural_ablations_checkpoints.zip
unzip stampgt_structural_ablations_checkpoints.zip -d checkpoints/structural_ablations
```

The archive includes `manifest.json` with checkpoint hashes and selected epochs. Pass a checkpoint to the matching generated downstream config:

```bash
python scripts/generate_finetune_configs.py
python scripts/run_finetune_standard_mean.py \\
  --config configs/finetune_standard_mean/structural_gt_wo_atom_se_learned_cross__esol__fold0.yaml \\
  --pretrained-checkpoint checkpoints/structural_ablations/14_structural_gt_wo_atom_se_learned_cross_epoch010.pt
```

## Provenance and reproducibility

The configs in `configs/pretrain/` specify the 5M pretraining setup and `overlap_clique` fragment graph mode. The results above are from the completed five-fold downstream runs. Release smoke/equivalence tests use small subsets and verify implementation consistency; they are not substitutes for the full training results. Original training logs remain in the experiment archive and are not included in this code release.
