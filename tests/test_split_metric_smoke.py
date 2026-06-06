import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math

import torch
from sklearn.metrics import mean_squared_error, roc_auc_score

from stampgt.training.finetune import compute_standard_multitask_auc, compute_standard_regression_metrics
from stampgt.utils.scaffold import standard_scaffold_balanced_split_indices


def test_standard_split_uses_five_fold_seeds():
    smiles = ["CCO", "CCN", "CCC", "CCCC", "c1ccccc1", "CC(=O)O", "CCCl", "CCBr", "C1CCCCC1", "CCOC"]
    splits = [standard_scaffold_balanced_split_indices(smiles, seed=i)[:3] for i in range(5)]
    assert len(splits) == 5
    for train, valid, test in splits:
        assert set(train).isdisjoint(valid)
        assert set(train).isdisjoint(test)
        assert set(valid).isdisjoint(test)


def test_standard_regression_metric_matches_sklearn():
    targets = torch.tensor([[1.0], [2.0], [float("nan")], [4.0]])
    predictions = torch.tensor([[1.2], [1.9], [3.0], [3.8]])
    metric = compute_standard_regression_metrics(targets, predictions)
    expected = mean_squared_error([1.0, 2.0, 4.0], [1.2, 1.9, 3.8]) ** 0.5
    assert abs(metric["rmse"] - expected) < 1e-6


def test_standard_auc_uses_sigmoid_and_nanmean():
    targets = torch.tensor([[0.0, 1.0], [1.0, float("nan")], [0.0, 0.0], [1.0, 1.0]])
    logits = torch.tensor([[-1.0, 1.0], [1.0, 0.0], [-0.5, -1.0], [0.5, 2.0]])
    metrics = compute_standard_multitask_auc(targets, logits)
    probs = torch.sigmoid(logits).numpy()
    expected0 = roc_auc_score([0, 1, 0, 1], probs[:, 0])
    expected1 = roc_auc_score([1, 0, 1], [probs[0, 1], probs[2, 1], probs[3, 1]])
    assert abs(metrics["auc"] - ((expected0 + expected1) / 2.0)) < 1e-6


if __name__ == "__main__":
    test_standard_split_uses_five_fold_seeds()
    test_standard_regression_metric_matches_sklearn()
    test_standard_auc_uses_sigmoid_and_nanmean()
    print("test_split_metric_smoke_passed")
