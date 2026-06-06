import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stampgt.data import MoleculeGraphDataset, collate_graphs
from stampgt.models import HierarchicalMolecularEncoder, MaskedHierarchicalPretrainer, MolecularPropertyPredictor
from stampgt.training import run_finetuning, run_pretraining
from stampgt.utils import load_config, set_global_seed


def test_public_imports():
    assert MoleculeGraphDataset is not None
    assert collate_graphs is not None
    assert HierarchicalMolecularEncoder is not None
    assert MaskedHierarchicalPretrainer is not None
    assert MolecularPropertyPredictor is not None
    assert run_finetuning is not None
    assert run_pretraining is not None
    assert load_config is not None
    assert set_global_seed is not None


if __name__ == "__main__":
    test_public_imports()
    print("test_imports_passed")
