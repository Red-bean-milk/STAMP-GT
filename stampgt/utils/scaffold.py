"""Scaffold split utilities."""

from __future__ import annotations

from collections import defaultdict
from random import Random

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def generate_scaffold(smiles: str) -> str:
    """Generate scaffold."""

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_split_indices(
    smiles_list: list[str],
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
    frac_test: float = 0.1,
    random_seed: int | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Scaffold split indices."""

    if abs(frac_train + frac_valid + frac_test - 1.0) > 1e-6:
        raise ValueError("Scaffold split fractions must sum to 1.0")

    scaffold_to_indices: dict[str, list[int]] = defaultdict(list)
    for index, smiles in enumerate(smiles_list):
        scaffold_to_indices[generate_scaffold(smiles)].append(index)

    if random_seed is None:
        scaffold_groups = sorted(
            scaffold_to_indices.values(),
            key=lambda group: (len(group), min(group)),
            reverse=True,
        )
    else:
        scaffold_groups = [sorted(group) for group in scaffold_to_indices.values()]
        Random(int(random_seed)).shuffle(scaffold_groups)

    train_cutoff = int(frac_train * len(smiles_list))
    valid_cutoff = int((frac_train + frac_valid) * len(smiles_list))

    train_indices: list[int] = []
    valid_indices: list[int] = []
    test_indices: list[int] = []

    for group in scaffold_groups:
        if len(train_indices) + len(group) <= train_cutoff:
            train_indices.extend(group)
        elif len(train_indices) + len(valid_indices) + len(group) <= valid_cutoff:
            valid_indices.extend(group)
        else:
            test_indices.extend(group)

    return train_indices, valid_indices, test_indices


def standard_scaffold_balanced_split_indices(
    smiles_list: list[str],
    sizes: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> tuple[list[int], list[int], list[int], dict[str, object]]:
    """Standard scaffold balanced split indices."""

    if len(sizes) != 3 or abs(sum(sizes) - 1.0) > 1e-6:
        raise ValueError(f"standard split sizes must contain three values summing to 1.0, got {sizes}")

    train_size = float(sizes[0]) * len(smiles_list)
    valid_size = float(sizes[1]) * len(smiles_list)
    test_size = float(sizes[2]) * len(smiles_list)

    scaffold_to_indices: dict[str, set[int]] = defaultdict(set)
    for index, smiles in enumerate(smiles_list):
        scaffold_to_indices[generate_scaffold(smiles)].add(index)

    index_sets = list(scaffold_to_indices.values())
    big_index_sets: list[set[int]] = []
    small_index_sets: list[set[int]] = []
    for index_set in index_sets:
        if len(index_set) > valid_size / 2.0 or len(index_set) > test_size / 2.0:
            big_index_sets.append(index_set)
        else:
            small_index_sets.append(index_set)

    rng = Random(int(seed))
    rng.shuffle(big_index_sets)
    rng.shuffle(small_index_sets)
    ordered_index_sets = big_index_sets + small_index_sets

    train: list[int] = []
    valid: list[int] = []
    test: list[int] = []
    train_scaffold_count = 0
    valid_scaffold_count = 0
    test_scaffold_count = 0
    for index_set in ordered_index_sets:
        if len(train) + len(index_set) <= train_size:
            train += list(index_set)
            train_scaffold_count += 1
        elif len(valid) + len(index_set) <= valid_size:
            valid += list(index_set)
            valid_scaffold_count += 1
        else:
            test += list(index_set)
            test_scaffold_count += 1

    metadata = {
        "split_type": "standard_scaffold_balanced",
        "source_protocol": "tencent-ailab/standard scaffold_split balanced=True",
        "seed": int(seed),
        "sizes": [float(value) for value in sizes],
        "num_samples": int(len(smiles_list)),
        "num_scaffolds": int(len(scaffold_to_indices)),
        "num_big_scaffolds": int(len(big_index_sets)),
        "num_small_scaffolds": int(len(small_index_sets)),
        "train_scaffold_count": int(train_scaffold_count),
        "valid_scaffold_count": int(valid_scaffold_count),
        "test_scaffold_count": int(test_scaffold_count),
    }
    return train, valid, test, metadata
