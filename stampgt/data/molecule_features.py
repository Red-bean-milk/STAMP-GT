"""Atom and bond feature encoders for molecular graph construction."""

from __future__ import annotations

from typing import Sequence

import torch
from rdkit import Chem

FRAGMENT_TYPE_TO_ID = {
    "ring": 0,
    "path": 1,
    "articulation": 2,
}

ATOM_SYMBOLS: Sequence[str] = (
    "B",
    "C",
    "N",
    "O",
    "F",
    "Si",
    "P",
    "S",
    "Cl",
    "As",
    "Se",
    "Br",
    "Te",
    "I",
    "At",
)

HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)

CHIRAL_TAGS = (
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
)

FORMAL_CHARGES = (-3, -2, -1, 0, 1, 2, 3)

RADICAL_ELECTRON_COUNTS = (0, 1, 2, 3, 4)

IMPLICIT_VALENCES = (0, 1, 2, 3, 4, 5, 6)

BOND_TYPES = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)

BOND_STEREOS = (
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
)


def _bond_type_count_vector(atom: Chem.Atom) -> list[float]:
    """Bond type count vector."""

    counts = {
        Chem.rdchem.BondType.SINGLE: 0.0,
        Chem.rdchem.BondType.DOUBLE: 0.0,
        Chem.rdchem.BondType.TRIPLE: 0.0,
        Chem.rdchem.BondType.AROMATIC: 0.0,
    }
    for bond in atom.GetBonds():
        bond_type = bond.GetBondType()
        if bond_type in counts:
            counts[bond_type] += 1.0
    return [
        counts[Chem.rdchem.BondType.SINGLE],
        counts[Chem.rdchem.BondType.DOUBLE],
        counts[Chem.rdchem.BondType.TRIPLE],
        counts[Chem.rdchem.BondType.AROMATIC],
    ]


def _bond_stereo_state_vector(atom: Chem.Atom) -> list[float]:
    """Bond stereo state vector."""

    has_cis = 0.0
    has_trans = 0.0
    for bond in atom.GetBonds():
        stereo = bond.GetStereo()
        if stereo == Chem.rdchem.BondStereo.STEREOZ:
            has_cis = 1.0
        elif stereo == Chem.rdchem.BondStereo.STEREOE:
            has_trans = 1.0
    has_none = 1.0 if has_cis == 0.0 and has_trans == 0.0 else 0.0
    return [has_cis, has_trans, has_none]


def _one_hot(value: object, choices: Sequence[object]) -> list[float]:
    """One hot."""

    encoded = [0.0] * (len(choices) + 1)
    try:
        index = choices.index(value)
    except ValueError:
        index = len(choices)
    encoded[index] = 1.0
    return encoded


def atom_to_feature_vector(atom: Chem.Atom) -> torch.Tensor:
    """Atom to feature vector."""

    features: list[float] = []
    features += _one_hot(atom.GetSymbol(), ATOM_SYMBOLS)
    features += _one_hot(atom.GetChiralTag(), CHIRAL_TAGS)
    features += _one_hot(atom.GetFormalCharge(), FORMAL_CHARGES)
    features += _one_hot(atom.GetNumRadicalElectrons(), RADICAL_ELECTRON_COUNTS)
    features += _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
    features += [float(atom.GetIsAromatic())]
    features += [float(atom.IsInRing())]
    features += _one_hot(
        atom.GetValence(Chem.rdchem.ValenceType.IMPLICIT),
        IMPLICIT_VALENCES,
    )
    features += _bond_type_count_vector(atom)
    features += _bond_stereo_state_vector(atom)
    return torch.tensor(features, dtype=torch.float32)


def bond_to_feature_vector(bond: Chem.Bond) -> torch.Tensor:
    """Bond to feature vector."""

    features: list[float] = []
    features += _one_hot(bond.GetBondType(), BOND_TYPES)
    features += _one_hot(bond.GetStereo(), BOND_STEREOS)
    features += [float(bond.GetIsConjugated())]
    features += [float(bond.IsInRing())]
    return torch.tensor(features, dtype=torch.float32)


def fragment_type_to_tensor(fragment_type: str) -> torch.Tensor:
    """Fragment type to tensor."""

    if fragment_type not in FRAGMENT_TYPE_TO_ID:
        raise KeyError(f"Unsupported fragment type: {fragment_type}")
    return torch.tensor(FRAGMENT_TYPE_TO_ID[fragment_type], dtype=torch.long)
