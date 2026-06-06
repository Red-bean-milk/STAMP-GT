#!/usr/bin/env python3
"""Generate BACE representative docking files for Discovery Studio."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS


DOCKING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = DOCKING_ROOT / "outputs/bace_representative_docking"

BOX_CENTER = (24.153, 12.739, 22.987)
BOX_SIZE = (24.0, 24.0, 24.0)
BOX_SOURCE = "co-crystal ligand SC7 in the chain-A pocket"

SOURCE_CLEAN_RECEPTOR = DOCKING_ROOT / "receptor/2QP8_receptor_clean.pdb"
SOURCE_CRYSTAL = DOCKING_ROOT / "receptor/2QP8.pdb"
SOURCE_LIGAND_SDF = DOCKING_ROOT / "inputs/bace_representative_molecule.sdf"
SOURCE_ATOM_MAPPING = DOCKING_ROOT / "inputs/bace_representative_atom_mapping.csv"
SOURCE_METADATA = DOCKING_ROOT / "inputs/bace_representative_metadata.json"
REFERENCE_DS_DIR = DOCKING_ROOT / "reference_outputs/discovery_studio"
REFERENCE_POST_DIR = DOCKING_ROOT / "reference_outputs/postprocessing"
VERIFY_SCRIPT = DOCKING_ROOT / "scripts/verify_representative_checkpoint.py"


RECEPTOR_PREP_ADJUSTMENTS = [
    {
        "residue": "ASP A 65",
        "atom": "HN",
        "reason": (
            "Removed to prevent a false Meeko inter-residue bond to SER A 234; "
            "the residue is far outside the chain-A SC7 box center."
        ),
    },
    {
        "residue": "SER A 234",
        "atom": "HG",
        "reason": (
            "Removed to prevent a false Meeko inter-residue bond to ASP A 65; "
            "the residue is far outside the chain-A SC7 box center."
        ),
    },
]


@dataclass
class CommandRecord:
    command: list[str]
    cwd: str
    returncode: int
    stdout_path: str | None = None
    stderr_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": shlex.join(self.command),
            "cwd": self.cwd,
            "returncode": self.returncode,
            "stdout_path": self.stdout_path,
            "stderr_path": self.stderr_path,
        }


COMMANDS: list[CommandRecord] = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["reference", "vina"],
        default="reference",
        help=(
            "reference copies the packaged Discovery Studio-ready reference files "
            "after checkpoint verification; vina reruns Meeko/Vina/OpenBabel."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cpu", help="Device used for checkpoint verification.")
    parser.add_argument("--skip-checkpoint-verification", action="store_true")
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--num-modes", type=int, default=20)
    parser.add_argument("--energy-range", type=int, default=4)
    return parser.parse_args()


def rel(path: Path | str | None, root: Path) -> str | None:
    if path is None:
        return None
    candidate = Path(path)
    try:
        return str(candidate.relative_to(root))
    except ValueError:
        return str(candidate)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cwd.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if stdout_path is not None:
        write_text(stdout_path, proc.stdout)
    if stderr_path is not None:
        write_text(stderr_path, proc.stderr)
    COMMANDS.append(
        CommandRecord(
            command=cmd,
            cwd=str(cwd),
            returncode=proc.returncode,
            stdout_path=rel(stdout_path, DOCKING_ROOT),
            stderr_path=rel(stderr_path, DOCKING_ROOT),
        )
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            "\n".join(
                [
                    f"Command failed with code {proc.returncode}: {shlex.join(cmd)}",
                    "--- stdout ---",
                    proc.stdout[-4000:],
                    "--- stderr ---",
                    proc.stderr[-4000:],
                ]
            )
        )
    return proc


def verify_checkpoint(output_dir: Path, device: str) -> dict[str, Any]:
    report_path = output_dir / "checkpoint_verification.json"
    cmd = [
        sys.executable,
        str(VERIFY_SCRIPT),
        "--device",
        device,
        "--report",
        str(report_path),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    return json.loads(report_path.read_text(encoding="utf-8"))


def materialize_reference_outputs(output_dir: Path) -> dict[str, Any]:
    ds_out = output_dir / "discovery_studio"
    post_out = output_dir / "postprocessing"
    ds_out.mkdir(parents=True, exist_ok=True)
    post_out.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for src in sorted(REFERENCE_DS_DIR.iterdir()):
        if src.is_file():
            dst = ds_out / src.name
            shutil.copy2(src, dst)
            copied[str(dst.relative_to(output_dir))] = sha256_file(dst)
    for src in sorted(REFERENCE_POST_DIR.iterdir()):
        if src.is_file():
            dst = post_out / src.name
            shutil.copy2(src, dst)
            copied[str(dst.relative_to(output_dir))] = sha256_file(dst)
    return copied


def pdb_chain(line: str) -> str:
    return line[21] if len(line) > 21 else ""


def pdb_resname(line: str) -> str:
    return line[17:20].strip()


def pdb_serial(line: str) -> int:
    return int(line[6:11])


def extract_chain_a_receptor(output_dir: Path) -> Path:
    out = output_dir / "input/2QP8_chainA_receptor_clean.pdb"
    atoms: list[str] = []
    removed: list[str] = []
    for line in SOURCE_CLEAN_RECEPTOR.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ATOM") and pdb_chain(line) == "A":
            residue_number = int(line[22:26])
            atom_name = line[12:16].strip()
            if (residue_number == 65 and atom_name == "HN") or (
                residue_number == 234 and atom_name == "HG"
            ):
                removed.append(line.rstrip())
                continue
            atoms.append(line.rstrip())
    if not atoms:
        raise RuntimeError("No chain-A ATOM records were found in 2QP8_receptor_clean.pdb.")
    write_text(out, "\n".join(atoms) + "\nTER\nEND\n")
    write_text(
        output_dir / "input/2QP8_chainA_receptor_clean_preparation_adjustments.txt",
        "Removed distant clashing hydrogens before Meeko receptor preparation:\n"
        + "\n".join(removed)
        + "\n",
    )
    return out


def copy_inputs(output_dir: Path, chain_a: Path) -> dict[str, Path]:
    paths = {
        "ligand": output_dir / "input/bace_representative_molecule.sdf",
        "mapping": output_dir / "input/bace_representative_atom_mapping.csv",
        "metadata": output_dir / "input/bace_representative_metadata.json",
        "ab_context": output_dir / "discovery_studio/2QP8_AB_context.pdb",
        "chain_a_ds": output_dir / "discovery_studio/2QP8_chainA_receptor_clean.pdb",
    }
    shutil.copy2(SOURCE_LIGAND_SDF, paths["ligand"])
    shutil.copy2(SOURCE_ATOM_MAPPING, paths["mapping"])
    shutil.copy2(SOURCE_METADATA, paths["metadata"])
    shutil.copy2(DOCKING_ROOT / "reference_outputs/discovery_studio/2QP8_AB_context.pdb", paths["ab_context"])
    shutil.copy2(chain_a, paths["chain_a_ds"])
    return paths


def extract_sc7_a_native(output_dir: Path) -> Path:
    pdb_out = output_dir / "native_redocking/sc7_A_native.pdb"
    lines = SOURCE_CRYSTAL.read_text(encoding="utf-8", errors="replace").splitlines()
    sc7_lines: list[str] = []
    serials: set[int] = set()
    for line in lines:
        if line.startswith("HETATM") and pdb_resname(line) == "SC7" and pdb_chain(line) == "A":
            sc7_lines.append(line.rstrip())
            serials.add(pdb_serial(line))
    if not sc7_lines:
        raise RuntimeError("No SC7 chain-A HETATM records were found in 2QP8.pdb.")

    conect_lines: list[str] = []
    seen: set[str] = set()
    for line in lines:
        if not line.startswith("CONECT"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        source = int(parts[1])
        if source not in serials:
            continue
        kept = [int(part) for part in parts[2:] if int(part) in serials]
        if not kept:
            continue
        rebuilt = f"CONECT{source:5d}" + "".join(f"{target:5d}" for target in kept)
        if rebuilt not in seen:
            conect_lines.append(rebuilt)
            seen.add(rebuilt)
    write_text(pdb_out, "\n".join(sc7_lines + conect_lines) + "\nEND\n")
    return pdb_out


def convert_native_pdb_to_sdf(native_pdb: Path, output_dir: Path) -> Path:
    native_sdf = output_dir / "native_redocking/sc7_A_native.sdf"
    run_cmd(
        ["obabel", str(native_pdb), "-O", str(native_sdf), "-h"],
        cwd=output_dir,
        stdout_path=output_dir / "native_redocking/obabel_native_sc7_to_sdf.stdout.txt",
        stderr_path=output_dir / "native_redocking/obabel_native_sc7_to_sdf.stderr.txt",
    )
    if not native_sdf.exists() or native_sdf.stat().st_size == 0:
        raise RuntimeError("Open Babel did not create native SC7 SDF.")
    return native_sdf


def get_versions(output_dir: Path) -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.replace("\n", " ")}
    for name, cmd in {"vina": ["vina", "--version"], "openbabel": ["obabel", "-V"]}.items():
        proc = run_cmd(
            cmd,
            cwd=output_dir,
            stdout_path=output_dir / f"{name}_version.stdout.txt",
            stderr_path=output_dir / f"{name}_version.stderr.txt",
        )
        versions[name] = (proc.stdout or proc.stderr).strip()
    import meeko
    import rdkit

    versions["meeko"] = getattr(meeko, "__version__", "unknown")
    versions["rdkit"] = getattr(rdkit, "__version__", "unknown")
    versions["numpy"] = np.__version__
    return versions


def prepare_receptor(chain_a: Path, output_dir: Path) -> dict[str, Path]:
    base = output_dir / "prepared/2QP8_chainA_receptor_clean"
    cmd = [
        "mk_prepare_receptor.py",
        "--read_pdb",
        str(chain_a),
        "-o",
        str(base),
        "-p",
        "-j",
        "-v",
        "--box_center",
        *(f"{value:.3f}" for value in BOX_CENTER),
        "--box_size",
        *(f"{value:.1f}" for value in BOX_SIZE),
    ]
    try:
        run_cmd(
            cmd,
            cwd=output_dir,
            stdout_path=output_dir / "prepared/mk_prepare_receptor.stdout.txt",
            stderr_path=output_dir / "prepared/mk_prepare_receptor.stderr.txt",
        )
    except RuntimeError:
        fallback = cmd.copy()
        read_pdb_index = fallback.index("--read_pdb")
        fallback[read_pdb_index] = "-i"
        run_cmd(
            fallback,
            cwd=output_dir,
            stdout_path=output_dir / "prepared/mk_prepare_receptor_fallback.stdout.txt",
            stderr_path=output_dir / "prepared/mk_prepare_receptor_fallback.stderr.txt",
        )

    outputs = {
        "pdbqt": base.with_suffix(".pdbqt"),
        "json": base.with_suffix(".json"),
        "box": base.with_suffix(".box.txt"),
    }
    for path in outputs.values():
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty receptor preparation output: {path}")
    return outputs


def prepare_ligand(input_sdf: Path, out_pdbqt: Path, log_prefix: Path, output_dir: Path) -> Path:
    run_cmd(
        ["mk_prepare_ligand.py", "-i", str(input_sdf), "-o", str(out_pdbqt), "--add_index_map"],
        cwd=output_dir,
        stdout_path=log_prefix.with_suffix(".stdout.txt"),
        stderr_path=log_prefix.with_suffix(".stderr.txt"),
    )
    if not out_pdbqt.exists() or out_pdbqt.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty ligand PDBQT: {out_pdbqt}")
    return out_pdbqt


def run_vina(
    *,
    receptor_pdbqt: Path,
    ligand_pdbqt: Path,
    box_config: Path,
    out_pdbqt: Path,
    log_path: Path,
    output_dir: Path,
    exhaustiveness: int,
    num_modes: int,
    energy_range: int,
) -> Path:
    run_cmd(
        [
            "vina",
            "--receptor",
            str(receptor_pdbqt),
            "--ligand",
            str(ligand_pdbqt),
            "--config",
            str(box_config),
            "--exhaustiveness",
            str(exhaustiveness),
            "--num_modes",
            str(num_modes),
            "--energy_range",
            str(energy_range),
            "--out",
            str(out_pdbqt),
        ],
        cwd=output_dir,
        stdout_path=log_path,
        stderr_path=log_path.with_suffix(".stderr.txt"),
    )
    if not out_pdbqt.exists() or out_pdbqt.stat().st_size == 0:
        raise RuntimeError(f"Vina did not create output PDBQT: {out_pdbqt}")
    return out_pdbqt


def export_vina_sdf(vina_pdbqt: Path, out_sdf: Path, log_prefix: Path, output_dir: Path) -> Path:
    run_cmd(
        ["mk_export.py", str(vina_pdbqt), "-s", str(out_sdf)],
        cwd=output_dir,
        stdout_path=log_prefix.with_suffix(".stdout.txt"),
        stderr_path=log_prefix.with_suffix(".stderr.txt"),
    )
    if not out_sdf.exists() or out_sdf.stat().st_size == 0:
        raise RuntimeError(f"mk_export.py did not create SDF: {out_sdf}")
    return out_sdf


def load_first_mol(path: Path, remove_hs: bool = False) -> Chem.Mol:
    supplier = Chem.SDMolSupplier(str(path), removeHs=remove_hs, sanitize=False)
    mol = next((item for item in supplier if item is not None), None)
    if mol is None:
        raise RuntimeError(f"Could not read first molecule from {path}")
    return mol


def read_pose_mols(path: Path) -> list[Chem.Mol]:
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
    mols = [mol for mol in supplier if mol is not None]
    if not mols:
        raise RuntimeError(f"No molecules found in {path}")
    return mols


def representative_mapping_rows(mapping_csv: Path) -> list[dict[str, Any]]:
    with mapping_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No rows found in {mapping_csv}")
    for row in rows:
        row["sdf_atom_order"] = int(row["sdf_atom_order"])
        row["atom_map_num"] = int(row["atom_map_num"])
        row["rdkit_atom_index"] = int(row["rdkit_atom_index"]) if row["rdkit_atom_index"] else None
    return sorted(rows, key=lambda row: int(row["sdf_atom_order"]))


def parse_meeko_index_map(pdbqt: Path) -> dict[int, int]:
    index_map: dict[int, int] = {}
    for line in pdbqt.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("REMARK INDEX MAP"):
            continue
        values = [int(value) for value in line.split()[3:]]
        for original_map_num, pdbqt_order in zip(values[0::2], values[1::2]):
            if pdbqt_order in index_map and index_map[pdbqt_order] != original_map_num:
                raise RuntimeError(f"Inconsistent Meeko INDEX MAP for PDBQT atom {pdbqt_order}")
            index_map[pdbqt_order] = original_map_num
    if not index_map:
        raise RuntimeError(f"No Meeko INDEX MAP records found in {pdbqt}")
    return index_map


def validate_original_mapping(sample_sdf: Path, mapping_csv: Path) -> dict[str, Any]:
    mol = load_first_mol(sample_sdf, remove_hs=False)
    map_nums = [atom.GetAtomMapNum() for atom in mol.GetAtoms()]
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    mapping_rows = representative_mapping_rows(mapping_csv)
    expected_maps = list(range(1, mol.GetNumAtoms() + 1))
    csv_maps = [int(row["atom_map_num"]) for row in mapping_rows]
    csv_symbols = [str(row["atom_symbol"]) for row in mapping_rows]
    return {
        "atom_count": mol.GetNumAtoms(),
        "heavy_atom_count": sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() != "H"),
        "sdf_atom_map_nums": map_nums,
        "matches_atom_index_mapping_csv": (
            map_nums == expected_maps and csv_maps == expected_maps and csv_symbols == symbols
        ),
    }


def restore_pose_maps(
    exported_sdf: Path,
    original_sdf: Path,
    docked_pdbqt: Path,
    mapped_all_sdf: Path,
    mapped_top1_sdf: Path,
    mapping_csv: Path,
    check_csv: Path,
) -> dict[str, Any]:
    original = load_first_mol(original_sdf, remove_hs=False)
    rows_by_map = {int(row["atom_map_num"]): row for row in representative_mapping_rows(mapping_csv)}
    original_atoms = [rows_by_map[index] for index in sorted(rows_by_map)]
    pdbqt_order_to_map = parse_meeko_index_map(docked_pdbqt)

    hydrogens_by_parent: dict[int, list[dict[str, Any]]] = {}
    for atom in original.GetAtoms():
        if atom.GetSymbol() != "H":
            continue
        parent = next((neighbor for neighbor in atom.GetNeighbors() if neighbor.GetSymbol() != "H"), None)
        if parent is None:
            continue
        hydrogens_by_parent.setdefault(parent.GetAtomMapNum(), []).append(rows_by_map[atom.GetAtomMapNum()])
    for rows in hydrogens_by_parent.values():
        rows.sort(key=lambda row: int(row["sdf_atom_order"]))

    poses = read_pose_mols(exported_sdf)
    writer_all = Chem.SDWriter(str(mapped_all_sdf))
    writer_top = Chem.SDWriter(str(mapped_top1_sdf))
    check_rows: list[dict[str, Any]] = []
    statuses: list[str] = []

    for pose_id, mol in enumerate(poses, start=1):
        pose = Chem.Mol(mol)
        mapping: list[dict[str, Any] | None] = [None] * pose.GetNumAtoms()
        sources: list[str | None] = [None] * pose.GetNumAtoms()
        used_maps: set[int] = set()

        for idx, atom in enumerate(pose.GetAtoms()):
            map_num = atom.GetAtomMapNum()
            if map_num <= 0 and (idx + 1) in pdbqt_order_to_map:
                map_num = pdbqt_order_to_map[idx + 1]
            row = rows_by_map.get(map_num)
            if row is None or row["atom_symbol"] != atom.GetSymbol():
                continue
            mapping[idx] = row
            sources[idx] = "exported_sdf_atom_map" if atom.GetAtomMapNum() > 0 else "meeko_index_map"
            used_maps.add(int(row["atom_map_num"]))

        used_h_by_parent: dict[int, int] = {}
        for idx, atom in enumerate(pose.GetAtoms()):
            if mapping[idx] is not None or atom.GetSymbol() != "H":
                continue
            parent = next((neighbor for neighbor in atom.GetNeighbors() if neighbor.GetSymbol() != "H"), None)
            if parent is None:
                continue
            parent_row = mapping[parent.GetIdx()]
            if parent_row is None:
                continue
            parent_map = int(parent_row["atom_map_num"])
            candidates = [
                row for row in hydrogens_by_parent.get(parent_map, []) if row["atom_map_num"] not in used_maps
            ]
            if not candidates:
                continue
            offset = used_h_by_parent.get(parent_map, 0)
            row = candidates[min(offset, len(candidates) - 1)]
            mapping[idx] = row
            sources[idx] = "hydrogen_parent_assignment"
            used_h_by_parent[parent_map] = offset + 1
            used_maps.add(int(row["atom_map_num"]))

        unused = [row for row in original_atoms if int(row["atom_map_num"]) not in used_maps]
        for idx, atom in enumerate(pose.GetAtoms()):
            if mapping[idx] is not None:
                continue
            match_idx = next((i for i, row in enumerate(unused) if row["atom_symbol"] == atom.GetSymbol()), None)
            if match_idx is None:
                mapping[idx] = {
                    "rdkit_atom_index": None,
                    "atom_symbol": atom.GetSymbol(),
                    "atom_map_num": 0,
                    "sdf_atom_order": None,
                }
                sources[idx] = "unmapped"
            else:
                row = unused.pop(match_idx)
                mapping[idx] = row
                sources[idx] = "symbol_sequence_fallback"
                used_maps.add(int(row["atom_map_num"]))

        source_set = sorted({source or "unmapped" for source in sources})
        if "unmapped" in source_set:
            status = "mapping_incomplete"
        elif "symbol_sequence_fallback" in source_set:
            status = "restored_with_symbol_sequence_fallback"
        else:
            status = "restored_by_sdf_maps_meeko_index_and_h_parent"

        for atom, row in zip(pose.GetAtoms(), mapping):
            assert row is not None
            atom.SetAtomMapNum(int(row["atom_map_num"] or 0))
        pose.SetProp("mapping_status", status)
        pose.SetProp("mapping_reference", "bace_representative_atom_mapping.csv")
        writer_all.write(pose)
        if pose_id == 1:
            writer_top.write(pose)
        statuses.append(status)

        for sdf_order, (atom, row, source) in enumerate(zip(pose.GetAtoms(), mapping, sources)):
            assert row is not None
            check_rows.append(
                {
                    "pose_id": pose_id,
                    "sdf_atom_order": sdf_order,
                    "atom_symbol": atom.GetSymbol(),
                    "atom_map_num": int(atom.GetAtomMapNum()),
                    "rdkit_atom_index": row["rdkit_atom_index"],
                    "mapping_status": status,
                    "mapping_source": source,
                }
            )

    writer_all.close()
    writer_top.close()
    with check_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(check_rows[0]))
        writer.writeheader()
        writer.writerows(check_rows)
    return {
        "pose_count": len(poses),
        "mapping_statuses": sorted(set(statuses)),
        "all_exported_atoms_mapped": all(row["atom_map_num"] for row in check_rows),
        "exported_atom_count_top1": poses[0].GetNumAtoms(),
    }


def parse_vina_results(pdbqt: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for line in pdbqt.read_text(encoding="utf-8", errors="replace").splitlines():
        if "VINA RESULT:" not in line:
            continue
        parts = line.replace("REMARK", "").replace("VINA RESULT:", "").split()
        if len(parts) >= 3:
            rows.append(
                {
                    "affinity_kcal_mol": float(parts[0]),
                    "rmsd_lb": float(parts[1]),
                    "rmsd_ub": float(parts[2]),
                }
            )
    return rows


def mol_centroid(mol: Chem.Mol) -> tuple[float, float, float]:
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
    centroid = coords.mean(axis=0)
    return float(centroid[0]), float(centroid[1]), float(centroid[2])


def distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3))))


def kabsch_rmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    a = coords_a - coords_a.mean(axis=0)
    b = coords_b - coords_b.mean(axis=0)
    cov = a.T @ b
    v, _, wt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(v @ wt))
    u = v @ np.diag([1.0, 1.0, d]) @ wt
    aligned = a @ u
    return float(np.sqrt(np.mean(np.sum((aligned - b) ** 2, axis=1))))


def initialize_rdkit_graph(mol: Chem.Mol) -> Chem.Mol:
    mol.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    try:
        Chem.FastFindRings(mol)
    except Exception:
        Chem.GetSymmSSSR(mol)
    return mol


def native_heavy_rmsd(native_reference_sdf: Path, redocked_sdf: Path) -> dict[str, Any]:
    try:
        ref = initialize_rdkit_graph(load_first_mol(native_reference_sdf, remove_hs=False))
        pose = initialize_rdkit_graph(load_first_mol(redocked_sdf, remove_hs=False))
        ref_no_h = initialize_rdkit_graph(Chem.RemoveHs(ref, sanitize=False))
        pose_no_h = initialize_rdkit_graph(Chem.RemoveHs(pose, sanitize=False))
        if ref_no_h.GetNumAtoms() != pose_no_h.GetNumAtoms():
            return {
                "computed": False,
                "reason": f"heavy atom count mismatch: native={ref_no_h.GetNumAtoms()} redocked={pose_no_h.GetNumAtoms()}",
            }

        ref_symbols = [atom.GetSymbol() for atom in ref_no_h.GetAtoms()]
        pose_symbols = [atom.GetSymbol() for atom in pose_no_h.GetAtoms()]
        if ref_symbols == pose_symbols:
            ref_match = tuple(range(ref_no_h.GetNumAtoms()))
            pose_match = tuple(range(pose_no_h.GetNumAtoms()))
            method = "heavy_atom_order"
        else:
            mcs = rdFMCS.FindMCS(
                [ref_no_h, pose_no_h],
                timeout=20,
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                matchValences=False,
            )
            if mcs.numAtoms != ref_no_h.GetNumAtoms():
                return {
                    "computed": False,
                    "reason": f"MCS covered {mcs.numAtoms}/{ref_no_h.GetNumAtoms()} heavy atoms",
                }
            pattern = Chem.MolFromSmarts(mcs.smartsString)
            if pattern is None:
                return {"computed": False, "reason": "MCS SMARTS could not be parsed"}
            ref_match = ref_no_h.GetSubstructMatch(pattern)
            pose_match = pose_no_h.GetSubstructMatch(pattern)
            method = "rdkit_mcs_heavy_atom_match"

        ref_conf = ref_no_h.GetConformer()
        pose_conf = pose_no_h.GetConformer()
        ref_coords = np.array([list(ref_conf.GetAtomPosition(i)) for i in ref_match], dtype=float)
        pose_coords = np.array([list(pose_conf.GetAtomPosition(i)) for i in pose_match], dtype=float)
        return {
            "computed": True,
            "heavy_atom_rmsd": kabsch_rmsd(ref_coords, pose_coords),
            "method": method,
            "matched_heavy_atoms": len(ref_match),
        }
    except Exception as exc:
        return {"computed": False, "reason": str(exc)}


def pdb_atom_name(symbol: str, atom_map_num: int, fallback_idx: int) -> str:
    label = f"{symbol}{atom_map_num or fallback_idx}"
    return label[:4].rjust(4)


def ligand_pdb_lines_from_mol(mol: Chem.Mol, start_serial: int, chain: str = "X") -> tuple[list[str], list[str]]:
    conf = mol.GetConformer()
    lines: list[str] = []
    serial_by_atom: dict[int, int] = {}
    for atom_index, atom in enumerate(mol.GetAtoms(), start=0):
        serial = start_serial + atom_index
        serial_by_atom[atom_index] = serial
        pos = conf.GetAtomPosition(atom_index)
        symbol = atom.GetSymbol()
        atom_name = pdb_atom_name(symbol, atom.GetAtomMapNum(), atom_index + 1)
        lines.append(
            f"HETATM{serial:5d} {atom_name} LIG {chain}{901:4d}    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
            f"{1.00:6.2f}{0.00:6.2f}          {symbol:>2s}"
        )
    conect = []
    for bond in mol.GetBonds():
        source = serial_by_atom[bond.GetBeginAtomIdx()]
        target = serial_by_atom[bond.GetEndAtomIdx()]
        conect.append(f"CONECT{source:5d}{target:5d}")
    return lines, conect


def receptor_atom_lines(path: Path) -> list[str]:
    return [
        line.rstrip()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.startswith("ATOM")
    ]


def max_pdb_serial(lines: list[str]) -> int:
    serials: list[int] = []
    for line in lines:
        try:
            serials.append(int(line[6:11]))
        except ValueError:
            pass
    return max(serials) if serials else 0


def write_merged_complex(receptor_pdb: Path, ligand_sdf: Path, out_pdb: Path) -> None:
    receptor_lines = receptor_atom_lines(receptor_pdb)
    mol = load_first_mol(ligand_sdf, remove_hs=False)
    ligand_lines, conect = ligand_pdb_lines_from_mol(mol, max_pdb_serial(receptor_lines) + 1)
    text = [
        "REMARK Vina chain-A docking merged complex",
        "REMARK Ligand atom names encode atom-map numbers where possible.",
        *receptor_lines,
        "TER",
        *ligand_lines,
        *conect,
        "END",
    ]
    write_text(out_pdb, "\n".join(text) + "\n")


def summarize_poses(run_name: str, pdbqt: Path, sdf: Path) -> list[dict[str, Any]]:
    vina_rows = parse_vina_results(pdbqt)
    mols = read_pose_mols(sdf)
    rows: list[dict[str, Any]] = []
    for pose_id, mol in enumerate(mols, start=1):
        centroid = mol_centroid(mol)
        dist = distance(centroid, BOX_CENTER)
        vina = vina_rows[pose_id - 1] if pose_id - 1 < len(vina_rows) else {}
        rows.append(
            {
                "run_name": run_name,
                "pose_id": pose_id,
                "affinity_kcal_mol": vina.get("affinity_kcal_mol"),
                "rmsd_lb": vina.get("rmsd_lb"),
                "rmsd_ub": vina.get("rmsd_ub"),
                "centroid_x": centroid[0],
                "centroid_y": centroid[1],
                "centroid_z": centroid[2],
                "distance_to_box_center": dist,
                "in_chain_a_pocket": dist <= max(BOX_SIZE) / 2.0,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_templates(output_dir: Path) -> None:
    interaction_columns = [
        "ligand_atom_label",
        "atom_map_num",
        "rdkit_atom_index",
        "ligand_sdf_atom_order",
        "protein_chain",
        "protein_residue_name",
        "protein_residue_number",
        "protein_atom_name",
        "interaction_type",
        "distance_angstrom",
        "notes",
    ]
    overlap_columns = [
        "rdkit_atom_index",
        "atom_map_num",
        "atom_symbol",
        "model_signal_source",
        "model_signal_value",
        "docking_interaction_observed",
        "interaction_type",
        "overlap_category",
        "notes",
    ]
    write_csv(output_dir / "postprocessing/docking_interaction_atoms_template.csv", [])
    (output_dir / "postprocessing/docking_interaction_atoms_template.csv").write_text(
        ",".join(interaction_columns) + "\n",
        encoding="utf-8",
    )
    write_csv(output_dir / "postprocessing/overlap_analysis_template.csv", [])
    (output_dir / "postprocessing/overlap_analysis_template.csv").write_text(
        ",".join(overlap_columns) + "\n",
        encoding="utf-8",
    )


def write_manifest(
    *,
    output_dir: Path,
    mode: str,
    verification: dict[str, Any] | None,
    versions: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(output_dir))] = {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "checkpoint_verification": verification,
        "box": {
            "center": BOX_CENTER,
            "size_angstrom": BOX_SIZE,
            "center_source": BOX_SOURCE,
        },
        "receptor_preparation_adjustments": RECEPTOR_PREP_ADJUSTMENTS,
        "environment": {
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "unknown"),
            "python_executable": sys.executable,
            "versions": versions or {},
        },
        "commands": [record.to_dict() for record in COMMANDS],
        "files": files,
        "extra": extra or {},
    }
    write_text(output_dir / "generation_manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def run_reference_mode(args: argparse.Namespace, verification: dict[str, Any] | None) -> None:
    copied = materialize_reference_outputs(args.output_dir)
    write_manifest(
        output_dir=args.output_dir,
        mode="reference",
        verification=verification,
        extra={"materialized_reference_files": copied},
    )
    print(f"Discovery Studio-ready reference files written to {args.output_dir / 'discovery_studio'}")


def run_vina_mode(args: argparse.Namespace, verification: dict[str, Any] | None) -> None:
    output_dir = args.output_dir
    for subdir in [
        "input",
        "prepared",
        "native_redocking",
        "results",
        "discovery_studio",
        "postprocessing",
    ]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    versions = get_versions(output_dir)
    chain_a = extract_chain_a_receptor(output_dir)
    copied = copy_inputs(output_dir, chain_a)
    native_pdb = extract_sc7_a_native(output_dir)
    native_sdf = convert_native_pdb_to_sdf(native_pdb, output_dir)
    precheck = validate_original_mapping(copied["ligand"], copied["mapping"])
    receptor_outputs = prepare_receptor(chain_a, output_dir)

    representative_pdbqt = prepare_ligand(
        copied["ligand"],
        output_dir / "prepared/bace_representative_molecule.pdbqt",
        output_dir / "prepared/mk_prepare_ligand_representative",
        output_dir,
    )
    native_pdbqt = prepare_ligand(
        native_sdf,
        output_dir / "native_redocking/sc7_A_native.pdbqt",
        output_dir / "native_redocking/mk_prepare_ligand_sc7_A",
        output_dir,
    )

    native_out = run_vina(
        receptor_pdbqt=receptor_outputs["pdbqt"],
        ligand_pdbqt=native_pdbqt,
        box_config=receptor_outputs["box"],
        out_pdbqt=output_dir / "native_redocking/sc7_A_redock_vina_out.pdbqt",
        log_path=output_dir / "native_redocking/vina_native_redocking.log",
        output_dir=output_dir,
        exhaustiveness=args.exhaustiveness,
        num_modes=args.num_modes,
        energy_range=args.energy_range,
    )
    native_exported_sdf = export_vina_sdf(
        native_out,
        output_dir / "native_redocking/sc7_A_redock_vina_out.sdf",
        output_dir / "native_redocking/mk_export_native_sc7",
        output_dir,
    )

    representative_out = run_vina(
        receptor_pdbqt=receptor_outputs["pdbqt"],
        ligand_pdbqt=representative_pdbqt,
        box_config=receptor_outputs["box"],
        out_pdbqt=output_dir / "results/bace_representative_2QP8_A_vina_out.pdbqt",
        log_path=output_dir / "results/vina_bace_representative.log",
        output_dir=output_dir,
        exhaustiveness=args.exhaustiveness,
        num_modes=args.num_modes,
        energy_range=args.energy_range,
    )
    representative_exported_sdf = export_vina_sdf(
        representative_out,
        output_dir / "results/bace_representative_2QP8_A_vina_out.sdf",
        output_dir / "results/mk_export_bace_representative",
        output_dir,
    )

    mapping_restore = restore_pose_maps(
        representative_exported_sdf,
        copied["ligand"],
        representative_out,
        output_dir / "results/bace_representative_2QP8_A_vina_out_mapped.sdf",
        output_dir / "discovery_studio/bace_representative_2QP8_chainA_top1_mapped.sdf",
        copied["mapping"],
        output_dir / "postprocessing/pose_atom_mapping_check.csv",
    )

    top1_sdf = output_dir / "discovery_studio/bace_representative_2QP8_chainA_top1_mapped.sdf"
    write_merged_complex(
        chain_a,
        top1_sdf,
        output_dir / "discovery_studio/bace_representative_2QP8_chainA_complex.pdb",
    )
    write_merged_complex(
        copied["ab_context"],
        top1_sdf,
        output_dir / "discovery_studio/bace_representative_2QP8_AB_context_complex.pdb",
    )
    write_templates(output_dir)

    pose_rows = []
    pose_rows.extend(summarize_poses("native_sc7_redocking", native_out, native_exported_sdf))
    pose_rows.extend(
        summarize_poses(
            "bace_representative",
            representative_out,
            output_dir / "results/bace_representative_2QP8_A_vina_out_mapped.sdf",
        )
    )
    write_csv(output_dir / "postprocessing/docking_pose_summary.csv", pose_rows)
    native_rmsd = native_heavy_rmsd(native_sdf, native_exported_sdf)
    write_manifest(
        output_dir=output_dir,
        mode="vina",
        verification=verification,
        versions=versions,
        extra={
            "original_mapping_precheck": precheck,
            "pose_mapping_restore": mapping_restore,
            "native_redocking_rmsd": native_rmsd,
        },
    )
    print(f"Vina docking files written to {output_dir}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    verification = None
    if not args.skip_checkpoint_verification:
        verification = verify_checkpoint(args.output_dir, args.device)
    if args.mode == "reference":
        run_reference_mode(args, verification)
    else:
        run_vina_mode(args, verification)


if __name__ == "__main__":
    main()
