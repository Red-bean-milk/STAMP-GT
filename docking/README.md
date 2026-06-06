# BACE Representative Molecule Docking

This directory contains the docking workflow used for the BACE representative
test-set molecule shown in the release examples. It is intentionally separated
from the main training code because it depends on docking-specific tools such
as Meeko, AutoDock Vina, and Open Babel.

## Contents

- `checkpoints/bace_representative_structural_gt_downstream_best.pt`: packaged
  BACE downstream checkpoint used to verify the representative molecule.
- `receptor/2QP8.pdb`: source 2QP8 crystal structure used to extract the native
  SC7 ligand for docking-box sanity checks.
- `receptor/2QP8_receptor_clean.pdb`: cleaned receptor PDB used to extract the
  chain-A receptor.
- `inputs/bace_representative_molecule.sdf`: 3D ligand SDF with atom-map numbers.
- `inputs/bace_representative_atom_mapping.csv`: atom-map table for the ligand.
- `reference_outputs/discovery_studio/`: ready-to-open reference PDB/SDF files.
- `scripts/verify_representative_checkpoint.py`: verifies that the packaged
  checkpoint predicts the representative BACE molecule as expected.
- `scripts/run_bace_representative_docking.py`: materializes the reference
  visualization files or reruns the full docking workflow.

## Environment

Use the dedicated docking conda environment if available. A typical setup is:

```bash
conda install -c conda-forge rdkit openbabel meeko vina
pip install -r docking/requirements.txt
```

The checkpoint verification step also requires PyTorch and the local STAMP-GT
package from this repository.

## Verify The Checkpoint

From the repository root:

```bash
python docking/scripts/verify_representative_checkpoint.py
```

The script loads the packaged checkpoint, builds the BACE downstream model, and
checks that the representative BACE test molecule has the expected logit and
probability. The report is written to `docking/outputs/checkpoint_verification.json`.

## Recreate Discovery Studio Files

For bitwise reproduction of the packaged visualization files:

```bash
python docking/scripts/run_bace_representative_docking.py --mode reference
```

This mode first verifies the checkpoint, then copies the packaged reference
files into `docking/outputs/bace_representative_docking/discovery_studio/`.
The generated PDB files can be opened directly in Discovery Studio:

- `bace_representative_2QP8_chainA_complex.pdb`
- `bace_representative_2QP8_AB_context_complex.pdb`

## Rerun Docking

To rerun Meeko receptor/ligand preparation, native SC7 redocking, ligand docking,
SDF export, atom-map restoration, and merged-complex PDB generation:

```bash
python docking/scripts/run_bace_representative_docking.py --mode vina
```

This mode writes all intermediate files under `docking/outputs/`. With the same
toolchain versions and command-line parameters, it reproduces the docking setup
used for the packaged reference outputs. Small numerical or pose-order changes
can occur across Vina/Open Babel/Meeko versions.

## Representative Molecule Naming

The released workflow describes the ligand as a BACE representative test-set
molecule, and file names follow that public description.
