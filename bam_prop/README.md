# bam-prop: automated property workflows on BAM-torch

`bam-prop` turns a short YAML file into a complete MLIP property calculation: structure building, LAMMPS
molecular dynamics with a BAM-torch model (`pair_style mliap unified` export, or `pair_style bam`), analysis,
quality gates and an HTML/Markdown report. A closed active-learning loop can label uncertain structures with
DFT, fine-tune the model and rerun the property. A lightweight student can be distilled from any teacher with
`bam_torch.distill` for faster production MD.

## Workflows

| `system:` | properties | main steps |
|---|---|---|
| `aluminum` | elastic constants C11/C12/C44 at 0 K and finite T, bulk/shear moduli | build cell → 0 K relax → strain/stress (0 K) → NPT → strain/stress (T) |
| `polymer` | density, bulk modulus, RDF/FFV/Rg, Tg, dynamics (MSD, bond ACF, dihedral rate), elastic | build amorphous cell (SMILES or repeat unit) → 5-stage equilibration → optional property jobs |
| `quinone` | vertical/adiabatic CO2 binding energies of molecular dianions | build complexes per site and orientation → single points / relaxations → bound/desorbed/reaction classification |
| `electrolyte` | ionic conductivity σ(T), activation energy, σ at a report temperature | ordered crystal → auto supercell → 0 K relax → NPT/NVT/production per temperature → MSD → Nernst–Einstein → Arrhenius |

Every step is a job with explicit outputs and gates (`PASS`/`WARN`/`FAIL`); a watcher resubmits, resumes and
regenerates the report. Runs can be stopped and continued (`retry`, `reset`, `skip`).

## Install

```bash
pip install -e bam_prop            # from the BAM-torch checkout; BAM-torch itself must be importable
pip install -e "bam_prop[polymer,test]"   # rdkit for the polymer builder, pytest for the tests
```

LAMMPS with ML-IAP (KOKKOS recommended) and the BAM-torch ML-IAP adapter are needed for MD. Machine settings
(python, LAMMPS binaries, SLURM partitions, DFT codes) live in a site file; `bamprop/data/sites/local.yaml` is
a single-machine template. Models are registered in `bamprop/data/models.yaml` (paths relative to that file).

## Quick start

```bash
bam-prop example electrolyte > my_run.yaml     # aluminum | polymer | quinone | electrolyte
bam-prop validate my_run.yaml
bam-prop check my_run.yaml                     # python, BAM-torch, LAMMPS, model files on this machine
bam-prop run my_run.yaml                       # builds the run directory and starts the watcher
bam-prop status <workdir>
bam-prop report <workdir>                      # report.html + summary.md
```

`executor: slurm | local | dry` selects how jobs are launched (`dry` writes every input without running).

## Closed loop (optional)

Add `targets:` and `loop: {enabled: true}` to a config, or call `bam-prop enable-loop <workdir>` on a finished run.
The loop runs

```
uncertainty (committee / student vs teacher) → decide → sample a DFT-sized pool → select →
approval (bam-prop approve | decline) → DFT labels → merge → multi-head fine-tune → export → rerun
```

- DFT labels: VASP (local, remote over SSH with `slurm`/`pbs`/`sge`/`none` schedulers, checked by `bam-prop check-dft`)
  or gpu4pyscf for molecules. Protocols are in `bamprop/data/dft/*.yaml`; `bam-prop kconv` converges k-points.
- Fine-tuning keeps a replay head on the original training data next to the new target head, with per-head
  reference energies and an early stop on the deployed head's validation loss.
- `bam-prop loop <workdir>` shows the decision, the selection, the cost estimate and the next model.

## Student distillation

```bash
bam-prop distill <workdir>          # teacher-labelled frames of the run (+ rattled / compressed frames),
                                    # trains a student with bam_torch.distill, checks forces vs the teacher
                                    # and LAMMPS vs python, registers it in models.yaml
```

The registered student can be used as the `model:` of any config, or as the fast member of the loop's
uncertainty committee. After every export, `python -m bamprop.mliap_e0 fix --pkl X --pt Y` makes sure the
ML-IAP file carries the per-element reference energies of the checkpoint.

## Layout

```
bamprop/
  cli.py, config.py, workflow.py, executor.py, lammps.py, report.py, registry.py, resmon.py
  systems/     aluminum.py polymer.py quinone.py electrolyte.py   (steps + gates per system)
  builders/    structure builders (fcc/alloy cells, amorphous polymers, quinone complexes, electrolyte supercells)
  analysis/    elastic, polymer density/static/Tg/dynamics/elastic, CO2 binding, ionic conductivity
  loop/        active learning: uncertainty, frame sampling, DFT (VASP / pyscf), multi-head fine-tuning, distillation sets
  templates/   LAMMPS input templates
  data/        models.yaml, sites/, examples/, dft/ (label protocols), train/ (student template)
tests/         pytest suite (no GPU, no LAMMPS needed)
```

## Tests

```bash
PYTHONPATH=bam_prop python -m pytest -q bam_prop/tests
```
