"""Helpers to render LAMMPS inputs and job scripts for either backend."""
import os
from pathlib import Path
from .registry import lammps_backend, env_block


def potential_block(model):
    sp = " ".join(model["species"])
    if model["backend"] == "pair_bam":
        return (f"pair_style      bam cutoff {model['cutoff']}\n"
                f"pair_coeff      * * {model['path']} {sp}\n"
                f"neighbor        1.0 bin\n"
                f"neigh_modify    every 1 delay 0 check yes")
    # ML-IAP unified (KOKKOS)
    return (f"pair_style      mliap unified {model['path']} 0\n"
            f"pair_coeff      * * {sp}")


def header_block(model):
    """units/atom_style lines that differ per backend."""
    lines = ["units           metal", "boundary        p p p", "atom_style      atomic",
             "atom_modify     map yes", "box tilt large"]
    if model["backend"] == "mliap":
        lines.insert(1, "newton          on")
    return "\n".join(lines)


def mass_lines(species):
    from ase.data import atomic_masses, atomic_numbers
    return "\n".join(f"mass {i+1} {atomic_masses[atomic_numbers[s]]:.4f}" for i, s in enumerate(species))


def lmp_command(site, model, infile, logfile, variables=None):
    lm = lammps_backend(site, model["backend"])
    var = " ".join(f"-var {k} {v}" for k, v in (variables or {}).items())
    return f"{lm['bin']} {lm['args']} -in {infile} -log {logfile} {var}".strip()


def job_script(site, model, jobname, workdir, body, walltime_h=24, executor="slurm", cpus=None, mem=None, gres=None):
    """Render a bash job script (SLURM header if executor=='slurm')."""
    lm = lammps_backend(site, model["backend"])
    sl = site["slurm"]
    lines = ["#!/bin/bash"]
    if executor in ("slurm", "dry"):
        lines += [f"#SBATCH --job-name={jobname}", "#SBATCH --nodes=1 --ntasks=1",
                  f"#SBATCH --cpus-per-task={cpus or sl.get('cpus', 8)}",
                  f"#SBATCH --gres={gres or sl.get('gres', 'gpu:1')}",
                  f"#SBATCH --time={int(walltime_h)}:00:00",
                  "#SBATCH --output=slurm_%x_%j.log"]
        if sl.get("partition"):
            lines.append(f"#SBATCH --partition={sl['partition']}")
        if mem or sl.get("mem"):
            lines.append(f"#SBATCH --mem={mem or sl['mem']}")
        lines += [f"#SBATCH {x}" for x in sl.get("extra", [])]
    from .registry import monitored
    lines += ["set -o pipefail", f'cd "{workdir}"', env_block(site, lm), "echo \"[bamprop] start $(date)\"",
              monitored(body + "\necho \"[bamprop] end $(date)\"", site.get("python", "python3"))]
    return "\n".join(lines) + "\n"


def write_data(atoms, path, species):
    """Write LAMMPS data with fixed type order = model species (always triclinic so tilt ops work)."""
    from ase.io import write
    import inspect
    from ase.io.lammpsdata import write_lammps_data
    kw = dict(specorder=list(species), masses=True)
    if "force_skew" in inspect.signature(write_lammps_data).parameters:
        kw["force_skew"] = True
    if "atom_style" in inspect.signature(write_lammps_data).parameters:
        kw["atom_style"] = "atomic"
    write(str(path), atoms, format="lammps-data", **kw)
