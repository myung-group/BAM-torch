"""Structural sanity of an equilibrated snapshot: interpenetration, bond lengths, chain integrity."""
import numpy as np
from ase.io import read
from ..builders.polymer_graph import molecules, min_distance_check


def check_snapshot(datafile, n_mol_expected=None):
    atoms = read(datafile, format="lammps-data", atom_style="atomic")
    sym = np.array(atoms.get_chemical_symbols())
    N = len(atoms)
    V = atoms.get_volume()
    rho = float(sum(atoms.get_masses()) / V * 1.66054)
    dmin, n_close = min_distance_check(atoms, 0.85)
    nmol, sizes, _ = molecules(atoms)
    out = dict(n_atoms=N, density_gcc=rho, box_A=[float(x) for x in atoms.cell.lengths()],
               min_distance_A=dmin, pairs_below_0p85A=n_close, n_molecules=int(nmol),
               mol_size_min=int(sizes.min()), mol_size_max=int(sizes.max()),
               composition={s: int((sym == s).sum()) for s in sorted(set(sym))})
    if n_mol_expected is not None:
        out["n_molecules_expected"] = int(n_mol_expected)
        out["chains_intact"] = bool(nmol == n_mol_expected)
    return out
