"""Crystal cell construction for the aluminum pipeline."""
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import read


def build_structure(st, species):
    """st = config['structure']; returns ASE Atoms with symbols limited to `species`."""
    t = st["type"]
    if t == "fcc":
        atoms = bulk(st["element"], "fcc", a=float(st["a"]), cubic=True) * tuple(int(x) for x in st["supercell"])
    elif t == "file":
        p = st["path"]
        if p.endswith(".data") or p.endswith(".lmp"):
            atoms = read(p, format="lammps-data", atom_style="atomic", Z_of_type={i + 1: _Z(s) for i, s in enumerate(st.get("species", species))})
        else:
            atoms = read(p)
        if st.get("supercell"):
            atoms = atoms * tuple(int(x) for x in st["supercell"])
    else:
        raise ValueError(t)
    atoms.set_pbc(True)
    sub = st.get("substitute")
    if sub:
        atoms = substitute(atoms, sub, seed=st.get("substitute_seed", 1))
    bad = sorted(set(atoms.get_chemical_symbols()) - set(species))
    if bad:
        raise ValueError(f"structure contains elements {bad} not supported by the model (species {species})")
    return atoms


def _Z(sym):
    from ase.data import atomic_numbers
    return atomic_numbers[sym]


def substitute(atoms, fractions, seed=1):
    """Randomly replace host atoms by solute elements with given atomic fractions."""
    rng = np.random.default_rng(seed)
    syms = np.array(atoms.get_chemical_symbols(), dtype=object)
    n = len(atoms)
    idx = rng.permutation(n)
    k = 0
    for el, frac in fractions.items():
        m = int(round(frac * n))
        syms[idx[k:k + m]] = el
        k += m
    atoms = atoms.copy()
    atoms.set_chemical_symbols(list(syms))
    return atoms


def describe(atoms):
    from collections import Counter
    c = Counter(atoms.get_chemical_symbols())
    comp = " ".join(f"{k}{v}" for k, v in sorted(c.items()))
    cell = atoms.cell.cellpar()
    return {"n_atoms": len(atoms), "composition": comp,
            "cell_lengths_A": [round(float(x), 4) for x in cell[:3]], "cell_angles_deg": [round(float(x), 3) for x in cell[3:]],
            "volume_A3": float(atoms.get_volume())}
