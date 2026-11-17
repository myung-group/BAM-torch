"""Crystal cell construction for the solid-electrolyte (ionic conductivity) pipeline.

The input is an ORDERED crystal (CIF, POSCAR, extxyz, ... anything ASE reads; LAMMPS data with `species`). A CIF with
partially occupied sites (e.g. the Li 48h sites of an argyrodite) is refused: the MD needs one concrete arrangement,
which has to be made beforehand (pymatgen OrderDisorderedStructureTransformation, supercell programs, ...).
The cell is then repeated to an MD-sized supercell: given explicitly, or `auto` = the smallest repetition with at
least `min_atoms` atoms and every perpendicular cell width >= `min_width_A`.
"""
import numpy as np
from ase.io import read

# mobile ions recognised automatically (first one present wins) and their formal charge
MOBILE_IONS = ("Li", "Na", "K", "Ag", "Cu", "Mg", "Zn", "Ca", "F")
FORMAL_CHARGE = {"Li": 1, "Na": 1, "K": 1, "Ag": 1, "Cu": 1, "H": 1, "Mg": 2, "Zn": 2, "Ca": 2, "F": -1, "O": -2}


class StructureError(ValueError):
    pass


def read_structure(st, species=None):
    p = str(st["path"])
    if p.endswith((".data", ".lmp")):
        from ase.data import atomic_numbers
        sp = st.get("species") or species
        if not sp:
            raise StructureError("a LAMMPS data file needs structure.species (element of type 1, 2, ...)")
        atoms = read(p, format="lammps-data", atom_style="atomic", Z_of_type={i + 1: atomic_numbers[s] for i, s in enumerate(sp)})
    else:
        atoms = read(p)
    occ = atoms.info.get("occupancy")
    if occ:
        partial = sorted({el for site in occ.values() for el, x in site.items() if float(x) < 0.999})
        if partial:
            raise StructureError(f"{p}: partially occupied sites ({', '.join(partial)}); give an ordered structure "
                                 "(e.g. pymatgen OrderDisorderedStructureTransformation, or an ordered supercell from the literature)")
    for key in ("momenta", "id", "type", "mmcharges", "spacegroup_kinds"):
        if key in atoms.arrays:
            del atoms.arrays[key]
    atoms.set_pbc(True)
    atoms.wrap()
    return atoms


def widths(cell):
    """Perpendicular widths of a cell (distance between opposite faces), A."""
    c = np.asarray(cell)
    v = abs(np.linalg.det(c))
    return np.array([v / np.linalg.norm(np.cross(c[(i + 1) % 3], c[(i + 2) % 3])) for i in range(3)])


def auto_supercell(atoms, min_atoms=400, min_width=12.0, nmax=12):
    n = np.ones(3, int)
    w0 = widths(atoms.cell)
    while True:
        w = w0 * n
        if len(atoms) * n.prod() >= min_atoms and w.min() >= min_width:
            return [int(x) for x in n]
        i = int(np.argmin(w))
        n[i] += 1
        if n.max() > nmax:
            return [int(x) for x in n]


def build_structure(st, species=None):
    atoms = read_structure(st, species)
    sc = st.get("supercell", "auto")
    if sc in (None, "auto"):
        sc = auto_supercell(atoms, int(st.get("min_atoms", 400)), float(st.get("min_width_A", 12.0)))
    sc = [int(x) for x in sc]
    big = atoms * tuple(sc)
    big.info = {"supercell": sc, "unit_cell_atoms": len(atoms)}
    return big


def pick_mobile_ion(symbols, wanted="auto"):
    els = set(symbols)
    if wanted and wanted != "auto":
        if wanted not in els:
            raise StructureError(f"mobile_ion {wanted} is not in the structure ({sorted(els)})")
        return wanted
    for el in MOBILE_IONS:
        if el in els:
            return el
    raise StructureError(f"no mobile ion found automatically in {sorted(els)}; set mobile_ion")


def describe(atoms, ion=None):
    from collections import Counter
    c = Counter(atoms.get_chemical_symbols())
    vol = float(atoms.get_volume())
    mass = float(atoms.get_masses().sum())
    d = {"composition": " ".join(f"{k}{v}" for k, v in sorted(c.items())), "n_atoms": len(atoms),
         "cell_lengths_A": [float(x) for x in atoms.cell.lengths()], "cell_angles_deg": [float(x) for x in atoms.cell.angles()],
         "volume_A3": vol, "density_gcc": mass / vol * 1.66053907, "supercell": atoms.info.get("supercell")}
    if ion:
        d["mobile_ion"] = ion
        d["n_mobile"] = int(c[ion])
    return d
