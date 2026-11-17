"""Amorphous polymer cell construction: SMILES -> RDKit conformers -> random low-density packing.

No packmol dependency: molecules are placed with random rotations and a minimum-image
inter-molecular distance check (same approach as the medium-cell builder used in production).
"""
import json, math
import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers

NA = 6.02214076e23


def _rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Descriptors
        return Chem, AllChem, Descriptors
    except ImportError as e:
        raise RuntimeError("RDKit is required to build polymer cells from SMILES (pip install rdkit)") from e


def embed_conformer(smiles, seed):
    Chem, AllChem, _ = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles[:60]}...")
    mol = Chem.AddHs(mol)
    p = AllChem.ETKDGv3()
    p.randomSeed = int(seed)
    p.useRandomCoords = True
    p.maxIterations = 300
    if AllChem.EmbedMolecule(mol, p) != 0:
        p.useRandomCoords = False
        if AllChem.EmbedMolecule(mol, p) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=400)
    except Exception:
        pass
    return mol


def mol_to_arrays(mol):
    conf = mol.GetConformer()
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    pos = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    return syms, pos - pos.mean(0)


def family_of(smiles):
    Chem, _, _ = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    return "aromatic" if (mol is not None and any(a.GetIsAromatic() for a in mol.GetAtoms())) else "aliphatic"


def _rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q); w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pack(mols, rho0, rng, tol=2.0, max_grow=40):
    """mols: list of (syms, centred positions). Random placement in a cubic box at density rho0 (g/cc)."""
    mass = sum(atomic_masses[atomic_numbers[s]] for syms, _ in mols for s in syms)
    L = ((mass / NA) / (rho0 / 1e24)) ** (1 / 3.0)
    for attempt in range(max_grow):
        placed_s, placed_p, ok = [], [], True
        for syms, p0 in mols:
            for t in range(800):
                p = p0 @ _rand_rot(rng).T + rng.uniform(0, L, 3)
                if not placed_p:
                    break
                q = np.vstack(placed_p)
                # coarse pre-check with molecule bounding sphere to save time
                dv = p[:, None, :] - q[None, :, :]
                dv -= L * np.round(dv / L)
                if np.sqrt((dv ** 2).sum(-1)).min() >= tol:
                    break
            else:
                ok = False
                break
            placed_s.append(syms); placed_p.append(p)
        if ok:
            break
        L *= 1.05
    if not ok:
        raise RuntimeError("random packing failed; reduce n_chains or init_density")
    atoms = Atoms(symbols=[s for ss in placed_s for s in ss], positions=np.vstack(placed_p), cell=[L, L, L], pbc=True)
    atoms.wrap()
    return atoms, L


def build_cell(st, init_density=0.30):
    """st = config['structure'] (type smiles/repeat). Returns (atoms, manifest dict)."""
    Chem, AllChem, Descriptors = _rdkit()
    smiles = st["smiles"]
    mol0 = Chem.AddHs(Chem.MolFromSmiles(smiles))
    natom_mol = mol0.GetNumAtoms()
    mw = Descriptors.MolWt(Chem.MolFromSmiles(smiles))
    n_mol = int(st["n_chains"]) if st.get("n_chains") else max(1, int(round(int(st.get("target_atoms", 5000)) / natom_mol)))
    seed = int(st.get("seed", 4321))
    rng = np.random.default_rng(seed)
    nconf = min(int(st.get("n_conformers", 12)), n_mol)
    confs = []
    for s in range(nconf * 2):
        m = embed_conformer(smiles, seed=1000 + 7 * s + seed)
        if m is not None:
            confs.append(mol_to_arrays(m))
        if len(confs) >= nconf:
            break
    if not confs:
        raise RuntimeError("RDKit conformer embedding failed for the given SMILES")
    mols = [confs[i % len(confs)] for i in range(n_mol)]
    atoms, L = pack(mols, init_density, rng)
    fam = st.get("family", "auto")
    if fam == "auto":
        fam = family_of(smiles)
    man = dict(smiles=smiles, n_mol=n_mol, atoms_per_mol=natom_mol, total_atoms=len(atoms), mw_per_mol=round(mw, 1),
               box_A=round(float(L), 3), init_density=init_density, n_conformers=len(confs), family=fam, seed=seed)
    return atoms, man


def load_cell_file(path, box_A=None, family="auto"):
    from ase.io import read
    if path.endswith(".data") or path.endswith(".lmp"):
        atoms = read(path, format="lammps-data", atom_style="atomic")
    else:
        atoms = read(path)
    if atoms.cell.rank < 3 or abs(atoms.cell.volume) < 1e-6:
        if not box_A:
            raise ValueError("structure file has no cell; give structure.box_A")
        atoms.set_cell([box_A] * 3)
    atoms.set_pbc(True)
    from .polymer_graph import molecules
    nmol, sizes, _ = molecules(atoms)
    man = dict(source=path, n_mol=int(nmol), atoms_per_mol=int(np.median(sizes)), total_atoms=len(atoms),
               box_A=round(float(atoms.cell.lengths()[0]), 3), family=family if family != "auto" else "unknown")
    return atoms, man
