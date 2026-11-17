"""Quinone-CO2 adduct geometry: fragment split, carbonate motif, graph hash, verdict, builder from SMILES.

The chemistry is anionic carbonate chemisorption, Q(2-) + CO2 -> Q(CO2)(2-):
  bound CO2 = carbonate carbon + its two terminal oxygens; the bridging O stays with the quinone
  (the charge-conserving split, -2 = -2 + 0). Rules ported from the adsorption-260803 validation
  (build_bound.py / geom_utils.py / topology_check.py) so numbers stay comparable with it.
"""
import hashlib
import numpy as np

D_DESORB = 2.2      # A - above this the carbonate bond is considered broken


def connectivity(atoms):
    from ase.neighborlist import build_neighbor_list
    return build_neighbor_list(atoms, self_interaction=False, bothways=True).get_connectivity_matrix(sparse=True).toarray()


def n_fragments(atoms):
    from scipy.sparse.csgraph import connected_components
    return int(connected_components(connectivity(atoms), directed=False)[0])


def wl_hash(atoms, rounds=3):
    """Weisfeiler-Lehman hash of elements + connectivity (coordinate independent): same skeleton -> same hash."""
    M = connectivity(atoms)
    labels = [str(s) for s in atoms.get_chemical_symbols()]
    for _ in range(rounds):
        labels = [hashlib.md5((labels[i] + "|" + ",".join(sorted(labels[j] for j in np.where(M[i])[0]))).encode()).hexdigest()[:8]
                  for i in range(len(atoms))]
    return hashlib.md5(",".join(sorted(labels)).encode()).hexdigest()[:12]


def carbonate_geometry(atoms):
    """Carbonate C bonded to exactly three O: two terminal (degree 1) + one bridging (degree >= 2). None if CO2 left."""
    M = connectivity(atoms)
    s = atoms.get_chemical_symbols()
    for j, x in enumerate(s):
        if x != "C":
            continue
        nb = np.where(M[j])[0]
        if len(nb) != 3 or any(s[k] != "O" for k in nb):
            continue
        term = [int(k) for k in nb if M[k].sum() == 1]
        brid = [int(k) for k in nb if M[k].sum() >= 2]
        if len(term) == 2 and len(brid) == 1:
            return {"carbonate_C": int(j), "terminal_O": term, "bridge_O": brid[0],
                    "d_CO2": round(float(atoms.get_distance(j, brid[0])), 4),
                    "oco_angle_deg": round(float(atoms.get_angle(term[0], j, term[1])), 2)}
    return None


def count_carbonates(atoms):
    M = connectivity(atoms); s = atoms.get_chemical_symbols(); n = 0
    for j, x in enumerate(s):
        nb = np.where(M[j])[0]
        if x == "C" and len(nb) == 3 and all(s[k] == "O" for k in nb) and sum(M[k].sum() == 1 for k in nb) == 2:
            n += 1
    return n


def split_fragments(atoms):
    """(quinone, co2, geometry) at the complex coordinates. Raises ValueError unless exactly one bound CO2 and no free one."""
    if n_fragments(atoms) != 1:
        raise ValueError("complex is not one connected molecule (a free CO2 or a detached fragment is present)")
    if count_carbonates(atoms) != 1:
        raise ValueError(f"expected exactly one bound CO2 (carbonate), found {count_carbonates(atoms)}")
    g = carbonate_geometry(atoms)
    co2_idx = [g["carbonate_C"]] + g["terminal_O"]
    rest = [i for i in range(len(atoms)) if i not in co2_idx]
    q, c = atoms[rest], atoms[co2_idx]
    for a in (q, c):
        a.calc = None
    return q, c, g


def kabsch_rmsd(P, Q):
    P = P - P.mean(axis=0); Q = Q - Q.mean(axis=0)
    V, S, W = np.linalg.svd(P.T @ Q)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(V @ W))])
    return float(np.sqrt((((P @ (V @ D @ W)) - Q) ** 2).sum(axis=1).mean()))


def heavy_positions(atoms):
    return atoms.get_positions()[[i for i, s in enumerate(atoms.get_chemical_symbols()) if s != "H"]]


def classify(start, final):
    """bound | desorbed | reaction, with the numbers behind the verdict."""
    m = {"n_frag": n_fragments(final), "formula_kept": final.get_chemical_formula() == start.get_chemical_formula(),
         "wl_kept": wl_hash(final) == wl_hash(start)}
    g = carbonate_geometry(final)
    m["d_CO2"] = g["d_CO2"] if g else None
    m["oco_angle_deg"] = g["oco_angle_deg"] if g else None
    m["rmsd_heavy_vs_start"] = round(kabsch_rmsd(heavy_positions(start), heavy_positions(final)), 4)
    if not m["formula_kept"]:
        v = "reaction"
    elif m["n_frag"] > 1 or m["d_CO2"] is None or m["d_CO2"] > D_DESORB:
        v = "desorbed"
    elif not m["wl_kept"]:
        v = "reaction"                      # same formula, different bonding (H shift, ring opening)
    else:
        v = "bound"
    m["verdict"] = v
    return v, m


def free_co2():
    from ase import Atoms
    return Atoms("CO2", positions=[[0, 0, 0], [1.162, 0, 0], [-1.162, 0, 0]])


# ---------------------------------------------------------------- builder: SMILES -> adducts
def _perp(v):
    a = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1.0, 0])
    p = np.cross(v, a)
    return p / np.linalg.norm(p)


def attach_co2(quinone, o_index, d_bridge=1.48, d_term=1.25, tilt_deg=60.0, angle_deg=115.0, twist_deg=0.0):
    """Quinone + CO2 bound as a carbonate on oxygen `o_index` (starting geometry for the MLP relaxation)."""
    from ase import Atoms
    M = connectivity(quinone)
    par = [k for k in np.where(M[o_index])[0]]
    if len(par) != 1:
        raise ValueError("binding site must be a carbonyl oxygen (bonded to exactly one atom)")
    pos = quinone.get_positions()
    u = pos[o_index] - pos[par[0]]; u /= np.linalg.norm(u)
    nb = [k for k in np.where(M[par[0]])[0] if k != o_index]
    n = np.cross(pos[nb[0]] - pos[par[0]], pos[nb[1]] - pos[par[0]]) if len(nb) >= 2 else _perp(u)
    n /= np.linalg.norm(n)
    t = np.radians(tilt_deg)
    c = pos[o_index] + d_bridge * (np.cos(t) * u + np.sin(t) * n)           # out of the ring plane: no clash with ortho groups
    b = (pos[o_index] - c) / d_bridge
    w = np.cross(b, np.cross(u, n)); w = w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-6 else _perp(b)
    if twist_deg:                                   # rotate the carbonate plane about the bridge bond
        tw = np.radians(twist_deg)
        w = w * np.cos(tw) + np.cross(b, w) * np.sin(tw)
    a = np.radians(angle_deg)
    o1 = c + d_term * (np.cos(a) * b + np.sin(a) * w)
    o2 = c + d_term * (np.cos(a) * b - np.sin(a) * w)
    return quinone + Atoms("CO2", positions=[c, o1, o2])


# starting orientations of the carbonate (tilt out of the ring plane, twist about the C-O bridge). A single start can relax into a
# higher local minimum (p-benzoquinone: -1.87 eV instead of the -2.06 eV found from the MD-derived starts), so every site gets several
# starts; the analysis merges those that end in the same minimum and the lowest one is the binding energy of that site.
ORIENTATIONS = ((60.0, 0.0), (0.0, 0.0), (0.0, 90.0), (90.0, 0.0), (90.0, 90.0), (30.0, 45.0))


def build_from_smiles(smiles, sites="all", seed=7, orientations=ORIENTATIONS):
    """[(name, complex)] - for every symmetry-distinct carbonyl oxygen of the (neutral) quinone SMILES, one adduct per start orientation."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from ase import Atoms
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if mol is None:
        raise ValueError(f"cannot parse SMILES {smiles!r}")
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise ValueError(f"RDKit could not embed {smiles!r}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    conf = mol.GetConformer()
    q = Atoms([a.GetSymbol() for a in mol.GetAtoms()], positions=[list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    carbonyl = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetDegree() == 1
                and any(b.GetBondTypeAsDouble() == 2.0 for b in a.GetBonds())]
    if not carbonyl:
        raise ValueError(f"{smiles!r} has no carbonyl oxygen to bind CO2")
    # symmetry-equivalent oxygens give the same adduct: keep one per canonical rank
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    seen, use = set(), []
    for o in carbonyl:
        if ranks[o] not in seen:
            seen.add(ranks[o]); use.append(o)
    if sites != "all":
        use = use[:int(sites)]
    out = []
    for k, o in enumerate(use):
        for j, (tilt, twist) in enumerate(orientations):
            cx = attach_co2(q, o, tilt_deg=tilt, twist_deg=twist)
            if count_carbonates(cx) == 1 and n_fragments(cx) == 1:          # skip starts that clash with a neighbouring group
                out.append((f"site{k + 1}" + (f"_{'abcdefgh'[j]}" if len(orientations) > 1 else ""), cx))
    return out
