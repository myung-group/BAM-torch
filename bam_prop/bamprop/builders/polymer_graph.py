"""Bond graph utilities shared by the polymer builders/analyses (distance-based, H/C/O/N)."""
import numpy as np
from ase.neighborlist import neighbor_list
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CUT = {("H", "H"): 0.90, ("C", "H"): 1.35, ("O", "H"): 1.25, ("N", "H"): 1.30,
       ("C", "C"): 1.90, ("C", "O"): 1.85, ("O", "O"): 1.80, ("C", "N"): 1.85, ("N", "O"): 1.80, ("N", "N"): 1.80}


def bcut(a, b):
    return CUT.get((a, b)) or CUT.get((b, a)) or 1.9


def bonds(atoms):
    sym = np.array(atoms.get_chemical_symbols())
    i, j, d = neighbor_list("ijd", atoms, cutoff=2.0)
    keep = np.array([d[k] < bcut(sym[i[k]], sym[j[k]]) for k in range(len(d))], dtype=bool) if len(d) else np.zeros(0, bool)
    return i[keep], j[keep], sym


def molecules(atoms):
    """Return (n_molecules, sizes array, labels) via connected components of the bond graph."""
    i, j, sym = bonds(atoms)
    N = len(atoms)
    g = coo_matrix((np.ones(len(i)), (i, j)), shape=(N, N))
    n, lab = connected_components(g, directed=False)
    return n, np.bincount(lab), lab


def min_distance_check(atoms, thresh=0.85):
    i, j, d = neighbor_list("ijd", atoms, cutoff=3.0)
    if len(d) == 0:
        return float("nan"), 0
    return float(d.min()), int((d < thresh).sum() // 2)
