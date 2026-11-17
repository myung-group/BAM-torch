"""Static structure from a production trajectory: intermolecular RDF, FFV (probe insertion), Rg, end-to-end."""
import numpy as np
from ase.io import read
from scipy.spatial import cKDTree
from ..builders.polymer_graph import molecules

VDW = {"H": 1.20, "C": 1.70, "O": 1.52, "N": 1.55}


def iter_frames(path):
    with open(path) as f:
        while True:
            ln = f.readline()
            if not ln:
                return
            f.readline(); f.readline(); n = int(f.readline()); f.readline()
            box = [list(map(float, f.readline().split()))[:2] for _ in range(3)]
            cols = f.readline().split()[2:]
            try:
                arr = np.loadtxt([f.readline() for _ in range(n)])
            except Exception:
                return
            if arr.ndim != 2 or arr.shape[0] != n:
                return
            arr = arr[np.argsort(arr[:, cols.index("id")])]
            xyz = [c for c in ("xu", "yu", "zu") if c in cols] or [c for c in ("x", "y", "z") if c in cols]
            yield np.array([b[1] - b[0] for b in box]), arr[:, [cols.index(c) for c in xyz]] - [b[0] for b in box]


def analyze(datafile, trajfile, n_rdf=30, n_ffv=5, rmax=12.0, dr=0.05, grid=0.4, probes=(0.0, 0.5, 1.0, 1.3)):
    atoms0 = read(datafile, format="lammps-data", atom_style="atomic")
    sym = np.array(atoms0.get_chemical_symbols()); N = len(atoms0)
    nmol, sizes, mol = molecules(atoms0)
    frames = list(iter_frames(trajfile))[-n_rdf:]
    if not frames:
        raise ValueError("no frames in trajectory")
    edges = np.arange(0, rmax + dr, dr); rc = 0.5 * (edges[1:] + edges[:-1])
    elements = sorted(set(sym))
    pairs = [(a, b) for k, a in enumerate(elements) for b in elements[k:] if a != "H" or b != "H"]
    hist = {p: np.zeros(len(rc)) for p in pairs}; hist["all"] = np.zeros(len(rc))
    els = {e: np.where(sym == e)[0] for e in elements}
    for L, pos in frames:
        w = pos % L; V = L.prod()
        trees = {e: cKDTree(w[els[e]], boxsize=L) for e in elements}
        tall = cKDTree(w, boxsize=L)
        intra = {p: np.zeros(len(rc)) for p in list(pairs) + ["all"]}
        for m in range(nmol):
            gi = np.where(mol == m)[0]; wm = w[gi]; symm = sym[gi]
            tm = cKDTree(wm, boxsize=L)
            intra["all"] += np.diff(tm.count_neighbors(tm, edges))
            for (a, b) in pairs:
                ia, ib = wm[symm == a], wm[symm == b]
                if len(ia) == 0 or len(ib) == 0:
                    continue
                intra[(a, b)] += np.diff(cKDTree(ia, boxsize=L).count_neighbors(cKDTree(ib, boxsize=L), edges))
        shell = 4 * np.pi * rc ** 2 * dr
        for (a, b) in pairs:
            na, nb = len(els[a]), len(els[b])
            tot = np.diff(trees[a].count_neighbors(trees[b], edges)).astype(float)
            hist[(a, b)] += (tot - intra[(a, b)]) / (shell * na * nb / V)
        tot = np.diff(tall.count_neighbors(tall, edges)).astype(float) - intra["all"]
        hist["all"] += tot / (shell * N * N / V)
    rdf = {("all" if p == "all" else f"{p[0]}{p[1]}"): (hist[p] / len(frames)).tolist() for p in hist}
    # Rg and end-to-end (heavy-atom chain ends approximated by the two farthest heavy atoms)
    rgs, ree = [], []
    heavy = sym != "H"
    for L, pos in frames:
        for m in range(nmol):
            p = pos[(mol == m)]
            rgs.append(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()))
            ph = pos[(mol == m) & heavy]
            if len(ph) > 2:
                d = np.linalg.norm(ph[0] - ph[-1])
                ree.append(d)
    ffv = {}
    for probe in probes:
        fr = []
        for L, pos in frames[-n_ffv:]:
            w = pos % L
            gx = [np.arange(0, l, grid) for l in L]
            G = np.stack(np.meshgrid(*gx, indexing="ij"), -1).reshape(-1, 3)
            free = np.ones(len(G), bool)
            for e in elements:
                t = cKDTree(w[els[e]], boxsize=L)
                dd, _ = t.query(G, k=1)
                free &= dd > (VDW.get(e, 1.7) + probe)
            fr.append(free.mean())
        ffv[str(probe)] = dict(mean=float(np.mean(fr)), std=float(np.std(fr)))
    return dict(n_frames=len(frames), n_molecules=int(nmol), r_A=rc.tolist(), rdf=rdf,
                Rg_A=dict(mean=float(np.mean(rgs)), std=float(np.std(rgs))),
                Ree_A=dict(mean=float(np.mean(ree)) if ree else float("nan"), std=float(np.std(ree)) if ree else float("nan")),
                ffv=ffv)
