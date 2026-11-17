"""Frame handling for the learning loop: read MD snapshots, describe them, pick a diverse subset (FPS).

Everything here is CPU-only and depends on numpy + ase, so it runs inside the watcher.
"""
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------- reading
def read_lammps_dump(path, species, every=1, max_frames=None, info=None):
    """Read a LAMMPS text dump (id type x|xu y|yu z|zu) into wrapped ase.Atoms with real chemical symbols."""
    from ase.io import read
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    frames = read(str(path), index=":", format="lammps-dump-text", specorder=list(species))
    frames = frames[::max(1, int(every))]
    if max_frames and len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, int(max_frames)).round().astype(int)
        frames = [frames[i] for i in sorted(set(idx))]
    out = []
    for k, a in enumerate(frames):
        a = a.copy()
        a.calc = None
        a.set_pbc(True)
        a.wrap()
        for key in ("momenta", "initial_charges"):
            if key in a.arrays:
                del a.arrays[key]
        a.info = dict(info or {}, source=str(path.name), frame=k)
        out.append(a)
    return out


def thin(frames, n):
    """Evenly keep at most n frames, preserving order."""
    if n is None or len(frames) <= n:
        return list(frames)
    idx = sorted(set(np.linspace(0, len(frames) - 1, int(n)).round().astype(int)))
    return [frames[i] for i in idx]


def balanced(groups, n):
    """Take about n frames in total, spread evenly over the groups (dict name -> list of frames)."""
    groups = {k: v for k, v in groups.items() if v}
    if not groups:
        return []
    total = sum(len(v) for v in groups.values())
    if total <= n:
        return [a for v in groups.values() for a in v]
    per = max(1, int(n) // len(groups))
    return [a for v in groups.values() for a in thin(v, per)]


# ---------------------------------------------------------------- descriptor + FPS
def descriptor(atoms, species, rcut=6.0, nbins=24):
    """Cheap permutation-invariant frame descriptor: per-pair radial histograms (per atom), number density, cell shape.

    It only has to separate strain states, densities, temperatures and local packing well enough for FPS;
    it is not used as a model input.
    """
    from ase.neighborlist import neighbor_list
    sym = np.array(atoms.get_chemical_symbols())
    i, j, d = neighbor_list("ijd", atoms, rcut)
    edges = np.linspace(0.6, rcut, nbins + 1)
    feats = []
    n = len(atoms)
    for a, sa in enumerate(species):
        for sb in species[a:]:
            m = (sym[i] == sa) & (sym[j] == sb)
            h, _ = np.histogram(d[m], bins=edges)
            feats.append(h / max(n, 1))
    vol = atoms.get_volume()
    lengths = atoms.cell.lengths(); angles = atoms.cell.angles()
    shape = np.concatenate([lengths / lengths.mean() - 1.0, (angles - 90.0) / 90.0])
    return np.concatenate([np.concatenate(feats), [n / vol * 10.0], shape * 5.0])


def descriptors(frames, species, rcut=6.0):
    X = np.array([descriptor(a, species, rcut=rcut) for a in frames], dtype=float)
    sd = X.std(0)
    sd[sd < 1e-12] = 1.0
    return (X - X.mean(0)) / sd


def fps(X, n, start=None, preselected=()):
    """Farthest point sampling on rows of X. `preselected` rows count as already chosen (not returned)."""
    N = len(X)
    n = min(int(n), N - len(set(preselected)))
    if n <= 0:
        return []
    chosen = []
    dmin = np.full(N, np.inf)
    for p in preselected:
        dmin = np.minimum(dmin, np.linalg.norm(X - X[p], axis=1))
    if not len(preselected):
        first = int(start) if start is not None else int(np.argmax(np.linalg.norm(X - X.mean(0), axis=1)))
        chosen.append(first)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[first], axis=1))
    while len(chosen) < n:
        dmin[list(preselected) + chosen] = -1.0
        k = int(np.argmax(dmin))
        chosen.append(k)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[k], axis=1))
    return chosen


def select(frames, scores, species, n, uncertain_fraction=0.5, threshold=None):
    """Pick n frames: the first part by FPS inside the high-uncertainty pool, the rest by FPS over everything.

    scores : per-frame uncertainty (None or array; nan = unknown). threshold : a frame counts as uncertain above it.
    Returns (indices, reasons).
    """
    N = len(frames)
    n = min(int(n), N)
    if n <= 0:
        return [], []
    X = descriptors(frames, species)
    picked, reasons = [], []
    if scores is not None:
        s = np.asarray(scores, dtype=float)
        ok = np.isfinite(s)
        if ok.any():
            thr = threshold if threshold is not None else np.nanpercentile(s[ok], 75)
            pool = np.where(ok & (s > thr))[0]
            k = min(len(pool), int(round(n * float(uncertain_fraction))))
            if k > 0:
                # start from the most uncertain frame, then spread out inside the pool
                start = int(np.argmax(s[pool]))
                sub = fps(X[pool], k, start=start)
                picked = [int(pool[q]) for q in sub]
                reasons = ["uncertain"] * len(picked)
    rest = fps(X, n - len(picked), preselected=picked)
    picked += [int(r) for r in rest]
    reasons += ["coverage"] * len(rest)
    return picked, reasons


# ---------------------------------------------------------------- clusters (non-periodic labels of a periodic MD cell)
def molecules_whole(atoms, mult=1.2):
    """Unwrapped positions + molecule index lists of a periodic frame: every bonded molecule made whole across the cell."""
    from ase.neighborlist import neighbor_list, natural_cutoffs
    n = len(atoms)
    i, j, S = neighbor_list("ijS", atoms, natural_cutoffs(atoms, mult=mult))
    cell = atoms.cell.array
    adj = [[] for _ in range(n)]
    for a, b, s in zip(i, j, S):
        adj[a].append((int(b), s))
    r = atoms.get_positions()
    pos = r.copy()
    seen = np.full(n, -1)
    mols = []
    for start in range(n):
        if seen[start] >= 0:
            continue
        mid = len(mols); seen[start] = mid; queue = [start]; members = [start]
        while queue:
            a = queue.pop()
            for b, s in adj[a]:
                if seen[b] < 0:
                    seen[b] = mid
                    pos[b] = pos[a] + (r[b] + s @ cell - r[a])          # the image of b that is bonded to a
                    queue.append(b); members.append(b)
        mols.append(sorted(members))
    return pos, mols


def cut_clusters(frame, n_clusters=1, r_include=4.0, max_atoms=300, min_atoms=60, pad=16.0, rng=None, info=None):
    """Non-periodic clusters of WHOLE molecules from a periodic frame (how the OPoly26 training frames look):
    a random centre molecule plus its neighbours (any atom within r_include of the centre), nearest first, while the
    cluster stays <= max_atoms. Each cluster gets a cubic vacuum box (extent + pad) for the frame descriptor / LAMMPS
    check; DFT inputs drop the box again."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    rng = rng or np.random.default_rng(0)
    pos, mols = molecules_whole(frame)
    if not mols:
        return []
    r = frame.get_positions(); cell = frame.cell.array
    which = np.empty(len(frame), int)
    for m, members in enumerate(mols):
        which[members] = m
    i, j, d, S = neighbor_list("ijdS", frame, float(r_include))
    out = []
    centres = rng.permutation(len(mols))[:int(n_clusters)]
    for c in centres:
        if len(mols[c]) > max_atoms:
            continue
        # nearest image of every neighbouring molecule: shift it as a whole so the found contact is realised
        best = {}
        for a, b, dd, s in zip(i, j, d, S):
            if which[a] != c or which[b] == c:
                continue
            m = int(which[b])
            if m not in best or dd < best[m][0]:
                best[m] = (float(dd), (r[b] + s @ cell) - pos[b])
        sel = [c]; natoms = len(mols[c])
        for m, (dd, shift) in sorted(best.items(), key=lambda kv: kv[1][0]):
            if natoms + len(mols[m]) > max_atoms:
                continue
            sel.append(m); natoms += len(mols[m])
        if natoms < min_atoms and len(sel) == len(mols):
            pass                                              # the whole cell is smaller than min_atoms: take it anyway
        elif natoms < min_atoms:
            continue
        idx, xyz = [], []
        for m in sel:
            shift = best[m][1] if m != c else np.zeros(3)
            idx += mols[m]; xyz += list(pos[mols[m]] + shift)
        a = Atoms(symbols=[frame[k].symbol for k in idx], positions=np.array(xyz))
        ext = a.positions.max(0) - a.positions.min(0)
        L = float(ext.max() + pad)
        a.set_cell([L, L, L]); a.center(); a.set_pbc(False)
        a.info = dict(info or {}, group=f"{frame.info.get('group', 'md')}_cluster", source=frame.info.get("source", ""), frame=frame.info.get("frame", 0),
                      n_molecules=len(sel), charge=int((info or {}).get("charge", 0)), centre_molecule=int(c))
        out.append(a)
    return out


def min_distance(atoms):
    from ase.neighborlist import neighbor_list
    d = neighbor_list("d", atoms, 1.2)
    return float(d.min()) if len(d) else 9.9


def dist_to_labelled(cands, refs):
    """Per candidate: the smallest distance to any reference frame with the same atoms in the same order, in A:
    max(largest minimum-image atom displacement, largest cell-matrix change); inf when no reference matches.
    Catches a structure that was already labelled in an earlier loop round (al_loop it1/it2, 2026-10-12: 56 of
    84 new DFT labels were the round-0 strain points again, 0.008 A away)."""
    groups = {}
    for r in refs:
        groups.setdefault((len(r), tuple(r.numbers)), []).append(r)
    stack = {k: (np.array([r.positions for r in v]), np.array([r.cell.array for r in v])) for k, v in groups.items()}
    out = []
    for a in cands:
        g = stack.get((len(a), tuple(a.numbers)))
        if g is None:
            out.append(float("inf")); continue
        R, C = g
        d = R - a.positions[None]
        pbc = np.asarray(a.pbc, bool)
        if pbc.any() and abs(np.linalg.det(a.cell.array)) > 1e-9:
            f = d @ np.linalg.inv(a.cell.array)
            f[..., pbc] -= np.round(f[..., pbc])
            d = f @ a.cell.array
        disp = np.linalg.norm(d, axis=2).max(axis=1)
        dc = np.abs(C - a.cell.array[None]).max(axis=(1, 2))
        out.append(float(np.maximum(disp, dc).min()))
    return out


def scalar_info(info):
    """Scalar metadata only, as plain python types (values read back from extxyz are numpy scalars and would otherwise be dropped)."""
    out = {}
    for k, v in info.items():
        if isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = float(v)
        elif isinstance(v, str):
            out[k] = v
    return out


def write_extxyz(path, frames):
    from ase.io import write
    clean = []
    for a in frames:
        b = a.copy(); b.calc = None
        b.info = scalar_info(a.info)
        clean.append(b)
    write(str(path), clean, format="extxyz")


def main(argv=None):
    """python -m bamprop.loop.frames collect --species H C O --out pool.extxyz [--max-per-group N] [--append] group=dumpfile ..."""
    import argparse, sys
    from ase.io import read
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["collect", "clusters"])
    p.add_argument("--species", nargs="+", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--max-per-group", type=int, default=None)
    p.add_argument("--max-atoms", type=int, default=None)
    p.add_argument("--append", action="store_true", help="keep structures already in --out")
    p.add_argument("--inp", help="clusters: periodic frames (extxyz) to cut")
    p.add_argument("--per-frame", type=int, default=1); p.add_argument("--r-include", type=float, default=4.0)
    p.add_argument("--min-atoms", type=int, default=60); p.add_argument("--pad", type=float, default=16.0); p.add_argument("--seed", type=int, default=0)
    p.add_argument("items", nargs="*", help="collect: group=dumpfile")
    a = p.parse_intermixed_args(argv)          # positional group=file items may follow the options
    if a.cmd == "clusters":
        # python -m bamprop.loop.frames clusters --inp pool_periodic.extxyz --out pool.extxyz --per-frame 1 --r-include 4 --max-atoms 300
        rng = np.random.default_rng(a.seed)
        src = read(a.inp, index=":")
        out = []
        for fr in src:
            fr.set_pbc(True)
            out += cut_clusters(fr, n_clusters=a.per_frame, r_include=a.r_include, max_atoms=a.max_atoms or 300, min_atoms=a.min_atoms, pad=a.pad, rng=rng)
        if not out:
            print("[frames] no cluster could be cut (max-atoms too small for one molecule?)", flush=True)
            return 1
        write_extxyz(a.out, out)
        sizes = [len(x) for x in out]
        print(f"[frames] {len(out)} clusters from {len(src)} frames, {min(sizes)}-{max(sizes)} atoms -> {a.out}", flush=True)
        return 0
    if not a.species:
        p.error("collect needs --species")
    frames = list(read(a.out, index=":")) if (a.append and Path(a.out).exists() and Path(a.out).stat().st_size) else []
    for it in a.items:
        group, path = it.split("=", 1)
        fr = read_lammps_dump(path, a.species, max_frames=a.max_per_group, info={"group": group})
        if a.max_atoms:
            fr = [x for x in fr if len(x) <= a.max_atoms]
        print(f"[frames] {group}: {len(fr)} frames from {path}", flush=True)
        frames += fr
    if not frames:
        print("[frames] no structures found", flush=True)
        return 1
    write_extxyz(a.out, frames)
    print(f"[frames] wrote {len(frames)} structures -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
