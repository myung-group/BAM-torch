"""Frames for distilling a student from a deployed (teacher) model, taken from a finished bamprop run.

    frames = run snapshots (the system's loop_frames: relaxed cells, MD / deformation / cooling trajectories, relaxation
             paths of molecules) + strained and rattled copies of the periodic ones + an optional subset of extra sources
             (the teacher's own training / replay data, an earlier frame set), capped and spread evenly over the groups.

The student then learns the teacher on exactly the kind of structure the property run visits (design slide A:
"pipeline trajectories + strain +-3 % + rattle + a subset of the training data"). CPU only (numpy + ase).
"""
import os
from pathlib import Path
import numpy as np
from . import frames as FR


def _strained(a, eps, rng, tag):
    """Random symmetric strain of magnitude eps (diagonal +-eps, shears +-eps/2) on a periodic frame.
    A NEGATIVE eps means isotropic compression by |eps| (plus small random shear): short-contact / repulsive frames
    a student otherwise never sees - without them the polymer student collapsed in bulk MD (2026-10-02)."""
    e = np.zeros((3, 3))
    if eps < 0:
        e[np.diag_indices(3)] = -abs(eps) * (1 + rng.uniform(-0.2, 0.2, 3))
        eps = abs(eps) / 4
    else:
        e[np.diag_indices(3)] = rng.uniform(-eps, eps, 3)
    sh = rng.uniform(-eps / 2, eps / 2, 3)
    e[0, 1] = e[1, 0] = sh[0]; e[0, 2] = e[2, 0] = sh[1]; e[1, 2] = e[2, 1] = sh[2]
    b = a.copy()
    b.set_cell(a.cell.array @ (np.eye(3) + e), scale_atoms=True)
    b.info = dict(a.info, augment=tag, strain=float(eps))
    return b


def augment(frames, rattles=(0.02, 0.05), strains=(0.02,), rng=None, max_copies=None):
    """Rattled copies of every frame, strained copies of the periodic ones."""
    rng = rng or np.random.default_rng(0)
    out = []
    for k, a in enumerate(frames):
        for s in rattles:
            b = a.copy(); b.rattle(float(s), seed=int(rng.integers(1 << 30)))
            b.info = dict(a.info, augment="rattle", sigma=float(s)); out.append(b)
        if a.pbc.all() and a.cell.volume > 0:
            for e in strains:
                out.append(_strained(a, float(e), rng, "strain"))
    if max_copies and len(out) > max_copies:
        out = FR.thin(out, max_copies)
    return out


def read_source(path, n=None, rng=None, tag="extra"):
    """A subset of a traj / extxyz file (random, seeded)."""
    from ase.io import read
    from ase.io.trajectory import Trajectory
    p = str(path)
    if p.endswith(".traj"):
        t = Trajectory(p); N = len(t)
        idx = sorted((rng or np.random.default_rng(0)).choice(N, size=min(N, int(n or N)), replace=False))
        fr = [t[int(i)] for i in idx]
    else:
        fr = read(p, index=":")
        if n and len(fr) > n:
            fr = [fr[int(i)] for i in sorted((rng or np.random.default_rng(0)).choice(len(fr), size=int(n), replace=False))]
    out = []
    for a in fr:
        b = a.copy(); b.calc = None
        b.info = dict(FR.scalar_info(a.info), group=tag, source=Path(p).name)
        out.append(b)
    return out


def build(groups, extras=(), n_extra=None, max_frames=3000, rattles=(0.02, 0.05), strains=(0.02,), seed=0):
    """groups: {name: [frames]} from the system's loop_frames; extras: paths. Returns (frames, summary)."""
    rng = np.random.default_rng(seed)
    per_group = max(1, int(max_frames) // (2 * max(len([g for g in groups.values() if g]), 1)))
    base = []
    for name, fr in groups.items():
        if not fr:
            continue
        for a in FR.thin(fr, per_group):
            b = a.copy(); b.calc = None
            b.info = dict(FR.scalar_info(a.info), group=name); base.append(b)
    aug = augment(base, rattles=rattles, strains=strains, rng=rng, max_copies=len(base))
    extra = []
    for p in extras:
        extra += read_source(p, n=n_extra, rng=rng, tag=f"extra:{Path(p).stem}")
    frames = base + aug + extra
    if len(frames) > max_frames:
        frames = FR.thin(frames, max_frames)
    summary = {}
    for a in frames:
        key = a.info.get("group", "?") + ("+" + a.info["augment"] if a.info.get("augment") else "")
        summary[key] = summary.get(key, 0) + 1
    return frames, summary
