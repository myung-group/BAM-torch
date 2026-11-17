"""Targeted structure generators for the learning loop.

Uncertainty-driven sampling only finds what the model is *unsure* about. A systematic property error
(pure-Al C12, polymer density) usually sits where the model is confidently wrong, so every loop also
adds structures designed around the failed property:

  aluminum : strain grid on the *relaxed* cell (the lesson of strain672: never strain a non-equilibrium
             snapshot) - single modes at small and large amplitude, random symmetric strain tensors
             (mode coupling), isotropic volume points, each with a small rattle. Thermal snapshots of
             strained cells come from the deform_T dumps of the run itself.
  polymer  : handled by an MLMD sampling job (templates/poly_sample.in) because bonded chains cannot be
             strained/compressed statically: equilibrium NPT, density scan, hot and compressed states.
"""
import numpy as np

VOIGT = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "yz": (1, 2), "xz": (0, 2), "xy": (0, 1)}


def _strained(atoms, eps, rattle, rng, tag):
    a = atoms.copy()
    F = np.eye(3) + eps
    a.set_cell(a.cell.array @ F.T, scale_atoms=True)
    if rattle > 0:
        a.positions += rng.normal(0.0, rattle, a.positions.shape)
    a.wrap()
    a.info = dict(tag)
    return a


def al_strain_grid(relaxed, modes, amplitudes=(0.002, 0.005, 0.01, 0.02), n_random=24, random_max=0.015,
                   volumes=(-0.03, -0.015, 0.015, 0.03), rattles=(0.0, 0.01), seed=11):
    """Strained copies of a relaxed cell. Engineering shear strain eps_ij = gamma/2 on both off-diagonals."""
    rng = np.random.default_rng(seed)
    out = []
    for mode in modes:
        i, j = VOIGT[mode]
        for amp in amplitudes:
            for sgn in (1, -1):
                for r in rattles:
                    e = np.zeros((3, 3))
                    if i == j:
                        e[i, i] = sgn * amp
                    else:
                        e[i, j] = e[j, i] = sgn * amp / 2.0
                    out.append(_strained(relaxed, e, r, rng, dict(recipe="strain_mode", mode=mode, strain=sgn * amp, rattle=r)))
    for k in range(int(n_random)):
        m = rng.uniform(-random_max, random_max, (3, 3))
        e = (m + m.T) / 2.0
        out.append(_strained(relaxed, e, 0.01, rng, dict(recipe="strain_random", index=k, rattle=0.01)))
    for dv in volumes:
        e = np.eye(3) * ((1.0 + dv) ** (1.0 / 3.0) - 1.0)
        for r in rattles:
            out.append(_strained(relaxed, e, r, rng, dict(recipe="volume", dV=dv, rattle=r)))
    return out


def pool_seed(seed, run_name, iteration):
    """Random stream of one loop round: the configured seed mixed with the run name and the iteration, so no two rounds
    (or two runs) regenerate the same rattles / random strains (al_loop it1/it2 re-labelled round-0 frames, 2026-10-12)."""
    import zlib
    return int(seed) + 1009 * int(iteration) + zlib.crc32(str(run_name).encode()) % 1000003


def al_candidates(relaxed, modes, cfg):
    r = cfg or {}
    return al_strain_grid(relaxed, modes,
                          amplitudes=tuple(r.get("amplitudes", (0.002, 0.005, 0.01, 0.02))),
                          n_random=int(r.get("n_random", 24)), random_max=float(r.get("random_max", 0.015)),
                          volumes=tuple(r.get("volumes", (-0.03, -0.015, 0.015, 0.03))),
                          rattles=tuple(r.get("rattles", (0.0, 0.01))), seed=int(r.get("seed", 11)))
