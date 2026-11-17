"""Density from the final NPT stage of the equilibration log + isothermal bulk modulus from volume fluctuations."""
import numpy as np
from ..util import parse_lammps_thermo

KB = 8.617333e-5           # eV/K
EV_A3_TO_GPA = 160.21766


def final_stage(logfile, min_rows=20):
    """Return (cols, rows) of the last thermo block with at least min_rows rows (the production NPT)."""
    blocks = [b for b in parse_lammps_thermo(logfile) if len(b[1]) >= min_rows]
    if not blocks:
        raise ValueError("no thermo block found in log")
    return blocks[-1]


def stage_blocks(logfile):
    return parse_lammps_thermo(logfile)


def density_stats(logfile, rho_exp=None, nblocks=5, use_fraction=0.5, conv_tol=0.005):
    cols, rows = final_stage(logfile)
    ci = {c: k for k, c in enumerate(cols)}
    rho = rows[:, ci["Density"]]
    T = rows[:, ci["Temp"]]
    P = rows[:, ci["Press"]]
    V = rows[:, ci["Volume"]] if "Volume" in ci else None
    n = len(rho)
    half = rho[: n // 2].mean(), rho[n // 2:].mean()
    tail = rho[int(n * (1 - use_fraction)):]
    blocks = [b.mean() for b in np.array_split(tail, nblocks)]
    mean, sem = float(np.mean(blocks)), float(np.std(blocks, ddof=1) / np.sqrt(nblocks)) if nblocks > 1 else 0.0
    quart = [float(q.mean()) for q in np.array_split(rho, 4)]
    out = dict(rho_gcc=mean, rho_sem=sem, rho_blocks=[float(b) for b in blocks], n_samples=int(n),
               T_mean=float(T.mean()), P_mean_bar=float(P.mean()), P_std_bar=float(P.std()),
               half_means=[float(half[0]), float(half[1])], drift=float(half[1] - half[0]), converged=bool(abs(half[1] - half[0]) < conv_tol),
               quartiles=quart, drift_pct_per_run=float(100 * (quart[-1] - quart[0]) / mean))
    if rho_exp:
        out["rho_exp"] = float(rho_exp)
        out["err_pct"] = 100.0 * (mean - rho_exp) / rho_exp
        out["within_10pct"] = bool(abs(out["err_pct"]) <= 10.0)
    if V is not None:
        m = slice(len(V) // 5, None)
        Tm = T[m].mean(); Vm = V[m]
        K = KB * Tm * Vm.mean() / Vm.var() * EV_A3_TO_GPA
        kb = []
        for b in np.array_split(Vm, nblocks):
            kb.append(KB * Tm * b.mean() / b.var() * EV_A3_TO_GPA)
        out["bulk_modulus"] = dict(K_GPa=float(K), K_sem=float(np.std(kb, ddof=1) / np.sqrt(nblocks)), K_blocks=[float(x) for x in kb],
                                   V_mean_A3=float(Vm.mean()), n=int(len(Vm)))
    return out


def trajectory_series(logfile):
    """Concatenate all thermo blocks -> dict of arrays for plotting (Step, Temp, Density, Press, PotEng).
    Steps are made monotonic across reset_timestep boundaries."""
    blocks = parse_lammps_thermo(logfile)
    out = {}
    offset, last = 0.0, None
    for cols, rows in blocks:
        if len(rows) == 0 or "Density" not in cols:
            continue
        step = rows[:, cols.index("Step")]
        if last is not None and step[0] + offset < last:
            offset = last
        for c in ("Temp", "Density", "Press", "PotEng"):
            if c in cols:
                out.setdefault(c, []).append(rows[:, cols.index(c)])
        out.setdefault("Step", []).append(step + offset)
        last = step[-1] + offset
    return {k: np.concatenate(v) for k, v in out.items()}
