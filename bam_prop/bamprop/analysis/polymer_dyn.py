"""Segmental dynamics from medium-cell production trajectories:
heavy-atom MSD (COM corrected, multi-origin), bond-vector P2 ACF -> KWW tau, rotatable dihedral transition rate."""
import os, json
from collections import deque
import numpy as np
from ase.io import read
from scipy.optimize import curve_fit
from ..builders.polymer_graph import bonds, molecules


def read_traj(path):
    steps, boxes, X = [], [], []
    with open(path) as f:
        while True:
            ln = f.readline()
            if not ln:
                break
            step = int(f.readline()); f.readline(); n = int(f.readline()); f.readline()
            box = [list(map(float, f.readline().split()))[:2] for _ in range(3)]
            cols = f.readline().split()[2:]
            try:
                arr = np.loadtxt([f.readline() for _ in range(n)])
            except Exception:
                break
            if arr.ndim != 2 or arr.shape[0] != n:
                break
            arr = arr[np.argsort(arr[:, cols.index("id")])]
            steps.append(step); boxes.append([b[1] - b[0] for b in box])
            X.append(arr[:, [cols.index(c) for c in ("xu", "yu", "zu")]])
    return np.array(steps), np.array(boxes), np.array(X)


def kww(t, A, tau, beta):
    return A * np.exp(-(t / tau) ** beta)


def analyze(datafile, fast_traj, slow_traj, rho_file=None, timestep_ps=0.001):
    atoms0 = read(datafile, format="lammps-data", atom_style="atomic")
    sym = np.array(atoms0.get_chemical_symbols()); N = len(atoms0); mass = atoms0.get_masses()
    bi, bj, _ = bonds(atoms0)
    nmol, _, _ = molecules(atoms0)
    adj = [[] for _ in range(N)]
    for a, b in zip(bi, bj):
        adj[a].append(b)
    heavy = sym != "H"
    hadj = [[b for b in adj[a] if heavy[b]] for a in range(N)]
    hbonds = np.array([(a, b) for a in range(N) if heavy[a] for b in hadj[a] if b > a])
    sp2 = np.array([sym[a] == "C" and len(adj[a]) == 3 for a in range(N)])

    def in_ring(b, c, maxlen=7):
        dist = {b: 0}; q = deque([b])
        while q:
            a = q.popleft()
            if dist[a] >= maxlen:
                continue
            for e in hadj[a]:
                if a == b and e == c:
                    continue
                if e == c:
                    return True
                if e not in dist:
                    dist[e] = dist[a] + 1; q.append(e)
        return False

    dih = []
    for b in range(N):
        if not heavy[b] or sp2[b]:
            continue
        for c in hadj[b]:
            if c <= b or sp2[c] or in_ring(b, c):
                continue
            for a in hadj[b]:
                if a == c:
                    continue
                for e in hadj[c]:
                    if e == b or e == a:
                        continue
                    dih.append((a, b, c, e))
    dih = np.array(dih) if dih else np.zeros((0, 4), int)

    sf, bf, Xf = read_traj(fast_traj)
    ss, bs, Xs = read_traj(slow_traj)
    dt_f = (sf[1] - sf[0]) * timestep_ps if len(sf) > 1 else 0.1
    dt_s = (ss[1] - ss[0]) * timestep_ps if len(ss) > 1 else 5.0

    def mic(v, L):
        return v - L * np.round(v / L)

    def msd_curve(X, dt):
        n = len(X)
        Y = X[:, heavy, :] - (X * mass[None, :, None]).sum(1, keepdims=True) / mass.sum()
        lags = np.unique(np.round(np.logspace(0, np.log10(max(n - 1, 1)), 60)).astype(int))
        lags = lags[(lags < n) & (lags > 0)]
        out = [((Y[lag:] - Y[:-lag]) ** 2).sum(-1).mean() for lag in lags]
        return lags * dt, np.array(out)

    t_msd_f, msd_f = msd_curve(Xf, dt_f)
    t_msd_s, msd_s = msd_curve(Xs, dt_s) if len(Xs) > 3 else (np.array([]), np.array([]))

    def interp(t, y, t0):
        return float(np.interp(t0, t, y)) if len(t) and t0 <= t[-1] else float("nan")

    msd_at = {"1ps": interp(t_msd_f, msd_f, 1), "10ps": interp(t_msd_f, msd_f, 10), "100ps": interp(t_msd_f, msd_f, 100),
              "500ps": interp(t_msd_s, msd_s, 500), "1ns": interp(t_msd_s, msd_s, 1000)}
    alpha = float("nan")
    if len(t_msd_s) > 6:
        m = t_msd_s >= t_msd_s[-1] / 4
        alpha = float(np.polyfit(np.log(t_msd_s[m]), np.log(msd_s[m]), 1)[0])

    def bond_acf(X, B, boxes, dt):
        n = len(X)
        U = np.array([mic(X[k][B[:, 1]] - X[k][B[:, 0]], np.array(boxes[k])) for k in range(n)])
        U /= np.linalg.norm(U, axis=-1, keepdims=True)
        lags = np.unique(np.round(np.logspace(0, np.log10(max(n - 1, 1)), 50)).astype(int)); lags = lags[(lags < n) & (lags > 0)]
        C = [1.0] + [float((1.5 * ((U[lag:] * U[:-lag]).sum(-1)) ** 2 - 0.5).mean()) for lag in lags]
        return np.concatenate([[0.0], lags * dt]), np.array(C)

    t_acf_f, C_f = bond_acf(Xf, hbonds, bf, dt_f)
    t_acf_s, C_s = bond_acf(Xs, hbonds, bs, dt_s) if len(Xs) > 3 else (np.array([0.0]), np.array([1.0]))
    sel = t_acf_s > t_acf_f[-1]
    t_all = np.concatenate([t_acf_f, t_acf_s[sel]]); C_all = np.concatenate([C_f, C_s[sel]])
    tau_kww = beta = tau_int = float("nan"); A = 1.0
    try:
        m = (t_all > 0) & (C_all > 0.02)
        p, _ = curve_fit(kww, t_all[m], C_all[m], p0=(0.9, 10.0, 0.5), bounds=([0.2, 0.01, 0.1], [1.0, 1e6, 1.0]), maxfev=20000)
        A, tau_kww, beta = map(float, p)
        from scipy.special import gamma
        tau_int = A * tau_kww / beta * gamma(1 / beta)
    except Exception:
        pass
    C_end, t_end = float(C_all[-1]), float(t_all[-1])

    rate = float("nan"); n_trans = 0
    if len(dih) and len(Xf) > 2:
        a, b, c, e = dih.T; phis = []
        for X, L in zip(Xf, bf):
            L = np.array(L)
            b0 = mic(X[a] - X[b], L); b1 = mic(X[c] - X[b], L); b2 = mic(X[e] - X[c], L)
            n1 = np.cross(b0, b1); n2 = np.cross(-b1, b2)
            n1 /= np.linalg.norm(n1, axis=1)[:, None]; n2 /= np.linalg.norm(n2, axis=1)[:, None]
            m1 = np.cross(n1, b1 / np.linalg.norm(b1, axis=1)[:, None])
            phis.append(np.degrees(np.arctan2((m1 * n2).sum(1), (n1 * n2).sum(1))))
        phis = np.array(phis)
        st = np.full(phis.shape, -1, int)
        st[np.abs(phis) > 150] = 0; st[(phis > 30) & (phis < 90)] = 1; st[(phis < -30) & (phis > -90)] = 2
        cur = st[0].copy(); cur[cur < 0] = 0; trans = 0
        for k in range(1, len(st)):
            s = st[k]; ch = (s >= 0) & (s != cur)
            trans += int(ch.sum()); cur[ch] = s[ch]
        n_trans = trans; T_tot = (len(Xf) - 1) * dt_f * 1e-3
        rate = trans / len(dih) / T_tot if T_tot > 0 else float("nan")

    rho = float("nan")
    if rho_file and os.path.exists(rho_file):
        vals = [float(l.split()[1]) for l in open(rho_file) if l.strip() and not l.startswith("#")]
        rho = float(np.mean(vals)) if vals else float("nan")
    res = dict(N=N, n_molecules=int(nmol), rho_prod=rho, n_fast=int(len(sf)), n_slow=int(len(ss)), dt_fast_ps=float(dt_f), dt_slow_ps=float(dt_s),
               msd_A2=msd_at, msd_alpha=alpha, acf_A=A, tau_kww_ps=tau_kww, beta=beta, tau_int_ps=tau_int,
               acf_last=dict(t_ps=t_end, C=C_end), n_dihedral=int(len(dih)), dihedral_transitions=int(n_trans), dihedral_rate_per_ns=rate)
    curves = dict(t_msd_f=t_msd_f, msd_f=msd_f, t_msd_s=t_msd_s, msd_s=msd_s, t_acf=t_all, C=C_all)
    return res, curves


def plot(res, curves, path, tag=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].loglog(curves["t_msd_f"], curves["msd_f"], "o-", ms=3, label="fast dump")
    if len(curves["t_msd_s"]):
        ax[0].loglog(curves["t_msd_s"], curves["msd_s"], "s-", ms=3, label="slow dump")
    ax[0].set_xlabel("t (ps)"); ax[0].set_ylabel("segmental MSD (A$^2$)"); ax[0].set_title(f"{tag} alpha={res['msd_alpha']:.2f}"); ax[0].legend()
    t_all, C_all = curves["t_acf"], curves["C"]
    ax[1].semilogx(t_all[1:], C_all[1:], "o", ms=3, label="P2 bond ACF")
    if np.isfinite(res["tau_kww_ps"]):
        tt = np.logspace(-1, np.log10(max(t_all[-1], 1)), 100)
        ax[1].semilogx(tt, kww(tt, res["acf_A"], res["tau_kww_ps"], res["beta"]), "-", label=f"KWW tau={res['tau_kww_ps']:.0f} ps, beta={res['beta']:.2f}")
    ax[1].set_xlabel("t (ps)"); ax[1].set_ylabel("C(t)"); ax[1].set_ylim(-0.05, 1.05); ax[1].legend()
    ax[1].set_title(f"dihedral rate {res['dihedral_rate_per_ns']:.1f}/ns")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(fig)
