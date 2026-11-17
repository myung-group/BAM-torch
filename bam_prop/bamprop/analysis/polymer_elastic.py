"""Isotropic elastic moduli of a glassy polymer cell from 13 stress blocks (ref + 6 modes x +/- strain).

Files stress_<name>.dat written by `fix ave/time ... file` with columns: step pxx pyy pzz pxy pxz pyz (bar).
sigma = -P. Normal mode a (x/y/z): C_aa = -dP_aa/de, C_ab = -dP_bb/de (b != a). Shear mode ab: G = -dP_ab/dgamma.
"""
import os, glob
import numpy as np

BAR2GPA = 1e-4
NAMES = ["xp", "xm", "yp", "ym", "zp", "zm", "xyp", "xym", "xzp", "xzm", "yzp", "yzm"]
COL = {"pxx": 1, "pyy": 2, "pzz": 3, "pxy": 4, "pxz": 5, "pyz": 6}


def read_block(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    arr = np.array([[float(x) for x in r] for r in rows])
    if arr.size == 0:
        raise ValueError(f"{path}: no averaged stress rows (fix ave/time produced no output)")
    return arr.mean(0), arr.std(0) / np.sqrt(max(1, len(arr)))


def analyze(d, eps=0.01):
    P = {}
    for n in ["ref"] + NAMES:
        f = os.path.join(d, f"stress_{n}.dat")
        if not os.path.exists(f):
            raise FileNotFoundError(f)
        P[n] = read_block(f)[0]
    C11, C12, G = [], [], []
    for ax, (pa, others) in {"x": ("pxx", ["pyy", "pzz"]), "y": ("pyy", ["pxx", "pzz"]), "z": ("pzz", ["pxx", "pyy"])}.items():
        dP = (P[f"{ax}p"] - P[f"{ax}m"]) / (2 * eps)
        C11.append(-dP[COL[pa]] * BAR2GPA)
        for ob in others:
            C12.append(-dP[COL[ob]] * BAR2GPA)
    for sh in ("xy", "xz", "yz"):
        dP = (P[f"{sh}p"] - P[f"{sh}m"]) / (2 * eps)
        G.append(-dP[COL["p" + sh]] * BAR2GPA)
    C11m, C12m, C44m = float(np.mean(C11)), float(np.mean(C12)), float(np.mean(G))
    K = (C11m + 2 * C12m) / 3
    G_iso = 0.5 * (0.5 * (C11m - C12m) + C44m)          # average of the two independent shear estimates
    E = 9 * K * G_iso / (3 * K + G_iso)
    nu = (3 * K - 2 * G_iso) / (2 * (3 * K + G_iso))
    return dict(strain=eps, C11_GPa=C11m, C12_GPa=C12m, C44_GPa=C44m, C11_components=C11, C12_components=C12, C44_components=G,
                C11_sd=float(np.std(C11)), C12_sd=float(np.std(C12)), C44_sd=float(np.std(G)),
                K_GPa=float(K), G_GPa=float(G_iso), E_GPa=float(E), nu=float(nu),
                G_from_C11C12=float(0.5 * (C11m - C12m)), G_from_shear=C44m,
                ref_pressure_bar=[float(x) for x in P["ref"][1:]])
