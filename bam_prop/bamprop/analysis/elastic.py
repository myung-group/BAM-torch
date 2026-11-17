"""Elastic constants from direct-deformation stress data (LAMMPS pressure tensor, bar).

Convention: sigma = -P. For strain mode i (Voigt: xx yy zz yz xz xy -> 1..6) with strain e_i
(normal: box scale 1+e; shear: engineering tilt/L = gamma), C_ji = -dP_j/de_i (slope of a linear fit).
"""
import numpy as np

BAR2GPA = 1.0e-4
MODES = ["xx", "yy", "zz", "yz", "xz", "xy"]
PCOLS = ["pxx", "pyy", "pzz", "pyz", "pxz", "pxy"]


def parse_results(path):
    """Read 'DATA mode strain pxx pyy pzz pyz [pxz pxy]' lines -> {mode: array[[strain, p...]]}."""
    data = {}
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if len(t) >= 7 and t[0] == "DATA":
                vals = [float(x) for x in t[2:]]
                if len(vals) == 5:            # cubic-only legacy format (no pxz, pxy)
                    vals = vals + [0.0, 0.0]
                data.setdefault(t[1], []).append(vals[:7])
    return {m: np.array(sorted(v, key=lambda r: r[0])) for m, v in data.items()}


def fit_matrix(data):
    """Return (C 6x6 GPa from available modes, mask of fitted columns, per-column fit quality)."""
    C = np.full((6, 6), np.nan)
    quality = {}
    for i, m in enumerate(MODES):
        if m not in data or len(data[m]) < 2:
            continue
        arr = data[m]
        eps = arr[:, 0]
        for j in range(6):
            p = np.polyfit(eps, arr[:, 1 + j], 1)
            C[j, i] = -p[0] * BAR2GPA
        # residual of the diagonal component as a quality flag
        fitp = np.polyfit(eps, arr[:, 1 + i], 1)
        resid = arr[:, 1 + i] - np.polyval(fitp, eps)
        quality[m] = {"n": int(len(eps)), "rms_resid_bar": float(np.sqrt(np.mean(resid ** 2))),
                      "strains": eps.tolist(), "stress_GPa": (-arr[:, 1:7] * BAR2GPA).tolist()}     # sigma = -P, for the stress-strain plot
    return C, quality


def cubic_from_modes(C):
    """Fill a cubic 6x6 from an xx (and yz) column."""
    C11 = C[0, 0]
    C12 = np.nanmean([C[1, 0], C[2, 0]])
    C44 = C[3, 3] if not np.isnan(C[3, 3]) else np.nan
    return build_cubic(C11, C12, C44)


def build_cubic(C11, C12, C44):
    M = np.zeros((6, 6))
    for i in range(3):
        for j in range(3):
            M[i, j] = C11 if i == j else C12
    for k in range(3, 6):
        M[k, k] = C44
    return M


def symmetrize(C):
    S = 0.5 * (C + C.T)
    asym = np.nanmax(np.abs(C - C.T)) if np.isfinite(C).all() else float("nan")
    return S, float(asym)


def vrh(C):
    """Voigt-Reuss-Hill bulk/shear + E, nu from a full 6x6 stiffness (GPa)."""
    c = C
    KV = (c[0, 0] + c[1, 1] + c[2, 2] + 2 * (c[0, 1] + c[0, 2] + c[1, 2])) / 9.0
    GV = ((c[0, 0] + c[1, 1] + c[2, 2]) - (c[0, 1] + c[0, 2] + c[1, 2]) + 3 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15.0
    out = {"K_V": KV, "G_V": GV}
    try:
        s = np.linalg.inv(c)
        KR = 1.0 / (s[0, 0] + s[1, 1] + s[2, 2] + 2 * (s[0, 1] + s[0, 2] + s[1, 2]))
        GR = 15.0 / (4 * (s[0, 0] + s[1, 1] + s[2, 2]) - 4 * (s[0, 1] + s[0, 2] + s[1, 2]) + 3 * (s[3, 3] + s[4, 4] + s[5, 5]))
        out.update(K_R=KR, G_R=GR)
        K, G = 0.5 * (KV + KR), 0.5 * (GV + GR)
    except np.linalg.LinAlgError:
        K, G = KV, GV
        out.update(K_R=float("nan"), G_R=float("nan"))
    E = 9 * K * G / (3 * K + G) if (3 * K + G) != 0 else float("nan")
    nu = (3 * K - 2 * G) / (2 * (3 * K + G)) if (3 * K + G) != 0 else float("nan")
    out.update(K=K, G=G, E=E, nu=nu)
    return {k: float(v) for k, v in out.items()}


def born_stable(C):
    ev = np.linalg.eigvalsh(0.5 * (C + C.T))
    return bool(np.all(ev > 0)), ev.tolist()


def analyze(results_file, symmetry="full"):
    data = parse_results(results_file)
    Craw, quality = fit_matrix(data)
    modes = [m for m in MODES if m in data]
    if symmetry == "cubic" or set(modes) <= {"xx", "yz"}:
        C = cubic_from_modes(Craw)
        asym = float("nan")
        sym_used = "cubic"
    else:
        missing = [m for m in MODES if m not in data]
        if missing:
            raise ValueError(f"full symmetry requested but modes missing: {missing}")
        C, asym = symmetrize(Craw)
        sym_used = "full"
    stable, ev = born_stable(C)
    res = {
        "symmetry": sym_used,
        "modes": modes,
        "C_GPa": C.tolist(),
        "C_raw_GPa": [[None if np.isnan(x) else float(x) for x in row] for row in Craw],
        "asymmetry_GPa": asym,
        "C11": float(C[0, 0]), "C12": float(C[0, 1]), "C44": float(C[3, 3]),
        "C22": float(C[1, 1]), "C33": float(C[2, 2]), "C13": float(C[0, 2]), "C23": float(C[1, 2]),
        "C55": float(C[4, 4]), "C66": float(C[5, 5]),
        "born_stable": stable, "eigenvalues": ev,
        "fit_quality": quality,
    }
    res.update(vrh(C))
    if sym_used == "cubic":
        res["C_prime"] = 0.5 * (res["C11"] - res["C12"])
        res["zener_A"] = 2 * res["C44"] / (res["C11"] - res["C12"]) if res["C11"] != res["C12"] else float("nan")
    return res


def compare(res, ref):
    """Percent errors vs a reference dict {C11:..., C12:..., ...}."""
    out = {}
    for k, v in (ref or {}).items():
        if k in res and v not in (None, 0):
            out[k] = {"calc": res[k], "ref": float(v), "err_pct": 100.0 * (res[k] - float(v)) / float(v)}
    return out
