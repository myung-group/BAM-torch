"""Tg from stepwise-cooling density scan: bilinear fit with leave-one-out uncertainty."""
import glob, os, re
import numpy as np


def read_rho_points(d):
    T, R = [], []
    for f in glob.glob(os.path.join(d, "rho_*.dat")):
        lines = [l for l in open(f).read().strip().split("\n") if l and not l.startswith("#")]
        if not lines:
            continue
        T.append(int(re.findall(r"rho_(\d+)\.dat", f)[0]))
        R.append(float(np.mean([float(l.split()[1]) for l in lines])))
    o = np.argsort(T)
    return np.array(T)[o], np.array(R)[o]


def bilinear(T, R, minpts=3):
    best = None
    for k in range(minpts, len(T) - minpts + 1):
        p1 = np.polyfit(T[:k], R[:k], 1); p2 = np.polyfit(T[k:], R[k:], 1)
        sse = ((np.polyval(p1, T[:k]) - R[:k]) ** 2).sum() + ((np.polyval(p2, T[k:]) - R[k:]) ** 2).sum()
        if p1[0] == p2[0]:
            continue
        Tg = (p2[1] - p1[1]) / (p1[0] - p2[0])
        if best is None or sse < best[0]:
            best = (sse, k, p1, p2, Tg)
    if best is None:
        raise ValueError("bilinear fit failed (too few points)")
    return best


def fit(d, tg_exp=None):
    T, R = read_rho_points(d)
    if len(T) < 6:
        raise ValueError(f"only {len(T)} density points in {d}")
    sse, k, p1, p2, Tg = bilinear(T, R)
    loo = []
    for i in range(len(T)):
        m = np.ones(len(T), bool); m[i] = False
        try:
            loo.append(bilinear(T[m], R[m])[4])
        except Exception:
            pass
    res = dict(n_points=int(len(T)), T=T.tolist(), rho=[round(float(x), 5) for x in R], Tg_MD_K=float(Tg),
               Tg_loo_sd_K=float(np.std(loo)) if loo else float("nan"), break_between=[int(T[k - 1]), int(T[k])],
               slope_glass=float(p1[0]), slope_melt=float(p2[0]), slope_ratio=float(p2[0] / p1[0]) if p1[0] else float("nan"),
               rms_resid_mg_cc=float(np.sqrt(sse / len(T)) * 1e3), inside_range=bool(T[0] < Tg < T[-1]),
               fit_glass=[float(x) for x in p1], fit_melt=[float(x) for x in p2])
    res["clear"] = bool(res["Tg_loo_sd_K"] < 15 and res["slope_ratio"] > 1.5)
    if tg_exp:
        res["Tg_exp_K"] = float(tg_exp)
        res["offset_K"] = float(Tg - tg_exp)
    return res


def plot(res, path, tag=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    T = np.array(res["T"]); R = np.array(res["rho"]); Tg = res["Tg_MD_K"]
    fig, a = plt.subplots(figsize=(5, 4))
    a.plot(T, R, "ko", label="MD NPT")
    tt = np.linspace(T.min(), Tg, 30); a.plot(tt, np.polyval(res["fit_glass"], tt), "-", color="tab:blue", label="glass")
    tt = np.linspace(Tg, T.max(), 30); a.plot(tt, np.polyval(res["fit_melt"], tt), "-", color="tab:red", label="melt")
    a.axvline(Tg, ls="--", color="gray")
    if res.get("Tg_exp_K"):
        a.axvline(res["Tg_exp_K"], ls=":", color="green", label=f"exp {res['Tg_exp_K']:.0f} K")
    a.set_title(f"{tag} Tg(MD) = {Tg:.0f} K (LOO +/-{res['Tg_loo_sd_K']:.0f})"); a.set_xlabel("T (K)"); a.set_ylabel("density (g/cm3)")
    a.legend(fontsize=8); plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(fig)
