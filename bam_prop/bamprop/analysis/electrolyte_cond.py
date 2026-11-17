"""Ionic conductivity from MD: mobile-ion MSD -> tracer diffusion coefficient -> Nernst-Einstein conductivity -> Arrhenius.

  MSD(t)  = < |r_i(t0 + t) - r_i(t0)|^2 >   over mobile ions i and time origins t0 (unwrapped coordinates)
  D       = slope of MSD(t) / 6             fitted where the motion is diffusive (log-log slope ~ 1)
  sigma   = N q^2 e^2 D / (V kB T H_R)       Nernst-Einstein; H_R = Haven ratio (1 = uncorrelated ions, the usual MLMD estimate)
  Arrhenius: ln(sigma T) = ln A - Ea / (kB T) over the temperatures with diffusive motion -> Ea, sigma at the report temperature

The error bar of D is the standard deviation of D over `n_blocks` consecutive blocks of the production run / sqrt(n_blocks).
"""
import numpy as np

KB_EV = 8.617333262e-5          # eV/K
KB_SI = 1.380649e-23            # J/K
E_SI = 1.602176634e-19          # C


def read_dump(path):
    """LAMMPS custom dump with 'id type xu yu zu' (sorted by id) -> steps (n_f,), pos (n_f, n_atoms, 3), types (n_atoms,)."""
    steps, frames, types = [], [], None
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(f.readline())
            f.readline(); n = int(f.readline())
            f.readline(); f.readline(); f.readline(); f.readline()
            hdr = f.readline().split()[2:]
            ix = [hdr.index(c) for c in ("xu", "yu", "zu")]
            it, ii = hdr.index("type"), hdr.index("id")
            a = np.loadtxt([f.readline() for _ in range(n)], ndmin=2)
            a = a[np.argsort(a[:, ii])]
            if types is None:
                types = a[:, it].astype(int)
            if len(a) != len(types):
                break                                    # truncated last frame of a killed run
            steps.append(step); frames.append(a[:, ix])
    if not frames:
        raise ValueError(f"no frames in {path}")
    return np.array(steps), np.array(frames), types


def msd_curve(pos, n_lags=60, max_frac=0.5):
    """Multiple-time-origin MSD (A^2) at ~log-spaced lags (frames) up to max_frac of the trajectory."""
    nf = len(pos)
    lmax = max(2, int(nf * max_frac))
    lags = np.unique(np.round(np.logspace(0, np.log10(lmax), n_lags)).astype(int))
    lags = lags[(lags >= 1) & (lags < nf)]
    msd = np.array([np.mean(np.sum((pos[l:] - pos[:-l]) ** 2, axis=2)) for l in lags])
    return lags, msd


def fit_diffusion(t_ps, msd, fit_range=(0.1, 1.0)):
    """Linear fit MSD = 6 D t + c on fit_range (fractions of the largest lag). Returns D (A^2/ps), slope_loglog, window."""
    tmax = t_ps.max()
    m = (t_ps >= fit_range[0] * tmax) & (t_ps <= fit_range[1] * tmax)
    if m.sum() < 3:
        m = t_ps >= 0.5 * tmax
    p = np.polyfit(t_ps[m], msd[m], 1)
    good = m & (msd > 0)
    beta = np.polyfit(np.log(t_ps[good]), np.log(msd[good]), 1)[0] if good.sum() >= 3 else np.nan
    return dict(D_A2_ps=float(p[0] / 6.0), intercept_A2=float(p[1]), loglog_slope=float(beta),
                fit_t_ps=[float(t_ps[m].min()), float(t_ps[m].max())])


def block_D(pos, dt_frame_ps, n_blocks=4, fit_range=(0.1, 1.0)):
    nf = len(pos)
    L = nf // n_blocks
    out = []
    for b in range(n_blocks):
        seg = pos[b * L:(b + 1) * L]
        if len(seg) < 20:
            continue
        lags, msd = msd_curve(seg, n_lags=30)
        out.append(fit_diffusion(lags * dt_frame_ps, msd, fit_range)["D_A2_ps"])
    return np.array(out)


def nernst_einstein(D_A2_ps, n_ions, volume_A3, T, charge=1, haven=1.0):
    """sigma in mS/cm."""
    D = D_A2_ps * 1e-8                     # A^2/ps -> m^2/s
    V = volume_A3 * 1e-30
    sigma = n_ions * (charge * E_SI) ** 2 * D / (V * KB_SI * T * haven)      # S/m
    return float(sigma * 10.0)                                               # S/m -> mS/cm


def analyze_T(dump, T, volume_A3, dt_ps, charge=1, haven=1.0, fit_range=(0.1, 1.0), n_blocks=4, min_msd_A2=4.0):
    steps, pos, types = read_dump(dump)
    dt_frame = float(np.median(np.diff(steps))) * dt_ps
    lags, msd = msd_curve(pos)
    t = lags * dt_frame
    fit = fit_diffusion(t, msd, fit_range)
    Db = block_D(pos, dt_frame, n_blocks, fit_range)
    D = fit["D_A2_ps"]
    D_err = float(Db.std(ddof=1) / np.sqrt(len(Db))) if len(Db) > 1 else float("nan")
    n = pos.shape[1]
    msd_end = float(msd[-1])
    diffusive = bool(msd_end >= min_msd_A2 and 0.7 <= fit["loglog_slope"] <= 1.3 and D > 0)
    sig = nernst_einstein(D, n, volume_A3, T, charge, haven)
    return dict(T_K=float(T), n_ions=int(n), n_frames=int(len(pos)), dt_frame_ps=dt_frame, prod_ps=float((steps[-1] - steps[0]) * dt_ps),
                volume_A3=float(volume_A3), msd_t_ps=[float(x) for x in t], msd_A2=[float(x) for x in msd], msd_end_A2=msd_end,
                D_A2_ps=D, D_err_A2_ps=D_err, D_cm2_s=D * 1e-4, D_err_cm2_s=D_err * 1e-4, D_blocks_A2_ps=[float(x) for x in Db],
                loglog_slope=fit["loglog_slope"], fit_t_ps=fit["fit_t_ps"], diffusive=diffusive,
                sigma_mS_cm=sig, sigma_err_mS_cm=sig * D_err / D if D > 0 and np.isfinite(D_err) else float("nan"))


def arrhenius(rows, report_T=300.0):
    """rows: per-T dicts (diffusive ones are used). Fit ln(sigma T) and ln D vs 1/T."""
    use = [r for r in rows if r.get("diffusive") and r["sigma_mS_cm"] > 0]
    if len(use) < 2:
        return {"n_points": len(use), "note": "fewer than 2 temperatures with diffusive ion motion: no Arrhenius fit"}
    T = np.array([r["T_K"] for r in use]); s = np.array([r["sigma_mS_cm"] for r in use]); D = np.array([r["D_cm2_s"] for r in use])
    x = 1.0 / T
    ps = np.polyfit(x, np.log(s * T), 1, full=False)
    pd = np.polyfit(x, np.log(D), 1)
    Ea = -ps[0] * KB_EV
    out = dict(n_points=int(len(use)), T_used_K=[float(t) for t in T], Ea_eV=float(Ea), Ea_D_eV=float(-pd[0] * KB_EV),
               lnA_sigmaT=float(ps[1]), report_T_K=float(report_T),
               sigma_report_mS_cm=float(np.exp(np.polyval(ps, 1.0 / report_T)) / report_T),
               D_report_cm2_s=float(np.exp(np.polyval(pd, 1.0 / report_T))))
    if len(use) >= 3:
        res = np.log(s * T) - np.polyval(ps, x)
        cov = np.polyfit(x, np.log(s * T), 1, cov=True)[1]
        out["Ea_err_eV"] = float(np.sqrt(cov[0, 0]) * KB_EV)
        out["r2"] = float(1 - (res ** 2).sum() / ((np.log(s * T) - np.log(s * T).mean()) ** 2).sum())
    return out


def compare(arr, ref):
    """Reference: {sigma_mS_cm: value at report_T, Ea_eV: value}."""
    out = {}
    if not ref or "Ea_eV" not in arr:
        return out
    if ref.get("sigma_mS_cm"):
        c, r = arr["sigma_report_mS_cm"], float(ref["sigma_mS_cm"])
        out["sigma"] = dict(calc=c, ref=r, err_pct=100 * (c - r) / r, ratio=c / r)
    if ref.get("Ea_eV"):
        c, r = arr["Ea_eV"], float(ref["Ea_eV"])
        out["Ea"] = dict(calc=c, ref=r, err_pct=100 * (c - r) / r)
    return out
