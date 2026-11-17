"""results.json -> figures (PNG) + self-contained HTML report + short Markdown summary."""
import base64, json, html
from pathlib import Path
import numpy as np
from .util import read_json, now
from .loop.dft import cost_text


def _fig_start():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------- figures
def al_figures(res, w):
    plt = _fig_start()
    figs = {}
    keys = ["C11", "C12", "C44"] if res.get("symmetry") == "cubic" else ["C11", "C22", "C33", "C12", "C13", "C23", "C44", "C55", "C66"]
    sets = [(k, res[k]) for k in ("elastic_0K", "elastic_finite_T") if k in res]
    if sets:
        fig, ax = plt.subplots(figsize=(1.1 * len(keys) + 2, 3.8))
        x = np.arange(len(keys)); wdt = 0.8 / (len(sets) + 1)
        for i, (lab, r) in enumerate(sets):
            ax.bar(x + i * wdt, [r.get(k, np.nan) for k in keys], wdt, label=("0 K" if lab == "elastic_0K" else f"{r.get('T_K', 0):.0f} K"))
        refs = {}
        for lab, r in sets:
            for k, v in r.get("vs_reference", {}).items():
                refs[k] = v["ref"]
        if refs:
            ax.bar(x + len(sets) * wdt, [refs.get(k, np.nan) for k in keys], wdt, label="reference", color="gray", alpha=0.6)
        ax.set_xticks(x + wdt * len(sets) / 2); ax.set_xticklabels(keys); ax.set_ylabel("GPa"); ax.legend(fontsize=8)
        ax.set_title(f"{res['name']}: elastic constants ({res['model']})")
        plt.tight_layout(); p = Path(w) / "fig_elastic.png"; plt.savefig(p, dpi=130); plt.close(fig)
        figs["elastic"] = str(p)
    return figs


def poly_figures(res, w):
    plt = _fig_start()
    figs = {}
    logf = Path(w) / "01_equil" / "log.equil"
    if logf.exists():
        from .analysis.polymer_density import trajectory_series
        try:
            s = trajectory_series(logf)
            dt = res.get("timestep_ps", 0.001)
            t = s["Step"] * 0.001
            fig, ax = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True)
            ax[0].plot(t, s["Density"], lw=0.8); ax[0].set_ylabel("density (g/cm3)")
            if "density" in res and res["density"].get("rho_exp"):
                ax[0].axhline(res["density"]["rho_exp"], ls="--", color="green", label=f"exp {res['density']['rho_exp']}")
                ax[0].legend(fontsize=8)
            ax[1].plot(t, s["Temp"], lw=0.8, color="tab:red"); ax[1].set_ylabel("T (K)"); ax[1].set_xlabel("time (ps)")
            ax[0].set_title(f"{res['name']}: equilibration ({res['model']})")
            plt.tight_layout(); p = Path(w) / "fig_density.png"; plt.savefig(p, dpi=130); plt.close(fig)
            figs["density"] = str(p)
        except Exception:
            pass
    for key, path in (("tg", "02_tg/tg_fit.png"), ("dynamics", "03_dynamics/dyn.png")):
        p = Path(w) / path
        if p.exists():
            figs[key] = str(p)
    st = read_json(Path(w) / "01_equil" / "static.json")
    if st and "rdf" in st:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        r = np.array(st["r_A"])
        for k, g in st["rdf"].items():
            if k != "all":
                ax.plot(r, g, lw=1, label=k)
        ax.set_xlabel("r (A)"); ax.set_ylabel("intermolecular g(r)"); ax.legend(fontsize=8); ax.set_xlim(2, r.max())
        plt.tight_layout(); p = Path(w) / "fig_rdf.png"; plt.savefig(p, dpi=130); plt.close(fig)
        figs["rdf"] = str(p)
    return figs


# ---------------------------------------------------------------- HTML
CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222;line-height:1.45}
h1{font-size:1.5rem;border-bottom:2px solid #ddd;padding-bottom:6px} h2{font-size:1.15rem;margin-top:28px;color:#333}
table{border-collapse:collapse;margin:8px 0;font-size:0.93rem} th,td{border:1px solid #ccc;padding:4px 10px;text-align:left}
th{background:#f3f3f3} .ok{color:#1a7f37;font-weight:600} .warn{color:#b26a00;font-weight:600} .fail{color:#c1121f;font-weight:600}
.note{background:#fff8e1;border-left:4px solid #f0b429;padding:8px 12px;margin:8px 0} .muted{color:#666;font-size:0.85rem}
img{max-width:100%;border:1px solid #eee;margin:6px 0} code{background:#f5f5f5;padding:1px 4px;border-radius:3px}
"""


def electrolyte_figures(res, w):
    plt = _fig_start()
    figs = {}
    rows = res.get("per_T", [])
    if rows:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        cm = plt.get_cmap("plasma")
        for i, r in enumerate(rows):
            c = cm(0.1 + 0.8 * i / max(1, len(rows) - 1))
            t, m = np.array(r["msd_t_ps"]), np.array(r["msd_A2"])
            ax[0].plot(t, m, color=c, label=f"{r['T_K']:.0f} K" + ("" if r["diffusive"] else " (not diffusive)"))
            ax[1].loglog(t[t > 0], m[t > 0], color=c)
            lo, hi = r["fit_t_ps"]
            tt = np.linspace(lo, hi, 20)
            ax[0].plot(tt, 6 * r["D_A2_ps"] * tt + (m[t >= lo][0] - 6 * r["D_A2_ps"] * lo if (t >= lo).any() else 0), "k:", lw=0.8)
        tt = np.logspace(np.log10(max(1e-3, min(r["msd_t_ps"][0] for r in rows))), np.log10(max(r["msd_t_ps"][-1] for r in rows)), 10)
        ax[1].loglog(tt, tt * (rows[-1]["msd_A2"][-1] / rows[-1]["msd_t_ps"][-1]), "k--", lw=0.8, label="slope 1 (diffusive)")
        ax[0].set_xlabel("lag time (ps)"); ax[0].set_ylabel(f"{res.get('mobile_ion', 'ion')} MSD (A$^2$)"); ax[0].legend(fontsize=8)
        ax[1].set_xlabel("lag time (ps)"); ax[1].set_ylabel("MSD (A$^2$)"); ax[1].legend(fontsize=8)
        plt.tight_layout(); p = Path(w) / "fig_msd.png"; plt.savefig(p, dpi=130); plt.close(fig)
        figs["msd"] = str(p)
        arr = res.get("arrhenius", {})
        fig, ax = plt.subplots(figsize=(5.2, 3.9))
        for r in rows:
            if r["sigma_mS_cm"] > 0:
                ax.errorbar(1000 / r["T_K"], r["sigma_mS_cm"], yerr=r.get("sigma_err_mS_cm") if np.isfinite(r.get("sigma_err_mS_cm", np.nan)) else None,
                            fmt="o" if r["diffusive"] else "x", color="C0" if r["diffusive"] else "gray", capsize=3)
        if "Ea_eV" in arr:
            T = np.linspace(min(arr["report_T_K"], min(arr["T_used_K"])), max(arr["T_used_K"]), 50)
            ax.plot(1000 / T, np.exp(arr["lnA_sigmaT"] - arr["Ea_eV"] / (8.617333262e-5 * T)) / T, "C0-", lw=1,
                    label=f"Ea = {arr['Ea_eV']:.3f} eV")
            ax.plot(1000 / arr["report_T_K"], arr["sigma_report_mS_cm"], "C3*", ms=11,
                    label=f"{arr['report_T_K']:.0f} K: {arr['sigma_report_mS_cm']:.3g} mS/cm")
        ref = (res.get("vs_reference") or {}).get("sigma")
        if ref:
            ax.plot(1000 / arr["report_T_K"], ref["ref"], "ks", mfc="none", ms=9, label=f"reference {ref['ref']:.3g} mS/cm")
        ax.set_yscale("log"); ax.set_xlabel("1000 / T (1/K)"); ax.set_ylabel("conductivity (mS/cm)")
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "no Arrhenius fit: fewer than 2 diffusive temperatures\n(x = not diffusive)", transform=ax.transAxes, ha="center", fontsize=8, color="gray")
        ax.set_title(f"{res['name']}: {res.get('mobile_ion')} conductivity ({res['model']})", fontsize=9)
        plt.tight_layout(); p = Path(w) / "fig_arrhenius.png"; plt.savefig(p, dpi=130); plt.close(fig)
        figs["arrhenius"] = str(p)
    return figs


def _electrolyte_body(res):
    parts = []
    st = res.get("structure", {})
    parts.append("<h2>Structure</h2>" + _table([[st.get("composition"), st.get("n_atoms"), " x ".join(str(x) for x in (st.get("supercell") or [])),
                                                  f"{res.get('mobile_ion')} ({st.get('n_mobile')})", _fmt(st.get("density_gcc"), 3)]],
                                                ["composition", "atoms", "supercell", "mobile ion (count)", "input density (g/cm3)"]))
    c = res.get("cell_0K")
    if c:
        parts.append("<h2>0 K cell</h2>" + _table([[_fmt(c["lx"], 3), _fmt(c["ly"], 3), _fmt(c["lz"], 3), _fmt(c["volume_A3"], 1), _fmt(c.get("density_gcc"), 3),
                                                   _fmt(c["pressure_bar"], 0)]], ["lx (A)", "ly (A)", "lz (A)", "volume (A^3)", "density (g/cm3)", "residual P (bar)"]))
    rows = [[_fmt(r["T_K"], 0), _fmt(r.get("volume_change_pct"), 1), _fmt(r["prod_ps"], 0), _fmt(r["msd_end_A2"], 1), _fmt(r["loglog_slope"], 2),
             f"{r['D_cm2_s']:.3e} &plusmn; {r['D_err_cm2_s']:.1e}" if np.isfinite(r["D_err_cm2_s"]) else f"{r['D_cm2_s']:.3e}",
             f"{r['sigma_mS_cm']:.3g}", '<span class="ok">yes</span>' if r["diffusive"] else '<span class="fail">no</span>'] for r in res.get("per_T", [])]
    parts.append("<h2>Diffusion and conductivity per temperature</h2>" +
                 _table(rows, ["T (K)", "dV vs 0 K (%)", "production (ps)", "MSD at max lag (A^2)", "log-log slope", "D (cm^2/s)", "sigma (mS/cm)", "diffusive"]))
    a = res.get("arrhenius", {})
    if "Ea_eV" in a:
        er = f" &plusmn; {a['Ea_err_eV']:.3f}" if "Ea_err_eV" in a else ""
        vs = res.get("vs_reference") or {}
        rr = [["Ea (eV)", f"{a['Ea_eV']:.3f}{er}", _fmt(vs.get("Ea", {}).get("ref"), 3), _fmt(vs.get("Ea", {}).get("err_pct"), 1)],
              [f"sigma at {a['report_T_K']:.0f} K (mS/cm)", f"{a['sigma_report_mS_cm']:.3g}", _fmt(vs.get("sigma", {}).get("ref"), 3),
               _fmt(vs.get("sigma", {}).get("err_pct"), 1)],
              [f"D at {a['report_T_K']:.0f} K (cm^2/s)", f"{a['D_report_cm2_s']:.3e}", "", ""]]
        parts.append(f"<h2>Arrhenius ({a['n_points']} temperatures)</h2>" + _table(rr, ["quantity", "MLMD", "reference", "error (%)"]))
    else:
        parts.append(f"<p class=\"fail\">{html.escape(a.get('note', 'no Arrhenius fit'))}</p>")
    parts.append("<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in res.get("notes", [])) + "</ul>")
    return "\n".join(parts)


def _img(path):
    p = Path(path)
    if not p.exists():
        return ""
    b = base64.b64encode(p.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" alt="{p.name}">'


def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return "nan" if np.isnan(v) else f"{v:.{nd}f}"
    return html.escape(str(v))


def _table(rows, header):
    h = "<tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in header) + "</tr>"
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table>{h}{b}</table>"


def quinone_figures(res, w):
    """E_ads per structure (grouped by quinone) and, when reference values exist, MLP-vs-DFT parity."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    figs = {}
    rows = res.get("structures", [])
    key = "e_adiab" if any(r.get("e_adiab") is not None for r in rows) else "e_vert"
    have = [r for r in rows if r.get(key) is not None]
    if have:
        have = sorted(have, key=lambda r: (r["formula_quinone"], r[key]))
        species = sorted({r["formula_quinone"] for r in have})
        cmap = plt.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(max(6, min(16, 0.12 * len(have) + 4)), 4))
        for k, r in enumerate(have):
            ax.bar(k, r[key], color=cmap(species.index(r["formula_quinone"]) % 10), width=0.85)
        for sp in species:
            ax.bar(0, 0, color=cmap(species.index(sp) % 10), label=sp)
        ax.set_ylabel(("adiabatic" if key == "e_adiab" else "vertical") + " CO$_2$ binding energy (eV)")
        ax.set_xlabel("structure (sorted within each quinone)"); ax.set_xticks([])
        ax.legend(fontsize=7, ncol=3, frameon=False); ax.set_title(f"{res.get('name')} - model {res.get('model')} (raw MLP values)")
        fig.tight_layout(); f = Path(w) / "fig_quinone_eads.png"; fig.savefig(f, dpi=130); plt.close(fig)
        figs["CO2 binding energy per structure"] = str(f)
    pairs = [(k, rk) for k, rk in (("e_vert", "e_vert_dft"), ("e_adiab", "e_adiab_dft")) if sum(1 for r in rows if r.get(k) is not None and r.get(rk) is not None) >= 2]
    if pairs:
        fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4.2), squeeze=False)
        for ax, (k, rk) in zip(axes[0], pairs):
            x = np.array([r[rk] for r in rows if r.get(k) is not None and r.get(rk) is not None])
            y = np.array([r[k] for r in rows if r.get(k) is not None and r.get(rk) is not None])
            off = (y - x).mean()
            ax.scatter(x, y, s=14, alpha=0.7, label="raw")
            ax.scatter(x, y - off, s=14, alpha=0.7, marker="x", label=f"offset {off:+.3f} eV removed")
            lo, hi = min(x.min(), (y - off).min(), y.min()), max(x.max(), (y - off).max(), y.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1); ax.set_xlabel(f"DFT {k.replace('e_', 'E_')} (eV)"); ax.set_ylabel("MLP (eV)")
            ax.set_title(f"{k.replace('e_', 'E_')}: MAE {np.abs(y - x).mean():.3f}, offset-free {np.abs(y - x - off).mean():.3f} eV", fontsize=9)
            ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); f = Path(w) / "fig_quinone_parity.png"; fig.savefig(f, dpi=130); plt.close(fig)
        figs["MLP vs DFT reference"] = str(f)
    return figs


def _quinone_body(res):
    parts = []
    rows = res.get("structures", [])
    sp = {}
    for r in rows:
        sp[r["formula_quinone"]] = sp.get(r["formula_quinone"], 0) + 1
    parts.append("<h2>Inputs</h2><p>" + f"{len(rows)} Q(CO<sub>2</sub>)<sup>2&minus;</sup> complexes: " + ", ".join(f"{k} &times;{v}" for k, v in sorted(sp.items())) +
                 (f" &middot; {len(res.get('skipped_inputs', []))} input(s) skipped (not exactly one bound CO<sub>2</sub>)" if res.get("skipped_inputs") else "") + "</p>")
    c = res.get("co2_free")
    if c:
        parts.append("<h2>Free CO<sub>2</sub> reference</h2>" + _table([[_fmt(c["e_mlp"], 4), _fmt(c.get("e_dft"), 4), _fmt(c.get("offset_eV"), 3)]],
                                                                       ["E MLP (eV)", "E DFT (eV)", "MLP &minus; DFT (eV)"]))
    acc = res.get("accuracy", {})
    arows = [[k.replace("e_", "E_"), v["n"], f"{v['mae']:.3f}", f"{v['bias']:+.3f}", f"{v['mae_offset_removed']:.3f}", f"{v['same_sign']}/{v['n']}", _fmt(v.get("r"), 4)]
             for k, v in acc.items() if isinstance(v, dict)]
    if arows:
        parts.append("<h2>Accuracy vs reference</h2>" + _table(arows, ["quantity", "n", "MAE (eV)", "bias (eV)", "MAE after removing the constant offset (eV)", "same sign", "R"]) +
                     (f"<p>Force MAE on the labelled complexes: {acc['force_mae_eV_A']:.4f} eV/&Aring;.</p>" if "force_mae_eV_A" in acc else "") +
                     '<p class="muted">A bias shared by every structure is a reference-energy offset, not a shape error: compare the offset-free MAE.</p>')
    if res.get("verdicts"):
        parts.append("<h2>After relaxation</h2><p>" + ", ".join(f"<b>{k}</b> {v}" for k, v in res["verdicts"].items()) + "</p>")
    if res.get("minima"):
        m = res["minima"]
        parts.append(f"<h2>Distinct minima ({len(m)})</h2>" + _table([[x["formula_quinone"], x["n_structures"], f"{x['e_adiab']:.4f}", _fmt(x.get("d_CO2"), 3), f"{x['spread_meV']:.1f}"] for x in m],
                                                                  ["quinone", "structures", "E_adiab raw (eV)", "d(C&ndash;O) (&Aring;)", "spread (meV)"]))
    srows = [[r["name"], r["formula_quinone"], _fmt(r.get("d_CO2_start"), 3), _fmt(r.get("e_vert"), 4), r.get("verdict", "-"), _fmt(r.get("d_CO2_final"), 3),
              _fmt(r.get("e_adiab"), 4), _fmt(r.get("e_adiab_co2ref"), 4), _fmt(r.get("e_adiab_dft", r.get("e_vert_dft")), 4)] for r in rows[:400]]
    parts.append("<h2>Structures</h2>" + _table(srows, ["name", "quinone", "d start (&Aring;)", "E_vert (eV)", "verdict", "d final (&Aring;)", "E_adiab raw (eV)", "E_adiab CO2-ref (eV)", "DFT ref (eV)"]))
    return "\n".join(parts)


def resources_rows(state):
    """[(step, wall min, GPU peak GB, host RSS GB, ms/step, atoms)] from the resources.json of every finished job."""
    rows = []
    for name, st in (state or {}).get("steps", {}).items():
        r = st.get("resources")
        if not r:
            continue
        rows.append((name, r.get("wall_s", 0) / 60.0, (r["gpu_peak_MiB"] / 1024.0) if r.get("gpu_peak_MiB") is not None else None,
                     (r["host_peak_rss_MB"] / 1024.0) if r.get("host_peak_rss_MB") else None, r.get("ms_per_step"), r.get("atoms")))
    return rows


def resources_lines(state):
    rows = resources_rows(state)
    if not rows:
        return []
    L = ["", "## Resources (per job: wall time, peak GPU memory of this job's processes, peak host RSS, LAMMPS throughput)"]
    for name, wall, gpu, rss, ms, nat in rows:
        L.append(f"- {name}: {wall:.1f} min" + (f", GPU peak {gpu:.1f} GB" if gpu is not None else "") + (f", host RSS {rss:.1f} GB" if rss else "")
                 + (f", LAMMPS {ms:.1f} ms/step ({nat} atoms)" if ms else ""))
    tot = sum(r[1] for r in rows); gmax = max((r[2] for r in rows if r[2] is not None), default=None)
    L.append(f"- total {tot:.1f} min" + (f", largest GPU footprint {gmax:.1f} GB" if gmax is not None else ""))
    return L


def _resources_section(state):
    rows = resources_rows(state)
    if not rows:
        return ""
    body = _table([[html.escape(n), f"{w:.1f}", "" if g is None else f"{g:.1f}", "" if r is None else f"{r:.1f}", "" if m is None else f"{m:.1f}", "" if a is None else str(a)]
                   for n, w, g, r, m, a in rows], ["step", "wall (min)", "GPU peak (GB)", "host RSS (GB)", "LAMMPS ms/step", "atoms"])
    return "<h2>Resources</h2>" + body


def _gates_section(state):
    rows = []
    for name, st in state.get("steps", {}).items():
        v = st.get("verify", {})
        status = st.get("status", "?")
        cls = {"done": "ok", "failed": "fail", "dry": "muted", "skipped": "warn"}.get(status, "warn")
        lines = []
        for c in v.get("checks", []):
            k = "ok" if c["ok"] else c["level"]
            lines.append(f'<span class="{k}">{"ok" if c["ok"] else c["level"].upper()}</span> {html.escape(c["name"])}: {html.escape(c["detail"])}')
        rows.append([html.escape(name), f'<span class="{cls}">{status}</span>', html.escape(str(st.get("jobid", ""))), "<br>".join(lines)])
    return _table(rows, ["step", "status", "job", "gates"])


def _al_body(res):
    parts = []
    st = res.get("structure", {})
    parts.append("<h2>Structure</h2>" + _table([[st.get("composition"), st.get("n_atoms"), " x ".join(f"{x:.3f}" for x in st.get("cell_lengths_A", [])),
                                                  res.get("symmetry")]], ["composition", "atoms", "cell (A)", "symmetry used"]))
    if "lattice_0K" in res:
        l = res["lattice_0K"]
        row = [_fmt(l.get("a_A"), 4), _fmt(l.get("a_ref_A"), 4), _fmt(l.get("a_err_pct"), 2)]
        parts.append("<h2>0 K lattice</h2>" + _table([row], ["a (A)", "reference", "error (%)"]))
    for key, title in (("elastic_0K", "Elastic constants, 0 K (static)"), ("elastic_finite_T", "Elastic constants, finite T (MD)")):
        if key not in res:
            continue
        r = res[key]
        t = f" at {r['T_K']:.0f} K" if "T_K" in r else ""
        keys = ["C11", "C12", "C44"] if r["symmetry"] == "cubic" else ["C11", "C22", "C33", "C12", "C13", "C23", "C44", "C55", "C66"]
        vs = r.get("vs_reference", {})
        rows = [[k, _fmt(r[k]), _fmt(vs.get(k, {}).get("ref")), _fmt(vs.get(k, {}).get("err_pct"), 1)] for k in keys]
        rows += [["K (VRH)", _fmt(r["K"]), "", ""], ["G (VRH)", _fmt(r["G"]), "", ""], ["E", _fmt(r["E"]), "", ""], ["nu", _fmt(r["nu"], 3), "", ""]]
        stab = '<span class="ok">Born stable</span>' if r["born_stable"] else '<span class="fail">Born UNSTABLE (negative eigenvalue)</span>'
        extra = f" &middot; max asymmetry {r['asymmetry_GPa']:.2f} GPa" if r["symmetry"] == "full" and np.isfinite(r["asymmetry_GPa"]) else ""
        parts.append(f"<h2>{title}{t}</h2>" + _table(rows, ["constant", "GPa", "reference", "error (%)"]) + f"<p>{stab}{extra}</p>")
    return "\n".join(parts)


def _poly_body(res):
    parts = []
    c = res.get("cell", {})
    parts.append("<h2>Cell</h2>" + _table([[c.get("n_mol"), c.get("atoms_per_mol"), c.get("total_atoms"), c.get("family"), _fmt(c.get("mw_per_mol"), 1)]],
                                           ["chains", "atoms/chain", "atoms", "family", "M (g/mol)"]))
    d = res.get("density")
    if d:
        rows = [[_fmt(res.get("temperature_K"), 0), f"{d['rho_gcc']:.4f} &plusmn; {d['rho_sem']:.4f}", _fmt(d.get("rho_exp"), 4), _fmt(d.get("err_pct"), 2),
                 '<span class="ok">within &plusmn;10 %</span>' if d.get("within_10pct") else ('<span class="warn">outside &plusmn;10 %</span>' if "err_pct" in d else "-"),
                 f"{d['drift']:+.4f}", f"{d['P_mean_bar']:.0f}"]]
        parts.append("<h2>Density</h2>" + _table(rows, ["T (K)", "rho MD (g/cm3)", "rho exp", "error (%)", "gate", "drift half/half", "&lt;P&gt; (bar)"]))
    if "bulk_modulus" in res:
        b = res["bulk_modulus"]
        parts.append("<h2>Bulk modulus (volume fluctuation)</h2>" + _table([[f"{b['K_GPa']:.2f} &plusmn; {b['K_sem']:.2f}", b["n"]]], ["K (GPa)", "samples"]))
    if "static" in res:
        s = res["static"]
        ffv = s.get("ffv", {})
        rows = [[k, f"{v['mean']:.4f} &plusmn; {v['std']:.4f}"] for k, v in ffv.items()]
        parts.append("<h2>Static structure</h2>" + _table([[f"{s['Rg_A']['mean']:.2f} &plusmn; {s['Rg_A']['std']:.2f}", f"{s['Ree_A']['mean']:.1f}", s["n_frames"]]], ["Rg (A)", "end-to-end (A)", "frames"])
                     + _table(rows, ["probe radius (A)", "fractional free volume"]))
    if "tg" in res:
        t = res["tg"]
        parts.append("<h2>Glass transition (stepwise cooling)</h2>" + _table([[f"{t['Tg_MD_K']:.0f} &plusmn; {t['Tg_loo_sd_K']:.0f}", _fmt(t.get("Tg_exp_K"), 0), _fmt(t.get("offset_K"), 0),
                                                                              f"{t['slope_ratio']:.2f}", "yes" if t["clear"] else "no"]], ["Tg MD (K)", "Tg exp", "offset (K)", "slope ratio", "clear kink"]))
    if "dynamics" in res:
        y = res["dynamics"]
        parts.append("<h2>Segmental dynamics</h2>" + _table([[f"{y['rho_prod']:.4f}", _fmt(y["tau_kww_ps"], 0), _fmt(y["beta"], 2), _fmt(y["tau_int_ps"], 0),
                                                              _fmt(y["msd_A2"].get("100ps")), _fmt(y["msd_A2"].get("1ns")), _fmt(y["msd_alpha"], 2), _fmt(y["dihedral_rate_per_ns"], 1)]],
                                                            ["rho", "tau_KWW (ps)", "beta", "tau_int (ps)", "MSD 100 ps (A2)", "MSD 1 ns", "alpha", "dihedral rate (/ns)"]))
    if "elastic" in res:
        e = res["elastic"]
        parts.append("<h2>Elastic moduli (glass, NVT)</h2>" + _table([[f"{e['C11_GPa']:.2f} &plusmn; {e['C11_sd']:.2f}", f"{e['C12_GPa']:.2f} &plusmn; {e['C12_sd']:.2f}", f"{e['C44_GPa']:.2f} &plusmn; {e['C44_sd']:.2f}",
                                                                      f"{e['K_GPa']:.2f}", f"{e['G_GPa']:.2f}", f"{e['E_GPa']:.2f}", f"{e['nu']:.3f}"]],
                                                                    ["C11", "C12", "C44", "K", "G", "E (GPa)", "nu"]))
    sc = res.get("structure_check", {})
    if sc:
        parts.append("<h2>Structure sanity (final snapshot)</h2>" + _table([[f"{sc.get('min_distance_A', float('nan')):.3f}", sc.get("pairs_below_0p85A"), sc.get("n_molecules"), sc.get("n_molecules_expected", "-")]],
                                                                           ["min distance (A)", "pairs &lt; 0.85 A", "molecules", "expected"]))
    return "\n".join(parts)


VERDICT_TEXT = {
    "trusted": ("ok", "TRUSTED - accuracy targets met and the model is inside its training domain for this run"),
    "trusted_warn": ("warn", "WARN - no enabled trigger fired, but the uncertainty trigger is off and the committee finds many uncertain frames"),
    "rerun_longer": ("warn", "NOT DECIDED - the property run is not converged: run it longer before fine-tuning"),
    "finetune": ("warn", "NOT TRUSTED YET - a fine-tuning round was triggered"),
    "finetune_blocked": ("fail", "NOT TRUSTED - fine-tuning is needed but cannot start (assets missing, see below)"),
    "stop_max_iterations": ("fail", "NOT TRUSTED - loop stopped at the iteration limit"),
    "stop_no_progress": ("fail", "NOT TRUSTED - another data round did not move the result"),
}


def _loop_info(w):
    """Closed-loop state of a run directory (None when the loop is off or has not decided yet)."""
    w = Path(w)
    d = read_json(w / "loop" / "decision.json")
    if d is None:
        return None
    info = dict(decision=d, selection=read_json(w / "loop" / "03_select" / "selection.json"),
                dataset=read_json(w / "loop" / "04_dataset" / "dataset.json"), ft_eval=read_json(w / "loop" / "05_finetune" / "ft_eval.json"),
                rerun=read_json(w / "loop" / "rerun.json"), approved=(w / "loop" / "APPROVED").exists(),
                declined=(w / "loop" / "DECLINED").exists(),
                pending=(w / "loop" / "APPROVAL_REQUEST.md").exists() and not (w / "loop" / "APPROVED").exists() and not (w / "loop" / "DECLINED").exists())
    cfg = read_json(w / "config_used.json", {})
    parent = (cfg.get("loop") or {}).get("parent")
    if parent and not Path(parent).is_absolute():
        parent = str((w / parent).resolve())                       # stored relative to the run folder
    if parent and (Path(parent) / "loop" / "decision.json").exists():
        info["parent"] = dict(path=parent, errors=read_json(Path(parent) / "loop" / "decision.json", {}).get("errors", {}),
                              model=read_json(Path(parent) / "config_used.json", {}).get("model"))
    return info


def _loop_section(w):
    info = _loop_info(w)
    if info is None:
        return ""
    d = info["decision"]
    cls, text = VERDICT_TEXT.get(d["verdict"], ("warn", d["verdict"]))
    parts = [f'<h2>Closed loop (iteration {d["iteration"]})</h2><p><span class="{cls}">{html.escape(text)}</span><br>{html.escape(d["why"])}</p>']
    rows = []
    for name, e in d.get("errors", {}).items():
        tol = e.get("target_pct")
        ok = tol is None or abs(e["err_pct"]) <= tol
        prev = (info.get("parent") or {}).get("errors", {}).get(name)
        rows.append([name, _fmt(e["calc"], 4), _fmt(e["ref"], 4), f'{e["err_pct"]:+.1f}', "-" if tol is None else f"&plusmn;{tol:g}",
                     "-" if tol is None else ("met" if ok else "MISSED"), f'{prev["err_pct"]:+.1f}' if prev else "-"])
    if rows:
        parts.append(_table(rows, ["property", "this run", "reference", "error (%)", "target (%)", "accuracy gate", "previous iteration (%)"]))
    u = d.get("uncertainty", {})
    if u.get("active"):
        g = "".join(f"<li>{html.escape(k)}: {v['uncertain']}/{v['n']} frames ({v['pct']:.1f} %)</li>" for k, v in (u.get("by_group") or {}).items())
        parts.append(f"<p>Uncertainty gate: <b>{u['uncertain_pct']:.1f} %</b> of the snapshots exceed {u['threshold_eV_A']:.3f} eV/&Aring; committee force disagreement "
                     f"(limit {u['limit_pct']} %).</p><ul>{g}</ul>")
    else:
        parts.append(f'<p class="muted">Uncertainty gate inactive: {html.escape(str(u.get("note") or "the registry entry of this model has no committee (pkl + uq.members)"))}.</p>')
    if d.get("missing_assets") and d["verdict"] == "finetune_blocked":
        parts.append("<div class='note'><b>Needed before fine-tuning can run here:</b><ul>" + "".join(f"<li>{html.escape(m)}</li>" for m in d["missing_assets"]) + "</ul></div>")
    s = info.get("selection")
    if s:
        parts.append(f"<p>Labelling set: {s['n_selected']} structures ({s['n_uncertain']} high-uncertainty + {s['n_coverage']} coverage; origin {html.escape(json.dumps(s['by_origin']))}), "
                     f"protocol <code>{html.escape(s['protocol'])}</code>, {html.escape(cost_text(s['cost']))}. "
                     + ("<b>Waiting for approval.</b>" if info["pending"] else ("Approved." if info["approved"] else ("<b>Declined by the user - nothing was submitted.</b>" if info.get("declined") else ""))) + "</p>")
    ds, ev = info.get("dataset"), info.get("ft_eval")
    if ds:
        parts.append(f"<p>New labels: {ds['n_labelled']} ({ds['n_rejected']} rejected) &rarr; target set {ds['n_base_train']}+{ds['n_new_train']} train / {ds['n_base_valid']}+{ds['n_new_valid']} valid.</p>")
    if ev:
        rows = [[k, f"{v['old']['force_mae_eV_A']:.4f}", f"{v['new']['force_mae_eV_A']:.4f}", f"{v['old']['energy_mae_meV_atom']:.2f}", f"{v['new']['energy_mae_meV_atom']:.2f}"]
                for k, v in ev.get("sets", {}).items()]
        parts.append(_table(rows, ["set", "force MAE old (eV/A)", "new", "energy MAE old (meV/atom)", "new"]))
    r = info.get("rerun")
    if r:
        parts.append(f"<p>Next iteration: <code>{html.escape(r['name'])}</code> with model <code>{html.escape(r['model'])}</code> "
                     f"({'launched' if r['launched'] else 'start with <code>bam-prop run ' + html.escape(r['config']) + '</code>'}).</p>")
    return "\n".join(parts)


def _element_notes(w):
    from .elements import warning_text
    m = read_json(Path(w) / "model_used.json", {}) or {}
    t = warning_text(m) if m.get("untrained_elements") else None
    return [t] if t else []


def render_html(workdir):
    w = Path(workdir)
    res = read_json(w / "results.json", {})
    state = read_json(w / "state.json", {})
    cfg = read_json(w / "config_used.json", {})
    title = f"bamprop report: {res.get('name', w.name)} ({res.get('system', '?')})"
    body = {"aluminum": _al_body, "quinone": _quinone_body, "electrolyte": _electrolyte_body}.get(res.get("system"), _poly_body)(res)
    figs = "".join(f"<h3>{html.escape(k)}</h3>{_img(p)}" for k, p in res.get("figures", {}).items())
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in _element_notes(w) + list(res.get("model_bias", [])))
    overall = state.get("overall", "running")
    cls = {"done": "ok", "failed": "fail"}.get(overall, "warn")
    if not res:
        body = '<p class="muted">no results yet</p>'

    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{CSS}</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="muted">model <code>{html.escape(str(res.get('model')))}</code> &middot; workflow status <span class="{cls}">{overall}</span> &middot; generated {now()} &middot; bamprop</p>
{body}
{_loop_section(w)}
<h2>Figures</h2>{figs or '<p class="muted">no figures</p>'}
<h2>Model applicability and known bias</h2>
<div class="note"><p>{html.escape(res.get('applicability', ''))}</p><ul>{notes}</ul></div>
{_resources_section(state)}
<h2>Workflow gates</h2>{_gates_section(state)}
<h2>Configuration</h2><pre class="muted">{html.escape(json.dumps({k: v for k, v in cfg.items() if not k.startswith('_')}, indent=1, ensure_ascii=False))}</pre>
</body></html>"""
    out = w / "report.html"
    out.write_text(doc)
    return out


def render_markdown(workdir):
    w = Path(workdir)
    res = read_json(w / "results.json", {})
    L = [f"# {res.get('name')} ({res.get('system')}) - model {res.get('model')}", ""]
    if res.get("system") == "aluminum":
        for key in ("elastic_0K", "elastic_finite_T"):
            if key in res:
                r = res[key]
                L.append(f"## {key}" + (f" ({r['T_K']:.0f} K)" if "T_K" in r else ""))
                L.append(f"C11 {r['C11']:.1f}  C12 {r['C12']:.1f}  C44 {r['C44']:.1f}  |  K {r['K']:.1f}  G {r['G']:.1f}  E {r['E']:.1f} GPa  nu {r['nu']:.3f}  |  Born {'stable' if r['born_stable'] else 'UNSTABLE'}")
                for k, v in r.get("vs_reference", {}).items():
                    L.append(f"  - {k}: {v['calc']:.1f} vs ref {v['ref']:.1f} ({v['err_pct']:+.1f} %)")
    elif res.get("system") == "electrolyte":
        for r in res.get("per_T", []):
            L.append(f"{r['T_K']:.0f} K: D {r['D_cm2_s']:.3e} cm2/s, sigma {r['sigma_mS_cm']:.3g} mS/cm, MSD {r['msd_end_A2']:.1f} A2, "
                     f"slope {r['loglog_slope']:.2f}" + ("" if r["diffusive"] else "  (not diffusive: not used)"))
        a = res.get("arrhenius", {})
        if "Ea_eV" in a:
            L.append(f"Arrhenius ({a['n_points']} T): Ea {a['Ea_eV']:.3f} eV, sigma({a['report_T_K']:.0f} K) {a['sigma_report_mS_cm']:.3g} mS/cm")
        else:
            L.append(a.get("note", "no Arrhenius fit"))
        for k, v in (res.get("vs_reference") or {}).items():
            L.append(f"  - {k}: {v['calc']:.3g} vs ref {v['ref']:.3g} ({v['err_pct']:+.1f} %)")
    elif res.get("system") == "quinone":
        rows = res.get("structures", [])
        L.append(f"{len(rows)} complexes; after relaxation: " + ", ".join(f"{k} {v}" for k, v in (res.get("verdicts") or {}).items()))
        c = res.get("co2_free")
        if c and c.get("offset_eV") is not None:
            L.append(f"free CO2: MLP {c['e_mlp']:.4f} vs DFT {c['e_dft']:.4f} eV (offset {c['offset_eV']:+.3f})")
        for k, v in (res.get("accuracy") or {}).items():
            if isinstance(v, dict):
                L.append(f"{k.replace('e_', 'E_')} vs DFT (n={v['n']}): MAE {v['mae']:.3f}, bias {v['bias']:+.3f}, offset-free MAE {v['mae_offset_removed']:.3f} eV")
        if "force_mae_eV_A" in (res.get("accuracy") or {}):
            L.append(f"force MAE on labelled complexes {res['accuracy']['force_mae_eV_A']:.4f} eV/A")
        L.append("## distinct minima (raw MLP E_adiab)")
        for m in (res.get("minima") or [])[:40]:
            L.append(f"  - {m['formula_quinone']:12s} {m['e_adiab']:+.4f} eV  d(C-O) {m.get('d_CO2')} A  ({m['n_structures']} structures)")
    else:
        d = res.get("density", {})
        if d:
            L.append(f"density {d['rho_gcc']:.4f} +/- {d['rho_sem']:.4f} g/cm3" + (f"  (exp {d['rho_exp']}, {d['err_pct']:+.2f} %)" if "rho_exp" in d else ""))
        if "bulk_modulus" in res:
            L.append(f"bulk modulus {res['bulk_modulus']['K_GPa']:.2f} +/- {res['bulk_modulus']['K_sem']:.2f} GPa")
        if "tg" in res:
            L.append(f"Tg(MD) {res['tg']['Tg_MD_K']:.0f} +/- {res['tg']['Tg_loo_sd_K']:.0f} K")
        if "dynamics" in res:
            L.append(f"tau_KWW {res['dynamics']['tau_kww_ps']:.0f} ps, beta {res['dynamics']['beta']:.2f}")
        if "elastic" in res:
            e = res["elastic"]; L.append(f"E {e['E_GPa']:.2f} G {e['G_GPa']:.2f} K {e['K_GPa']:.2f} GPa nu {e['nu']:.3f}")
    info = _loop_info(w)
    if info:
        d = info["decision"]
        L += ["", f"## Closed loop (iteration {d['iteration']})", f"{VERDICT_TEXT.get(d['verdict'], ('', d['verdict']))[1]}", f"  {d['why']}"]
        L += [f"  - accuracy miss: {m}" for m in d.get("accuracy_misses", [])]
        u = d.get("uncertainty", {})
        L.append(f"  - uncertainty gate: {u['uncertain_pct']:.1f} % uncertain (limit {u['limit_pct']} %)" if u.get("active") else f"  - uncertainty gate: inactive ({u.get('note') or 'no committee'})")
        if info.get("selection"):
            s_ = info["selection"]
            L.append(f"  - labelling set: {s_['n_selected']} structures, {cost_text(s_['cost'])}" + ("  ** WAITING FOR APPROVAL: bam-prop approve <workdir> **" if info["pending"] else ("  (declined by the user - nothing submitted)" if info.get("declined") else "")))
        if info.get("rerun"):
            L.append(f"  - next iteration: {info['rerun']['name']} (model {info['rerun']['model']})")
    L += resources_lines(read_json(w / "state.json", {}))
    L += ["", "## Known model bias"] + [f"- {n}" for n in _element_notes(w) + list(res.get("model_bias", []))]
    out = w / "summary.md"
    out.write_text("\n".join(L) + "\n")
    return out
