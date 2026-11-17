"""CO2 binding energies of quinone dianions from the single-point / relaxation outputs (CPU only).

  E_vert  = E[complex] - E[quinone @ complex coords] - E[CO2 @ complex coords]      (fragments frozen)
  E_adiab = E[complex_opt] - E[quinone_opt] - E[CO2_opt]                             (everything relaxed)

Two facts from the adsorption-260803 validation shape what is reported:
  * the model never saw an isolated CO2, so its CO2 reference energy is off by a constant (~+1.0 eV for epoch 37).
    If the registry knows the DFT energy of free CO2, the offset measured in THIS run is reported and a
    "CO2-referenced" E_adiab is given next to the raw one. Neither is unbiased - the report says so.
  * many starting structures relax into the same minimum; minima are merged (same skeleton, |dE| < merge tol).
"""
import numpy as np


def stats(calc, ref):
    calc, ref = np.asarray(calc, float), np.asarray(ref, float)
    d = calc - ref
    out = dict(n=int(len(d)), mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d ** 2).mean())), bias=float(d.mean()),
               max_abs=float(np.abs(d).max()), mae_offset_removed=float(np.abs(d - d.mean()).mean()), std=float(d.std()),
               same_sign=int(max((d > 0).sum(), (d < 0).sum())))
    if len(d) > 2 and calc.std() > 0 and ref.std() > 0:
        out["r"] = float(np.corrcoef(calc, ref)[0, 1])
    return out


def merge_minima(rows, key="e_adiab", tol_eV=0.005):
    """Group relaxed structures that ended in the same minimum: same complex skeleton and energies within tol."""
    groups = []
    for r in sorted((r for r in rows if r.get(key) is not None and r.get("verdict") == "bound"), key=lambda r: (r["wl_hash_complex"], r[key])):
        for g in groups:
            if g["wl_hash_complex"] == r["wl_hash_complex"] and abs(g["members"][-1][key] - r[key]) < tol_eV:
                g["members"].append(r); break
        else:
            groups.append({"wl_hash_complex": r["wl_hash_complex"], "members": [r]})
    out = []
    for g in groups:
        e = [m[key] for m in g["members"]]
        out.append(dict(formula_quinone=g["members"][0]["formula_quinone"], wl_hash_complex=g["wl_hash_complex"], n_structures=len(e),
                        e_adiab=float(np.mean(e)), spread_meV=float(1000 * (max(e) - min(e))), d_CO2=g["members"][0].get("d_CO2_final"),
                        names=[m["name"] for m in g["members"]]))
    return sorted(out, key=lambda m: m["e_adiab"])


def assemble(inputs, evert, relax, co2_free_dft_eV=None, reference=None, merge_tol_eV=0.005):
    """inputs: list of meta dicts, evert/relax: {name: {...}} from quinone_run. Returns the results dict (without figures)."""
    reference = reference or {}
    rows = []
    e_co2_free = (relax or {}).get("__co2_free__", {}).get("e_final")
    for meta in inputs:
        n = meta["name"]
        r = dict(name=n, formula_quinone=meta["formula_quinone"], natoms=meta["natoms_complex"], d_CO2_start=meta["d_CO2"],
                 wl_hash_quinone=meta["wl_hash_quinone"], wl_hash_complex=meta["wl_hash_complex"], known_species=meta.get("known_species"))
        ev = (evert or {}).get(n)
        if ev:
            r["e_vert"] = ev["e_complex"] - ev["e_quinone"] - ev["e_co2"]
            r["fmax_start"] = ev.get("fmax_complex")
            if ev.get("force_mae_vs_label") is not None:
                r["force_mae_vs_label"] = ev["force_mae_vs_label"]
        rx = (relax or {}).get(n)
        if rx:
            r.update(verdict=rx["verdict"], d_CO2_final=rx.get("d_CO2"), converged=rx["converged"], rmsd_vs_start=rx.get("rmsd_heavy_vs_start"),
                     steps=rx.get("steps"))
            if rx["verdict"] == "bound" and e_co2_free is not None:
                r["e_adiab"] = rx["e_complex"] - rx["e_quinone"] - e_co2_free
                if co2_free_dft_eV is not None:
                    r["e_adiab_co2ref"] = rx["e_complex"] - rx["e_quinone"] - float(co2_free_dft_eV)
        ref = reference.get(n, {})
        for k in ("e_vert_dft", "e_adiab_dft"):
            if ref.get(k) not in (None, ""):
                r[k] = float(ref[k])
        rows.append(r)
    out = dict(structures=rows, n_structures=len(rows))
    if e_co2_free is not None:
        out["co2_free"] = dict(e_mlp=e_co2_free, e_dft=co2_free_dft_eV,
                               offset_eV=(e_co2_free - float(co2_free_dft_eV)) if co2_free_dft_eV is not None else None)
    if relax:
        v = [r.get("verdict") for r in rows if r.get("verdict")]
        out["verdicts"] = {k: v.count(k) for k in sorted(set(v))}
        out["minima"] = merge_minima(rows, tol_eV=merge_tol_eV)
    acc = {}
    for key, refkey in (("e_vert", "e_vert_dft"), ("e_adiab", "e_adiab_dft"), ("e_adiab_co2ref", "e_adiab_dft")):
        pair = [(r[key], r[refkey]) for r in rows if r.get(key) is not None and r.get(refkey) is not None]
        if len(pair) >= 2:
            acc[key] = stats(*zip(*pair))
    fm = [r["force_mae_vs_label"] for r in rows if r.get("force_mae_vs_label") is not None]
    if fm:
        acc["force_mae_eV_A"] = float(np.mean(fm))
    out["accuracy"] = acc
    return out
