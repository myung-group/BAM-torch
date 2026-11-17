"""GPU side of the quinone-CO2 pipeline (needs bam_torch). Runs inside jobs, never in the watcher.

    python -m bamprop.quinone_run evert spec.json     single points: complex + frozen fragments
    python -m bamprop.quinone_run relax spec.json     FIRE -> LBFGS: complex, bare quinone, free CO2; verdict per structure

Optimiser settings follow the adsorption-260803 validation (FIRE to 0.05 eV/A, then LBFGS to 0.01 eV/A):
MD snapshots start with large forces and plain LBFGS tends to blow up in the first steps.
Both commands are resumable: finished structures are read back from their json.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np


def _calc(spec):
    from .loop.calc import load_calculator
    return load_calculator(spec["pkl"], zbased=bool(spec.get("zbased", False)), head_e_corr=spec.get("head_e_corr"))


def _names(root):
    return sorted(d.name for d in Path(root).iterdir() if d.is_dir() and not d.name.startswith((".", "000")))


def cmd_evert(spec):
    from ase.io import read
    calc = _calc(spec)
    inp, out = Path(spec["inputs"]), Path(spec["out"])
    res = json.load(open(out)) if out.exists() else {}
    for k, n in enumerate(_names(inp)):
        if n in res:
            continue
        row = {}
        for kind in ("complex", "quinone", "co2"):
            a = read(str(inp / n / f"{kind}.extxyz"))
            label_f = None
            try:
                label_f = a.get_forces() if a.calc is not None else None
            except Exception:
                label_f = None
            a.calc = calc
            row[f"e_{kind}"] = float(a.get_potential_energy())
            if kind == "complex":
                f = a.get_forces()
                row["fmax_complex"] = float(np.linalg.norm(f, axis=1).max())
                if label_f is not None:
                    row["force_mae_vs_label"] = float(np.abs(f - label_f).mean())
        res[n] = row
        if (k + 1) % 20 == 0:
            json.dump(res, open(out, "w"), indent=1); print(f"  [{k + 1}] {n}", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print(f"[evert] {len(res)} structures"); print("EVERT_COMPLETE", flush=True)
    return 0


def _relax(atoms, calc, outdir, tag, p):
    from ase.io import read, write
    from ase.optimize import FIRE, LBFGS
    outdir.mkdir(parents=True, exist_ok=True)
    final = outdir / f"{tag}_final.extxyz"
    if final.exists():
        a = read(str(final))
        return dict(e_final=a.info["mlp_energy"], fmax_final=a.info["mlp_fmax"], steps=a.info["mlp_steps"], converged=bool(a.info["mlp_converged"])), a
    a = atoms.copy(); a.calc = calc
    t0 = time.time(); e0 = float(a.get_potential_energy()); n = 0
    traj, log = str(outdir / f"{tag}_opt.traj"), str(outdir / f"{tag}_opt.log")
    with FIRE(a, trajectory=traj, logfile=log) as opt:
        opt.run(fmax=p["fmax_fire"], steps=p["max_fire"]); n += opt.get_number_of_steps()
    with LBFGS(a, trajectory=traj, logfile=log, append_trajectory=True) as opt:
        opt.run(fmax=p["fmax"], steps=p["max_lbfgs"]); n += opt.get_number_of_steps()
    e1 = float(a.get_potential_energy()); f1 = float(np.linalg.norm(a.get_forces(), axis=1).max())
    b = a.copy(); b.calc = None
    b.info = {"mlp_energy": e1, "mlp_fmax": f1, "mlp_steps": int(n), "mlp_converged": bool(f1 <= p["fmax"])}
    write(str(final), b)
    return dict(e_start=e0, e_final=e1, fmax_final=f1, steps=int(n), converged=bool(f1 <= p["fmax"]), seconds=round(time.time() - t0, 1)), b


def cmd_relax(spec):
    from ase.io import read
    from .builders.quinone_complex import classify, free_co2
    calc = _calc(spec)
    p = dict(fmax_fire=0.05, fmax=0.01, max_fire=300, max_lbfgs=1000); p.update(spec.get("optimizer", {}))
    inp, work, out = Path(spec["inputs"]), Path(spec["workdir"]), Path(spec["out"])
    res = json.load(open(out)) if out.exists() else {}
    if "__co2_free__" not in res:
        r, _ = _relax(free_co2(), calc, work / "000-CO2_free", "co2", p)
        res["__co2_free__"] = r
        print(f"[relax] free CO2: E = {r['e_final']:.4f} eV", flush=True)
    names = _names(inp); t0 = time.time()
    for k, n in enumerate(names):
        if n in res:
            continue
        start = read(str(inp / n / "complex.extxyz")); start.calc = None
        rc, final = _relax(start, calc, work / n, "complex", p)
        rq, _ = _relax(read(str(inp / n / "quinone.extxyz")), calc, work / n, "quinone", p)
        verdict, m = classify(start, final)
        res[n] = dict(e_complex=rc["e_final"], e_quinone=rq["e_final"], steps=rc["steps"] + rq["steps"],
                      converged=bool(rc["converged"] and rq["converged"]), fmax_complex=rc["fmax_final"], **m)
        if (k + 1) % 10 == 0 or k + 1 == len(names):
            json.dump(res, open(out, "w"), indent=1)
            el = time.time() - t0
            print(f"  [{k + 1}/{len(names)}] {n} {verdict}  {el / 60:.1f} min", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("RELAX_COMPLETE", flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print(__doc__); return 2
    spec = json.load(open(argv[1]))
    return {"evert": cmd_evert, "relax": cmd_relax}[argv[0]](spec)


if __name__ == "__main__":
    sys.exit(main())
