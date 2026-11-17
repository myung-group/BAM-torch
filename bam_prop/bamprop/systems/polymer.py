"""Polymer pipeline: amorphous cell -> 5-stage equilibration -> density (+bulk modulus) -> optional
static structure (RDF/FFV/Rg), Tg scan, segmental dynamics, elastic constants.
"""
import os, json, shutil
from pathlib import Path
import numpy as np
from ..workflow import Step, check, gate
from ..lammps import potential_block, header_block, lmp_command, job_script, write_data
from ..util import render, template_path, log_has_error, read_json, write_json
from ..builders import polymer_cell as PC
from ..analysis import polymer_density as PD, polymer_structure as PS, polymer_tg as PT, polymer_dyn as PDY, polymer_elastic as PE


def _tmpl(name):
    return template_path(name).read_text()


def _ps(ps, dt):
    return int(round(float(ps) / float(dt)))


class _PStep(Step):
    def __init__(self, sysobj, *a, **k):
        super().__init__(*a, **k)
        self.s = sysobj

    def _common(self, ctx):
        return dict(header=header_block(ctx.model), potential=potential_block(ctx.model))

    def _write_job(self, ctx, d, jobname, body, walltime_key, walltime_h=None):
        script = d / "job.sh"
        wt = walltime_h or ctx.cfg["params"]["walltime_h"].get(walltime_key, 24)
        script.write_text(job_script(ctx.site, ctx.model, jobname, d, body, walltime_h=wt, executor=ctx.executor.kind))
        os.chmod(script, 0o755)
        return script

    def _stderr_errors(self, d, prefix="slurm_"):
        errs = [e for e in (log_has_error(p) for p in Path(d).glob(f"{prefix}*.log")) if e]
        return errs


class Equil(_PStep):
    def prepare(self, ctx):
        d = ctx.subdir("01_equil")
        p = ctx.cfg["params"]; st = ctx.cfg["structure"]
        atoms, man = self.s.build_cell(ctx)
        write_data(atoms, d / "initial.data", ctx.model["species"])
        write_json(d / "manifest.json", man)
        dt = p["timestep_ps"]
        txt = render(_tmpl("poly_equil.in"), data="initial.data", dt=dt, restart_every=p["restart_every_steps"],
                     T_hi=float(p["T_hi_K"]), T=float(ctx.cfg["temperature_K"]), P=float(p["pressure_bar"]), seed=20260101,
                     n_nvt=_ps(p["nvt_ps"], dt), n_npt=_ps(p["npt_ps"], dt), n_cool=_ps(p["cool_ps"], dt), n_prod=_ps(p["prod_ps"], dt),
                     dump_every=_ps(p["dump_every_ps"], dt), **self._common(ctx))
        (d / "in.equil").write_text(txt)
        body = lmp_command(ctx.site, ctx.model, "in.equil", "log.equil")
        total_ps = p["nvt_ps"] + p["npt_ps"] + p["cool_ps"] + p["prod_ps"]
        return self._write_job(ctx, d, f"bp_eq_{ctx.cfg['name']}"[:40], body, "equil")

    def already_done(self, ctx):
        d = ctx.workdir / "01_equil"
        return (d / "equilibrated.data").exists() and "EQUIL_COMPLETE" in (d / "log.equil").read_text(errors="ignore")

    def verify(self, ctx):
        d = ctx.workdir / "01_equil"
        ch = []
        logf = d / "log.equil"
        ch.append(check("EQUIL_COMPLETE", logf.exists() and "EQUIL_COMPLETE" in logf.read_text(errors="ignore"), "5 stages finished"))
        err = log_has_error(logf) if logf.exists() else "log missing"
        ch.append(check("log-errors", err is None, err or "no ERROR in log"))
        errs = self._stderr_errors(d)
        ch.append(check("stderr", not errs, errs[0] if errs else "clean"))
        if not ch[0]["ok"]:
            return gate(ch)
        try:
            man = read_json(d / "manifest.json", {})
            stats = PD.density_stats(logf, rho_exp=ctx.cfg.get("rho_exp"))
            ch.append(check("density-converged", stats["converged"], f"first/second half {stats['half_means'][0]:.4f}/{stats['half_means'][1]:.4f} g/cc (drift {stats['drift']:+.4f}, tol 0.005)", level="warn"))
            ch.append(check("pressure", abs(stats["P_mean_bar"]) < 200, f"<P>={stats['P_mean_bar']:.0f} bar", level="warn"))
            Tt = float(ctx.cfg["temperature_K"])
            ch.append(check("temperature", abs(stats["T_mean"] - Tt) < 5, f"<T>={stats['T_mean']:.1f} K (target {Tt})", level="warn"))
            snap = PS.check_snapshot(d / "equilibrated.data", n_mol_expected=man.get("n_mol"))
            ch.append(check("no-interpenetration", snap["pairs_below_0p85A"] == 0, f"min distance {snap['min_distance_A']:.3f} A, {snap['pairs_below_0p85A']} pairs < 0.85 A"))
            if "chains_intact" in snap:
                ch.append(check("chains-intact", snap["chains_intact"], f"{snap['n_molecules']} molecules (expected {snap['n_molecules_expected']})"))
            write_json(d / "density.json", stats)
            write_json(d / "structure_check.json", snap)
        except Exception as e:
            ch.append(check("post-check", False, f"{type(e).__name__}: {e}"))
        return gate(ch)


class StaticAnalysis(_PStep):
    def __init__(self, sysobj):
        super().__init__(sysobj, "static", deps=["equil"], kind="python", description="RDF / FFV / Rg from production trajectory")

    def run(self, ctx):
        d = ctx.workdir / "01_equil"
        p = ctx.cfg["params"]["static"]
        res = PS_analyze(d, p)
        write_json(ctx.workdir / "01_equil" / "static.json", res)
        return {"Rg_A": res["Rg_A"], "ffv": res["ffv"]}

    def verify(self, ctx):
        return gate([check("static.json", (ctx.workdir / "01_equil" / "static.json").exists(), "written")])


def PS_analyze(d, p):
    from ..analysis import polymer_static
    return polymer_static.analyze(str(d / "equilibrated.data"), str(d / "traj.equil.lammpstrj"),
                                  n_rdf=p["n_rdf_frames"], n_ffv=p["n_ffv_frames"])


class MediumCell:
    """Build (once) the ~cell_atoms medium cell from the equilibrated 5k cell (whole molecules, repacked at 0.3 g/cc)."""

    @staticmethod
    def build(ctx, target_atoms, out_dir, seed=7):
        out = Path(out_dir) / "medium.data"
        if out.exists():
            return out
        from ase.io import read
        src = ctx.workdir / "01_equil" / "equilibrated.data"
        atoms = read(src, format="lammps-data", atom_style="atomic")
        from ..builders.polymer_graph import molecules
        nmol, sizes, lab = molecules(atoms)
        per_mol = int(np.median(sizes))
        k = max(2, int(round(target_atoms / per_mol)))
        k = min(k, nmol)
        rng = np.random.default_rng(seed)
        pos = atoms.get_positions(); cell = atoms.cell.array; inv = np.linalg.inv(cell)
        from ..builders.polymer_graph import bonds
        bi, bj, sym = bonds(atoms)
        adj = [[] for _ in range(len(atoms))]
        for a, b in zip(bi, bj):
            adj[a].append(b); adj[b].append(a)

        def unwrap(idx):
            p = pos[idx].copy(); loc = {g: l for l, g in enumerate(idx)}
            seen = {idx[0]}; stack = [idx[0]]
            while stack:
                a = stack.pop()
                for b in adj[a]:
                    if b in loc and b not in seen:
                        dv = pos[b] - pos[a]; f = dv @ inv; f -= np.round(f)
                        p[loc[b]] = p[loc[a]] + f @ cell
                        seen.add(b); stack.append(b)
            return p

        mols = []
        for m in rng.choice(nmol, size=k, replace=False):
            gi = np.where(lab == m)[0]
            p = unwrap(gi); p -= p.mean(0)
            mols.append((list(sym[gi]), p))
        small, L = PC.pack(mols, 0.30, rng)
        write_data(small, out, ctx.model["species"])
        write_json(Path(out_dir) / "medium_manifest.json", dict(n_mol=k, atoms_per_mol=per_mol, n_atoms=len(small), box_A=float(L), seed=seed))
        return out


class TgScan(_PStep):
    def __init__(self, sysobj):
        super().__init__(sysobj, "tg", deps=["equil"], description="Tg scan (stepwise cooling, medium cell)", dirname="02_tg")

    def temps(self, ctx):
        c = ctx.cfg["params"]["tg"]
        return list(range(int(c["T_hi"]), int(c["T_lo"]) - 1, -int(c["dT"])))

    def prepare(self, ctx):
        d = ctx.subdir("02_tg")
        c = ctx.cfg["params"]["tg"]; p = ctx.cfg["params"]; dt = p["timestep_ps"]
        if not ctx.dry:
            MediumCell.build(ctx, c["cell_atoms"], d)
        head = render(_tmpl("poly_tg_head.in"), data="medium.data", dt=dt, T_hi=float(c["T_hi"]), T_lo=float(c["T_lo"]), dT=c["dT"],
                      P=float(p["pressure_bar"]), seed=20260905, **self._common(ctx))
        L = [head]; prev = float(c["T_hi"])
        for k, T in enumerate(self.temps(ctx)):
            L.append(f"""# --- point {k}: {T} K ---
fix c{k} all npt temp {prev} {T}.0 0.1 iso {p['pressure_bar']} {p['pressure_bar']} 1.0
run {_ps(c['ramp_ps'], dt)}
unfix c{k}
fix e{k} all npt temp {T}.0 {T}.0 0.1 iso {p['pressure_bar']} {p['pressure_bar']} 1.0
run {_ps(c['eq_ps'], dt)}
fix a{k} all ave/time 100 {max(1, _ps(c['meas_ps'], dt)//100)} {_ps(c['meas_ps'], dt)} v_dens v_v file rho_{T:03d}.dat
run {_ps(c['meas_ps'], dt)}
unfix a{k}
unfix e{k}""")
            prev = float(T)
        L.append('write_data tg_final.data\nprint "TG_SCAN_COMPLETE"')
        (d / "in.tg").write_text("\n".join(L))
        total = 100000 + len(self.temps(ctx)) * _ps(c["ramp_ps"] + c["eq_ps"] + c["meas_ps"], dt)
        hours = min(int(total / 10 / 3600 * 1.3) + 2, p["walltime_h"]["tg"])
        return self._write_job(ctx, d, f"bp_tg_{ctx.cfg['name']}"[:40], lmp_command(ctx.site, ctx.model, "in.tg", "log.tg"), "tg", walltime_h=hours)

    def already_done(self, ctx):
        f = ctx.workdir / "02_tg" / "log.tg"
        return f.exists() and "TG_SCAN_COMPLETE" in f.read_text(errors="ignore")

    def verify(self, ctx):
        d = ctx.workdir / "02_tg"
        ch = [check("TG_SCAN_COMPLETE", (d / "log.tg").exists() and "TG_SCAN_COMPLETE" in (d / "log.tg").read_text(errors="ignore"), "scan finished")]
        err = log_has_error(d / "log.tg"); ch.append(check("log-errors", err is None, err or "clean"))
        if not ch[0]["ok"]:
            return gate(ch)
        try:
            res = PT.fit(str(d), tg_exp=ctx.cfg.get("tg_exp_K"))
            PT.plot(res, d / "tg_fit.png", ctx.cfg["name"])
            write_json(d / "tg_result.json", res)
            ch.append(check("points", res["n_points"] == len(self.temps(ctx)), f"{res['n_points']}/{len(self.temps(ctx))} density points"))
            ch.append(check("Tg-inside-range", res["inside_range"], f"Tg {res['Tg_MD_K']:.0f} K"))
            ch.append(check("fit-residual", res["rms_resid_mg_cc"] < 15, f"rms {res['rms_resid_mg_cc']:.1f} mg/cc (<15)", level="warn"))
            ch.append(check("kink-clear", res["slope_ratio"] > 1.5, f"melt/glass slope ratio {res['slope_ratio']:.2f} (>1.5)", level="warn"))
            ch.append(check("LOO-sd", res["Tg_loo_sd_K"] < 30, f"LOO sd {res['Tg_loo_sd_K']:.0f} K", level="warn"))
        except Exception as e:
            ch.append(check("tg-fit", False, f"{type(e).__name__}: {e}"))
        return gate(ch)


class Dynamics(_PStep):
    def __init__(self, sysobj):
        super().__init__(sysobj, "dynamics", deps=["equil"], description="segmental dynamics (MSD, bond ACF, dihedral rate)", dirname="03_dynamics")

    def prepare(self, ctx):
        d = ctx.subdir("03_dynamics")
        c = ctx.cfg["params"]["dynamics"]; p = ctx.cfg["params"]; dt = p["timestep_ps"]
        if not ctx.dry:
            MediumCell.build(ctx, c["cell_atoms"], d)
        n_prod = _ps(c["prod_ps"], dt)
        n_fast = min(100000, n_prod)
        txt = render(_tmpl("poly_dyn.in"), data="medium.data", dt=dt, T=float(c["T"]), T_hi=float(c["T_hi"]), P=float(p["pressure_bar"]),
                     seed=20260905, prod_ps=c["prod_ps"], n_fast=n_fast, n_rest=max(0, n_prod - n_fast),
                     n_nvt=_ps(c["nvt_ps"], dt), n_comp=_ps(c["comp_ps"], dt), n_ramp=_ps(c["ramp_ps"], dt), n_eq=_ps(c["eq_ps"], dt), **self._common(ctx))
        (d / "in.dyn").write_text(txt)
        total = _ps(c["nvt_ps"] + c["comp_ps"] + c["ramp_ps"] + c["eq_ps"], dt) + n_prod
        hours = min(int(total / 10 / 3600 * 1.3) + 2, p["walltime_h"]["dynamics"])
        return self._write_job(ctx, d, f"bp_dyn_{ctx.cfg['name']}"[:40], lmp_command(ctx.site, ctx.model, "in.dyn", "log.dyn"), "dynamics", walltime_h=hours)

    def already_done(self, ctx):
        f = ctx.workdir / "03_dynamics" / "log.dyn"
        return f.exists() and "DYN_COMPLETE" in f.read_text(errors="ignore")

    def verify(self, ctx):
        d = ctx.workdir / "03_dynamics"
        ch = [check("DYN_COMPLETE", (d / "log.dyn").exists() and "DYN_COMPLETE" in (d / "log.dyn").read_text(errors="ignore"), "production finished")]
        err = log_has_error(d / "log.dyn"); ch.append(check("log-errors", err is None, err or "clean"))
        if not ch[0]["ok"]:
            return gate(ch)
        try:
            res, curves = PDY.analyze(str(d / "medium.data"), str(d / "traj.fast.lammpstrj"), str(d / "traj.slow.lammpstrj"),
                                      str(d / "rho_prod.dat"), timestep_ps=ctx.cfg["params"]["timestep_ps"])
            np.savez(d / "dyn_curves.npz", **curves)
            PDY.plot(res, curves, d / "dyn.png", ctx.cfg["name"])
            write_json(d / "dyn_result.json", res)
            prod = ctx.cfg["params"]["dynamics"]["prod_ps"]
            ch.append(check("frames", res["n_slow"] >= 0.9 * prod / 5 and res["n_fast"] >= 0.9 * min(1000, prod * 10), f"fast {res['n_fast']} / slow {res['n_slow']} frames"))
            rho5k = read_json(ctx.workdir / "01_equil" / "density.json", {}).get("rho_gcc")
            if rho5k:
                dev = res["rho_prod"] / rho5k - 1
                ch.append(check("density-vs-large-cell", abs(dev) < 0.05, f"{res['rho_prod']:.4f} vs {rho5k:.4f} ({dev*100:+.1f} %)", level="warn"))
            ch.append(check("acf-decay", res["acf_last"]["C"] < 0.95, f"C(t_end)={res['acf_last']['C']:.2f}", level="warn"))
            ch.append(check("kww-fit", np.isfinite(res["tau_kww_ps"]), f"tau_KWW {res['tau_kww_ps']:.0f} ps beta {res['beta']:.2f}", level="warn"))
        except Exception as e:
            ch.append(check("dyn-analysis", False, f"{type(e).__name__}: {e}"))
        return gate(ch)


class Elastic(_PStep):
    def __init__(self, sysobj):
        super().__init__(sysobj, "elastic", deps=["equil"], description="isotropic elastic moduli (13 strain blocks, NVT)", dirname="04_elastic")

    def prepare(self, ctx):
        d = ctx.subdir("04_elastic")
        c = ctx.cfg["params"]["elastic"]; p = ctx.cfg["params"]; dt = p["timestep_ps"]
        src = ctx.workdir / "01_equil" / "equilibrated.data"
        if src.exists():
            shutil.copy(src, d / "ref.data")
        eps = float(c["strain"]); n_relax = _ps(c["relax_ps"], dt); n_avg = _ps(c["avg_ps"], dt)
        com = self._common(ctx)

        def block(name, deform, seed):
            return render(_tmpl("poly_el_block.in"), data="ref.data", dt=dt, deform=deform, T=float(c["T"]), seed=seed,
                          n_relax=n_relax, n_avg=n_avg, n_avg_rep=max(1, n_avg // 10), name=name, **com)
        L = [block("ref", "", 101)]; k = 102
        for ax in "xyz":
            for sgn, lab in ((1, "p"), (-1, "m")):
                L.append(block(f"{ax}{lab}", f"change_box all {ax} scale {1 + sgn * eps} remap", k)); k += 1
        for tilt in ("xy", "xz", "yz"):
            for sgn, lab in ((1, "p"), (-1, "m")):
                Lref = {"xy": "ly", "xz": "lz", "yz": "lz"}[tilt]
                L.append(block(f"{tilt}{lab}", f"change_box all triclinic\nvariable dlt equal {sgn * eps}*{Lref}\nchange_box all {tilt} delta ${{dlt}} remap", k)); k += 1
        L.append('print "EL_COMPLETE"\n')
        (d / "in.el").write_text("\n".join(L))
        return self._write_job(ctx, d, f"bp_el_{ctx.cfg['name']}"[:40], lmp_command(ctx.site, ctx.model, "in.el", "log.el"), "elastic")

    def already_done(self, ctx):
        f = ctx.workdir / "04_elastic" / "log.el"
        return f.exists() and "EL_COMPLETE" in f.read_text(errors="ignore")

    def verify(self, ctx):
        d = ctx.workdir / "04_elastic"
        ch = [check("EL_COMPLETE", (d / "log.el").exists() and "EL_COMPLETE" in (d / "log.el").read_text(errors="ignore"), "13 blocks finished")]
        err = log_has_error(d / "log.el"); ch.append(check("log-errors", err is None, err or "clean"))
        if not ch[0]["ok"]:
            return gate(ch)
        try:
            res = PE.analyze(str(d), eps=float(ctx.cfg["params"]["elastic"]["strain"]))
            write_json(d / "el_result.json", res)
            ch.append(check("moduli-positive", res["K_GPa"] > 0 and res["G_GPa"] > 0, f"K {res['K_GPa']:.2f} G {res['G_GPa']:.2f} E {res['E_GPa']:.2f} GPa"))
            ch.append(check("shear-consistency", abs(res["G_from_C11C12"] - res["G_from_shear"]) < 0.5 * max(res["G_GPa"], 0.1),
                            f"G (C11-C12)/2 = {res['G_from_C11C12']:.2f}, G shear = {res['G_from_shear']:.2f} GPa", level="warn"))
        except Exception as e:
            ch.append(check("el-analysis", False, f"{type(e).__name__}: {e}"))
        return gate(ch)


class Analysis(_PStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "analysis", deps=deps, kind="python")

    def run(self, ctx):
        return self.s.analyze(ctx)

    def verify(self, ctx):
        return gate([check("results.json", (ctx.workdir / "results.json").exists(), "analysis written")])


class PolymerSystem:
    name = "polymer"

    def __init__(self, cfg, model):
        self.cfg, self.model = cfg, model

    def build_cell(self, ctx):
        st = self.cfg["structure"]
        if st["type"] == "file":
            atoms, man = PC.load_cell_file(st["path"], st.get("box_A"), st.get("family", "auto"))
        else:
            atoms, man = PC.build_cell(st, init_density=self.cfg["params"]["init_density"])
        man["family"] = st["family"] if st.get("family", "auto") != "auto" else man.get("family", "unknown")
        bad = sorted(set(atoms.get_chemical_symbols()) - set(self.model["species"]))
        if bad:
            raise ValueError(f"cell contains elements {bad} outside model species {self.model['species']}")
        return atoms, man

    def steps(self):
        props = self.cfg["properties"]; wt = self.cfg["params"]["walltime_h"]
        steps = [Equil(self, "equil", walltime_h=wt["equil"], description="5-stage equilibration (density)", dirname="01_equil")]
        deps = ["equil"]
        if "static" in props:
            steps.append(StaticAnalysis(self)); deps.append("static")
        if "tg" in props:
            steps.append(TgScan(self)); deps.append("tg")
        if "dynamics" in props:
            steps.append(Dynamics(self)); deps.append("dynamics")
        if "elastic" in props:
            steps.append(Elastic(self)); deps.append("elastic")
        steps.append(Analysis(self, deps))
        if self.cfg.get("loop", {}).get("enabled"):
            from ..loop.steps import loop_steps
            steps += loop_steps(self, self.cfg)
        return steps

    # ----- learning loop hooks -----
    _DUMPS = (("equil", "01_equil/traj.equil.lammpstrj"), ("tg", "02_tg/traj.tg.lammpstrj"), ("dynamics", "03_dynamics/traj.slow.lammpstrj"))

    def loop_frames(self, ctx):
        from ..loop import frames as FR
        w, sp = ctx.workdir, self.model["species"]
        g = {name: FR.read_lammps_dump(w / rel, sp, max_frames=80, info={"group": name}) for name, rel in self._DUMPS}
        g["elastic"] = []
        for f in sorted((w / "04_elastic").glob("snap_el_*.lammpstrj")):
            g["elastic"] += FR.read_lammps_dump(f, sp, info={"group": "elastic"})
        return g

    def loop_errors(self, res):
        out = {}
        d = res.get("density", {})
        if "err_pct" in d:
            out["density"] = {"calc": d["rho_gcc"], "ref": d["rho_exp"], "err_pct": d["err_pct"]}
        tg = res.get("tg", {})
        if tg.get("Tg_MD_K") and self.cfg.get("tg_exp_K"):
            ref = float(self.cfg["tg_exp_K"])
            out["tg"] = {"calc": tg["Tg_MD_K"], "ref": ref, "err_pct": 100.0 * (tg["Tg_MD_K"] - ref) / ref}
        return out

    UNCONVERGED_DEV_PCT = 30.0

    def loop_unconverged(self, ctx, res):
        """Reason the property run itself is not converged (then more labels would not help: ops_final 6-4, a 5 ps PEG run
        at -61 % sent the loop to an 80-minute pool), else None."""
        st = read_json(ctx.workdir / "01_equil" / "density.json", {}) or {}
        why = []
        if st and st.get("converged") is False:
            why.append(f"density still drifting ({st['half_means'][0]:.3f} -> {st['half_means'][1]:.3f} g/cc between the halves of the run)")
        d = res.get("density", {})
        if "err_pct" in d and abs(float(d["err_pct"])) > self.UNCONVERGED_DEV_PCT:
            why.append(f"density {d['rho_gcc']:.3f} vs experiment {d['rho_exp']:.3f} g/cc ({d['err_pct']:+.0f} %, more than ±{self.UNCONVERGED_DEV_PCT:g} %: "
                       "a model error of this size is unlikely, an unequilibrated cell is)")
        return "; ".join(why) or None

    def loop_pool_checks(self, ctx, d):
        """Labels are expensive: refuse a candidate pool whose 'equilibrium' cell never reached the bulk density."""
        from ase.io import read
        src = d / ("pool_periodic.extxyz" if (d / "pool_periodic.extxyz").exists() else "pool.extxyz")     # clusters carry a vacuum box: judge the sampled cell
        eq = [a for a in read(str(src), index=":") if a.info.get("group") == "eq"]
        ref = read_json(ctx.workdir / "01_equil" / "density.json", {}).get("rho_gcc")
        if not eq or not ref:
            return [check("sample-density", False, "no equilibrium frames or no reference density", level="warn")]
        rho = float(np.mean([a.get_masses().sum() / a.get_volume() * 1.66054 for a in eq]))
        lim = float(ctx.cfg["loop"]["select"]["sample"].get("max_density_dev_pct", 10.0))
        dev = 100.0 * (rho / ref - 1.0)
        hint = ("the PRODUCTION cell is the dilute one: run the property calculation longer (equilibration / production) first"
                if dev > 0 else "the small sampling cell is the dilute one: increase loop.select.sample comp_ps / eq_ps")
        return [check("sample-density", abs(dev) <= lim, f"small cell {rho:.3f} vs production cell {ref:.3f} g/cc ({dev:+.1f} %, limit ±{lim:g} %)"
                      + ("" if abs(dev) <= lim else f": {hint}"))]

    def loop_pool(self, ctx, d, step):
        """DFT-sized small cell (whole chains from the equilibrated cell) sampled by MLMD:
        equilibrium, hot, compressed, and a density scan around equilibrium (the EOS a too-dense model gets wrong)."""
        p = ctx.cfg["params"]; dt = p["timestep_ps"]; L = ctx.cfg["loop"]["select"]; sm = L["sample"]
        T = float(ctx.cfg["temperature_K"]); P = float(p["pressure_bar"])
        com = dict(header=header_block(ctx.model), potential=potential_block(ctx.model))
        if not ctx.dry:
            MediumCell.build(ctx, int(L["cell_atoms"]), d, seed=11 + int(ctx.cfg["loop"].get("iteration", 0)))
        every, nb, nr = _ps(sm["every_ps"], dt), _ps(sm["block_ps"], dt), _ps(sm["relax_ps"], dt)
        txt = [render(_tmpl("poly_sample_prep.in"), data="medium.data", natoms=L["cell_atoms"], dt=dt, T=T, T_hi=float(p["T_hi_K"]), P=P, seed=20260920,
                      n_nvt=_ps(sm["nvt_ps"], dt), n_comp=_ps(sm["comp_ps"], dt), n_cool=_ps(sm["cool_ps"], dt), n_eq=_ps(sm["eq_ps"], dt),
                      every=every, n_block=nb, **com)]
        states = [("hot", f"NPT at {T + sm['T_hot_offset_K']:.0f} K", "", T + float(sm["T_hot_offset_K"]),
                   f"npt temp {T + sm['T_hot_offset_K']:.1f} {T + sm['T_hot_offset_K']:.1f} 0.1 iso {P} {P} 1.0"),
                  ("comp", f"NPT at {sm['P_hi_bar']:.0f} bar", "", T, f"npt temp {T} {T} 0.1 iso {sm['P_hi_bar']} {sm['P_hi_bar']} 1.0")]
        for sc in sm["density_scales"]:
            f = (1.0 / float(sc)) ** (1.0 / 3.0)
            states.append((f"rho{int(round(sc * 100)):03d}", f"NVT at {sc:.2f} x equilibrium density",
                           f"change_box all x scale {f:.6f} y scale {f:.6f} z scale {f:.6f} remap", T, f"nvt temp {T} {T} 0.1"))
        names = ["eq"]
        for k, (name, comment, deform, Ts, ens) in enumerate(states):
            txt.append(render(_tmpl("poly_sample_block.in"), name=name, comment=comment, deform=deform, T=Ts, seed=777 + k, ensemble=ens,
                              dt=dt, n_relax=nr, n_block=nb, every=every, **com))
            names.append(name)
        txt.append('print "SAMPLE_COMPLETE"\n')
        (d / "in.sample").write_text("\n".join(txt))
        py = step._py(ctx)
        from ..loop.steps import protocol_of
        molecular = protocol_of(ctx)["code"] == "pyscf"
        pool = "pool_periodic.extxyz" if molecular else "pool.extxyz"
        items = " ".join(f"{n}=sample_{n}.lammpstrj" for n in names)
        body = ["grep -q SAMPLE_COMPLETE log.sample 2>/dev/null || " + lmp_command(ctx.site, ctx.model, "in.sample", "log.sample") + " || exit 1",   # resumable
                f"{py} -m bamprop.loop.frames collect --species {' '.join(self.model['species'])} --out {pool} {items} || exit 1"]
        # snapshots of this run that are already DFT-sized (tutorial-size Tg / dynamics cells)
        extra = " ".join(f"{name}=../../{rel}" for name, rel in self._DUMPS[1:])
        body.append(f"{py} -m bamprop.loop.frames collect --species {' '.join(self.model['species'])} --out {pool} --append "
                    f"--max-atoms {int(L['max_atoms_dft'])} --max-per-group 40 {extra}")
        if molecular:
            # the training data (OPoly26) are non-periodic clusters of whole molecules: label the same kind of object,
            # with the same functional, instead of periodic cells (which would need another functional and a separate head)
            C = L["cluster"]
            body.append(f"{py} -m bamprop.loop.frames clusters --inp {pool} --out pool.extxyz --per-frame {int(C['per_frame'])} "
                        f"--r-include {float(C['r_include_A'])} --max-atoms {min(int(C['max_atoms']), int(L['max_atoms_dft']))} "
                        f"--min-atoms {int(C['min_atoms'])} --pad {float(C['pad_A'])} --seed {int(ctx.cfg['loop'].get('iteration', 0))} || exit 1")
        return "\n".join(body)

    def analyze(self, ctx):
        w = ctx.workdir
        man = read_json(w / "01_equil" / "manifest.json", {})
        out = {"system": "polymer", "name": self.cfg["name"], "model": self.model["name"], "cell": man,
               "temperature_K": float(self.cfg["temperature_K"]), "family": man.get("family", "unknown")}
        dens = read_json(w / "01_equil" / "density.json")
        if dens is None and (w / "01_equil" / "log.equil").exists():
            dens = PD.density_stats(w / "01_equil" / "log.equil", rho_exp=self.cfg.get("rho_exp"))
        if dens:
            out["density"] = dens
            if "bulk_modulus" in dens and "bulk_modulus" in self.cfg["properties"]:
                out["bulk_modulus"] = dens["bulk_modulus"]
        out["structure_check"] = read_json(w / "01_equil" / "structure_check.json", {})
        for key, path in (("static", "01_equil/static.json"), ("tg", "02_tg/tg_result.json"),
                          ("dynamics", "03_dynamics/dyn_result.json"), ("elastic", "04_elastic/el_result.json")):
            r = read_json(w / path)
            if r is not None:
                if key == "static":
                    r = {k: v for k, v in r.items() if k not in ("rdf", "r_A")}
                out[key] = r
        notes = list(self.model.get("bias", []))
        if out["family"] == "aliphatic":
            notes.insert(0, "This material is aliphatic: expect about +10 % density overestimation with this model; "
                            "FFV, dynamics and moduli inherit that bias. Use relative comparisons between materials.")
        out["model_bias"] = notes
        out["applicability"] = self.model.get("applicability", "")
        write_json(w / "results.json", out)
        try:
            from ..report import poly_figures
            out["figures"] = poly_figures(out, w)
            write_json(w / "results.json", out)
        except Exception as e:
            ctx.log(f"figure generation failed: {e}")
        return out
