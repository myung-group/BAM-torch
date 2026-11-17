"""Aluminum / Al-alloy elastic-constant pipeline.

Steps
  relax0K   : 0 K box+atom relaxation (fix box/relax tri) -> relaxed0K.data, L0K.txt
  static0K  : 0 K static deformation, all modes x strains in one job -> results_0K.txt
  npt_T     : NPT at T (tri or iso) -> LT.txt (averaged box), thermo log
  deform_T_<mode> : strained NVT stress averaging, one job per mode -> res_T_<mode>.txt
  analysis  : Cij (0 K and T), VRH moduli, Born stability, comparison with reference -> results.json
"""
import os, json
from pathlib import Path
import numpy as np
from ..workflow import Step, check, gate
from ..lammps import potential_block, header_block, mass_lines, lmp_command, job_script, write_data
from ..util import render, template_path, log_has_error, parse_lammps_thermo, read_json, write_json
from ..builders.al_cell import build_structure, describe
from ..analysis import elastic as EL

MODES_CUBIC = ["xx", "yz"]
MODES_FULL = ["xx", "yy", "zz", "yz", "xz", "xy"]


def _tmpl(name):
    return template_path(name).read_text()


class _AlStep(Step):
    def __init__(self, sysobj, *a, **k):
        super().__init__(*a, **k)
        self.s = sysobj

    def _common(self, ctx):
        m = ctx.model
        return dict(header=header_block(m), potential=potential_block(m), masses=mass_lines(m["species"]))

    def _write_job(self, ctx, d, jobname, body, walltime_key, script_name="job.sh"):
        script = d / script_name
        wt = ctx.cfg["params"]["walltime_h"].get(walltime_key, 24)
        script.write_text(job_script(ctx.site, ctx.model, jobname, d, body, walltime_h=wt, executor=ctx.executor.kind))
        os.chmod(script, 0o755)
        return script


class Relax0K(_AlStep):
    def prepare(self, ctx):
        d = ctx.subdir("01_relax0K")
        atoms = self.s.atoms(ctx)
        write_data(atoms, d / "initial.data", ctx.model["species"])
        write_json(d / "structure.json", describe(atoms))
        mn = ctx.cfg["params"]["minimize"]
        txt = render(_tmpl("al_relax0K.in"), data="initial.data", etol=mn["etol"], ftol=mn["ftol"],
                     maxiter=mn["maxiter"], maxeval=mn["maxeval"], relax_mode=self.s.relax_mode(ctx), **self._common(ctx))
        (d / "in.relax0K").write_text(txt)
        body = lmp_command(ctx.site, ctx.model, "in.relax0K", "log.relax0K")
        return self._write_job(ctx, d, f"bp_r0K_{ctx.cfg['name']}"[:40], body, "relax0K")

    def already_done(self, ctx):
        d = ctx.workdir / "01_relax0K"
        return (d / "relaxed0K.data").exists() and (d / "L0K.txt").exists()

    def verify(self, ctx):
        d = ctx.workdir / "01_relax0K"
        ch = [check("relaxed0K.data", (d / "relaxed0K.data").exists(), "relaxed structure written"),
              check("L0K.txt", (d / "L0K.txt").exists(), "box parameters written")]
        err = log_has_error(d / "log.relax0K")
        ch.append(check("log-errors", err is None, err or "no ERROR in log"))
        if (d / "P0K.txt").exists():
            try:
                press = float((d / "P0K.txt").read_text().split()[1])
                ch.append(check("pressure-relaxed", abs(press) < 50, f"residual pressure {press:.1f} bar", level="warn"))
            except Exception:
                pass
        return gate(ch)


class Static0K(_AlStep):
    def prepare(self, ctx):
        d = ctx.subdir("02_static0K")
        src = ctx.workdir / "01_relax0K" / "relaxed0K.data"
        if src.exists():
            (d / "relaxed0K.data").write_bytes(src.read_bytes())
        mn = ctx.cfg["params"]["minimize"]
        txt = render(_tmpl("al_deform0K.in"), data="relaxed0K.data", etol=mn["etol"], ftol=mn["ftol"],
                     maxiter=mn["maxiter"], maxeval=mn["maxeval"], **self._common(ctx))
        (d / "in.deform0K").write_text(txt)
        body = [": > results_0K.txt", "read -r _ LX LY LZ XY XZ YZ < L0K.txt"]
        for mode in self.s.modes(ctx):
            for st in ctx.cfg["params"]["strains"]:
                sf, dt = _strain_vars(mode, st)
                body.append(lmp_command(ctx.site, ctx.model, "in.deform0K", f"log_0K_{mode}_{st}.log",
                                        dict(mode=mode, strain=st, sfac=sf, dtilt=dt, resfile="results_0K.txt"))
                            + f" > out_0K_{mode}_{st}.txt 2>&1 && echo \"[0K] {mode} {st} done\"")
        body.insert(0, f"cp ../01_relax0K/L0K.txt . 2>/dev/null; cp ../01_relax0K/relaxed0K.data . 2>/dev/null")
        return self._write_job(ctx, d, f"bp_s0K_{ctx.cfg['name']}"[:40], "\n".join(body), "static0K")

    def _expected(self, ctx):
        return len(self.s.modes(ctx)) * len(ctx.cfg["params"]["strains"])

    def already_done(self, ctx):
        f = ctx.workdir / "02_static0K" / "results_0K.txt"
        return f.exists() and sum(1 for l in open(f) if l.startswith("DATA")) >= self._expected(ctx)

    def verify(self, ctx):
        f = ctx.workdir / "02_static0K" / "results_0K.txt"
        n = sum(1 for l in open(f) if l.startswith("DATA")) if f.exists() else 0
        ch = [check("stress-lines", n >= self._expected(ctx), f"{n}/{self._expected(ctx)} DATA lines")]
        errs = [log_has_error(p) for p in (ctx.workdir / "02_static0K").glob("log_0K_*.log")]
        errs = [e for e in errs if e]
        ch.append(check("log-errors", not errs, errs[0] if errs else "no ERROR in logs"))
        return gate(ch)


class NPT(_AlStep):
    def prepare(self, ctx):
        d = ctx.subdir("03_npt")
        src = ctx.workdir / "01_relax0K" / "relaxed0K.data"
        if src.exists():
            (d / "relaxed0K.data").write_bytes(src.read_bytes())
        p = ctx.cfg["params"]
        txt = render(_tmpl("al_npt.in"), data="relaxed0K.data", T=float(ctx.cfg["temperature_K"]),
                     nequil=p["npt_equil_steps"], navg=p["npt_avg_steps"], navg_rep=max(1, p["npt_avg_steps"] // 10), dt=p["timestep_ps"],
                     nsnap_every=max(1, p["npt_avg_steps"] // 5),
                     couple=self.s.npt_couple(ctx), seed=p["seed"], **self._common(ctx))
        (d / "in.npt").write_text(txt)
        body = "cp ../01_relax0K/relaxed0K.data . 2>/dev/null\n" + lmp_command(ctx.site, ctx.model, "in.npt", "log.npt")
        return self._write_job(ctx, d, f"bp_npt_{ctx.cfg['name']}"[:40], body, "npt")

    def already_done(self, ctx):
        return (ctx.workdir / "03_npt" / "LT.txt").exists()

    def verify(self, ctx):
        d = ctx.workdir / "03_npt"
        ch = [check("LT.txt", (d / "LT.txt").exists(), "averaged box written")]
        err = log_has_error(d / "log.npt")
        ch.append(check("log-errors", err is None, err or "no ERROR in log"))
        try:
            blocks = parse_lammps_thermo(d / "log.npt")
            cols, rows = blocks[-1]
            T = rows[:, cols.index("Temp")].mean()
            P = rows[:, cols.index("Press")].mean()
            Tt = float(ctx.cfg["temperature_K"])
            ch.append(check("temperature", abs(T - Tt) < 0.05 * Tt + 5, f"<T>={T:.1f} K (target {Tt})", level="warn"))
            ch.append(check("pressure", abs(P) < 1000, f"<P>={P:.0f} bar (target 0)", level="warn"))
        except Exception as e:
            ch.append(check("thermo-parse", False, str(e), level="warn"))
        return gate(ch)


class DeformT(_AlStep):
    def __init__(self, sysobj, mode, **k):
        super().__init__(sysobj, f"deform_T_{mode}", deps=["npt_T", "relax0K"], dirname="04_deform_T", **k)
        self.mode = mode

    def prepare(self, ctx):
        d = ctx.subdir("04_deform_T")
        p = ctx.cfg["params"]
        if not (d / "in.deformT").exists():
            txt = render(_tmpl("al_deformT.in"), data="relaxed0K.data", T=float(ctx.cfg["temperature_K"]),
                         nequil=p["deform_equil_steps"], nprod=p["deform_prod_steps"], nprod_rep=max(1, p["deform_prod_steps"] // 10),
                         nsnap_every=max(1, p["deform_prod_steps"] // 5),
                         dt=p["timestep_ps"], **self._common(ctx))
            (d / "in.deformT").write_text(txt)
        body = ["cp ../01_relax0K/relaxed0K.data . 2>/dev/null", "cp ../03_npt/LT.txt . 2>/dev/null",
                "read -r _ LX LY LZ XY XZ YZ < LT.txt", f": > res_T_{self.mode}.txt"]
        for k, st in enumerate(p["strains"]):
            sf, dt = _strain_vars(self.mode, st, lref_var=True)
            body.append(lmp_command(ctx.site, ctx.model, "in.deformT", f"log_T_{self.mode}_{st}.log",
                                    dict(LX="$LX", LY="$LY", LZ="$LZ", XY="$XY", XZ="$XZ", YZ="$YZ", mode=self.mode, strain=st,
                                         sfac=sf, dtilt=dt, seed=p["seed"] + 17 * k + 1, resfile=f"res_T_{self.mode}.txt"))
                        + f" > out_T_{self.mode}_{st}.txt 2>&1 && echo \"[T] {self.mode} {st} done\"")
        return self._write_job(ctx, d, f"bp_d{self.mode}_{ctx.cfg['name']}"[:40], "\n".join(body), "deform", script_name=f"job_{self.mode}.sh")

    def _res(self, ctx):
        return ctx.workdir / "04_deform_T" / f"res_T_{self.mode}.txt"

    def already_done(self, ctx):
        f = self._res(ctx)
        return f.exists() and sum(1 for l in open(f) if l.startswith("DATA")) >= len(ctx.cfg["params"]["strains"])

    def verify(self, ctx):
        f = self._res(ctx)
        n = sum(1 for l in open(f) if l.startswith("DATA")) if f.exists() else 0
        ch = [check("stress-lines", n >= len(ctx.cfg["params"]["strains"]), f"{n}/{len(ctx.cfg['params']['strains'])} DATA lines")]
        errs = [e for e in (log_has_error(p) for p in (ctx.workdir / "04_deform_T").glob(f"log_T_{self.mode}_*.log")) if e]
        ch.append(check("log-errors", not errs, errs[0] if errs else "no ERROR in logs"))
        return gate(ch)


def _strain_vars(mode, st, lref_var=False):
    """(sfac, dtilt) LAMMPS variables for a given mode/strain. Shear tilt = strain * reference box length."""
    if mode in ("xx", "yy", "zz"):
        return f"{1.0 + st:.6f}", "0.0"
    ref = {"yz": "LZ", "xz": "LZ", "xy": "LY"}[mode]   # tilt is added to the box vector along the second index
    if lref_var:
        return "1.0", f"$(awk -v s={st} -v l=${ref} 'BEGIN{{print s*l}}')"
    return "1.0", f"$(awk -v s={st} -v l=${ref} 'BEGIN{{print s*l}}')"


class Analysis(_AlStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "analysis", deps=deps, kind="python")

    def run(self, ctx):
        return self.s.analyze(ctx)

    def verify(self, ctx):
        r = read_json(ctx.workdir / "results.json", {})
        return gate([check("results.json", bool(r), "analysis written")])


class AluminumSystem:
    name = "aluminum"

    def __init__(self, cfg, model):
        self.cfg, self.model = cfg, model
        self._atoms = None

    # ----- structure -----
    def atoms(self, ctx=None):
        if self._atoms is None:
            self._atoms = build_structure(self.cfg["structure"], self.model["species"])
        return self._atoms

    def symmetry(self, ctx=None):
        s = self.cfg["params"]["symmetry"]
        if s != "auto":
            return s
        st = self.cfg["structure"]
        return "cubic" if (st["type"] == "fcc" and not st.get("substitute")) else "full"

    def modes(self, ctx=None):
        return MODES_CUBIC if self.symmetry() == "cubic" else MODES_FULL

    def relax_mode(self, ctx=None):
        return "iso" if self.symmetry() == "cubic" else "tri"

    def npt_couple(self, ctx=None):
        return "iso" if self.symmetry() == "cubic" else "tri"

    # ----- steps -----
    def steps(self):
        props = self.cfg["properties"]
        wt = self.cfg["params"]["walltime_h"]
        steps = [Relax0K(self, "relax0K", walltime_h=wt["relax0K"], description="0 K cell relaxation", dirname="01_relax0K")]
        deps = ["relax0K"]
        if "elastic_0K" in props:
            steps.append(Static0K(self, "static0K", deps=["relax0K"], walltime_h=wt["static0K"], description="0 K static deformation", dirname="02_static0K"))
            deps.append("static0K")
        if "elastic_finite_T" in props:
            steps.append(NPT(self, "npt_T", deps=["relax0K"], walltime_h=wt["npt"], description=f"NPT {self.cfg['temperature_K']} K", dirname="03_npt"))
            for m in self.modes():
                steps.append(DeformT(self, m, walltime_h=wt["deform"], description=f"strained NVT mode {m}"))
                deps.append(f"deform_T_{m}")
        steps.append(Analysis(self, deps))
        if self.cfg.get("loop", {}).get("enabled"):
            from ..loop.steps import loop_steps
            steps += loop_steps(self, self.cfg)
        return steps

    # ----- learning loop hooks -----
    def loop_frames(self, ctx):
        """Snapshots of this run, grouped by where they come from (input of the uncertainty gate)."""
        from ..loop import frames as FR
        w, sp = ctx.workdir, self.model["species"]
        g = {"static0K": [], "deform_T": [], "npt": FR.read_lammps_dump(w / "03_npt" / "snap_npt.lammpstrj", sp, info={"group": "npt"})}
        from ase.io import read
        from ase.data import atomic_numbers
        g["relaxed"] = []
        for f in (w / "01_relax0K" / "relaxed0K.data", w / "03_npt" / "thermal_T.data"):
            if f.exists():
                a = read(str(f), format="lammps-data", atom_style="atomic")
                if "type" in a.arrays:
                    a.set_atomic_numbers([atomic_numbers[sp[t - 1]] for t in a.get_array("type")])
                for key in ("momenta", "type", "id"):
                    if key in a.arrays:
                        del a.arrays[key]
                a.wrap(); a.info = {"group": "relaxed", "source": f.name}
                g["relaxed"].append(a)
        for f in sorted((w / "02_static0K").glob("snap_0K_*.lammpstrj")):
            g["static0K"] += FR.read_lammps_dump(f, sp, info={"group": "static0K"})
        for f in sorted((w / "04_deform_T").glob("snap_T_*.lammpstrj")):
            g["deform_T"] += FR.read_lammps_dump(f, sp, info={"group": "deform_T"})
        return g

    def loop_errors(self, res):
        """{property: {calc, ref, err_pct}} for the accuracy gate."""
        out = {}
        lat = res.get("lattice_0K", {})
        if "a_err_pct" in lat:
            out["a"] = {"calc": lat["a_A"], "ref": lat["a_ref_A"], "err_pct": lat["a_err_pct"]}
        for key, tag in (("elastic_0K", "0K"), ("elastic_finite_T", "T")):
            for name, e in (res.get(key, {}).get("vs_reference") or {}).items():
                out[f"{name}_{tag}"] = dict(e)
        return out

    def loop_pool(self, ctx, d, step):
        """Candidates = targeted strain grid on the relaxed cell + the run's own snapshots (all DFT-sized)."""
        from ..loop import frames as FR, recipes as RC
        if ctx.dry:
            return "echo '[pool] dry'"
        S = ctx.cfg["loop"]["select"]
        relaxed = self.loop_frames(ctx)["relaxed"][0].copy()
        rc = S.get("recipe") or {}
        st = ctx.cfg["structure"]
        if rc.get("supercell") and st.get("type") == "fcc" and not st.get("substitute"):
            # Strain frames on a smaller cell of the same relaxed lattice parameter: elastic constants are a bulk
            # property, and a metal needs a dense k-mesh for a usable DFT stress - on the 108-atom cell that is
            # 4x4x4 and ~1.5 GPU-h per single point (2026-09-23), on a 32-atom cell 6x6x6 is minutes.
            from ase.build import bulk
            n0 = [int(x) for x in st["supercell"]]
            a = float(np.mean([relaxed.cell.lengths()[i] / n0[i] for i in range(3)]))
            base = bulk(st["element"], "fcc", a=a, cubic=True) * tuple(int(x) for x in rc["supercell"])
            base.set_pbc(True)
            ctx.log(f"pool: strain recipe on a {len(base)}-atom cell (a = {a:.4f} A from the relaxed {len(relaxed)}-atom cell)")
        else:
            base = relaxed
        # a new random stream every iteration: with one fixed seed each round regenerated the same rattles and random strains
        rc = dict(rc, seed=RC.pool_seed(rc.get("seed", 11), ctx.cfg["name"], ctx.cfg["loop"].get("iteration", 0)))
        pool = RC.al_candidates(base, MODES_FULL if self.symmetry() != "cubic" else ["xx", "yy", "zz", "yz", "xz", "xy"], rc)
        for a in pool:
            a.info["group"] = "recipe"
        for name, fr in self.loop_frames(ctx).items():
            pool += FR.thin(fr, 60)
        pool = [a for a in pool if len(a) <= int(S["max_atoms_dft"])]
        FR.write_extxyz(d / "pool.extxyz", pool)
        return f"echo '[pool] {len(pool)} candidate structures'"

    # ----- analysis -----
    def analyze(self, ctx):
        w = ctx.workdir
        out = {"system": "aluminum", "name": self.cfg["name"], "model": self.model["name"],
               "structure": read_json(w / "01_relax0K" / "structure.json", {}), "symmetry": self.symmetry()}
        l0 = w / "01_relax0K" / "L0K.txt"
        if l0.exists():
            v = l0.read_text().split()
            try:
                out["lattice_0K"] = {"box": [float(x) for x in v[1:7]]}
                st = self.cfg["structure"]
                if st["type"] == "fcc":
                    n = st["supercell"][0]
                    a = float(v[1]) / n
                    out["lattice_0K"]["a_A"] = a
                    ref = self.cfg.get("reference", {}).get("a_A")
                    if ref:
                        out["lattice_0K"]["a_ref_A"] = ref
                        out["lattice_0K"]["a_err_pct"] = 100 * (a - ref) / ref
            except Exception:
                pass
        ref = self.cfg.get("reference", {})
        f0 = w / "02_static0K" / "results_0K.txt"
        if f0.exists():
            r0 = EL.analyze(f0, self.symmetry())
            r0["vs_reference"] = EL.compare(r0, ref.get("elastic_0K", ref.get("elastic")))
            out["elastic_0K"] = r0
        fT = sorted((w / "04_deform_T").glob("res_T_*.txt")) if (w / "04_deform_T").exists() else []
        if fT:
            merged = w / "04_deform_T" / "results_T.txt"
            merged.write_text("".join(p.read_text() for p in fT))
            rT = EL.analyze(merged, self.symmetry())
            rT["T_K"] = float(self.cfg["temperature_K"])
            rT["vs_reference"] = EL.compare(rT, ref.get("elastic_finite_T", ref.get("elastic")))
            lt = w / "03_npt" / "LT.txt"
            if lt.exists():
                v = lt.read_text().split()
                rT["box_T"] = [float(x) for x in v[1:7]]
                if self.cfg["structure"]["type"] == "fcc":
                    rT["a_T_A"] = float(v[1]) / self.cfg["structure"]["supercell"][0]
            out["elastic_finite_T"] = rT
        out["model_bias"] = self.model.get("bias", [])
        out["applicability"] = self.model.get("applicability", "")
        write_json(w / "results.json", out)
        try:
            from ..report import al_figures
            out["figures"] = al_figures(out, w)
            write_json(w / "results.json", out)
        except Exception as e:
            ctx.log(f"figure generation failed: {e}")
        return out
