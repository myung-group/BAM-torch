"""Solid electrolyte: ionic conductivity from MLMD.

Steps
  relax0K      : 0 K box + atom relaxation of the (super)cell                    -> relaxed0K.data, cell0K.txt
  md_<T>K      : one job per temperature (they run in parallel): NPT -> NVT at the averaged cell -> NVT production with
                 unwrapped mobile-ion positions                                   -> prod_ion.lammpstrj, cellT.txt
  analysis     : MSD -> D (block error bars) -> Nernst-Einstein sigma per T -> Arrhenius Ea and sigma at report_T_K
"""
import os
from pathlib import Path
import numpy as np
from ..workflow import Step, check, gate
from ..lammps import potential_block, header_block, mass_lines, lmp_command, job_script, write_data
from ..util import render, template_path, log_has_error, parse_lammps_thermo, read_json, write_json
from ..builders import electrolyte_cell as EC
from ..analysis import electrolyte_cond as CD


def _tmpl(name):
    return template_path(name).read_text()


def tdir(T):
    return f"02_md_{int(round(float(T)))}K"


class _SEStep(Step):
    def __init__(self, sysobj, *a, **k):
        super().__init__(*a, **k)
        self.s = sysobj

    def _common(self, ctx):
        m = ctx.model
        return dict(header=header_block(m), potential=potential_block(m), masses=mass_lines(m["species"]))

    def _write_job(self, ctx, d, jobname, body, walltime_h, script_name="job.sh"):
        script = d / script_name
        script.write_text(job_script(ctx.site, ctx.model, jobname, d, body, walltime_h=walltime_h, executor=ctx.executor.kind))
        os.chmod(script, 0o755)
        return script


class Relax0K(_SEStep):
    def prepare(self, ctx):
        d = ctx.subdir("01_relax0K")
        atoms = self.s.atoms()
        write_data(atoms, d / "initial.data", ctx.model["species"])
        write_json(d / "structure.json", EC.describe(atoms, self.s.ion()))
        mn = ctx.cfg["params"]["minimize"]
        txt = render(_tmpl("se_relax.in"), data="initial.data", etol=mn["etol"], ftol=mn["ftol"], maxiter=mn["maxiter"],
                     maxeval=mn["maxeval"], relax_mode=self.s.cell_mode(), **self._common(ctx))
        (d / "in.relax0K").write_text(txt)
        body = lmp_command(ctx.site, ctx.model, "in.relax0K", "log.relax0K")
        return self._write_job(ctx, d, f"bp_se0K_{ctx.cfg['name']}"[:40], body, ctx.cfg["params"]["walltime_h"]["relax"])

    def already_done(self, ctx):
        d = ctx.workdir / "01_relax0K"
        return (d / "relaxed0K.data").exists() and (d / "cell0K.txt").exists()

    def verify(self, ctx):
        d = ctx.workdir / "01_relax0K"
        ch = [check("relaxed0K.data", (d / "relaxed0K.data").exists(), "relaxed structure written")]
        err = log_has_error(d / "log.relax0K")
        ch.append(check("log-errors", err is None, err or "no ERROR in log"))
        c0 = d / "cell0K.txt"
        st = read_json(d / "structure.json", {})
        if c0.exists() and st.get("volume_A3"):
            v = [float(x) for x in c0.read_text().split()[1:]]
            dv = 100 * (v[6] - st["volume_A3"]) / st["volume_A3"]
            ch.append(check("volume-change", abs(dv) < 15, f"0 K volume {v[6]:.1f} A^3 ({dv:+.1f} % vs input)", level="warn"))
            ch.append(check("pressure-relaxed", abs(v[7]) < 500, f"residual pressure {v[7]:.0f} bar", level="warn"))
        return gate(ch)


class MDT(_SEStep):
    def __init__(self, sysobj, T, walltime_h):
        super().__init__(sysobj, f"md_{int(round(float(T)))}K", deps=["relax0K"], walltime_h=walltime_h,
                         description=f"NPT -> NVT production at {float(T):.0f} K", dirname=tdir(T))
        self.T = float(T)

    def prepare(self, ctx):
        d = ctx.subdir(tdir(self.T))
        p = ctx.cfg["params"]; dt = float(p["timestep_ps"])
        steps = lambda ps: max(1, int(round(float(ps) / dt)))
        n_avg = steps(p["npt_ps"]) // 2
        couple = self.s.cell_mode()
        if couple == "tri":
            cb = ("change_box      all x scale $(v_alx/lx) y scale $(v_aly/ly) z scale $(v_alz/lz) "
                  "xy final ${axy} xz final ${axz} yz final ${ayz} remap units box")
        else:
            cb = "change_box      all x scale $(v_alx/lx) y scale $(v_aly/ly) z scale $(v_alz/lz) remap units box"
        dump_every = steps(p["dump_every_ps"])
        txt = render(_tmpl("se_md.in"), data="relaxed0K.data", T=self.T, seed=int(p["seed"]) + int(self.T), dt=dt,
                     ion_type=ctx.model["species"].index(self.s.ion()) + 1, couple=couple, change_box=cb,
                     npt_ps=p["npt_ps"], nvt_ps=p["nvt_ps"], prod_ps=p["prod_ps"],
                     n_npt_eq=steps(p["npt_ps"]) - n_avg, n_npt_avg=n_avg, navg_rep=max(1, n_avg // 10),
                     n_nvt=steps(p["nvt_ps"]), n_prod=steps(p["prod_ps"]), dump_every=dump_every,
                     snap_every=max(dump_every, steps(p["prod_ps"]) // int(p["n_snapshots"])),
                     snap_every_npt=max(1, steps(p["npt_ps"]) // 10), thermo_every=max(100, steps(1.0)),
                     **self._common(ctx))
        (d / "in.md").write_text(txt)
        body = "cp ../01_relax0K/relaxed0K.data . 2>/dev/null\n" + lmp_command(ctx.site, ctx.model, "in.md", "log.md")
        return self._write_job(ctx, d, f"bp_se{int(self.T)}_{ctx.cfg['name']}"[:40], body, self.walltime_h)

    def already_done(self, ctx):
        d = ctx.workdir / tdir(self.T)
        return (d / "md_done.txt").exists() and (d / "prod_ion.lammpstrj").exists()

    def verify(self, ctx):
        d = ctx.workdir / tdir(self.T)
        ch = [check("md_done", (d / "md_done.txt").exists(), "production finished"),
              check("trajectory", (d / "prod_ion.lammpstrj").exists(), "mobile-ion trajectory written")]
        err = log_has_error(d / "log.md")
        ch.append(check("log-errors", err is None, err or "no ERROR in log"))
        try:
            cols, rows = parse_lammps_thermo(d / "log.md")[-1]
            Tm = rows[:, cols.index("Temp")].mean()
            ch.append(check("temperature", abs(Tm - self.T) < 0.05 * self.T + 10, f"<T> production {Tm:.0f} K (target {self.T:.0f})", level="warn"))
        except Exception as e:
            ch.append(check("thermo-parse", False, str(e), level="warn"))
        c0, cT = ctx.workdir / "01_relax0K" / "cell0K.txt", d / "cellT.txt"
        if c0.exists() and cT.exists():
            v0 = float(c0.read_text().split()[7]); vT = float(cT.read_text().split()[7])
            dv = 100 * (vT - v0) / v0
            ch.append(check("thermal-expansion", -2 < dv < 15, f"NPT volume {vT:.0f} A^3 ({dv:+.1f} % vs 0 K)", level="warn"))
        fin = d / "final_T.data"
        if fin.exists():
            dmin = self.s.min_distance(fin)
            ch.append(check("no-collapse", dmin > 0.6, f"shortest interatomic distance {dmin:.2f} A at the end of production"))
        return gate(ch)


class Analysis(_SEStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "analysis", deps=deps, kind="python", description="MSD -> D -> Nernst-Einstein -> Arrhenius")

    def run(self, ctx):
        return self.s.analyze(ctx)

    def verify(self, ctx):
        r = read_json(ctx.workdir / "results.json", {})
        ch = [check("results.json", bool(r), "analysis written")]
        rows = r.get("per_T", [])
        nd = sum(1 for x in rows if x.get("diffusive"))
        ch.append(check("diffusive-temperatures", nd >= 2, f"{nd}/{len(rows)} temperatures with diffusive ion motion "
                        "(MSD >= params.min_msd_A2 and log-log slope 0.7-1.3)", level="warn"))
        return gate(ch)


class ElectrolyteSystem:
    name = "electrolyte"

    def __init__(self, cfg, model):
        self.cfg, self.model = cfg, model
        self._atoms = None

    def atoms(self, ctx=None):
        if self._atoms is None:
            self._atoms = EC.build_structure(self.cfg["structure"], self.model["species"])
        return self._atoms

    def ion(self):
        return EC.pick_mobile_ion(self.atoms().get_chemical_symbols(), self.cfg.get("mobile_ion", "auto"))

    def charge(self):
        q = self.cfg["params"].get("ion_charge")
        return float(q) if q is not None else float(EC.FORMAL_CHARGE.get(self.ion(), 1))

    def cell_mode(self):
        m = self.cfg["params"]["cell"]
        if m != "auto":
            return m
        ang = self.atoms().cell.angles()
        return "aniso" if np.allclose(ang, 90.0, atol=0.01) else "tri"

    def temperatures(self):
        return [float(t) for t in self.cfg["temperatures_K"]]

    def min_distance(self, data):
        from ase.io import read
        from ase.neighborlist import neighbor_list
        a = read(str(data), format="lammps-data", atom_style="atomic")
        d = neighbor_list("d", a, 4.0)
        return float(d.min()) if len(d) else 4.0

    def steps(self):
        wt = self.cfg["params"]["walltime_h"]
        steps = [Relax0K(self, "relax0K", walltime_h=wt["relax"], description="0 K cell relaxation", dirname="01_relax0K")]
        deps = []
        for T in self.temperatures():
            s = MDT(self, T, wt["md"]); steps.append(s); deps.append(s.name)
        steps.append(Analysis(self, deps))
        if self.cfg.get("loop", {}).get("enabled"):
            from ..loop.steps import loop_steps
            steps += loop_steps(self, self.cfg)
        return steps

    # ----- snapshots of the run (student distillation: `bam-prop distill <workdir>`) -----
    def loop_frames(self, ctx):
        """Structures this run visited, grouped by origin: the 0 K cell, NPT (volume fluctuations) and production
        snapshots of every temperature. A student distilled on them reproduces the teacher on this material."""
        from ..loop import frames as FR
        from ase.io import read
        from ase.data import atomic_numbers
        w, sp = ctx.workdir, self.model["species"]
        g = {"relaxed": []}
        f = w / "01_relax0K" / "relaxed0K.data"
        if f.exists():
            a = read(str(f), format="lammps-data", atom_style="atomic")
            if "type" in a.arrays:
                a.set_atomic_numbers([atomic_numbers[sp[t - 1]] for t in a.get_array("type")])
            for key in ("momenta", "type", "id"):
                if key in a.arrays:
                    del a.arrays[key]
            a.wrap(); a.info = {"group": "relaxed", "source": f.name}
            g["relaxed"].append(a)
        for T in self.temperatures():
            d = w / tdir(T)
            g[f"npt_{int(T)}K"] = FR.read_lammps_dump(d / "snap_npt.lammpstrj", sp, info={"group": f"npt_{int(T)}K", "T_K": T})
            g[f"md_{int(T)}K"] = FR.read_lammps_dump(d / "snap.lammpstrj", sp, info={"group": f"md_{int(T)}K", "T_K": T})
        return {k: v for k, v in g.items() if v}

    # ----- learning loop hooks -----
    def loop_errors(self, res):
        """{property: {calc, ref, err_pct}} for the accuracy gate: sigma at report_T_K and Ea (targets: sigma, Ea in %)."""
        out = {}
        for k, e in (res.get("vs_reference") or {}).items():
            out[k] = {"calc": e["calc"], "ref": e["ref"], "err_pct": e["err_pct"]}
        return out

    def loop_unconverged(self, ctx, res):
        """An Arrhenius fit needs >= 2 temperatures where the ions really diffused; otherwise an accuracy miss says
        nothing about the model (the MD was too short / too cold) - run longer instead of labelling."""
        rows = res.get("per_T", [])
        nd = sum(1 for r in rows if r.get("diffusive"))
        if nd < 2:
            slow = ", ".join(f"{r['T_K']:.0f} K (MSD {r['msd_end_A2']:.1f} A^2, slope {r['loglog_slope']:.2f})" for r in rows if not r.get("diffusive"))
            return (f"only {nd} of {len(rows)} temperatures show diffusive {res.get('mobile_ion', 'ion')} motion ({slow}): "
                    "lengthen params.prod_ps or use higher temperatures")
        bad = [r for r in rows if r.get("diffusive") and np.isfinite(r.get("D_err_A2_ps", np.nan)) and r["D_err_A2_ps"] > 0.5 * r["D_A2_ps"]]
        if bad:
            return "D error bar above 50 % at " + ", ".join(f"{r['T_K']:.0f} K" for r in bad) + ": lengthen params.prod_ps"
        return None

    def small_cell(self, ctx):
        """DFT-sized cell for the labels: the input crystal repeated to >= loop.select.sample.se_min_atoms atoms and
        widths >= se_min_width_A (the 416-atom MD cell would cost hours per VASP single point)."""
        sm = ctx.cfg["loop"]["select"]["sample"]
        unit = EC.read_structure(self.cfg["structure"], self.model["species"])
        sc = EC.auto_supercell(unit, int(sm.get("se_min_atoms", 40)), float(sm.get("se_min_width_A", 8.0)))
        a = unit * tuple(sc)
        a.info = {"supercell": sc}
        return a

    def loop_pool(self, ctx, d, step):
        """Candidates = MLMD snapshots of a DFT-sized cell of this crystal: NPT at every MD temperature, a hot block
        (max T + T_hot_offset_K: hopping events, distorted environments) and a compressed block (P_hi_bar)."""
        p = ctx.cfg["params"]; L = ctx.cfg["loop"]["select"]; sm = L["sample"]; dt = float(p["timestep_ps"])
        ps = lambda x: max(1, int(round(float(x) / dt)))
        if not ctx.dry:
            a = self.small_cell(ctx)
            if len(a) > int(L["max_atoms_dft"]):
                raise ValueError(f"the DFT cell has {len(a)} atoms > loop.select.max_atoms_dft {L['max_atoms_dft']}")
            write_data(a, d / "small.data", ctx.model["species"])
            write_json(d / "small_cell.json", EC.describe(a, self.ion()))
        com = dict(header=header_block(ctx.model), potential=potential_block(ctx.model), masses=mass_lines(ctx.model["species"]))
        couple = self.cell_mode()
        Ts = self.temperatures()
        states = [(f"T{int(T)}", f"NPT at {T:.0f} K", T, f"npt temp {T} {T} $(100*dt) {couple} 0.0 0.0 $(1000*dt)") for T in Ts]
        Th = max(Ts) + float(sm["T_hot_offset_K"])
        states.append(("hot", f"NPT at {Th:.0f} K (hot: hops, distorted environments)", Th, f"npt temp {Th} {Th} $(100*dt) {couple} 0.0 0.0 $(1000*dt)"))
        Pc, Tc = float(sm["P_hi_bar"]), float(np.median(Ts))
        states.append(("comp", f"NPT at {Pc:.0f} bar, {Tc:.0f} K (compressed)", Tc, f"npt temp {Tc} {Tc} $(100*dt) {couple} {Pc} {Pc} $(1000*dt)"))
        txt = [render(_tmpl("se_sample_head.in"), data="small.data", dt=dt, relax_mode=couple, thermo_every=max(100, ps(1.0)), **com)]
        for k, (name, comment, T, ens) in enumerate(states):
            txt.append(render(_tmpl("se_sample_block.in"), name=name, comment=comment, T=T, seed=int(p["seed"]) + 101 * (k + 1) + int(ctx.cfg["loop"].get("iteration", 0)),
                              ensemble=ens, n_relax=ps(sm["relax_ps"]), n_block=ps(sm["block_ps"]), every=ps(sm["every_ps"])))
        txt.append('print "SAMPLE_COMPLETE"\n')
        (d / "in.sample").write_text("\n".join(txt))
        py = step._py(ctx)
        items = " ".join(f"{n}=sample_{n}.lammpstrj" for n, *_ in states)
        return "\n".join(["grep -q SAMPLE_COMPLETE log.sample 2>/dev/null || " + lmp_command(ctx.site, ctx.model, "in.sample", "log.sample") + " || exit 1",
                          f"{py} -m bamprop.loop.frames collect --species {' '.join(self.model['species'])} --out pool.extxyz {items} || exit 1"])

    def loop_pool_checks(self, ctx, d):
        """The small cell must sit at the production cell's volume per atom at the same temperature (else its labels
        describe another state)."""
        from ase.io import read
        out = []
        fr = read(str(d / "pool.extxyz"), index=":")
        for T in self.temperatures():
            g = [a for a in fr if a.info.get("group") == f"T{int(T)}"]
            cT = ctx.workdir / tdir(T) / "cellT.txt"
            if not g or not cT.exists():
                continue
            v_small = float(np.mean([a.get_volume() / len(a) for a in g]))
            n_big = read_json(ctx.workdir / "01_relax0K" / "structure.json", {}).get("n_atoms")
            if not n_big:
                continue
            v_big = float(cT.read_text().split()[7]) / n_big
            dev = 100 * (v_small / v_big - 1)
            out.append(check(f"volume-{int(T)}K", abs(dev) <= 5.0, f"small cell {v_small:.2f} vs MD cell {v_big:.2f} A^3/atom ({dev:+.1f} %, limit ±5 %)", level="warn"))
        return out

    # ----- analysis -----
    def analyze(self, ctx):
        w = ctx.workdir; p = self.cfg["params"]
        out = {"system": "electrolyte", "name": self.cfg["name"], "model": self.model["name"],
               "structure": read_json(w / "01_relax0K" / "structure.json", {}), "mobile_ion": self.ion(), "ion_charge": self.charge(),
               "haven_ratio": float(p["haven_ratio"]), "method": "Nernst-Einstein from the tracer MSD of the mobile ions"}
        c0 = w / "01_relax0K" / "cell0K.txt"
        if c0.exists():
            v = [float(x) for x in c0.read_text().split()[1:]]
            st = out["structure"]
            mass = st.get("density_gcc", 0) * st.get("volume_A3", 0)
            out["cell_0K"] = dict(lx=v[0], ly=v[1], lz=v[2], volume_A3=v[6], pressure_bar=v[7], pe_eV_atom=v[8],
                                  density_gcc=mass / v[6] if v[6] else None)
        rows = []
        for T in self.temperatures():
            d = w / tdir(T)
            dump, cT = d / "prod_ion.lammpstrj", d / "cellT.txt"
            if not (dump.exists() and cT.exists()):
                continue
            vol = float(cT.read_text().split()[7])
            try:
                r = CD.analyze_T(dump, T, vol, float(p["timestep_ps"]), self.charge(), float(p["haven_ratio"]),
                                 tuple(p["msd_fit_range"]), int(p["n_blocks"]), float(p["min_msd_A2"]))
            except Exception as e:
                ctx.log(f"analysis {T:.0f} K failed: {e}"); continue
            r["volume_change_pct"] = 100 * (vol - out["cell_0K"]["volume_A3"]) / out["cell_0K"]["volume_A3"] if "cell_0K" in out else None
            rows.append(r)
        out["per_T"] = rows
        out["arrhenius"] = CD.arrhenius(rows, float(self.cfg["report_T_K"]))
        out["vs_reference"] = CD.compare(out["arrhenius"], self.cfg.get("reference") or {})
        out["notes"] = [f"tracer (self) diffusion of {self.ion()}; conductivity by Nernst-Einstein with Haven ratio {float(p['haven_ratio'])}",
                        "the room-temperature value is an Arrhenius extrapolation from the MD temperatures (assumes no phase change in between)",
                        "a temperature counts only if the ions really diffuse in the production window (see per-T 'diffusive')"]
        out["model_bias"] = self.model.get("bias", [])
        out["applicability"] = self.model.get("applicability", "")
        write_json(w / "results.json", out)
        try:
            from ..report import electrolyte_figures
            out["figures"] = electrolyte_figures(out, w)
            write_json(w / "results.json", out)
        except Exception as e:
            ctx.log(f"figure generation failed: {e}")
        return out
