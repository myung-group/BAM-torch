"""Quinone-CO2 capture pipeline: Q(2-) + CO2 -> Q(CO2)(2-) (anionic carbonate chemisorption), molecular / non-periodic.

Steps
  vertical : single points on every complex and on its frozen fragments          -> E_vert
  relax    : FIRE -> LBFGS of complex, bare quinone dianion and free CO2; verdict
             bound | desorbed | reaction per structure                           -> E_adiab, minima
  analysis : tables, merged minima, accuracy vs reference values if given        -> results.json, report

The model is evaluated through its python calculator (no LAMMPS): the systems are 15-40 atom anions in vacuum.
Workflow and conventions follow the adsorption-260803 validation so that numbers are comparable with it.
"""
import os, csv
from pathlib import Path
import numpy as np
from ..workflow import Step, check, gate
from ..util import read_json, write_json
from ..builders import quinone_complex as QC
from ..analysis import quinone_eads as QA


class _QStep(Step):
    def __init__(self, sysobj, *a, **k):
        super().__init__(*a, **k)
        self.s = sysobj

    def _job(self, ctx, d, jobname, cmd, spec, walltime_h):
        from ..loop.steps import job_script, _section
        from ..loop.calc import is_zbased
        spec = dict(spec, pkl=ctx.model["path"], zbased=is_zbased(ctx.model), head_e_corr=ctx.model.get("head_e_corr"))
        write_json(d / f"spec_{cmd}.json", spec)
        sec = _section(ctx.site, "train")
        body = f"{sec['python']} -m bamprop.quinone_run {cmd} spec_{cmd}.json > {cmd}.log 2>&1"
        script = d / "job.sh"
        script.write_text(job_script(ctx.site, sec, jobname[:40], d, body, walltime_h, ctx.executor.kind))
        os.chmod(script, 0o755)
        return script

    def _log_ok(self, d, name, marker):
        f = d / f"{name}.log"
        txt = f.read_text(errors="ignore") if f.exists() else ""
        err = next((txt[txt.find(p):][:300].replace("\n", " | ") for p in ("Traceback", "CUDA out of memory", "Killed") if p in txt), None)
        return [check(marker, marker in txt, "finished" if marker in txt else f"{name}.log: marker missing"), check("log-errors", err is None, err or "clean")]


class Vertical(_QStep):
    def prepare(self, ctx):
        d = ctx.subdir("02_vertical")
        inp = self.s.ensure_inputs(ctx)
        return self._job(ctx, d, f"bp_qv_{ctx.cfg['name']}", "evert", dict(inputs=str(inp), out="evert.json"), ctx.cfg["params"]["walltime_h"]["vertical"])

    def already_done(self, ctx):
        r = read_json(ctx.workdir / "02_vertical" / "evert.json")
        return bool(r) and len(r) >= len(self.s.inputs(ctx))

    def verify(self, ctx):
        d = ctx.workdir / "02_vertical"
        ch = self._log_ok(d, "evert", "EVERT_COMPLETE")
        r = read_json(d / "evert.json", {})
        n = len(self.s.inputs(ctx))
        ch.append(check("single-points", len(r) >= n, f"{len(r)}/{n} structures"))
        bad = [k for k, v in r.items() if not all(np.isfinite(v[x]) for x in ("e_complex", "e_quinone", "e_co2"))]
        ch.append(check("finite-energies", not bad, f"{len(bad)} non-finite" if bad else "all finite"))
        return gate(ch)


class Relax(_QStep):
    def prepare(self, ctx):
        d = ctx.subdir("03_relax")
        inp = self.s.ensure_inputs(ctx)
        return self._job(ctx, d, f"bp_qr_{ctx.cfg['name']}", "relax", dict(inputs=str(inp), workdir="structures", out="relax.json",
                                                                          optimizer=ctx.cfg["params"]["optimizer"]), ctx.cfg["params"]["walltime_h"]["relax"])

    def already_done(self, ctx):
        r = read_json(ctx.workdir / "03_relax" / "relax.json")
        return bool(r) and len(r) >= len(self.s.inputs(ctx)) + 1

    def verify(self, ctx):
        d = ctx.workdir / "03_relax"
        ch = self._log_ok(d, "relax", "RELAX_COMPLETE")
        r = {k: v for k, v in (read_json(d / "relax.json", {}) or {}).items() if not k.startswith("__")}
        n = len(self.s.inputs(ctx))
        ch.append(check("relaxed", len(r) >= n, f"{len(r)}/{n} structures"))
        if r:
            nc = [k for k, v in r.items() if not v["converged"]]
            ch.append(check("converged", len(nc) <= 0.05 * len(r), f"{len(nc)} not converged to fmax {ctx.cfg['params']['optimizer']['fmax']} eV/A" + (f": {nc[:5]}" if nc else "")))
            v = [x["verdict"] for x in r.values()]
            ch.append(check("bound", v.count("bound") == len(v), ", ".join(f"{k} {v.count(k)}" for k in sorted(set(v))) +
                            " (desorbed = CO2 left during relaxation: a result, not an error; reaction = bonding changed, inspect)", level="warn"))
        return gate(ch)


class Analysis(_QStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "analysis", deps=deps, kind="python")

    def run(self, ctx):
        return self.s.analyze(ctx)

    def verify(self, ctx):
        return gate([check("results.json", (ctx.workdir / "results.json").exists(), "analysis written")])


class QuinoneSystem:
    name = "quinone"

    def __init__(self, cfg, model):
        self.cfg, self.model = cfg, model

    # ----- inputs -----
    def _load_complexes(self):
        from ase.io import read
        st = self.cfg["structure"]
        if st["type"] == "smiles":
            orient = QC.ORIENTATIONS if st.get("orientations", "all") == "all" else QC.ORIENTATIONS[:int(st["orientations"])]
            return QC.build_from_smiles(st["smiles"], sites=st.get("sites", "all"), orientations=orient)
        p = Path(st["path"])
        if p.is_dir():                                   # <dir>/<name>/complex.extxyz (layout of the validation sets)
            out = [(d.name, read(str(d / "complex.extxyz"))) for d in sorted(p.iterdir()) if (d / "complex.extxyz").exists()]
        else:
            fr = read(str(p), index=":")
            out = [(f"{k + 1:03d}-{a.get_chemical_formula()}", a) for k, a in enumerate(fr)]
        lim = st.get("max_structures")
        return out[:int(lim)] if lim else out

    def ensure_inputs(self, ctx):
        """01_inputs/<name>/{complex,quinone,co2}.extxyz + inputs.json (idempotent)."""
        from ase.io import write
        d = ctx.subdir("01_inputs")
        if (d / "inputs.json").exists():
            return d
        known = set(self.model.get("known_species") or [])
        allowed = set(self.model["species"])
        metas, skipped = [], []
        for name, a in self._load_complexes():
            bad = sorted(set(a.get_chemical_symbols()) - allowed)
            try:
                if bad:
                    raise ValueError(f"elements {bad} outside the model species {sorted(allowed)}")
                q, c, g = QC.split_fragments(a)
            except ValueError as e:
                skipped.append(dict(name=name, why=str(e))); continue
            (d / name).mkdir(exist_ok=True)
            write(str(d / name / "complex.extxyz"), a); write(str(d / name / "quinone.extxyz"), q); write(str(d / name / "co2.extxyz"), c)
            hq = QC.wl_hash(q)
            metas.append(dict(name=name, formula_complex=a.get_chemical_formula(), formula_quinone=q.get_chemical_formula(), natoms_complex=len(a),
                              wl_hash_quinone=hq, wl_hash_complex=QC.wl_hash(a), known_species=(hq in known) if known else None, **g))
        if not metas:
            raise ValueError("no usable complex: every input needs exactly one bound CO2 (carbonate) and no free CO2. " +
                             "; ".join(f"{s['name']}: {s['why']}" for s in skipped[:3]))
        write_json(d / "inputs.json", dict(structures=metas, skipped=skipped))
        return d

    def inputs(self, ctx):
        return (read_json(ctx.workdir / "01_inputs" / "inputs.json", {}) or {}).get("structures", [])

    # ----- steps -----
    def steps(self):
        props = self.cfg["properties"]
        steps, deps = [], []
        if "vertical" in props:
            steps.append(Vertical(self, "vertical", description="single points: complex and frozen fragments (E_vert)", dirname="02_vertical")); deps.append("vertical")
        if "adiabatic" in props:
            steps.append(Relax(self, "relax", description="FIRE->LBFGS of complex, quinone, free CO2 + verdict (E_adiab)", dirname="03_relax")); deps.append("relax")
        steps.append(Analysis(self, deps))
        if self.cfg.get("loop", {}).get("enabled"):
            from ..loop.steps import loop_steps
            steps += loop_steps(self, self.cfg)
        return steps

    # ----- learning loop hooks -----
    # Frames get a vacuum box so the loop's frame descriptor (needs a cell) works; the DFT inputs and the labelled
    # frames drop it again (the training data are non-periodic). Every frame carries its total charge for the labels.
    BOX_A = 30.0
    CHARGE = {"complex": -2, "quinone": -2, "co2": 0}     # Q(2-) + CO2 -> Q(CO2)(2-): the bridging O stays with the quinone

    def _boxed(self, a, **info):
        b = a.copy(); b.calc = None
        b.set_cell([self.BOX_A] * 3); b.center(); b.set_pbc(False)
        b.info = dict(info)
        return b

    def _relax_dir(self, ctx, name):
        return ctx.workdir / "03_relax" / "structures" / name

    def loop_frames(self, ctx):
        """Snapshots of this run for the uncertainty gate: starting adducts, relaxation paths (complex + bare quinone), end points."""
        from ase.io import read
        from ..loop import frames as FR
        w = ctx.workdir
        g = {"start": [], "relax_path": [], "final": [], "quinone": []}
        for m in self.inputs(ctx):
            n = m["name"]; sd = self._relax_dir(ctx, n)
            st = w / "01_inputs" / n / "complex.extxyz"
            if st.exists():
                g["start"].append(self._boxed(read(str(st)), group="start", name=n, charge=self.CHARGE["complex"], wl_quinone=m["wl_hash_quinone"]))
            for tag, grp in (("complex", "relax_path"), ("quinone", "quinone")):
                tr = sd / f"{tag}_opt.traj"
                if tr.exists():
                    fr = FR.thin(read(str(tr), index=":"), 15)
                    g[grp] += [self._boxed(a, group=grp, name=n, charge=self.CHARGE[tag], step=i, wl_quinone=m["wl_hash_quinone"]) for i, a in enumerate(fr)]
            fin = sd / "complex_final.extxyz"
            if fin.exists():
                g["final"].append(self._boxed(read(str(fin)), group="final", name=n, charge=self.CHARGE["complex"], wl_quinone=m["wl_hash_quinone"]))
        return g

    def loop_errors(self, res):
        """{E_adiab, E_vert}: MAE vs the DFT reference table (when the run has one) as % of the mean |reference|."""
        out = {}
        acc = res.get("accuracy") or {}
        for key, name in (("e_adiab", "E_adiab"), ("e_vert", "E_vert")):
            st = acc.get(key)
            if not st or int(st.get("n") or 0) < 2:          # one pair is no statistic (assemble() has the same rule)
                continue
            pairs = [(r[key], r[key + "_dft"]) for r in res.get("structures", []) if r.get(key) is not None and r.get(key + "_dft") is not None]
            calc, ref = (np.array(x, dtype=float) for x in zip(*pairs))
            out[name] = dict(calc=float(calc.mean()), ref=float(ref.mean()), err_pct=100.0 * float(st["mae"]) / max(float(np.abs(ref).mean()), 1e-6),
                             mae_eV=float(st["mae"]), bias_eV=float(st["bias"]), n=int(st["n"]))
        return out

    def _trained(self):
        return set(self.model.get("known_species") or []) | set(self.model.get("trained_species") or [])

    def loop_triggers(self, ctx, res):
        """novelty: a quinone skeleton the model was neither validated on nor fine-tuned on (unknown_species in results)."""
        known = self._trained()
        if not known:
            return {"novelty": None}
        unknown = sorted({r["formula_quinone"] for r in res.get("structures", []) if r.get("wl_hash_quinone") not in known})
        return {"novelty": (f"quinone skeleton(s) {', '.join(unknown)} outside the species the model was trained or validated on" if unknown else None)}

    def loop_pool(self, ctx, d, step):
        """Candidates around THIS run's structures (all DFT-sized): relaxation paths, minima + rattled copies, a CO2 distance
        scan along the carbonate bond of every bound minimum (the coordinate the training data scanned), the bare quinone
        dianion, and free CO2 (absent from the training data: the source of the constant E_ads offset)."""
        from ase.io import read
        from ..loop import frames as FR
        if ctx.dry:
            return "echo '[pool] dry'"
        S = ctx.cfg["loop"]["select"]; rc = S.get("recipe") or {}
        rattles = [float(x) for x in rc.get("rattles", [0.03, 0.06])]
        scan = [float(x) for x in rc.get("scan_d_A", [1.6, 1.8, 2.0, 2.3, 2.6, 3.0])]
        it = int(ctx.cfg["loop"].get("iteration", 0))
        fr = self.loop_frames(ctx)
        pool = FR.thin(fr["start"], 30) + FR.thin(fr["relax_path"], 60) + FR.thin(fr["quinone"], 30)
        seed = 0

        def rattled(a, grp):
            nonlocal seed
            out = []
            for sg in rattles:
                b = a.copy(); seed += 1
                b.rattle(sg, seed=1000 * it + seed)
                b.info = dict(a.info, group=grp, sigma=sg)
                out.append(b)
            return out
        for a in fr["final"]:
            a = a.copy(); a.info = dict(a.info, group="minimum")
            pool.append(a); pool += rattled(a, "rattle")
            g = QC.carbonate_geometry(a)
            if g:
                idx = [g["carbonate_C"]] + list(g["terminal_O"])
                pos = a.get_positions()
                u = pos[g["carbonate_C"]] - pos[g["bridge_O"]]; d0 = float(np.linalg.norm(u)); u /= d0
                for dd in scan:
                    b = a.copy(); pnew = b.get_positions(); pnew[idx] += (dd - d0) * u; b.set_positions(pnew)
                    b.info = dict(a.info, group="scan", d_CO2=dd)
                    pool.append(b)
        for m in self.inputs(ctx):
            fq = self._relax_dir(ctx, m["name"]) / "quinone_final.extxyz"
            if fq.exists():
                q = self._boxed(read(str(fq)), group="quinone_minimum", name=m["name"], charge=self.CHARGE["quinone"], wl_quinone=m["wl_hash_quinone"])
                pool.append(q); pool += rattled(q, "quinone_rattle")
        co2 = ctx.workdir / "03_relax" / "structures" / "000-CO2_free" / "co2_final.extxyz"
        c = self._boxed(read(str(co2)) if co2.exists() else QC.free_co2(), group="co2_free", name="CO2", charge=self.CHARGE["co2"])
        pool.append(c); pool += rattled(c, "co2_rattle")
        pool = [a for a in pool if len(a) <= int(S["max_atoms_dft"])]
        FR.write_extxyz(d / "pool.extxyz", pool)
        groups = {}
        for a in pool:
            groups[a.info["group"]] = groups.get(a.info["group"], 0) + 1
        ctx.log(f"pool: {len(pool)} candidates " + ", ".join(f"{k} {v}" for k, v in groups.items()))
        return f"echo '[pool] {len(pool)} candidate structures'"

    def loop_register(self, ctx, entry):
        """The fine-tuned model has now been trained on the labelled skeletons: record them (not 'validated' - the report keeps warning)."""
        from ase.io import read
        try:
            new = read(str(ctx.workdir / "loop" / "04_dataset" / "new_train.traj"), index=":")
        except Exception:
            new = []
        hashes = sorted({a.info.get("wl_quinone") for a in new if a.info.get("wl_quinone")})
        entry["trained_species"] = sorted(set(entry.get("trained_species") or []) | set(hashes))
        if hashes:
            entry.setdefault("bias", []).append(f"skeleton(s) {', '.join(hashes)} were fine-tuned on in loop iteration "
                                                f"{int(ctx.cfg['loop'].get('iteration', 0)) + 1} but never validated against independent DFT.")

    # ----- analysis -----
    def _reference(self):
        t = (self.cfg.get("reference") or {}).get("table")
        if not t:
            return {}
        with open(t) as f:
            return {r.get("name") or r.get("folder"): r for r in csv.DictReader(f)}

    def analyze(self, ctx):
        w = ctx.workdir
        meta = read_json(w / "01_inputs" / "inputs.json", {})
        out = QA.assemble(meta.get("structures", []), read_json(w / "02_vertical" / "evert.json"), read_json(w / "03_relax" / "relax.json"),
                          co2_free_dft_eV=(self.model.get("reference") or {}).get("co2_free_dft_eV"), reference=self._reference(),
                          merge_tol_eV=float(self.cfg["params"]["merge_tol_meV"]) / 1000.0)
        out.update(system="quinone", name=self.cfg["name"], model=self.model["name"], skipped_inputs=meta.get("skipped", []))
        notes = list(self.model.get("bias", []))
        unknown = sorted({r["formula_quinone"] for r in out["structures"] if r.get("known_species") is False})
        if unknown:
            notes.insert(0, f"Quinone skeleton(s) {', '.join(unknown)} are NOT among the species this model was validated on: "
                            "the validation measured interpolation on trained species only - treat these numbers as unvalidated extrapolation.")
        off = (out.get("co2_free") or {}).get("offset_eV")
        if off is not None:
            notes.insert(0, f"Free-CO2 reference energy of this model is off by {off:+.3f} eV vs DFT (no isolated CO2 in the training data). "
                            "Raw E_adiab carries this offset with opposite sign; the CO2-referenced value removes it but still keeps the "
                            "quinone/complex offset. Trust differences between quinones and sites, not absolute values.")
        out["model_bias"] = notes
        out["applicability"] = self.model.get("applicability", "")
        write_json(w / "results.json", out)
        try:
            from ..report import quinone_figures
            out["figures"] = quinone_figures(out, w)
            write_json(w / "results.json", out)
        except Exception as e:
            ctx.log(f"figure generation failed: {e}")
        return out
