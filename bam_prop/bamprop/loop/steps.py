"""Learning-loop steps appended after `analysis` when `loop.enabled: true`.

    uq        committee force disagreement on the snapshots of this run            (GPU job)
    decide    accuracy targets + uncertainty ratio -> trusted | finetune | stop     (python)
    pool      candidate structures for labelling (+ their uncertainty)              (GPU job)
    select    uncertain + diverse subset, DFT inputs, cost estimate                  (python)
    approve   a person reads APPROVAL_REQUEST.md and runs `bam-prop approve`         (approval)
    label_k   DFT single points, resumable, k parallel chunks                        (job)
    merge     collect labels, filter, split, merge with the existing target set      (python)
    finetune  multihead fine-tuning (target + replay), then old-vs-new evaluation    (GPU job)
    distill   optional student of the new model                                      (GPU job)
    export    ML-IAP export, LAMMPS-vs-python force check, registry version +1       (GPU job)
    rerun     same YAML with the new model as iteration k+1                          (python)

If `decide` says the run can be trusted (or that another round cannot help) every later step is skipped.
"""
import os, re, json, shutil
from pathlib import Path
import numpy as np
import yaml
from ..workflow import Step, check, gate, SKIPPED, PENDING
from ..registry import env_block, lammps_backend, get_model
from ..lammps import potential_block, header_block, lmp_command, write_data
from ..util import read_json, write_json, log_has_error, render, template_path, now
from . import frames as FR
from . import dft as DFT
from . import remote_vasp as RV
from .calc import is_zbased

LOOP_DIR = "loop"

# Training settings of every loop fine-tuning come from the RESEARCH input.json (loop/ft_settings.py, user decision 2026-10-13):
# teacher = its own checkpoint, student = its teacher's checkpoint; registry train.hyper / loop.finetune.hyper values win;
# nepoch is a safety cap (300) and the early stop (patience 3) ends the training. The former STUDENT_MH_HYPER
# (target_weight 2, EMA 0.99, 15 epochs; quinone 2026-10-12) is gone - set it in loop.finetune.hyper to compare.

LOOP_DEFAULTS = {
    "enabled": False,
    "iteration": 0,
    "parent": None,
    "max_iterations": 3,
    "stop_change_pct": 2.0,            # stop when the tracked properties moved less than this between iterations
    "triggers": ["accuracy", "uncertainty", "novelty"],   # novelty: a system-specific trigger (quinone: a skeleton the model never saw); inactive elsewhere
    "uq": {"k_sigma": 3.0, "max_uncertain_pct": 5.0, "max_frames": 200},
    "select": {"n_structures": 100, "uncertain_fraction": 0.5, "max_atoms_dft": 450, "cell_atoms": 350,
               "min_dist_labelled_A": 0.02,   # drop candidates this close (minimum image, A) to a structure already labelled in an earlier round; 0 = off
               "recipe": {}, "sample": {"block_ps": 4.0, "relax_ps": 1.0, "every_ps": 0.2, "T_hot_offset_K": 150.0,
                                        "P_hi_bar": 5000.0, "density_scales": [0.90, 0.95, 1.05, 1.10],
                                        "nvt_ps": 20.0, "comp_ps": 80.0, "cool_ps": 20.0, "eq_ps": 20.0,   # same compression length as the Tg cell
                                        "max_density_dev_pct": 10.0,
                                        "se_min_atoms": 40, "se_min_width_A": 8.0},   # electrolyte: DFT-sized cell of the crystal
               # code=pyscf protocols (molecular labels of a periodic MD cell): whole-molecule clusters cut from the sampled frames
               "cluster": {"per_frame": 1, "r_include_A": 4.0, "max_atoms": 140, "min_atoms": 60, "pad_A": 16.0}},
               #   max_atoms 140 (was 300, ops_final 6-1): one 132-atom wB97M-V single point needs ~140 GB host RAM, ~N^3
    "dft": {"protocol": None, "n_jobs": 1, "walltime_h": 48, "min_success_fraction": 0.8,
            "require_confirmed_kpoints": True},   # vasp protocols must copy the training set or be converged by `bam-prop kconv` (2026-10-05)
    "approve": "manual",                  # manual: a person runs `bam-prop approve` | auto: the loop approves itself when the labelling
    "approve_max_gpu_hours": 10.0,        #   can run on this site and its estimated cost is <= approve_max_gpu_hours (else it waits for a person)
    "approve_max_cpu_hours": 200.0,       #   remote VASP (dft.vasp.remote): the budget is CPU-computer job hours instead (v1.3)
    "finetune": {"init_from": "auto", "walltime_h": 72, "max_base_degradation_pct": 20.0, "hyper": {},   # init_from: auto | current | foundation (see Finetune.prepare)
                 "base_guard": True,              # the fine-tuned model is NOT deployed (the starting model stays) when its force MAE on the
                 "max_base_degradation_pct_student": 50.0,   # base validation set got worse than the limit (student: teacher-labelled base set,
                                                  # wider limit). false: warning only. ops_final 6-2: quinone student 0.044 -> 0.093 eV/A passed
                 "mode": "auto",                  # auto: student when the run's model is a student or a registry student names it as teacher, else teacher (design 2026-09-23)
                                                  # teacher: multihead fine-tuning of the deployed model (needs a large GPU: 17M-parameter RACE ~35 GB)
                                                  # student: fine-tune a distilled student on the DFT labels instead (fits a 16 GB card); see Finetune.prepare
                 "student": None,                 # student mode: registry name of the student (entry needs pkl + teacher); default = the run's own model if it is a student
                 "student_method": "multihead",   # student mode: multihead (target head = DFT, replay head = the distillation set) | single (legacy: DFT only + reg_frames)
                 "reg_frames": "auto", "reg_max": 500, "lambda_dft": 1.0,   # student mode: teacher-labelled regulariser frames; auto = the student's distillation set (<= reg_max), none = off
                 "max_replay_frames": 20000,      # random subset of the replay set per round (the Al/quinone replay has 142k frames); null = all
                 "max_target_frames": None,       # null = the whole existing target set + every new label
                 "require_improvement": True},    # false: a worse model only warns (smoke tests with 1 epoch)
    "distill": {"enabled": False, "walltime_h": 48, "max_rel_force_err": 0.15, "student": {}},
    "export": {"max_rel_force_mismatch": 0.03, "max_force_mismatch_eV_A": 1e-3, "walltime_h": 2},
    #   gate = rms(F_lammps - F_python) / rms(F_python) on a rattled frame. A wrong head / species order / missing EMA gives tens of percent
    #   (the 2026-09-16 pair_bam export: 22 %). The production alloy-model export itself shows 2e-3 eV/A max (about 1 %) against python on
    #   rattled fcc Al - cause not identified yet - so the absolute number only warns.
}


def loop_dir(ctx, *parts):
    return ctx.subdir(LOOP_DIR, *parts)


def protocol_of(ctx):
    return DFT.load_protocol(ctx.cfg["loop"]["dft"]["protocol"] or ctx.model.get("dft_protocol"))


def remote_of(ctx, prot=None):
    """Normalized dft.vasp.remote of this site (VASP on another computer over SSH), or None (local / pyscf)."""
    prot = prot or protocol_of(ctx)
    if prot["code"] != "vasp":
        return None
    vs = ((ctx.site.get("dft") or {}).get("vasp")) or {}
    if not vs.get("remote"):
        return None
    r = RV.remote_cfg(vs, prot["binary"])
    r["potcar_map"] = dict(prot.get("potcar_map") or {}, **(r.get("potcar_map") or {}))    # protocol flavours (Mg_pv) unless the site says otherwise
    return r


def where_text(ctx, prot, n_jobs):
    """Where the labelling runs (approval request / logs) - raises DFT.DFTError when this site cannot run it."""
    DFT.site_dft(ctx.site, prot["binary"], code=prot["code"])
    r = remote_of(ctx, prot)
    if r:
        return (f"CPU computer {RV.target(r)} over SSH (VASP: {r['cmd']}, up to {r['max_parallel']} job(s) at a time, "
                f"remote folder {r['workdir']})")
    return f"this site ({ctx.site['name']}), {n_jobs} parallel job(s), {prot['code']}"


# ------------------------------------------------------------------ helpers
def _section(site, name, with_lammps=False):
    """Site settings for python GPU work ('train') - falls back to the ML-IAP LAMMPS environment.
    with_lammps: the job also runs LAMMPS, so the ML-IAP environment is layered on top (PYTHONPATH joined)."""
    sec = dict(site.get(name) or {})
    lm = site.get("lammps", {}).get("mliap", {})
    sec.setdefault("python", site.get("python", "python3"))
    sec["env"] = dict(sec.get("env") or lm.get("env", {}))
    sec["modules"] = list(sec.get("modules") or lm.get("modules", []))
    sec.setdefault("slurm", {})
    sec["python"] = os.path.expanduser(sec["python"])
    if with_lammps:
        for k, v in (lm.get("env") or {}).items():
            if k == "PYTHONPATH" and sec["env"].get(k):
                have = sec["env"][k].split(":")
                sec["env"][k] = ":".join(have + [x for x in str(v).split(":") if x not in have])
            else:
                sec["env"][k] = v
        sec["modules"] += [m for m in lm.get("modules", []) if m not in sec["modules"]]
    return sec


def job_script(site, sec, jobname, workdir, body, walltime_h, executor, gpu=True):
    sl = dict(site["slurm"]); sl.update(sec.get("slurm", {}))
    lines = ["#!/bin/bash"]
    if executor in ("slurm", "dry"):
        lines += [f"#SBATCH --job-name={jobname}", "#SBATCH --nodes=1 --ntasks=1", f"#SBATCH --cpus-per-task={sl.get('cpus', 8)}",
                  f"#SBATCH --time={int(walltime_h)}:00:00", "#SBATCH --output=slurm_%x_%j.log"]
        if gpu or sl.get("gres"):
            lines.append(f"#SBATCH --gres={sl.get('gres', 'gpu:1')}")
        if sl.get("partition"):
            lines.append(f"#SBATCH --partition={sl['partition']}")
        if sl.get("mem"):
            lines.append(f"#SBATCH --mem={sl['mem']}")
        lines += [f"#SBATCH {x}" for x in sl.get("extra", [])]
    from ..registry import monitored
    lines += ["set -o pipefail", f'cd "{workdir}"', env_block(site, sec), 'echo "[bamprop] start $(date)"',
              monitored(body + '\necho "[bamprop] end $(date)"', sec.get("python") or site.get("python", "python3"))]
    return "\n".join(lines) + "\n"


def _members(model):
    """[(pkl, zbased)]: deployed model first, then uq.members (a path, or {path:, zbased:} for another z-table model)."""
    from .calc import is_zbased
    uq = model.get("uq") or {}
    pkl = model.get("pkl")
    if not pkl or not uq.get("members"):
        return []
    out = [(os.path.expanduser(pkl), is_zbased(model))]
    for m in uq["members"]:
        if isinstance(m, dict):
            out.append((os.path.expanduser(m["path"]), bool(m.get("zbased", False))))
        else:
            out.append((os.path.expanduser(m), False))     # e.g. a distilled student: trained from traj files, ordinary species table
    return out


def committee(model):
    """[deployed pkl, other members...] or [] when no committee is configured."""
    return [m for m, _ in _members(model)]


def committee_args(model):
    mem = _members(model)
    return f"--models {' '.join(m for m, _ in mem)} --zbased {' '.join(str(int(z)) for _, z in mem)}"


SANE_FACTOR = 5.0


def committee_sane(uq):
    """False when the members disagree strongly on (almost) every frame: that is a bad member, not an extrapolating model."""
    med = uq.get("sigma_rms_median")
    return med is None or med <= SANE_FACTOR * float(uq.get("threshold_eV_A", 1e9))


def uq_threshold(ctx):
    uq = ctx.model.get("uq") or {}
    ref = float(uq.get("force_mae_ref_eV_A", 0.03))
    return float(ctx.cfg["loop"]["uq"]["k_sigma"]) * ref


def missing_assets(model, need_committee=False):
    """What the registry entry still lacks for an automatic fine-tuning round."""
    miss = []
    tr = model.get("train") or {}
    def need(path, what):
        if not path:
            miss.append(f"{what}: not set in the model registry"); return
        if not Path(os.path.expanduser(str(path))).exists():
            miss.append(f"{what}: {path} not found on this machine")
    need(model.get("pkl"), "pkl (python checkpoint of the deployed model)")
    need(tr.get("foundation_model"), "train.foundation_model")
    for part in ("train", "valid"):
        need((tr.get("replay") or {}).get(part), f"train.replay.{part}")
        t = (tr.get("target") or {}).get(part)
        if t:                                   # optional: the first round of a model creates its target set
            need(t, f"train.target.{part}")
    if not model.get("dft_protocol"):
        miss.append("dft_protocol: not set in the model registry")
    else:
        try:
            prot = DFT.load_protocol(model["dft_protocol"])
            if not prot["kpoints_confirmed"]:
                miss.append(f"dft_protocol {prot['name']}: k-points not confirmed (bam-prop kconv {prot['name']} --site <site.yaml> --write)")
        except DFT.DFTError as e:
            miss.append(f"dft_protocol: {e}")
    if need_committee and not committee(model):
        miss.append("uq.members: no committee (uncertainty gate inactive)")
    return miss


class _LoopStep(Step):
    def __init__(self, sysobj, name, deps, kind="job", description="", dirname=None, walltime_h=24):
        super().__init__(name, deps=deps, kind=kind, walltime_h=walltime_h, description=description, dirname=dirname)
        self.s = sysobj

    def lcfg(self, ctx):
        return ctx.cfg["loop"]

    def _write(self, ctx, d, jobname, body, walltime_h, section="train", gpu=True, sec=None):
        sec = sec or _section(ctx.site, section)
        script = Path(d) / "job.sh"
        script.write_text(job_script(ctx.site, sec, jobname[:40], d, body, walltime_h, ctx.executor.kind, gpu=gpu))
        os.chmod(script, 0o755)
        return script

    def _py(self, ctx):
        return _section(ctx.site, "train")["python"]

    def _log_checks(self, d, marker, logname):
        f = Path(d) / logname
        txt = f.read_text(errors="ignore") if f.exists() else ""
        ch = [check(marker, marker in txt, f"{logname}: {'finished' if marker in txt else 'marker missing'}")]
        err = None
        for pat in ("Traceback", "CUDA out of memory", "Segmentation fault", "Killed"):
            if pat in txt:
                err = txt[txt.find(pat):][:300].replace("\n", " | ")
                break
        ch.append(check("log-errors", err is None, err or "clean"))
        return ch


# ------------------------------------------------------------------ 1. uncertainty gate
class UQ(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "uq", deps, description="uncertainty gate: committee force disagreement on run snapshots",
                         dirname=f"{LOOP_DIR}/01_uq", walltime_h=6)

    def prepare(self, ctx):
        d = loop_dir(ctx, "01_uq")
        members = committee(ctx.model)
        n = 0
        if not ctx.dry:
            groups = self.s.loop_frames(ctx)
            fr = FR.balanced(groups, int(self.lcfg(ctx)["uq"]["max_frames"]))
            FR.write_extxyz(d / "frames.extxyz", fr)
            n = len(fr)
            write_json(d / "frames.json", {"n": n, "groups": {k: len(v) for k, v in groups.items()}})
        if not members or (n == 0 and not ctx.dry):
            why = "no committee configured for this model (registry: pkl + uq.members)" if not members else \
                  "this run has no snapshots (made before the loop existed?) - `bam-prop reset <workdir> <md step>` to regenerate them"
            body = (f'echo "[uq] {why} - uncertainty gate inactive"\n'
                    f'echo \'{{"available": false, "why": "{why}"}}\' > uq.json\necho UQ_COMPLETE > uq.log')
            return self._write(ctx, d, f"bp_uq_{ctx.cfg['name']}", body, 1, gpu=False)
        body = (f"{self._py(ctx)} -m bamprop.loop.uq_eval --frames frames.extxyz {committee_args(ctx.model)} "
                f"--threshold {uq_threshold(ctx):.6f} --out uq.json > uq.log 2>&1")
        return self._write(ctx, d, f"bp_uq_{ctx.cfg['name']}", body, self.walltime_h)

    def already_done(self, ctx):
        return (ctx.workdir / LOOP_DIR / "01_uq" / "uq.json").exists()

    def verify(self, ctx):
        d = ctx.workdir / LOOP_DIR / "01_uq"
        ch = self._log_checks(d, "UQ_COMPLETE", "uq.log")
        r = read_json(d / "uq.json")
        ch.append(check("uq.json", r is not None, "written"))
        if r and r.get("available", True):
            lim = float(self.lcfg(ctx)["uq"]["max_uncertain_pct"])
            ch.append(check("committee-sane", committee_sane(r), f"median committee disagreement {r.get('sigma_rms_median', 0):.3f} eV/A "
                            f"(threshold {r['threshold_eV_A']:.3f}); above {SANE_FACTOR:g}x a member is not a faithful model and the gate is ignored", level="warn"))
            ch.append(check("uncertain-ratio", r["uncertain_pct"] <= lim,
                            f"{r['uncertain_pct']:.1f} % of {r['n_frames']} frames above {r['threshold_eV_A']:.3f} eV/A (limit {lim} %)", level="warn"))
        elif r:
            ch.append(check("uncertainty-gate", False, f"inactive: {r.get('why', 'no committee')} - trust is judged by the accuracy targets only", level="warn"))
        return gate(ch)


# ------------------------------------------------------------------ 2. decision
class Decide(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "decide", deps, kind="python", description="trusted, or fine-tune? (accuracy targets + uncertainty ratio)")

    def run(self, ctx):
        L = self.lcfg(ctx)
        res = read_json(ctx.workdir / "results.json", {})
        errors = self.s.loop_errors(res)
        targets = ctx.cfg.get("targets") or {}
        misses = []
        for name, e in errors.items():
            tol = next((float(v) for k, v in targets.items() if name == k or name.startswith(k + "_")), None)
            e["target_pct"] = tol
            if tol is not None and abs(e["err_pct"]) > tol:
                misses.append(f"{name}: {e['err_pct']:+.1f} % (target ±{tol:g} %)")
        # system-specific triggers (quinone: a skeleton outside the trained/validated species): {name: reason or None}
        extra = self.s.loop_triggers(ctx, res) if hasattr(self.s, "loop_triggers") else {}
        new_el = ctx.model.get("untrained_elements")
        if new_el:                                       # any system: elements the model was not fine-tuned on (bamprop/elements.py)
            why_el = f"element(s) {', '.join(new_el)} outside the fine-tuning data of '{ctx.model['name']}'"
            extra = dict(extra)
            extra["novelty"] = "; ".join(x for x in (extra.get("novelty"), why_el) if x)
        extra_fired = {k: v for k, v in extra.items() if v and k in L["triggers"]}
        uq = read_json(ctx.workdir / LOOP_DIR / "01_uq" / "uq.json", {}) or {}
        uq_on = bool(uq.get("available", True)) and "uncertain_pct" in uq
        uq_note = uq.get("why")
        if uq_on and not committee_sane(uq):
            uq_on = False
            if extra_fired.get("novelty"):
                # 2026-10-06 (quinone_loop): a student distilled on the trained species disagrees with the teacher by
                # 0.2-0.3 eV/A on EVERY frame of a new skeleton while agreeing to 0.02 eV/A on known ones - that is the
                # novelty itself, not a broken member. The trigger has already fired; the scores are still not used for
                # the selection (they carry no ranking information when every frame is "uncertain").
                uq_note = (f"committee disagreement {uq['sigma_rms_median']:.3f} eV/A on every frame (> {SANE_FACTOR:g}x the threshold) is consistent "
                           "with the novelty trigger (species outside both members' training); labels are selected for coverage, not by score")
            else:
                uq_note = (f"committee unreliable: median disagreement {uq['sigma_rms_median']:.3f} eV/A is more than {SANE_FACTOR:g}x the threshold "
                           "on every kind of frame - a member (unconverged student?) is not a faithful model, so the uncertainty trigger is ignored")
        uq_fired = uq_on and uq["uncertain_pct"] > float(L["uq"]["max_uncertain_pct"])
        fired = []
        if "accuracy" in L["triggers"] and misses:
            fired.append("accuracy")
        if "uncertainty" in L["triggers"] and uq_fired:
            fired.append("uncertainty")
        fired += list(extra_fired)
        # the property run itself is not converged (system hook): an accuracy miss then says nothing about the model
        unconv = self.s.loop_unconverged(ctx, res) if hasattr(self.s, "loop_unconverged") else None
        rerun_longer = False
        if unconv and "accuracy" in fired:
            fired.remove("accuracy")
            rerun_longer = not fired
        uq_off_warn = (uq_on and "uncertainty" not in L["triggers"] and uq.get("uncertain_pct") is not None
                       and uq["uncertain_pct"] > float(L["uq"]["max_uncertain_pct"]))
        it = int(L.get("iteration", 0))
        progress = None
        parent = L.get("parent")
        if parent and Path(parent, "results.json").exists():
            pe = self.s.loop_errors(read_json(Path(parent) / "results.json", {}))
            ch = [abs(errors[k]["calc"] - pe[k]["calc"]) / max(abs(pe[k]["calc"]), 1e-12) * 100 for k in errors if k in pe]
            progress = max(ch) if ch else None
        miss_assets = missing_assets_for_mode(ctx)
        if rerun_longer:
            verdict, why = "rerun_longer", ("the property run is not converged - run it longer before any fine-tuning (more labels would not "
                                            "fix this): " + unconv + "; accuracy miss " + "; ".join(misses))
        elif not fired:
            gates = []
            gates.append(f"{len(errors)} accuracy target(s) met" if targets and errors else "no accuracy targets set")
            if not uq_on:
                gates.append("uncertainty gate inactive (no committee)")
            elif "uncertainty" not in L["triggers"]:
                gates.append(f"uncertainty trigger OFF ({uq['uncertain_pct']:.1f} % of frames uncertain, limit {float(L['uq']['max_uncertain_pct']):g} %)")
            else:
                gates.append("uncertain-frame ratio below the limit")
            if extra:
                gates.append(", ".join(f"{k} not triggered" for k in extra if k in L["triggers"]) or "no system trigger enabled")
            if uq_off_warn:
                verdict, why = "trusted_warn", ("no enabled trigger fired, but the committee finds the model uncertain on "
                                                f"{uq['uncertain_pct']:.0f} % of the frames: " + "; ".join(gates))
            else:
                verdict, why = "trusted", "nothing asks for more data: " + "; ".join(gates)
        elif it >= int(L["max_iterations"]):
            verdict, why = "stop_max_iterations", f"iteration {it} reached max_iterations={L['max_iterations']}"
        elif progress is not None and progress < float(L["stop_change_pct"]):
            verdict, why = "stop_no_progress", (f"properties moved only {progress:.2f} % since the previous iteration (< {L['stop_change_pct']} %): "
                                                "more data of this kind is not what limits the model (check functional / cutoff / dispersion)")
        elif not ctx.model.get("dft_protocol"):
            verdict, why = "finetune_blocked", "fine-tuning is needed but the model registry has no dft_protocol: new labels could not be made consistent with the training data"
        else:
            # labels are worth making even while a training asset is missing: candidate search, selection and DFT go ahead,
            # the approval request names what is missing, and the `finetune` step refuses to start until it is there.
            verdict, why = "finetune", "triggered by " + " + ".join(fired) + "".join(f"; {k}: {v}" for k, v in extra_fired.items()) \
                + (f" (before fine-tuning can start, add: {'; '.join(miss_assets)})" if miss_assets else "")
        out = dict(verdict=verdict, why=why, triggers_fired=fired, accuracy_misses=misses, errors=errors, iteration=it, extra_triggers=extra,
                   uncertainty=dict(active=uq_on, note=uq_note, uncertain_pct=uq.get("uncertain_pct"), limit_pct=L["uq"]["max_uncertain_pct"],
                                    threshold_eV_A=uq.get("threshold_eV_A"), by_group=uq.get("by_group")),
                   progress_vs_parent_pct=progress, missing_assets=miss_assets, property_unconverged=unconv, decided_at=now())
        write_json(loop_dir(ctx) / "decision.json", out)
        if verdict != "finetune":
            after = self._all_names[self._all_names.index("decide") + 1:] if "decide" in self._all_names else ()
            for name in after:
                ctx.step_state(name).update(status=SKIPPED, note=f"not needed: {verdict}")
        ctx.log(f"loop decision: {verdict} - {why}")
        return out

    _all_names = ()

    def verify(self, ctx):
        r = read_json(ctx.workdir / LOOP_DIR / "decision.json")
        ch = [check("decision.json", r is not None, "written")]
        if r:
            ch.append(check("verdict", r["verdict"] in ("trusted", "finetune"), f"{r['verdict']}: {r['why']}", level="warn"))
            if unconverged_note := r.get("property_unconverged"):
                ch.append(check("property-converged", False, unconverged_note, level="warn"))
        return gate(ch)


# ------------------------------------------------------------------ 3. candidate pool
class Pool(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "pool", deps, description="candidate structures for labelling (run snapshots + targeted recipe) and their uncertainty",
                         dirname=f"{LOOP_DIR}/02_pool", walltime_h=24)

    def prepare(self, ctx):
        d = loop_dir(ctx, "02_pool")
        body = self.s.loop_pool(ctx, d, self)          # system-specific: writes inputs, returns shell lines that end with pool.extxyz
        members = committee(ctx.model)
        if members:
            body += (f"\n{self._py(ctx)} -m bamprop.loop.uq_eval --frames pool.extxyz {committee_args(ctx.model)} "
                     f"--threshold {uq_threshold(ctx):.6f} --out uq_pool.json > uq_pool.log 2>&1 || exit 1")
        body += "\necho POOL_COMPLETE > pool.log"
        return self._write(ctx, d, f"bp_pool_{ctx.cfg['name']}", body, self.walltime_h, sec=_section(ctx.site, "train", with_lammps=True))

    def already_done(self, ctx):
        d = ctx.workdir / LOOP_DIR / "02_pool"
        return (d / "pool.log").exists() and (d / "pool.extxyz").exists()

    def verify(self, ctx):
        d = ctx.workdir / LOOP_DIR / "02_pool"
        ch = self._log_checks(d, "POOL_COMPLETE", "pool.log")
        n = 0
        if (d / "pool.extxyz").exists():
            from ase.io import read
            n = len(read(str(d / "pool.extxyz"), index=":"))
        want = int(self.lcfg(ctx)["select"]["n_structures"])
        ch.append(check("pool-size", n >= max(2, want // 2), f"{n} candidate structures (want to select {want})"))
        if committee(ctx.model):
            ch += [c for c in self._log_checks(d, "UQ_COMPLETE", "uq_pool.log")]
        if hasattr(self.s, "loop_pool_checks") and (d / "pool.extxyz").exists():
            ch += self.s.loop_pool_checks(ctx, d)          # e.g. the sampled small cell must be as dense as the production cell
        return gate(ch)


# ------------------------------------------------------------------ 4. selection + DFT inputs
MIN_SELECT = 3         # 1 label goes to validation and the fine-tuning needs 2 new training labels (merge 'new-labels', v1.3)


def labelled_paths(ctx, max_hops=12):
    """DFT label sets of the earlier rounds: loop/04_dataset/new_*.traj of every parent run (loop.parent chain) and the
    run model's registered target set unless that is a distillation set (a student without a parent: teacher labels)."""
    out = []
    m = ctx.model
    if not (m.get("student") and not m.get("parent")):
        out += [os.path.expanduser(str(v)) for v in ((m.get("train") or {}).get("target") or {}).values() if v]
    x, seen = ctx.workdir, set()
    par = (ctx.cfg.get("loop") or {}).get("parent")
    while par and len(seen) < max_hops:
        q = Path(os.path.expanduser(str(par)))
        q = q if q.is_absolute() else (x / q).resolve()
        if not q.exists() and (x.parent / q.name).exists():
            q = x.parent / q.name
        if q in seen or not q.exists():
            break
        seen.add(q)
        out += [str(q / LOOP_DIR / "04_dataset" / f"new_{n}.traj") for n in ("train", "valid")]
        par = ((read_json(q / "config_used.json", {}) or {}).get("loop") or {}).get("parent")
        x = q
    return [p for p in dict.fromkeys(out) if os.path.exists(p)]


def labelled_frames(ctx):
    from ase.io import read
    frames = []
    for p in labelled_paths(ctx):
        try:
            frames += read(p, index=":")
        except Exception as e:
            ctx.log(f"select: could not read labelled set {p}: {e}")
    return frames


def candidates(ctx, pool, S, uq):
    """Pool frames that may be labelled (size, no clashes, not a duplicate of an earlier round's label) and their committee
    scores - the scores go through the SAME mask as the frames (review_final 3: a duplicate dropped after the scores were
    cut shifted every later score to another frame, or ran past the end)."""
    keep = [k for k, a in enumerate(pool) if len(a) <= int(S["max_atoms_dft"]) and FR.min_distance(a) > 0.6]
    allsc = None
    if uq and uq.get("frames") and committee_sane(uq):
        allsc = np.array([f["sigma_rms"] for f in uq["frames"]], dtype=float)
    tol = float(S.get("min_dist_labelled_A", 0.02) or 0)
    n_dup, n_ref = 0, 0
    if tol > 0 and keep:
        refs = labelled_frames(ctx)
        n_ref = len(refs)
        if refs:
            dist = FR.dist_to_labelled([pool[k] for k in keep], refs)
            n_dup = sum(x < tol for x in dist)
            keep = [k for k, x in zip(keep, dist) if x >= tol]
            ctx.log(f"select: {n_dup} candidate(s) within {tol:g} A of the {n_ref} structures labelled before - dropped")
    cand = [pool[k] for k in keep]
    scores = allsc[keep] if allsc is not None else None
    return cand, scores, n_dup, n_ref


class Select(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "select", deps, kind="python", description="uncertain + diverse subset (FPS), DFT inputs, cost estimate")

    def run(self, ctx):
        from ase.io import read
        L = self.lcfg(ctx); S = L["select"]
        pdir = ctx.workdir / LOOP_DIR / "02_pool"
        pool = read(str(pdir / "pool.extxyz"), index=":")
        cand, scores, n_dup, n_ref = candidates(ctx, pool, S, read_json(pdir / "uq_pool.json"))
        want = int(S["n_structures"])
        if want < MIN_SELECT:
            ctx.log(f"select: loop.select.n_structures {want} raised to {MIN_SELECT} (1 label goes to validation, the fine-tuning "
                    f"needs at least 2 new training labels)")
            want = MIN_SELECT
        idx, reasons = FR.select(cand, scores, ctx.model["species"], want,
                                 uncertain_fraction=float(S["uncertain_fraction"]), threshold=uq_threshold(ctx) if scores is not None else None)
        chosen = [cand[i] for i in idx]
        for a, r, i in zip(chosen, reasons, idx):
            a.info["selected_as"] = r
            if scores is not None:
                a.info["sigma_rms"] = float(scores[i])
        sdir = loop_dir(ctx, "03_select")
        FR.write_extxyz(sdir / "selected.extxyz", chosen)
        prot = protocol_of(ctx)
        if L["dft"]["require_confirmed_kpoints"] and not prot["kpoints_confirmed"]:
            raise DFT.DFTError(DFT.kpoints_unconfirmed_message(prot, ctx.site.get("name")))
        ddir = ctx.workdir / LOOP_DIR / "dft"
        if ddir.exists():
            shutil.rmtree(ddir)
        DFT.write_inputs(ddir, chosen, prot, site=ctx.site, species_order=ctx.model["species"])
        DFT.write_run_all(ddir, prot)
        cost = DFT.estimate_cost(chosen, prot)
        try:
            r = remote_of(ctx, prot)
        except RV.RemoteError:
            r = None
        if r:
            cost["runs_on"] = dict(kind="remote", host=RV.target(r), max_parallel=int(r["max_parallel"]))
            cost.update(DFT.estimate_cpu_cost(chosen, prot, r))      # CPU job hours; gpu_hours 0 (this GPU is not used)
        by_recipe = {}
        for a in chosen:
            key = str(a.info.get("recipe", a.info.get("group", a.info.get("source", "run"))))
            by_recipe[key] = by_recipe.get(key, 0) + 1
        out = dict(n_pool=len(pool), n_candidates=len(cand), n_duplicates=n_dup, n_labelled_ref=n_ref, n_selected=len(chosen), n_uncertain=reasons.count("uncertain"),
                   n_coverage=reasons.count("coverage"), by_origin=by_recipe, protocol=prot["name"], cost=cost, n_requested=want)
        write_json(sdir / "selection.json", out)
        return out

    def verify(self, ctx):
        r = read_json(ctx.workdir / LOOP_DIR / "03_select" / "selection.json")
        ch = [check("selection.json", r is not None, "written")]
        if r:
            ok = r["n_selected"] >= MIN_SELECT
            ch.append(check("structures", ok, f"{r['n_selected']} structures ({r['n_uncertain']} uncertain + {r['n_coverage']} coverage), "
                                              f"{DFT.cost_text(r['cost'])} of DFT"
                                              + ("" if ok else f" - at least {MIN_SELECT} needed (1 for validation + 2 new training labels): "
                                                               f"the candidate pool is too small, sample more")))
            mem_ok, mem_why = host_memory_check(ctx, r)
            if mem_why:
                ch.append(check("host-memory", mem_ok, mem_why, level="warn"))
        return gate(ch)


# ------------------------------------------------------------------ 5. approval
class Approve(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "approve", deps, kind="approval", description="person approves the DFT submission")

    def request(self, ctx):
        L = self.lcfg(ctx)
        d = read_json(ctx.workdir / LOOP_DIR / "decision.json", {})
        s = read_json(ctx.workdir / LOOP_DIR / "03_select" / "selection.json", {})
        try:
            prot = protocol_of(ctx)
            where = where_text(ctx, prot, L['dft']['n_jobs'])
        except (DFT.DFTError, RV.RemoteError) as e:
            where = f"NOT on this site: {e}"
        mem_ok, mem_why = host_memory_check(ctx, s)
        mem_line = ("" if mem_ok else "WARNING - ") + (mem_why[:1].upper() + mem_why[1:] if mem_why else "Host memory: no estimate for this protocol")
        u = d.get("uncertainty") or {}
        uq_line = (f"{float(u['uncertain_pct']):.1f} % (limit {L['uq']['max_uncertain_pct']} %)" if u.get("uncertain_pct") is not None
                   else f"not evaluated ({u.get('note') or 'the model has no committee'})")
        txt = f"""# Approval request - DFT labelling for run '{ctx.cfg['name']}' (iteration {L.get('iteration', 0)})

Why: {d.get('why', '')}
Accuracy misses: {'; '.join(d.get('accuracy_misses', [])) or 'none'}
Uncertain frames: {uq_line}

Structures to label: {s.get('n_selected')} ({s.get('n_uncertain')} high-uncertainty + {s.get('n_coverage')} coverage)
Origin: {json.dumps(s.get('by_origin', {}), ensure_ascii=False)}
Atoms per structure: {s.get('cost', {}).get('atoms_min')} - {s.get('cost', {}).get('atoms_max')}
DFT protocol: {s.get('protocol')}   (inputs: {ctx.workdir / LOOP_DIR / 'dft'})
Estimated cost: {DFT.cost_text(s.get('cost') or {})} (protocol estimate)
Where it runs: {where}
{mem_line}
{('WARNING - fine-tuning cannot start yet, the model registry lacks: ' + '; '.join(d.get('missing_assets') or [])) if d.get('missing_assets') else 'Fine-tuning assets: complete'}

After labelling the pipeline continues on its own: merge -> multihead fine-tuning -> export -> re-run of the same YAML.

Approve:  bam-prop approve {ctx.workdir}
Decline:  bam-prop decline {ctx.workdir}      (nothing is submitted; the run ends with the current result, marked as not trusted)
"""
        (loop_dir(ctx) / "APPROVAL_REQUEST.md").write_text(txt)

    def approved(self, ctx):
        return (ctx.workdir / LOOP_DIR / "APPROVED").exists()

    def auto_approve(self, ctx):
        """loop.approve: auto -> approve without a person when the DFT can run here and the estimate is within budget.
        Returns True when the APPROVED marker was written (the runner then continues as after `bam-prop approve`)."""
        L = self.lcfg(ctx)
        sel = read_json(ctx.workdir / LOOP_DIR / "03_select" / "selection.json", {}) or {}
        try:
            prot = protocol_of(ctx); where_text(ctx, prot, L["dft"]["n_jobs"]); site_ok, site_why = True, ""
        except (DFT.DFTError, RV.RemoteError) as e:
            site_ok, site_why = False, str(e).splitlines()[0]
        mem_ok, mem_why = host_memory_check(ctx, sel)
        ok, why = auto_approve_decision(L, sel, site_ok, site_why, mem_ok, mem_why)
        if ok:
            (ctx.workdir / LOOP_DIR / "APPROVED").write_text(f"approved automatically at {now()} - {why}\n")
            ctx.log(f"loop: DFT labelling approved automatically ({why})")
        else:
            ctx.log(f"loop: automatic approval not possible ({why}) -> waiting for `bam-prop approve {ctx.workdir}`")
        return ok

    def clear(self, ctx):
        """Called by Runner.reset_steps: a re-run of select (new structures) must ask for approval again - a stale APPROVED
        marker resubmitted 39 OOM-bound 264-atom clusters without anyone looking (peg_loop, 2026-10-06)."""
        for f in ("APPROVED", "APPROVAL_REQUEST.md"):
            (ctx.workdir / LOOP_DIR / f).unlink(missing_ok=True)

    def verify(self, ctx):
        f = ctx.workdir / LOOP_DIR / "APPROVED"
        return gate([check("approved", f.exists(), f.read_text().strip() if f.exists() else "not approved")])


# ------------------------------------------------------------------ 6. DFT labelling
class Label(_LoopStep):
    def __init__(self, sysobj, deps, chunk, n_chunks):
        super().__init__(sysobj, f"label_{chunk + 1}", deps, description=f"DFT single points, chunk {chunk + 1}/{n_chunks}",
                         dirname=f"{LOOP_DIR}/dft", walltime_h=48)
        self.chunk, self.n = chunk, n_chunks

    def prepare(self, ctx):
        L = self.lcfg(ctx)
        prot = protocol_of(ctx)
        d = loop_dir(ctx, "dft")
        try:
            vs = DFT.site_dft(ctx.site, prot["binary"], code=prot["code"])
        except DFT.DFTError as e:
            if not ctx.dry:
                raise
            vs = {"cmd_std": f"echo 'no VASP on this site: {ctx.site.get('name')}'", "cmd_gam": "echo 'no VASP on this site'",
                  "python": "echo 'no gpu4pyscf python on this site'"}
        r = remote_of(ctx, prot) if (vs or {}).get("remote") else None
        if r:
            # VASP on the CPU computer: this job only drives it over SSH (upload, nohup runs, polling, results back)
            dirs = sorted(p.name for p in d.glob("s[0-9]*") if p.is_dir())
            spec = dict(remote=r, dft_dir=str(d), run_id=RV.run_id(d, ctx.workdir.name), folders=[n for i, n in enumerate(dirs) if i % self.n == self.chunk],
                        # local executor: chunks run one after another, each may fill the remote; SLURM: chunks run together, share it
                        parallel=int(r["max_parallel"]) if ctx.executor.kind != "slurm" else max(1, int(r["max_parallel"]) // self.n))
            write_json(d / f"remote_spec_{self.chunk + 1}.json", spec)
            sec = _section(ctx.site, "train")
            body = (f"{sec['python']} -m bamprop.loop.remote_vasp remote_spec_{self.chunk + 1}.json > label_{self.chunk + 1}.remote.log 2>&1 || "
                    f"{{ tail -5 label_{self.chunk + 1}.remote.log; exit 1; }}\necho LABEL_CHUNK_COMPLETE > label_{self.chunk + 1}.log")
            script = d / f"job_label_{self.chunk + 1}.sh"
            script.write_text(job_script(ctx.site, sec, f"bp_dft{self.chunk + 1}_{ctx.cfg['name']}"[:40], d, body, L["dft"]["walltime_h"],
                                         ctx.executor.kind, gpu=False))
            os.chmod(script, 0o755)
            return script
        sec = dict(python=ctx.site.get("python", "python3"), env=dict(vs.get("env", {})), modules=list(vs.get("modules", [])),
                   slurm=dict(vs.get("slurm", {})))
        body = "ulimit -s unlimited\n" + DFT.run_script(prot, vs, self.chunk, self.n) + f"\necho LABEL_CHUNK_COMPLETE > label_{self.chunk + 1}.log"
        script = d / f"job_label_{self.chunk + 1}.sh"
        script.write_text(job_script(ctx.site, sec, f"bp_dft{self.chunk + 1}_{ctx.cfg['name']}"[:40], d, body, L["dft"]["walltime_h"], ctx.executor.kind))
        os.chmod(script, 0o755)
        return script

    def _mine(self, ctx):
        d = ctx.workdir / LOOP_DIR / "dft"
        dirs = sorted(p for p in d.glob("s[0-9]*") if p.is_dir())
        return [p for i, p in enumerate(dirs) if i % self.n == self.chunk]

    def already_done(self, ctx):
        mine = self._mine(ctx); prot = protocol_of(ctx)
        return bool(mine) and all(DFT.finished(p, prot) for p in mine)

    def verify(self, ctx):
        mine = self._mine(ctx); prot = protocol_of(ctx)
        n = sum(DFT.finished(p, prot) for p in mine)
        frac = float(self.lcfg(ctx)["dft"]["min_success_fraction"])
        return gate([check("finished", bool(mine) and n >= frac * len(mine), f"{n}/{len(mine)} single points finished (need {frac:.0%})")])


# ------------------------------------------------------------------ 7. dataset
MIN_VALID = 3          # validation frames of a round at least (v1.1, 2026-10-13)


def valid_count(n, frac=0.1, min_valid=MIN_VALID):
    """Validation frames out of n new labels: 10 %, at least min_valid, while 2 stay for training (and 1 when n is 2)."""
    if n < 2:
        return 0
    return max(1, min(max(int(n * frac), min_valid), n - 2))


def dft_base(ctx):
    """True when the fine-tuning trains on 04_dataset/target_* (base = earlier DFT labels): teacher mode, or a student with a
    parent. A first-round student uses new_* only - its registry target set is the distillation set (teacher labels)."""
    try:
        if finetune_mode(ctx) != "student":
            return True
        return bool(student_pair(ctx)[0].get("parent"))
    except Exception:
        return not ctx.model.get("student") or bool(ctx.model.get("parent"))


class Merge(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "merge", deps, kind="python", description="collect labels, filter, split (validation 10 %, at least 3), merge with the existing target set")

    def run(self, ctx):
        from ase.io import read
        from ase.io.trajectory import Trajectory
        L = self.lcfg(ctx)
        prot = protocol_of(ctx)
        new, report = DFT.collect(ctx.workdir / LOOP_DIR / "dft", prot, max_force=prot.get("max_force_eV_A"))
        d = loop_dir(ctx, "04_dataset")
        write_json(d / "label_report.json", report)
        rng = np.random.default_rng(20260920 + int(L.get("iteration", 0)))
        # validation frames: 10 %, but at least MIN_VALID (v1.1) - the early stop and the checkpoint choice judge this set,
        # and 1-3 frames made that judgement coarse (Al round 1: 1 frame ran to the 300-epoch cap, quinone: 3 frames)
        idx = rng.permutation(len(new)); nv = valid_count(len(new))
        parts = {"valid": [new[i] for i in sorted(idx[:nv])], "train": [new[i] for i in sorted(idx[nv:])]}
        tr = ctx.model.get("train", {})
        out = dict(n_labelled=len(new), n_rejected=sum(1 for r in report if not r["ok"]), n_new_train=len(parts["train"]), n_new_valid=len(parts["valid"]))
        base = {name: read(os.path.expanduser(tr["target"][name]), index=":") if (tr.get("target") or {}).get(name) else []
                for name in ("train", "valid")}
        # few labels: top the validation set up from the earlier DFT labels (the base target train set) when the fine-tuning
        # trains on target_* (teacher, or a student that already has DFT rounds behind it)
        moved = []
        if dft_base(ctx) and len(base["valid"]) + nv < MIN_VALID and len(base["train"]) > 2:
            k = min(MIN_VALID - len(base["valid"]) - nv, len(base["train"]) - 2)
            pick = set(int(i) for i in rng.permutation(len(base["train"]))[:k])
            moved = [a for i, a in enumerate(base["train"]) if i in pick]
            base["train"] = [a for i, a in enumerate(base["train"]) if i not in pick]
        out["n_valid_from_base_train"] = len(moved)
        for name in ("train", "valid"):
            t = Trajectory(str(d / f"new_{name}.traj"), "w")
            for a in parts[name]:
                t.write(a)
            t.close()
            t = Trajectory(str(d / f"target_{name}.traj"), "w")
            for a in list(base[name]) + (moved if name == "valid" else []) + parts[name]:
                t.write(a)
            t.close()
            out[f"n_base_{name}"] = len(base[name])
            out[f"target_{name}"] = str(d / f"target_{name}.traj")
        used = out["n_base_valid"] + len(moved) + nv if dft_base(ctx) else nv
        out["n_valid_used"] = used
        if used < MIN_VALID:
            out["warning"] = (f"only {used} validation frame(s) (< {MIN_VALID}): the early stop and the checkpoint choice "
                              f"judge a very small set - label more structures")
            ctx.log("merge: WARNING " + out["warning"])
        write_json(d / "dataset.json", out)
        return out

    def verify(self, ctx):
        r = read_json(ctx.workdir / LOOP_DIR / "04_dataset" / "dataset.json")
        ch = [check("dataset.json", r is not None, "written")]
        if r:
            ok = r["n_new_train"] >= 2
            ch.append(check("new-labels", ok, f"{r['n_labelled']} new labels ({r['n_rejected']} rejected) -> "
                                              f"train {r['n_base_train']}+{r['n_new_train']}, valid {r['n_base_valid']}+{r['n_new_valid']}"
                                              + ("" if ok else f" - at least 2 new training labels are needed (select {MIN_SELECT}+ structures "
                                                               f"that converge; 1 goes to validation)")))
            nv = r["n_base_valid"] + r["n_new_valid"]
            ch.append(check("validation-set", nv >= 1, f"{nv} validation frame(s)" if nv else "target validation set is empty: the trainer cannot run"))
            if r.get("warning"):
                ch.append(check("validation-size", False, r["warning"], level="warn"))
        return gate(ch)


# ------------------------------------------------------------------ 8. fine-tuning
def _has_stress(path, nmax=2000):
    """Does any frame carry a stress label? Every frame up to nmax, an even sample of larger sets (the first frames alone
    can be stress-free molecules in front of periodic ones)."""
    try:
        from ase.io import read
        from ase.io.trajectory import Trajectory
        if str(path).endswith(".traj"):
            t = Trajectory(str(path))
            idx = np.unique(np.linspace(0, len(t) - 1, min(len(t), nmax)).round().astype(int)) if len(t) else []
            frames = (t[int(i)] for i in idx)
        else:
            frames = read(str(path), index=":")
        return any(a.calc is not None and "stress" in a.calc.results for a in frames)
    except Exception:
        return False


def finetune_mode(ctx):
    """'student' or 'teacher'. auto = student whenever one exists: the run's model is a student, loop.finetune.student names one,
    or a registry entry declares this model as its teacher. Models without a student (quinone by design, a polymer whose
    student is not distilled yet) fall back to teacher mode."""
    F = ctx.cfg["loop"]["finetune"]
    mode = F.get("mode", "auto")
    if mode != "auto":
        return mode
    if ctx.model.get("student") or F.get("student"):
        return "student"
    from ..registry import load_models
    try:
        models = load_models(ctx.cfg.get("models_file"))
    except Exception:
        return "teacher"
    for name, m in models.items():
        if m.get("student") and m.get("teacher") == ctx.model["name"] and m.get("pkl"):
            F["student"] = name                       # remembered for student_pair / the registry entry of the new model
            return "student"
    return "teacher"


def host_memory_check(ctx, selection):
    """(ok, text) - does the largest selected structure fit the host memory of the machine that runs the labels?
    Local runs: this PC's MemAvailable; SLURM sites: dft.pyscf.host_mem_gb of the site file (not checked when missing).
    ops_final 6-1: a 264-atom PEG cluster needs several hundred GB, the test PC had 62 GB and nothing stopped it."""
    need = (selection.get("cost") or {}).get("host_mem_gb_max")
    if need is None:
        return True, ""
    n = (selection.get("cost") or {}).get("atoms_max")
    if getattr(ctx.executor, "kind", "local") == "local":
        avail, total = DFT.mem_available_gb()
        have, where = avail, f"this PC: {avail:.0f} GB free of {total:.0f} GB" if avail else "this PC"
    else:
        have = ((ctx.site.get("dft") or {}).get("pyscf") or {}).get("host_mem_gb")
        have = float(have) if have else None
        where = f"site dft.pyscf.host_mem_gb {have:g} GB" if have else "site has no dft.pyscf.host_mem_gb - not checked"
    msg = f"host memory: the largest structure ({n} atoms) needs about {need:.0f} GB ({where})"
    if have is None:
        return True, msg
    if need > have:
        return False, (msg + " - NOT ENOUGH. Lower loop.select.cluster.max_atoms (polymer clusters) and cut the candidates again "
                       "(bam-prop reset <workdir> pool), or copy <workdir>/loop/dft to a large-memory server, run "
                       "`bash run_all.sh` there, copy the folders back and run `bam-prop retry <workdir>`")
    return True, msg


def auto_approve_decision(L, selection, site_ok, site_why="", mem_ok=True, mem_why=""):
    """(approve?, reason) for loop.approve: auto. Pure function so the policy is testable: the labelling must be runnable on
    this site, there must be structures, the largest one must fit the host memory, and the estimated cost must not exceed
    loop.approve_max_gpu_hours (remote VASP: CPU job hours <= loop.approve_max_cpu_hours)."""
    if str(L.get("approve", "manual")).lower() != "auto":
        return False, "loop.approve is manual"
    if not site_ok:
        return False, f"DFT cannot run on this site: {site_why}"
    if not mem_ok:
        return False, mem_why
    n = int(selection.get("n_selected") or 0)
    if n < 1:
        return False, "no structures selected"
    c = selection.get("cost") or {}
    unit = "cpu" if c.get("cpu_hours") is not None else "gpu"
    cost = float(c.get(f"{unit}_hours") or 0.0)
    key = f"approve_max_{unit}_hours"
    lim = float(L.get(key, LOOP_DEFAULTS[key]) or 0.0)
    u = unit.upper() + "-h"
    if lim > 0 and cost > lim:
        return False, f"estimated {cost:.1f} {u} exceeds loop.{key} {lim:g}"
    return True, f"loop.approve: auto, {n} structures, estimated {cost:.1f} {u} <= {lim:g} {u}, protocol {selection.get('protocol')}"


def missing_assets_for_mode(ctx):
    """Assets the coming fine-tuning round needs, by mode: student mode needs the student / teacher checkpoints only
    (no foundation / replay set - those belong to the teacher's multihead fine-tuning), teacher mode the full list."""
    if finetune_mode(ctx) != "student":
        return missing_assets(ctx.model)
    try:
        stu, tea = student_pair(ctx)
    except Exception as e:
        return [f"student fine-tuning: {e}"]
    miss = []
    for what, m in (("student", stu), ("teacher", tea)):
        if not m.get("pkl"):
            miss.append(f"{what} '{m.get('name')}': no pkl checkpoint in the registry")
        elif not Path(os.path.expanduser(str(m["pkl"]))).exists():
            miss.append(f"{what} '{m.get('name')}': {m['pkl']} not found on this machine")
    return miss


def student_pair(ctx):
    """(student entry, teacher entry) for finetune.mode == student.
    The student is the run's own model when that is a student (`student: true`, iteration >= 1), else the registry
    model named in loop.finetune.student. The teacher is the student's `teacher:` entry, else the run's model."""
    from ..registry import get_model
    F = ctx.cfg["loop"]["finetune"]
    mf = ctx.cfg.get("models_file")
    if ctx.model.get("student"):
        stu = ctx.model
    elif F.get("student"):
        stu = get_model(F["student"], mf)
    else:
        raise RuntimeError("loop.finetune.mode is 'student' but loop.finetune.student names no registry model and the run's model is not a student")
    if not stu.get("pkl"):
        raise RuntimeError(f"student '{stu['name']}' has no `pkl:` (checkpoint) in the registry")
    tea = get_model(stu["teacher"], mf) if stu.get("teacher") else ctx.model
    if not tea.get("pkl"):
        raise RuntimeError(f"teacher '{tea['name']}' has no `pkl:` in the registry")
    return stu, tea


def trained_dft_sets(loop_root, cumulative):
    """{train, valid} DFT sets a student fine-tuning used, from its spec_finetune.json (multihead: target, single: dft_*);
    without a spec: 04_dataset/target_* when cumulative (the student has a parent), else new_*."""
    sp = read_json(Path(loop_root) / "05_finetune" / "spec_finetune.json", {}) or {}
    if sp.get("method") == "student_multihead" and (sp.get("target") or {}).get("train"):
        return dict(train=str(sp["target"]["train"]), valid=str(sp["target"]["valid"]))
    if sp.get("dft_train"):
        return dict(train=str(sp["dft_train"]), valid=str(sp["dft_valid"]))
    d4 = Path(loop_root) / "04_dataset"
    k = "target" if cumulative else "new"
    return dict(train=str(d4 / f"{k}_train.traj"), valid=str(d4 / f"{k}_valid.traj"))


def loop_nepoch(F):
    """Epoch cap of a loop fine-tuning: loop.finetune.hyper.nepoch when the user set one (smoke tests), else the safety cap.
    A registry `train.hyper.nepoch` is the recipe of the ORIGINAL training and no longer caps the loop - the early stop
    (patience 3 on the validation loss) ends it (user decision 2026-10-13)."""
    from .early_stop import SAFETY_NEPOCH
    return int((F.get("hyper") or {}).get("nepoch") or SAFETY_NEPOCH)


class Finetune(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "finetune", deps, description="multihead fine-tuning (target + replay) and old-vs-new evaluation",
                         dirname=f"{LOOP_DIR}/05_finetune", walltime_h=72)

    def prepare(self, ctx):
        L = self.lcfg(ctx); F = L["finetune"]
        d = loop_dir(ctx, "05_finetune")
        tr = ctx.model.get("train") or {}; ds = ctx.workdir / LOOP_DIR / "04_dataset"
        py = self._py(ctx)
        if finetune_mode(ctx) == "student":
            # Small-GPU path: the deployed (teacher) model is left alone; the distilled student is fine-tuned on the new
            # DFT labels only. The student's own "old data" are teacher labels of the very region the DFT corrects, so
            # they are not replayed by default (reg_frames, if given, should lie outside the DFT set's coverage).
            stu, tea = student_pair(ctx)
            hyper = dict((stu.get("train") or {}).get("hyper", {})); hyper.update(F.get("hyper", {}))
            hyper["nepoch"] = loop_nepoch(F)          # legacy single-head student path (student_finetune)
            x = lambda v: os.path.expanduser(str(v)) if v else None
            # Iteration >= 1: the run's student is itself a fine-tuned student (registry `parent`), whose target set is the DFT
            # labels of the earlier rounds -> train on ALL DFT labels so far (04_dataset/target_*.traj = earlier + new), and take
            # the regulariser from the ROOT distilled student (teacher labels on the trained species), not from DFT frames.
            # (2026-10-06, al_loop_it1: the auto regulariser took round-1 DFT frames as teacher-labelled frames and the
            # round-2 model got worse on the labels, stress MAE 0.034 -> 0.068 GPa.)
            root, hops = stu, 0
            while root.get("parent") and hops < 10:
                try:
                    root = get_model(root["parent"], ctx.cfg.get("models_file"))
                except Exception:
                    break
                hops += 1
            dft_cumulative = bool(stu.get("parent"))
            dft_train = ds / ("target_train.traj" if dft_cumulative else "new_train.traj")
            dft_valid = ds / ("target_valid.traj" if dft_cumulative else "new_valid.traj")
            root_set = (root.get("train") or {}).get("target") or {}
            if F.get("student_method", "multihead") == "multihead":
                # Multihead fine-tuning of the student (2026-10-12): head 0 = the DFT labels (all rounds so far), head 1 =
                # replay of the ROOT student's distillation set (what the student already knew), so the shared body cannot
                # drift away from it. Single-head fine-tuning on 27 labels of one molecule doubled the force error on every
                # other molecule (oBQ_CO2_10122: 0.040 -> 0.077 eV/A on the distillation validation set, +95 %).
                # The student is converted to two heads exactly first (loop/multihead.py); its per-element reference
                # energies are kept and the DFT energies are moved onto them by one constant per atom (few labels cannot
                # fit per-element references).
                if not root_set.get("train") or not root_set.get("valid"):
                    raise RuntimeError(f"student multihead fine-tuning needs the distillation set of '{root.get('name')}' (registry train.target) as replay")
                # settings = the teacher's research input.json; only loop.finetune.hyper overrides it (the student's registry
                # hyper is its distillation recipe, not a fine-tuning one)
                hyper = dict(F.get("hyper") or {})
                auto = {} if (_has_stress(dft_train) or _has_stress(x(root_set["train"]))) else {"str_lambda": 0.0}   # molecules: no stress
                spec = dict(method="student_multihead", student=stu["name"], teacher=tea["name"], root_student=root.get("name"),
                            research_from=os.path.expanduser(str(tea["pkl"])), auto=auto,
                            arch_from=stu["pkl"], init_from="current", foundation_model=os.path.expanduser(str(stu["pkl"])),
                            target=dict(train=str(dft_train), valid=str(dft_valid)), dft_cumulative=dft_cumulative,
                            replay=dict(train=x(root_set["train"]), valid=x(root_set["valid"])), hyper=hyper, zbased=False,
                            target_foundation_e0s=True, align_target_energy=True,
                            subsample=dict(replay=F.get("max_replay_frames"), target=F.get("max_target_frames")))
                write_json(d / "spec_finetune.json", spec)
                sets = {"new_labels": str(ds / "new_valid.traj")}
                if dft_cumulative:
                    sets["dft_valid_all"] = str(dft_valid)
                sets["base_valid"] = x(root_set["valid"])
                write_json(d / "spec_eval.json", dict(old_model=stu["pkl"], run_dir=".", sets=sets, out="ft_eval.json", zbased_old=False, zbased_new=False,
                                                      compare_heads=["target", "replay"], max_base_degradation_pct=float(F["max_base_degradation_pct"])))
                ctx.log(f"finetune(student): multihead - target = {'all' if dft_cumulative else 'new'} DFT labels, replay = distillation set of {root.get('name')}")
                body = (f"{py} -m bamprop.loop.train_run finetune spec_finetune.json > finetune.log 2>&1 || exit 1\n"
                        f"{py} -m bamprop.loop.train_run evaluate spec_eval.json > evaluate.log 2>&1")
                return self._write(ctx, d, f"bp_sft_{ctx.cfg['name']}", body, F["walltime_h"])
            # regulariser: by default a subset of the root student's distillation set (teacher labels on the trained species).
            # Without it 36 labels of one new quinone moved the student 0.017 -> 0.097 eV/A away from the teacher on the known
            # species (2026-10-06). reg_frames: auto (default) | a traj/extxyz path | none
            reg = F.get("reg_frames", "auto")
            if reg in ("auto", None):
                # auto: regularise only when the round was triggered by NOVELTY (new species: keep the known ones, quinone
                # 0.017 -> 0.020 eV/A instead of 0.097). For an ACCURACY round the DFT corrects the very region the teacher
                # got wrong, and teacher-labelled frames - even of other compositions - fought the DFT fit every time
                # (al_loop_it1 round 2: DFT stress MAE 0.034 -> 0.09 / 0.24 / 0.27 GPa with three regulariser variants,
                # 0.36 -> 0.057 without any in round 1). So: none.
                dec = read_json(ctx.workdir / LOOP_DIR / "decision.json", {}) or {}
                novelty = "novelty" in (dec.get("triggers_fired") or [])
                # bulk system labelled with NON-PERIODIC clusters (polymer): the labels carry no stress, so the student's bulk
                # mechanics are known only from the teacher - without a regulariser the fine-tuned PEG student came back with a
                # negative shear modulus (peg_loop_it1, 2026-10-06). Regularise then too (bulk frames with teacher stress).
                no_stress_labels = False
                try:
                    from ase.io import read as _read
                    first = _read(str(dft_train), index=":3")
                    no_stress_labels = bool(first) and not any(a.calc is not None and "stress" in a.calc.results for a in first)
                except Exception:
                    pass
                bulk_system = ctx.model.get("backend") != "ase"
                why = "novelty round" if novelty else ("bulk system with stress-free cluster labels" if (no_stress_labels and bulk_system) else "")
                reg = ((root.get("train") or {}).get("target") or {}).get("train") if why else None
                ctx.log(f"finetune(student): regulariser {('= root distillation set (' + why + ')') if reg else 'none (accuracy round, labels carry stress)'}")
            elif str(reg).lower() in ("none", "false", "off", ""):
                reg = None
            spec = dict(mode="student", student=stu["name"], teacher=tea["name"], student_pkl=stu["pkl"], teacher_pkl=tea["pkl"],
                        dft_train=str(dft_train), dft_valid=str(dft_valid), dft_cumulative=dft_cumulative, root_student=root.get("name"),
                        reg_frames=x(reg), reg_max=F.get("reg_max", 500), lambda_dft=F.get("lambda_dft", 1.0),
                        hyper=hyper, zbased_teacher=is_zbased(tea))
            write_json(d / "spec_finetune.json", spec)
            sets = {"new_labels": str(ds / "new_valid.traj")}
            if dft_cumulative:
                sets["dft_valid_all"] = str(dft_valid)            # every DFT label so far (the real target of the fine-tuned student)
            sv = ((root.get("train") or {}).get("target") or {}).get("valid")
            if sv:
                sets["base_valid"] = os.path.expanduser(sv)      # teacher-labelled: a change here is expected, only reported
            write_json(d / "spec_eval.json", dict(old_model=stu["pkl"], run_dir=".", sets=sets, out="ft_eval.json", zbased_old=False, zbased_new=False))
            body = (f"{py} -m bamprop.loop.train_run student_finetune spec_finetune.json > finetune.log 2>&1 || exit 1\n"
                    f"{py} -m bamprop.loop.train_run evaluate spec_eval.json > evaluate.log 2>&1")
            return self._write(ctx, d, f"bp_sft_{ctx.cfg['name']}", body, F["walltime_h"])
        miss = missing_assets(ctx.model)
        if miss and not ctx.dry:
            raise RuntimeError("fine-tuning assets missing in the model registry: " + "; ".join(miss))
        x = lambda v: os.path.expanduser(str(v)) if v else "MISSING"
        pkl = x(ctx.model.get("pkl"))
        # settings = this model's research input.json; registry train.hyper (minus its nepoch: the recipe of the original
        # training, not a cap) and loop.finetune.hyper override it
        hyper = {k: v for k, v in (tr.get("hyper") or {}).items() if k != "nepoch"}; hyper.update(F.get("hyper") or {})
        tt = ds / "target_train.traj"
        rp = tr.get("replay") or {}
        # stress off only when NEITHER set carries it (review_final 7: molecular target labels + a periodic replay set with
        # stress kept the replay stress loss only in student mode); same rule as the student branch
        rtr = x(rp.get("train"))
        replay_stress = rtr != "MISSING" and Path(rtr).exists() and _has_stress(rtr)
        auto = {"str_lambda": 0.0} if tt.exists() and not _has_stress(tt) and not replay_stress else {}
        # The multihead trainer re-expands the readouts of a single-head foundation and the converted model starts with
        # (almost) zero forces - measured 2026-09-20: force slope vs labels 0.00-0.04 for both the MPtrj and the OPoly26
        # foundation. The body keeps its knowledge, the readouts are re-learned over many epochs (how epoch44 was made).
        # A deployed model that already is multihead needs no conversion, so continuing from it is the cheaper default.
        init = F["init_from"]
        if init == "auto":
            init = "current" if (ctx.model.get("multihead") or "--head" in str(ctx.model.get("export_args", ""))) else "foundation"
        spec = dict(arch_from=pkl, init_from=init, foundation_model=pkl if init == "current" else x(tr.get("foundation_model")),
                    research_from=pkl, auto=auto,
                    target=dict(train=str(ds / "target_train.traj"), valid=str(ds / "target_valid.traj")),
                    replay=dict(train=x(rp.get("train")), valid=x(rp.get("valid"))), hyper=hyper, zbased=is_zbased(ctx.model),
                    subsample=dict(replay=F.get("max_replay_frames"), target=F.get("max_target_frames")))
        write_json(d / "spec_finetune.json", spec)
        sets = {"new_labels": str(ds / "new_valid.traj")}
        if (tr.get("target") or {}).get("valid"):
            sets["base_valid"] = os.path.expanduser(tr["target"]["valid"])
        write_json(d / "spec_eval.json", dict(old_model=pkl, run_dir=".", sets=sets, out="ft_eval.json", zbased_old=is_zbased(ctx.model), zbased_new=is_zbased(ctx.model)))
        body = (f"{py} -m bamprop.loop.train_run finetune spec_finetune.json > finetune.log 2>&1 || exit 1\n"
                f"{py} -m bamprop.loop.train_run evaluate spec_eval.json > evaluate.log 2>&1")
        return self._write(ctx, d, f"bp_ft_{ctx.cfg['name']}", body, F["walltime_h"])

    def already_done(self, ctx):
        return (ctx.workdir / LOOP_DIR / "05_finetune" / "ft_eval.json").exists()

    def verify(self, ctx):
        d = ctx.workdir / LOOP_DIR / "05_finetune"
        ch = self._log_checks(d, "FINETUNE_COMPLETE", "finetune.log") + self._log_checks(d, "EVAL_COMPLETE", "evaluate.log")
        r = read_json(d / "ft_eval.json")
        strict = self.lcfg(ctx)["finetune"].get("require_improvement", True)
        # checkpoint_choice.json (v1.1/v1.4): best epoch of the deployed head's validation loss -> starting model (trainer best: total-loss runs)
        cc = read_json(d / "checkpoint_choice.json", {}) or {}
        if cc.get("source"):
            improved = cc["source"] in ("trainer_best", "monitor_best")
            what = f"checkpoint: {cc['source']}" + (f" (epoch {cc['best_epoch']})" if cc.get("best_epoch") else "")
        else:
            improved = bool(list((d / "checkpoints").glob("ckpt_best_epoch_*.pkl"))) if (d / "checkpoints").exists() else False
            what = "best checkpoint written" if improved else "latest checkpoint is used"
        # multihead student: the trainer's starting reference is its initial test, which the summed head losses rarely beat even
        # when both heads improve (quinone 2026-10-12) - the new-label / base-set gates below judge the deployed head instead
        mh = (read_json(d / "spec_finetune.json", {}) or {}).get("method") == "student_multihead"
        ch.append(check("validation-improved", improved, what if improved else
                        f"validation loss never improved on the starting model ({what})", level="fail" if strict and not mh else "warn"))
        if r:
            if r.get("deploy_head_name"):
                hs = r.get("head_scores", {})
                ch.append(check("deployed-head", True, f"deployed head: {r['deploy_head_name']} (force MAE per head: "
                                + "; ".join(f"{h} " + ", ".join(f"{s} {v:.4f}" for s, v in sc.items()) for h, sc in hs.items()) + ")", level="info"))
            n = r["sets"].get("new_labels")
            if n:
                f_ok = n["new"]["force_mae_eV_A"] < n["old"]["force_mae_eV_A"]
                msg = f"force MAE on the new labels {n['old']['force_mae_eV_A']:.4f} -> {n['new']['force_mae_eV_A']:.4f} eV/A"
                if "stress_mae_GPa" in n["new"]:
                    # elastic labels: strain frames of a perfect crystal have ~zero forces, the stress is the quantity being learned
                    s_ok = n["new"]["stress_mae_GPa"] < n["old"]["stress_mae_GPa"]
                    msg += f"; stress MAE {n['old']['stress_mae_GPa']:.3f} -> {n['new']['stress_mae_GPa']:.3f} GPa"
                    f_ok = f_ok or s_ok
                ch.append(check("new-labels-improved", f_ok, msg, level="fail" if self.lcfg(ctx)["finetune"].get("require_improvement", True) else "warn"))
            b = r["sets"].get("base_valid")
            if b:
                F = self.lcfg(ctx)["finetune"]
                student = finetune_mode(ctx) == "student"
                guard = bool(F.get("base_guard", True))
                lim = float(F["max_base_degradation_pct"])
                if student:
                    lim = float(F.get("max_base_degradation_pct_student", 50.0))
                worse = 100 * (b["new"]["force_mae_eV_A"] / max(b["old"]["force_mae_eV_A"], 1e-12) - 1)
                # Multihead student: the base set holds OTHER molecules/structures (teacher-labelled), so it gets a wider limit;
                # beyond it the round has damaged the model (quinone 2026-10-13: +111 %, CO2 energy offset 0.08 -> 0.62 eV).
                msg = (f"force MAE on the existing validation set {b['old']['force_mae_eV_A']:.4f} -> {b['new']['force_mae_eV_A']:.4f} eV/A "
                       f"({worse:+.1f} %, limit +{lim:g} %)")
                if worse > lim and guard:
                    msg += (" - NOT deployed, the starting model stays in use (base_guard). Usual cause: too few new labels for the "
                            "target weight; label more structures or set loop.finetune.base_guard: false to deploy anyway")
                elif student:
                    msg += " [student: the base set is teacher-labelled and covers other structures]"
                level = "fail" if guard or (not student and F.get("require_improvement", True)) else "warn"
                ch.append(check("base-not-degraded", worse <= lim, msg, level=level))
        return gate(ch)


# ------------------------------------------------------------------ 9. distillation (optional)
class Distill(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "distill", deps, description="student of the new model (speed only; inherits the teacher bias)",
                         dirname=f"{LOOP_DIR}/06_distill", walltime_h=48)

    def prepare(self, ctx):
        from .train_run import best_checkpoint
        D = self.lcfg(ctx)["distill"]
        d = loop_dir(ctx, "06_distill")
        teacher = best_checkpoint(str(ctx.workdir / LOOP_DIR / "05_finetune")) or "MISSING"
        frames = ctx.workdir / LOOP_DIR / "02_pool" / "pool.extxyz"
        from ..util import data_path
        write_json(d / "spec_distill.json", dict(teacher=teacher, frames=str(frames), student_template=str(data_path("train", "student_template.json")),
                                                 student=D.get("student", {}), zbased_teacher=is_zbased(ctx.model)))
        body = f"{self._py(ctx)} -m bamprop.loop.train_run distill spec_distill.json > distill.log 2>&1"
        return self._write(ctx, d, f"bp_kd_{ctx.cfg['name']}", body, D["walltime_h"])

    def already_done(self, ctx):
        return (ctx.workdir / LOOP_DIR / "06_distill" / "distill_eval.json").exists()

    def verify(self, ctx):
        d = ctx.workdir / LOOP_DIR / "06_distill"
        ch = self._log_checks(d, "DISTILL_COMPLETE", "distill.log")
        r = read_json(d / "distill_eval.json")
        if r:
            lim = float(self.lcfg(ctx)["distill"]["max_rel_force_err"])
            ch.append(check("student-fidelity", r["force_rel_err"] <= lim, f"student force error {100 * r['force_rel_err']:.1f} % of mean |F| vs teacher (limit {100 * lim:.0f} %)"))
        return gate(ch)


# ------------------------------------------------------------------ 10. export + registry
def export_head_args(args, head=None):
    """create_lammps_mliap arguments with every `--head X` removed, then `--head head` when given."""
    args = re.sub(r"\s*--head(?:=|\s+)\S+", "", args or "").strip()
    return f"{args} --head {head}".strip() if head else args


class Export(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "export", deps, description="ML-IAP export, LAMMPS-vs-python force check, registry version +1",
                         dirname=f"{LOOP_DIR}/07_export", walltime_h=2)

    def _student_mode(self, ctx):
        return finetune_mode(ctx) == "student"

    def _mh_student(self, ctx):
        sp = read_json(ctx.workdir / LOOP_DIR / "05_finetune" / "spec_finetune.json", {}) or {}
        return self._student_mode(ctx) and sp.get("method") == "student_multihead"

    def _deploy_head(self, ctx):
        ev = read_json(ctx.workdir / LOOP_DIR / "05_finetune" / "ft_eval.json", {}) or {}
        return ev.get("deploy_head_name", "target")

    def new_name(self, ctx):
        m = student_pair(ctx)[0] if self._student_mode(ctx) else ctx.model
        base = m.get("base_name", m["name"])
        return f"{base}_ft{int(self.lcfg(ctx).get('iteration', 0)) + 1}"

    def _python_backend(self, ctx):
        # the SYSTEM's backend decides, in student mode too: a quinone student is used through the python calculator, so its
        # checkpoint is the deployable file (2026-10-06: the first quinone_student_ft1 was registered as an mliap .pt and it1 crashed)
        return ctx.model.get("backend") == "ase"

    def prepare(self, ctx):
        from .train_run import best_checkpoint
        d = loop_dir(ctx, "07_export")
        L = self.lcfg(ctx)
        use_student = L["distill"]["enabled"]
        ft = ctx.workdir / LOOP_DIR / "05_finetune"
        pkl = str(ctx.workdir / LOOP_DIR / "06_distill" / "student.pkl") if use_student else (best_checkpoint(str(ft)) or str(ft / "checkpoints" / "MISSING.pkl"))
        name = self.new_name(ctx)
        if self._python_backend(ctx):
            # the model is used through its python calculator (quinone): the checkpoint IS the deployable file.
            # Check that it loads and gives finite energies/forces on the labelled structures, and how far it moved from its parent.
            old = student_pair(ctx)[0] if self._student_mode(ctx) else ctx.model
            write_json(d / "spec_pycheck.json", dict(frames=str(ctx.workdir / LOOP_DIR / "03_select" / "selected.extxyz"), max_frames=5,
                                                     old_pkl=old["pkl"], new_pkl=pkl, zbased=is_zbased(old) and not self._student_mode(ctx),
                                                     head_e_corr=None if self._student_mode(ctx) else ctx.model.get("head_e_corr"), out="pycheck.json"))
            write_json(d / "export.json", dict(name=name, pkl=pkl, pt=pkl, student=bool(use_student) or self._student_mode(ctx),
                                               finetuned_student=self._student_mode(ctx), multihead=self._mh_student(ctx), backend="ase",
                                               head=self._deploy_head(ctx) if self._mh_student(ctx) else None))
            body = f"{self._py(ctx)} -m bamprop.loop.train_run pycheck spec_pycheck.json > pycheck.log 2>&1"
            return self._write(ctx, d, f"bp_exp_{ctx.cfg['name']}", body, L["export"]["walltime_h"])
        pt = d / f"{name}_mliap_oeq.pt"
        args = ctx.model.get("export_args", "--backend oeq")
        if self._student_mode(ctx):
            use_student = True                       # a fine-tuned student: single head, ordinary species table
            args = student_pair(ctx)[0].get("export_args", "--backend oeq")
        if use_student or self._mh_student(ctx):
            # a parent's `--head <name>` must not survive: single-head students have none, a multihead-fine-tuned student
            # exports the head chosen by evaluate this round
            args = export_head_args(args, self._deploy_head(ctx) if self._mh_student(ctx) else None)
        # one frame for the LAMMPS-vs-python check
        if not ctx.dry:
            from ase.io import read
            fr = read(str(ctx.workdir / LOOP_DIR / "03_select" / "selected.extxyz"), index=0)
            fr.calc = None
            fr.rattle(0.05, seed=3)            # forces well away from zero: a relative comparison is meaningless on a relaxed structure
            write_data(fr, d / "sp.data", ctx.model["species"])
            from ase.io import write as awrite
            awrite(str(d / "sp.extxyz"), fr)
        m = dict(ctx.model, path=str(pt), backend="mliap")
        (d / "in.sp").write_text(f"{header_block(m)}\nread_data sp.data\n{potential_block(m)}\n"
                                 "dump d all custom 1 forces.dump id fx fy fz\ndump_modify d sort id format float %20.10f\nrun 0\n")
        write_json(d / "spec_lmpcheck.json", dict(frame="sp.extxyz", pkl=pkl, dump="forces.dump", out="lmpcheck.json", zbased=is_zbased(ctx.model) and not use_student))
        write_json(d / "export.json", dict(name=name, pkl=pkl, pt=str(pt), student=bool(use_student), finetuned_student=self._student_mode(ctx),
                                           multihead=self._mh_student(ctx), head=self._deploy_head(ctx) if self._mh_student(ctx) else None))
        py = self._py(ctx)
        body = (f"{py} -m bam_torch.lammps.create_lammps_mliap --pkl {pkl} {args} --output {pt} > export.log 2>&1 || exit 1\n"
                f"{py} -m bamprop.mliap_e0 fix --pkl {pkl} --pt {pt} >> export.log 2>&1 || exit 1\n"   # E0 keys of older exporters
                f"{lmp_command(ctx.site, m, 'in.sp', 'log.sp')} > out.sp 2>&1 || exit 1\n"
                f"{py} -m bamprop.loop.train_run lmpcheck spec_lmpcheck.json > lmpcheck.log 2>&1")
        return self._write(ctx, d, f"bp_exp_{ctx.cfg['name']}", body, L["export"]["walltime_h"], sec=_section(ctx.site, "train", with_lammps=True))

    def already_done(self, ctx):
        d = ctx.workdir / LOOP_DIR / "07_export"
        return (d / ("pycheck.json" if self._python_backend(ctx) else "lmpcheck.json")).exists()

    def verify(self, ctx):
        d = ctx.workdir / LOOP_DIR / "07_export"
        ex = read_json(d / "export.json", {})
        ch = [check("model-file", bool(ex) and Path(ex["pt"]).exists(), ex.get("pt", "export.json missing"))]
        if self._python_backend(ctx):
            ch += self._log_checks(d, "PYCHECK_COMPLETE", "pycheck.log")
            r = read_json(d / "pycheck.json")
            if r:
                ch.append(check("finite-predictions", r["finite"], f"{r['n_frames']} labelled structures: energies and forces finite"))
                ch.append(check("moved-from-parent", True, f"rms(F_new - F_parent) / rms(F_parent) = {100 * r['rel_rms_change']:.1f} %, "
                                                           f"max |dF| {r['max_abs_dF_eV_A']:.3f} eV/A", level="info"))
            if all(c["ok"] or c["level"] != "fail" for c in ch):
                self._register(ctx, ex)
            return gate(ch)
        ch += self._log_checks(d, "LMPCHECK_COMPLETE", "lmpcheck.log")
        r = read_json(d / "lmpcheck.json")
        if r:
            E = self.lcfg(ctx)["export"]
            rel = r.get("rel_rms_mismatch")
            if rel is not None:
                ch.append(check("lammps-equals-python", rel <= float(E.get("max_rel_force_mismatch", 0.03)),
                                f"rms(F_lammps - F_python) / rms(F_python) = {100 * rel:.2f} % (limit {100 * float(E.get('max_rel_force_mismatch', 0.03)):g} %)"))
            lim = float(E["max_force_mismatch_eV_A"])
            ch.append(check("lammps-python-max-dF", r["max_abs_dF_eV_A"] <= lim, f"max |dF| {r['max_abs_dF_eV_A']:.1e} eV/A (note above {lim:g})", level="warn"))
        if all(c["ok"] or c["level"] != "fail" for c in ch):
            self._register(ctx, ex)
        return gate(ch)

    def _register(self, ctx, ex):
        """Write the new model as a registry entry (version +1). The parent entry is never modified."""
        L = self.lcfg(ctx)
        ds = read_json(ctx.workdir / LOOP_DIR / "04_dataset" / "dataset.json", {})
        ev = read_json(ctx.workdir / LOOP_DIR / "05_finetune" / "ft_eval.json", {})
        parent = student_pair(ctx)[0] if ex.get("finetuned_student") else ctx.model
        entry = {k: v for k, v in parent.items() if k not in ("name",)}
        if ex.get("finetuned_student"):
            entry.update(student=True, teacher=parent.get("teacher") or ctx.model["name"], zbased=False,
                         export_args=f"--backend oeq --head {ex.get('head') or 'target'}" if ex.get("multihead") else "--backend oeq")
            if ex.get("multihead"):
                entry["multihead"] = True
            entry.pop("note", None)
            for k in ("dft_protocol", "applicability"):            # the next round labels with the teacher's protocol
                if k not in entry and k in ctx.model:
                    entry[k] = ctx.model[k]
            # committee of the next iteration = this fine-tuned student + its (unchanged) teacher: without it the it1 run had no
            # uncertainty gate at all (quinone_loop_it1, 2026-10-06). The teacher may use another Z table (zbased).
            # The teacher is looked up in the registry: from iteration 1 on the run's model is itself a fine-tuned student.
            tea = student_pair(ctx)[1]
            tea_pkl = tea.get("pkl")
            uq = dict(entry.get("uq") or ctx.model.get("uq") or {})
            if tea_pkl:
                uq["members"] = [{"path": os.path.expanduser(str(tea_pkl)), "zbased": bool(is_zbased(tea))}]
            uq.setdefault("force_mae_ref_eV_A", (ctx.model.get("uq") or {}).get("force_mae_ref_eV_A", 0.03))
            entry["uq"] = uq
        entry.update(path=ex["pt"], pkl=ex["pkl"], backend=ex.get("backend", "mliap"), parent=parent["name"], base_name=parent.get("base_name", parent["name"]),
                     version=int(parent.get("version", 0)) + 1,
                     description=f"{parent.get('description', parent['name'])} | loop iteration {int(L.get('iteration', 0)) + 1}: "
                                 f"+{ds.get('n_labelled', '?')} DFT labels from run '{ctx.cfg['name']}'")
        tr = dict(entry.get("train") or {})
        if ex.get("finetuned_student"):
            # the DFT sets the student was actually trained on: round 1 the new labels, later rounds every label so far
            # (04_dataset/target_* = this registry entry's target + the new labels). Registering only new_* lost the
            # round-1 labels from round 3 on (review 2026-10-12).
            tr["target"] = trained_dft_sets(ctx.workdir / LOOP_DIR, bool(parent.get("parent")))
        else:
            tr["target"] = dict(train=ds.get("target_train"), valid=ds.get("target_valid"))
        entry["train"] = tr
        entry["bias"] = [f"[inherited from {parent['name']} - re-check against the report of this run] {b}" for b in parent.get("bias", [])]
        if ex.get("finetuned_student"):
            entry["bias"].append("student fine-tuned on DFT labels (loop/05_finetune/ft_eval.json): the teacher is unchanged, so teacher and student now differ where the DFT corrected the student.")
        elif ex.get("student"):
            entry["bias"].append("distilled student: adds its own fit error vs the fine-tuned teacher (loop/06_distill/distill_eval.json).")
        if ctx.model.get("untrained_elements"):          # the new labels contained them: the next model is fine-tuned on them
            entry["species"] = list(ctx.model["species"])
        entry.pop("untrained_elements", None)
        if hasattr(self.s, "loop_register"):
            self.s.loop_register(ctx, entry)              # system-specific bookkeeping (quinone: skeletons now trained on)
        entry["provenance"] = dict(run=str(ctx.workdir), ft_eval=ev.get("sets"), created=now())
        # paths inside the installation are written relative to the yaml that holds them (registry.relative_paths)
        from ..registry import relative_paths
        f = ctx.workdir / LOOP_DIR / "models_next.yaml"
        with open(f, "w") as fh:
            yaml.safe_dump({"models": {ex["name"]: relative_paths(entry, f)}}, fh, sort_keys=False, allow_unicode=True)
        reg = ctx.cfg["loop"].get("registry_file")
        if reg:
            reg = Path(os.path.expanduser(reg))
            cur = yaml.safe_load(reg.read_text()) if reg.exists() else {}
            cur = cur or {}
            cur.setdefault("models", {})[ex["name"]] = relative_paths(entry, reg)
            reg.write_text(yaml.safe_dump(cur, sort_keys=False, allow_unicode=True))


# ------------------------------------------------------------------ 11. next iteration
class Rerun(_LoopStep):
    def __init__(self, sysobj, deps):
        super().__init__(sysobj, "rerun", deps, kind="python", description="same YAML, new model, iteration k+1")

    def run(self, ctx):
        L = self.lcfg(ctx)
        ex = read_json(ctx.workdir / LOOP_DIR / "07_export" / "export.json", {})
        it = int(L.get("iteration", 0)) + 1
        cfg = {k: v for k, v in ctx.cfg.items() if not k.startswith("_")}
        base = ctx.cfg.get("_base_name") or ctx.cfg["name"].rsplit("_it", 1)[0]
        cfg["name"] = f"{base}_it{it}"
        cfg["model"] = ex["name"]
        cfg["workdir"] = str(ctx.workdir.parent / cfg["name"]) if ctx.cfg.get("workdir") else None    # next to its parent run
        cfg["models_file"] = str(ctx.workdir / LOOP_DIR / "models_next.yaml")
        if ctx.cfg.get("models_file"):
            # keep the user's registry visible too: next registry = user file + the new entry. The user's entries use paths
            # relative to THEIR yaml, so anchor them first (models_next.yaml lives elsewhere; al_loop_it1 lost its
            # teacher checkpoint this way, 2026-10-06)
            from ..registry import _anchor_paths, relative_paths
            uf = Path(os.path.expanduser(ctx.cfg["models_file"]))
            merged = yaml.safe_load(uf.read_text()) or {}
            merged["models"] = {k: relative_paths(_anchor_paths(dict(v), str(uf.resolve().parent)), cfg["models_file"])
                                for k, v in (merged.get("models") or {}).items()}
            nxt = yaml.safe_load(Path(cfg["models_file"]).read_text())
            merged["models"].update(nxt["models"])
            Path(cfg["models_file"]).write_text(yaml.safe_dump(merged, sort_keys=False, allow_unicode=True))
        cfg["loop"] = dict(L, iteration=it, parent=str(ctx.workdir))
        f = ctx.workdir / LOOP_DIR / f"next_run_it{it}.yaml"
        f.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        out = dict(config=str(f), name=cfg["name"], model=ex["name"], iteration=it, launched=False)
        if L.get("auto_rerun", True) and ctx.executor.kind == "slurm":
            import subprocess, sys
            r = subprocess.run([sys.executable, "-m", "bamprop.cli", "run", str(f)], capture_output=True, text=True)
            out.update(launched=r.returncode == 0, launch_output=(r.stdout + r.stderr)[-600:])
        write_json(ctx.workdir / LOOP_DIR / "rerun.json", out)
        ctx.log(f"next iteration: {f}" + ("" if out["launched"] else f"  -> start it with `bam-prop run {f}`"))
        return out

    def verify(self, ctx):
        r = read_json(ctx.workdir / LOOP_DIR / "rerun.json")
        return gate([check("next-run", r is not None, f"{r['name']} with model {r['model']}" + (" (launched)" if r and r["launched"] else " (config written)") if r else "missing")])


# ------------------------------------------------------------------ assembly
def loop_steps(sysobj, cfg, analysis_dep="analysis"):
    L = cfg["loop"]
    n_jobs = max(1, int(L["dft"]["n_jobs"]))
    steps = [UQ(sysobj, [analysis_dep]), Decide(sysobj, ["uq"]), Pool(sysobj, ["decide"]), Select(sysobj, ["pool"]), Approve(sysobj, ["select"])]
    labels = [Label(sysobj, ["approve"], k, n_jobs) for k in range(n_jobs)]
    steps += labels
    steps.append(Merge(sysobj, [s.name for s in labels]))
    steps.append(Finetune(sysobj, ["merge"]))
    last = "finetune"
    if L["distill"]["enabled"]:
        steps.append(Distill(sysobj, ["finetune"])); last = "distill"
    steps.append(Export(sysobj, [last]))
    steps.append(Rerun(sysobj, ["export"]))
    names = tuple(s.name for s in steps)
    for s in steps:
        if isinstance(s, Decide):
            s._all_names = names
    return steps
