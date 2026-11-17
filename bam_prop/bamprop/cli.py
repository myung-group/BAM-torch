"""bam-prop command line interface."""
import argparse, os, sys, subprocess, json, shutil
from pathlib import Path
from .config import load_config, ConfigError, example_text
from .registry import get_model, load_site, load_models, RegistryError
from .executor import make_executor
from .workflow import Context, Runner
from .systems import get_system
from .util import write_json, read_json, now, data_path


def _workdir(cfg, site):
    if cfg.get("workdir"):
        return Path(os.path.expanduser(cfg["workdir"])).resolve()
    root = Path(os.path.expanduser(site.get("scratch_root", "./bamprop_runs")))
    return (root / cfg["name"]).resolve()


_PORTABLE = (("models_file",), ("site",), ("structure", "path"), ("reference", "table"), ("loop", "parent"), ("loop", "registry_file"))


def _portable(cfg, workdir, to_relative):
    """config_used.json stores its paths relative to the run folder, so a copied/moved tree still opens."""
    import copy
    cfg = copy.deepcopy(cfg)
    for keys in _PORTABLE:
        d = cfg
        for k in keys[:-1]:
            d = d.get(k) if isinstance(d, dict) else None
        if not isinstance(d, dict) or not d.get(keys[-1]) or not isinstance(d[keys[-1]], str):
            continue
        v = d[keys[-1]]
        if keys == ("site",) and "/" not in v and not v.endswith((".yaml", ".yml")):
            continue                                                   # built-in site name
        if to_relative:
            d[keys[-1]] = os.path.relpath(v, workdir) if os.path.isabs(v) else v
        else:
            d[keys[-1]] = v if os.path.isabs(os.path.expanduser(v)) else os.path.normpath(os.path.join(str(workdir), v))
    cfg["_paths_relative_to_run_folder"] = bool(to_relative)
    return cfg


def _build(cfg_path=None, workdir=None, executor_override=None):
    """Return (ctx, runner, system). Either from a config file (new run) or from an existing workdir."""
    if workdir is not None:
        workdir = Path(workdir).resolve()
        cfg = read_json(workdir / "config_used.json")
        if cfg is None:
            raise SystemExit(f"{workdir} has no config_used.json (not a bamprop run directory)")
        cfg = _portable(cfg, workdir, to_relative=False)
        cfg["workdir"] = str(workdir)
    else:
        cfg = load_config(cfg_path)
    if executor_override:
        cfg["executor"] = executor_override
    if os.environ.get("BAMPROP_AUTO_APPROVE") == "1" and cfg.get("loop", {}).get("enabled"):
        cfg["loop"]["approve"] = "auto"                 # `bam-prop run --auto-approve`; persisted in config_used.json below
    site = load_site(cfg["site"])
    model = _run_model(cfg)
    if model["system"] != cfg["system"]:
        raise SystemExit(f"model '{model['name']}' is registered for system '{model['system']}', config asks for '{cfg['system']}'")
    if workdir is None:
        _require_model_files(cfg, model)
        workdir = _workdir(cfg, site)
        workdir.mkdir(parents=True, exist_ok=True)
        write_json(workdir / "config_used.json", _portable(cfg, workdir, to_relative=True))
        write_json(workdir / "model_used.json", model)
    ex = make_executor(cfg["executor"])
    ctx = Context(cfg, model, site, workdir, ex)
    system = get_system(cfg["system"])(cfg, model)
    runner = Runner(ctx, system.steps(), max_concurrent=cfg.get("max_concurrent_jobs", 4))
    return ctx, runner, system


def _require_model_files(cfg, model):
    """Stop before the first step when the registered model file is not on this computer (2026-10-12: an unpacked release
    whose models.yaml still held the build-server paths failed only inside relax0K with a FileNotFoundError)."""
    from .registry import missing_model_files
    if cfg.get("executor") == "dry":
        return
    miss = missing_model_files(model)
    need = [m for m in miss if m.startswith("path:") or cfg.get("loop", {}).get("enabled") or model.get("backend") == "ase"]
    mf = cfg.get("models_file") or "the built-in registry"
    if need:
        raise SystemExit(f"model '{model['name']}' file(s) not found on this computer: {'; '.join(need)}\n"
                         f"  fix the entry in {mf} (paths relative to that file are resolved from its folder) or copy the files there; "
                         f"`bam-prop check <config>` lists everything that is missing")
    for m in miss:
        print(f"WARNING model '{model['name']}': {m} not found (needed only by the learning loop)", file=sys.stderr)


def _run_model(cfg, warn=True):
    """Registry entry, with species extended by structure elements the model supports but was not fine-tuned on."""
    from .elements import extend_model, warning_text, ElementError
    model = get_model(cfg["model"], cfg.get("models_file"))
    try:
        model = extend_model(model, cfg)
    except ElementError as e:
        raise ConfigError(str(e))
    w = warning_text(model) if warn else None
    if w:
        print("WARNING " + w, file=sys.stderr)
    return model


def _finish(ctx):
    from .report import render_html, render_markdown
    h = render_html(ctx.workdir); m = render_markdown(ctx.workdir)
    ctx.log(f"report written: {h}")
    print(Path(m).read_text())


def cmd_run(a):
    ex = "dry" if a.dry_run else ("local" if a.local else None)
    if getattr(a, "auto_approve", False):
        cfg0 = load_config(a.config)
        if not cfg0.get("loop", {}).get("enabled"):
            raise SystemExit("--auto-approve needs a closed-loop config (loop.enabled: true)")
        os.environ["BAMPROP_AUTO_APPROVE"] = "1"
    ctx, runner, system = _build(cfg_path=a.config, executor_override=ex)
    ctx.log(f"bamprop run '{ctx.cfg['name']}' system={ctx.cfg['system']} model={ctx.model['name']} executor={ctx.executor.kind} workdir={ctx.workdir}")
    print(f"workdir: {ctx.workdir}")
    steps = ", ".join(s.name for s in runner.steps)
    ctx.log(f"steps: {steps}")
    if ctx.executor.kind in ("dry", "local") or a.foreground:
        ok = runner.loop(poll=ctx.cfg.get("poll_seconds", 300), on_finish=_finish)
        if ctx.executor.kind == "dry":
            print("dry run finished: inputs and job scripts rendered under", ctx.workdir)
        return 0 if ok else 1
    # slurm: submit first wave now, then detach a watcher
    runner.pass_once()
    _spawn_watcher(ctx.workdir, ctx.cfg.get("poll_seconds", 300))
    print(f"submitted; background watcher started. Check with: bam-prop status {ctx.workdir}")
    return 0


def _kill_watcher(workdir):
    pid = Path(workdir) / "watcher.pid"
    if pid.exists():
        try:
            os.kill(int(pid.read_text().strip()), 15)
        except Exception:
            pass
        pid.unlink(missing_ok=True)


def _spawn_watcher(workdir, poll):
    _kill_watcher(workdir)
    log = open(Path(workdir) / "watcher.out", "a")
    cmd = [sys.executable, "-m", "bamprop.cli", "watch", str(workdir), "--poll", str(poll)]
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(workdir))
    (Path(workdir) / "watcher.pid").write_text(str(p.pid))
    return p.pid


def cmd_watch(a):
    ctx, runner, system = _build(workdir=a.workdir)
    if a.once:
        runner.pass_once()
        if runner.all_done() and not ctx.dry:
            ctx.state["overall"] = "done"; ctx.save(); _finish(ctx)
        return 0
    ok = runner.loop(poll=a.poll, on_finish=_finish)
    return 0 if ok else 1


def cmd_status(a):
    w = Path(a.workdir).resolve()
    st = read_json(w / "state.json")
    cfg = read_json(w / "config_used.json", {})
    if st is None:
        raise SystemExit("no state.json in " + str(w))
    print(f"{cfg.get('name')}  system={cfg.get('system')}  model={cfg.get('model')}  overall={st.get('overall', 'running')}")
    ex = None
    if cfg.get("executor") == "slurm":
        ex = make_executor("slurm")
    for name, s in st.get("steps", {}).items():
        jid = s.get("jobid", "")
        live = ""
        if ex and s.get("status") == "submitted" and jid:
            try:
                live = " ".join(ex.state(jid))
            except Exception:
                live = ""
        v = s.get("verify", {})
        fails = [c for c in v.get("checks", []) if not c["ok"]]
        extra = ("  !! " + "; ".join(f"{c['name']}: {c['detail']}" for c in fails)) if fails else ""
        r = s.get("resources") or {}
        res = ""
        if r:
            res = f"  {r.get('wall_s', 0) / 60:6.1f} min"
            if r.get("gpu_peak_MiB") is not None:
                res += f"  GPU {r['gpu_peak_MiB'] / 1024:5.1f} GB"
            if r.get("host_peak_rss_MB"):
                res += f"  RSS {r['host_peak_rss_MB'] / 1024:5.1f} GB"
            if r.get("ms_per_step"):
                res += f"  {r['ms_per_step']:.1f} ms/step"
        print(f"  {name:22s} {s.get('status','pending'):10s} {jid:10s} {live}{res}{extra}")
    pid = w / "watcher.pid"
    if pid.exists():
        p = pid.read_text().strip()
        alive = Path(f"/proc/{p}").exists()
        print(f"watcher pid {p}: {'running' if alive else 'not running (use `bam-prop watch <workdir>` to resume)'}")
    if st.get("overall") == "waiting_approval":
        print(f"WAITING FOR APPROVAL: read {w / 'loop' / 'APPROVAL_REQUEST.md'}, then `bam-prop approve {w}` or `bam-prop decline {w}`")
    if (w / "report.html").exists():
        print(f"report: {w / 'report.html'}")
    return 0


def cmd_retry(a):
    ctx, runner, system = _build(workdir=a.workdir)
    _kill_watcher(ctx.workdir)
    runner.pass_once()                      # settle jobs that finished meanwhile
    runner.reset_failed(a.steps or None)
    ctx.log(f"retry: reset failed steps {a.steps or '(all)'}")
    if ctx.executor.kind == "slurm":
        runner.pass_once()
        _spawn_watcher(ctx.workdir, ctx.cfg.get("poll_seconds", 300))
        print("resubmitted; watcher restarted")
    else:
        runner.loop(on_finish=_finish)
    return 0


def cmd_reset(a):
    ctx, runner, system = _build(workdir=a.workdir)
    _kill_watcher(ctx.workdir)
    done = runner.reset_steps(a.steps, clean=a.clean)
    ctx.log(f"reset steps {done} (clean={a.clean})")
    print("reset:", ", ".join(done))
    if not a.no_resume:
        if ctx.executor.kind == "slurm":
            runner.pass_once(); _spawn_watcher(ctx.workdir, ctx.cfg.get("poll_seconds", 300)); print("resubmitted; watcher restarted")
        else:
            runner.loop(on_finish=_finish)
    return 0


def _resume(ctx, runner):
    if ctx.executor.kind == "slurm":
        runner.pass_once()
        if runner.all_done():
            ctx.state["overall"] = "done"; ctx.save(); _finish(ctx)
        else:
            _spawn_watcher(ctx.workdir, ctx.cfg.get("poll_seconds", 300)); print("continuing; watcher restarted")
    else:
        runner.loop(on_finish=_finish)


def _who(a):
    """Who decided: the web user (--by, ops_final 6-5: a web approval was logged under the server's OS account) and the OS account."""
    import getpass
    by = getattr(a, "by", None)
    return f"{by} (OS user {getpass.getuser()})" if by else getpass.getuser()


def cmd_approve(a):
    """Approve the DFT submission of the learning loop (the only point where a person decides)."""
    import getpass
    ctx, runner, system = _build(workdir=a.workdir)
    if "approve" not in runner.by_name:
        raise SystemExit("this run has no learning loop (loop.enabled: true)")
    if ctx.status_of("approve") != "waiting":
        raise SystemExit(f"nothing to approve: step 'approve' is '{ctx.status_of('approve')}'")
    req = ctx.workdir / "loop" / "APPROVAL_REQUEST.md"
    if req.exists() and not a.yes:
        print(req.read_text())
        if input("Submit these DFT calculations? [y/N] ").strip().lower() not in ("y", "yes"):
            print("not approved"); return 1
    _kill_watcher(ctx.workdir)
    who = _who(a)
    (ctx.workdir / "loop" / "APPROVED").write_text(f"approved by {who} at {now()}" + (f" - {a.note}" if a.note else "") + "\n")
    ctx.log(f"loop: DFT labelling approved by {who}")
    ctx.state.pop("overall", None); ctx.save()
    _resume(ctx, runner)
    return 0


def cmd_decline(a):
    """Decline the DFT submission: nothing is submitted, the loop ends, the report says 'not trusted'."""
    ctx, runner, system = _build(workdir=a.workdir)
    if ctx.status_of("approve") != "waiting":
        raise SystemExit(f"nothing to decline: step 'approve' is '{ctx.status_of('approve')}'")
    _kill_watcher(ctx.workdir)
    names = [s.name for s in runner.steps]
    runner.skip_steps(names[names.index("approve"):])
    for n in names[names.index("approve"):]:
        ctx.step_state(n)["note"] = "declined by user"
    who = _who(a)
    (ctx.workdir / "loop" / "DECLINED").write_text(f"declined by {who} at {now()}\n")
    ctx.log(f"loop: DFT labelling declined by {who} - loop stopped")
    ctx.save()
    _resume(ctx, runner)
    return 0


def cmd_enable_loop(a):
    """Switch the learning loop on for a finished run: the loop steps start from its analysis, nothing is recomputed."""
    from .config import _validate_loop
    w = Path(a.workdir).resolve()
    cfg = read_json(w / "config_used.json")
    if cfg is None:
        raise SystemExit(f"{w} has no config_used.json (not a bamprop run directory)")
    if (cfg.get("loop") or {}).get("enabled"):
        raise SystemExit("this run already has the learning loop")
    overall = (read_json(w / "state.json", {}) or {}).get("overall")
    if overall != "done":
        raise SystemExit(f"the run must have finished first (state: {overall})")
    raw = json.loads(a.loop) if a.loop else {}
    for k in ("iteration", "parent", "registry_file"):
        raw.pop(k, None)
    raw["enabled"] = True
    cfg["loop"] = raw
    if a.targets:
        cfg["targets"] = json.loads(a.targets)
    try:
        _validate_loop(cfg, cfg["system"])
    except ConfigError as e:
        raise SystemExit(f"loop settings: {e}")
    write_json(w / "config_used.json", cfg)                 # paths in it stay relative to the run folder
    ctx, runner, system = _build(workdir=w)
    _kill_watcher(ctx.workdir)
    ctx.state.pop("overall", None)
    ctx.log(f"loop: switched on after the run (triggers {cfg['loop']['triggers']}, approve {cfg['loop']['approve']})")
    ctx.save()
    if not a.no_resume:
        _resume(ctx, runner)
    return 0


def cmd_loop(a):
    """Show where the closed loop stands: decision, selection, pending approval, new model."""
    from .loop.dft import cost_text
    w = Path(a.workdir).resolve()
    d = read_json(w / "loop" / "decision.json")
    if d is None:
        print("no loop decision yet (loop.enabled: true and the run must reach the 'decide' step)"); return 0
    print(f"iteration {d['iteration']}  verdict: {d['verdict']}\n  {d['why']}")
    for name, e in d.get("errors", {}).items():
        t = f"target ±{e['target_pct']:g} %" if e.get("target_pct") is not None else "no target"
        print(f"  {name:10s} {e['calc']:.4g} vs {e['ref']:.4g}  ({e['err_pct']:+.1f} %, {t})")
    u = d.get("uncertainty", {})
    print(f"  uncertainty gate: {'active' if u.get('active') else 'inactive (no committee)'}"
          + (f", {u['uncertain_pct']:.1f} % uncertain (limit {u['limit_pct']} %)" if u.get("uncertain_pct") is not None else ""))
    for m in d.get("missing_assets", []):
        print(f"  missing: {m}")
    s = read_json(w / "loop" / "03_select" / "selection.json")
    if s:
        print(f"selection: {s['n_selected']} structures ({s['n_uncertain']} uncertain + {s['n_coverage']} coverage), {cost_text(s['cost'])} DFT, origin {s['by_origin']}")
    if (w / "loop" / "DECLINED").exists():
        print("labelling DECLINED by the user: loop stopped, result stays NOT TRUSTED")
    elif (w / "loop" / "APPROVAL_REQUEST.md").exists() and not (w / "loop" / "APPROVED").exists():
        print(f"PENDING APPROVAL -> bam-prop approve {w}   |   bam-prop decline {w}")
    r = read_json(w / "loop" / "rerun.json")
    if r:
        print(f"next iteration: {r['name']} with model {r['model']} ({'launched' if r['launched'] else 'start with: bam-prop run ' + r['config']})")
    return 0


def cmd_skip(a):
    ctx, runner, system = _build(workdir=a.workdir)
    if any(runner.by_name[n].kind == "approval" for n in a.steps if n in runner.by_name):
        raise SystemExit("an approval step cannot be skipped (that would submit the DFT jobs unapproved): use `bam-prop approve` or `bam-prop decline`")
    _kill_watcher(ctx.workdir)
    runner.skip_steps(a.steps)
    ctx.log(f"skip steps {a.steps}")
    if ctx.executor.kind == "slurm":
        runner.pass_once()
        if runner.all_done():
            ctx.state["overall"] = "done"; ctx.save(); _finish(ctx)
        else:
            _spawn_watcher(ctx.workdir, ctx.cfg.get("poll_seconds", 300)); print("continuing; watcher restarted")
    else:
        runner.loop(on_finish=_finish)
    return 0


def cmd_analyze(a):
    ctx, runner, system = _build(workdir=a.workdir)
    res = system.analyze(ctx)
    _finish(ctx)
    return 0


def cmd_report(a):
    from .report import render_html, render_markdown
    w = Path(a.workdir).resolve()
    if not (w / "results.json").exists():
        ctx, runner, system = _build(workdir=w)
        system.analyze(ctx)
    print(render_html(w)); print(render_markdown(w).read_text())
    return 0


def cmd_cancel(a):
    ctx, runner, system = _build(workdir=a.workdir)
    _kill_watcher(ctx.workdir)
    for name, s in ctx.state["steps"].items():
        if s.get("status") == "submitted" and ctx.executor.kind == "slurm":
            ctx.executor.cancel(s["jobid"]); s["status"] = "failed"; s["verify"] = {"pass": False, "checks": [{"name": "cancelled", "ok": False, "level": "fail", "detail": "cancelled by user"}]}
    ctx.state["overall"] = "cancelled"; ctx.save()
    if list((ctx.workdir / "loop" / "dft").glob("remote_spec_*.json")):      # VASP jobs on the remote computer (dft.vasp.remote)
        from .loop import remote_vasp as RV
        RV.cancel_run(ctx.workdir / "loop" / "dft")
    print("cancelled")
    return 0


def cmd_check(a):
    """Is this machine ready to run the config? Python env, BAM-torch, LAMMPS (ML-IAP + KOKKOS), model files, loop assets, DFT."""
    from .registry import lammps_backend
    cfg = load_config(a.config)
    site = load_site(cfg["site"]); model = _run_model(cfg)
    rows = []
    def add(ok, what, detail="", need=True):
        rows.append((bool(ok), need, what, str(detail)))
    def py(section):
        sec = dict(site.get(section) or {})
        lm = (site.get("lammps") or {}).get("mliap", {})
        return os.path.expanduser(sec.get("python", site.get("python", "python3"))), dict(sec.get("env") or lm.get("env") or {})
    def with_env(env):
        e = dict(os.environ)
        for k, v in env.items():
            e[k] = os.path.expandvars(str(v).replace("$PATH", e.get("PATH", "")).replace("$PYTHONPATH", e.get("PYTHONPATH", "")))
        return e
    def run_py(exe, env, code):
        e = with_env(env)
        try:
            r = subprocess.run([exe, "-c", code], capture_output=True, text=True, env=e, timeout=300)
            return r.returncode == 0, (r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or [""])[-1][:160]
        except Exception as ex:
            return False, f"{type(ex).__name__}: {ex}"
    exe, env = py("train")
    add(Path(exe).exists() or shutil.which(exe), "python interpreter", exe)
    ok, d = run_py(exe, env, "import torch, ase, yaml; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| ase', ase.__version__)")
    add(ok and "cuda True" in d, "torch + CUDA + ase", d)
    ok, d = run_py(exe, env, "import bam_torch, bam_torch.lammps.create_lammps_mliap as c, bam_torch.training as t; print(bam_torch.__file__)")
    add(ok, "BAM-torch importable (git clone -b BAM-LAMMPS https://github.com/myung-group/BAM-torch.git)", d)
    ok, d = run_py(exe, env, "import bamprop; print(bamprop.__file__)")
    add(ok, "bamprop installed in that python (pip install -e bam_prop)", d)
    if cfg["system"] == "polymer":
        ok, d = run_py(exe, env, "import rdkit; print('rdkit', rdkit.__version__)"); add(ok, "rdkit (polymer / quinone builders)", d)
    if model["backend"] == "mliap":
        lm = lammps_backend(site, "mliap")
        add(Path(lm["bin"]).exists(), "LAMMPS binary", lm["bin"])
        if Path(lm["bin"]).exists():
            # with the site's lammps.mliap env, as the jobs run it: without it lmp cannot even load libpython of the relocated
            # environment and the check reported 'missing ML-IAP' on a working install (WSL, wsl_thpark_install.log)
            try:
                r = subprocess.run([lm["bin"], "-h"], capture_output=True, text=True, env=with_env(dict(lm.get("env") or {})), timeout=120)
                out, err = r.stdout, (r.stderr.strip().splitlines() or [""])[-1][:160]
            except Exception as ex:
                out, err = "", f"{type(ex).__name__}: {ex}"
            ok = "ML-IAP" in out and "KOKKOS" in out
            add(ok, "LAMMPS built with ML-IAP and KOKKOS", "packages found" if ok else
                (f"`lmp -h` failed: {err}" if not out else "missing ML-IAP and/or KOKKOS in `lmp -h`"))
        ok, d = run_py(exe, dict(lm.get("env") or {}), "import lammps, lammps.mliap; print(lammps.__file__)")
        add(ok, "LAMMPS python module (PYTHONPATH of the lammps.mliap section)", d)
    add(Path(model["path"]).exists(), f"model file of '{model['name']}'", model["path"])
    if model.get("pkl"):
        add(Path(model["pkl"]).exists(), f"checkpoint (pkl) of '{model['name']}'", model["pkl"],
            need=bool(cfg.get("loop", {}).get("enabled") or model["backend"] == "ase"))
    if cfg.get("loop", {}).get("enabled"):
        from .loop.steps import missing_assets, committee
        miss = missing_assets(model)
        add(not miss, "closed loop: checkpoint + foundation + replay (+ target) registered", "; ".join(miss) or "complete")
        add(bool(committee(model)), "closed loop: committee for the uncertainty gate", "present" if committee(model) else "none - the gate stays inactive", need=False)
        from .loop import dft as DFT
        try:
            prot = DFT.load_protocol(cfg["loop"]["dft"]["protocol"] or model.get("dft_protocol"))
            vs = DFT.site_dft(site, prot["binary"], code=prot["code"])
            if prot["code"] == "pyscf":
                ok, d = run_py(vs["python"], dict(vs.get("env") or {}), "import gpu4pyscf, pyscf, cupy, ase; print('gpu4pyscf', gpu4pyscf.__version__, '| pyscf', pyscf.__version__)")
                add(ok, f"DFT labelling ({prot['name']}): gpu4pyscf in {vs['python']}", d, need=False)
            elif vs.get("remote"):                                   # VASP on another computer over SSH (dft.vasp.remote)
                from .loop import remote_vasp as RV
                r = RV.remote_cfg(vs, prot["binary"])
                for ok, what, d in RV.check_remote(r, prot["binary"], model["species"]):
                    add(ok, f"DFT labelling ({prot['name']}): {what}", d, need=False)
                add(prot["kpoints_confirmed"], f"DFT labelling ({prot['name']}): k-points confirmed",
                    str(prot["kpoints"]) if prot["kpoints_confirmed"] else f"not confirmed - bam-prop kconv {prot['name']} --site {cfg['site']} --write",
                    need=bool(cfg["loop"]["dft"]["require_confirmed_kpoints"]))
            else:
                DFT.potcar_text([s_ for s_ in model["species"]], vs)
                add(True, f"DFT labelling ({prot['name']}): site command + POTCARs for {model['species']}", vs.get(f"cmd_{prot['binary']}"))
                add(prot["kpoints_confirmed"], f"DFT labelling ({prot['name']}): k-points confirmed",
                    str(prot["kpoints"]) if prot["kpoints_confirmed"] else f"not confirmed - bam-prop kconv {prot['name']} --site {cfg['site']} --write",
                    need=bool(cfg["loop"]["dft"]["require_confirmed_kpoints"]))
        except Exception as ex:
            add(False, "DFT labelling on this site", str(ex)[:200], need=False)
    bad = 0
    for ok, need, what, detail in rows:
        mark = "OK  " if ok else ("FAIL" if need else "note")
        bad += (not ok and need)
        print(f"[{mark}] {what}" + (f"\n       {detail}" if detail else ""))
    print("ready" if not bad else f"{bad} problem(s): edit the `vars:` block of the site file ({cfg['site']}) or install what is missing")
    return 0 if not bad else 1


def _find_site(arg=None):
    """site.yaml of this installation: --site, else the first site.yaml above the current folder, else next to bam_prop/."""
    if arg:
        return Path(os.path.expanduser(arg))
    for q in [Path.cwd(), *Path.cwd().parents]:
        if (q / "site.yaml").exists():
            return q / "site.yaml"
    return Path(__file__).resolve().parents[2] / "site.yaml"


def cmd_check_dft(a):
    """bam-prop check-dft [--site site.yaml]: can the Al loop label on the remote VASP computer (dft.vasp.remote)?"""
    from .loop import remote_vasp as RV
    f = _find_site(a.site)
    if not f.exists():
        print(f"site.yaml not found: {f}  (pass it with --site)"); return 1
    site = load_site(str(f))
    vs = (site.get("dft") or {}).get("vasp") or {}
    print(f"site settings: {f}")
    if not vs.get("remote"):
        if vs:
            print("dft.vasp has no remote block: VASP runs on this computer (nothing remote to check)."); return 0
        print("dft.vasp.remote is missing. To use a remote VASP computer, uncomment and fill the dft: vasp: remote: example in site.yaml."); return 1
    try:
        r = RV.remote_cfg(vs, a.binary)
        from .loop.dft import load_protocol
        r["potcar_map"] = dict(load_protocol(a.protocol).get("potcar_map") or {}, **(r.get("potcar_map") or {}))
    except Exception as e:
        print(f"[FAIL] settings error: {e}"); return 1
    print(f"remote VASP computer: {RV.target(r)} (port {r['port']}), scheduler {r['scheduler']}"
          + (f", queue {r['job'].get('queue')}, {r['job'].get('cores')} cores, {RV._hms(r['job'])}" if r["scheduler"] != "none" else "")
          + f", max parallel jobs {r['max_parallel']}")
    bad = 0
    for ok, what, d in RV.check_remote(r, a.binary, a.species):
        bad += not ok
        print(f"[{'OK' if ok else 'FAIL'}] {what}" + (f"\n       {d}" if d else ""))
    print("remote VASP ready" if not bad else f"{bad} problem(s): fix the [FAIL] items above and run `bam-prop check-dft` again")
    return 0 if not bad else 1


def cmd_distill(a):
    """Distil a student of the run's (teacher) model on the structures the run visited, check it, register it.

    bam-prop distill <run workdir> [--name NAME] [--extra traj ...] [--n-extra N] [--max-frames N] [--nepoch N] [--register models.yaml]
    """
    import yaml
    from .loop.steps import job_script, _section
    from .loop import distill_set as DS, frames as FR
    from .loop.calc import is_zbased
    from .lammps import potential_block, header_block, lmp_command, write_data
    from .registry import monitored
    ctx, runner, system = _build(workdir=a.workdir)
    teacher = ctx.model
    if not teacher.get("pkl"):
        raise SystemExit(f"model '{teacher['name']}' has no `pkl:` checkpoint in the registry - nothing to distil from")
    name = a.name or f"{teacher.get('base_name', teacher['name'])}_student"
    out = Path(a.out).resolve() if a.out else (ctx.workdir / "distill")
    out.mkdir(parents=True, exist_ok=True)
    groups = system.loop_frames(ctx)
    frames, summary = DS.build(groups, extras=a.extra or [], n_extra=a.n_extra, max_frames=a.max_frames,
                               rattles=tuple(a.rattle), strains=tuple(a.strain), seed=a.seed)
    if not frames:
        raise SystemExit("no frames: the run has no snapshots (finish the property steps first)")
    FR.write_extxyz(out / "frames.extxyz", frames)
    print(f"frames: {len(frames)} -> {out / 'frames.extxyz'}  " + ", ".join(f"{k} {v}" for k, v in sorted(summary.items())))
    student = {"nepoch": a.nepoch, "nbatch": a.nbatch, "cutoff": a.cutoff, "str_lambda": a.str_lambda}
    for k in ("enr_lambda", "frc_lambda", "learning_rate"):
        if getattr(a, k, None) is not None:
            student[k] = getattr(a, k)
    for k in ("hidden_channels", "nlayers", "max_ell"):
        if getattr(a, k, None):
            student[k] = getattr(a, k)
    spec = dict(teacher=teacher["pkl"], frames=str(out / "frames.extxyz"), student_template=str(data_path("train", "student_template.json")),
                student=student, zbased_teacher=is_zbased(teacher), head_e_corr=teacher.get("head_e_corr"))
    write_json(out / "spec_distill.json", spec)
    py = _section(ctx.site, "train")["python"]
    body = [f"{py} -m bamprop.loop.train_run distill spec_distill.json > distill.log 2>&1 || exit 1"]
    pt = None
    if teacher["backend"] != "ase":
        # deployable LAMMPS file + the same LAMMPS-vs-python force check the loop's export step makes
        pt = out / f"{name}_mliap_oeq.pt"
        fr = frames[0].copy(); fr.calc = None; fr.rattle(0.05, seed=3)
        if not (fr.pbc.all() and fr.cell.volume > 0):
            fr.set_cell([30, 30, 30]); fr.center(); fr.set_pbc(True)
        write_data(fr, out / "sp.data", teacher["species"])
        from ase.io import write as awrite
        awrite(str(out / "sp.extxyz"), fr)
        m = dict(teacher, path=str(pt), backend="mliap")
        (out / "in.sp").write_text(f"{header_block(m)}\nread_data sp.data\n{potential_block(m)}\n"
                                   "dump d all custom 1 forces.dump id fx fy fz\ndump_modify d sort id format float %20.10f\nrun 0\n")
        write_json(out / "spec_lmpcheck.json", dict(frame="sp.extxyz", pkl="student.pkl", dump="forces.dump", out="lmpcheck.json", zbased=False))
        body += [f"{py} -m bam_torch.lammps.create_lammps_mliap --pkl student.pkl --backend oeq --output {pt} > export.log 2>&1 || exit 1",
                 f"{py} -m bamprop.mliap_e0 fix --pkl student.pkl --pt {pt} >> export.log 2>&1 || exit 1",   # E0 keys of older exporters
                 f"{lmp_command(ctx.site, m, 'in.sp', 'log.sp')} > out.sp 2>&1 || exit 1",
                 f"{py} -m bamprop.loop.train_run lmpcheck spec_lmpcheck.json > lmpcheck.log 2>&1"]
    script = out / "job.sh"
    script.write_text(job_script(ctx.site, _section(ctx.site, "train", with_lammps=pt is not None), f"bp_kd_{name}"[:40], out, "\n".join(body),
                                 a.walltime_h, ctx.executor.kind))
    os.chmod(script, 0o755)
    if a.no_run:
        print(f"written: {script} (not run)"); return 0
    jid = ctx.executor.submit(out, script)
    if ctx.executor.kind != "local":
        print(f"submitted {jid}; when it is done run again with --register-only to register the student"); return 0
    return _register_student(ctx, teacher, name, out, pt, a.register or ctx.cfg.get("models_file"))


def cmd_kconv(a):
    """Converge the k-points of a VASP label protocol on a small test cell and write the result into the protocol.

    bam-prop kconv <protocol> --site site.yaml [--out DIR] [--executor slurm|local] [--ladder 0.20 0.16 ...] [--sigma 0.2 ...]
                   [--cells 8.09 12.13] [--write]
    First call: writes the ladder (4 structures per rung: ref, xx -/+ strain, yz shear) and submits it. Later calls (same --out):
    analyse what has finished; when the ladder is converged and --write is given, the protocol gets kpoints.kspacing + confirmed.
    """
    from .loop import kconv as KC, dft as DFT
    from .loop.steps import job_script
    prot = DFT.load_protocol(a.protocol)
    if prot["code"] != "vasp":
        raise SystemExit(f"protocol {prot['name']} is code={prot['code']}: no k-points to converge")
    if prot["kpoints"].get("confirmed") == "training-set":
        raise SystemExit(f"protocol {prot['name']} copies the k-points of its training set (confirmed: training-set) - converging them would break label consistency")
    site = load_site(a.site)
    out = Path(a.out or f"kconv_{prot['name']}").resolve()
    tol = {"c_GPa": a.tol_c, "c44_GPa": a.tol_c44, "e_meV_atom": a.tol_e, "p_GPa": a.tol_p}
    structures = KC.test_structures(a.element, a.a, a.strain, lattice=a.lattice)
    test = dict(element=a.element, lattice=a.lattice, a=a.a, n_atoms=len(structures["ref"]), strain=a.strain, isym=2)
    man = read_json(out / "manifest.json")
    if man is None:
        rows = KC.plan(prot, structures, ladder=a.ladder, sigmas=a.sigma)
        problems = KC.write_inputs(out, prot, rows, structures, site=site)
        vs = DFT.site_dft(site, prot["binary"])
        sec = dict(python=site.get("python", "python3"), env=dict(vs.get("env", {})), modules=list(vs.get("modules", [])), slurm=dict(vs.get("slurm", {})))
        ex = make_executor(a.executor or ("slurm" if site["slurm"].get("partition") else "local"))
        if problems:
            print("WARNING " + "; ".join(problems))
            if ex.kind != "dry":
                shutil.rmtree(out)
                raise SystemExit(f"cannot run the ladder on site '{site['name']}' without POTCARs (fix dft.vasp.potcar_dir / potcar_files in {a.site})")
        jobs = []
        for c in range(a.n_jobs):
            body = "ulimit -s unlimited\n" + DFT.run_script(prot, vs, c, a.n_jobs).replace("[label]", "[kconv]")
            script = out / f"job_kconv_{c + 1}.sh"
            script.write_text(job_script(site, sec, f"bp_kconv{c + 1}_{prot['name']}"[:40], out, body, a.walltime_h, ex.kind))
            os.chmod(script, 0o755)
            jobs.append(str(ex.submit(out, script)))
        write_json(out / "jobs.json", dict(jobs=jobs, executor=ex.kind, submitted=now()))
        print(f"kconv ladder for {prot['name']}: {len(rows)} single points in {out}\n  rungs: " +
              ", ".join(f"{r['kspacing']:.3f}->{'x'.join(map(str, r['mesh']))}" for r in rows if r["structure"] == "ref" and r["sigma"] == rows[0]["sigma"]) +
              f"\n  submitted {len(jobs)} job(s) ({ex.kind}): {' '.join(jobs)}\n  run the same command again when they are done (add --write to update the protocol)")
        return 0
    rep = KC.analyze(out, strain=a.strain, tol=tol, extra_roots=a.also or [])
    write_json(out / "kconv_report.json", rep)
    print(KC.text_report(rep))
    # the protocol's own SIGMA decides unless --use-sigma picks another converged ladder (then the protocol's SIGMA is updated too)
    sigma = a.use_sigma if a.use_sigma is not None else KC._protocol_sigma(prot)
    sig = f"{sigma:g}"
    v = rep["by_sigma"].get(sig)
    if v is None or v["status"] != "converged":
        n_done = sum(DFT.n_finished(d) for d in [out] + [Path(x) for x in (a.also or [])])
        conv = [s_ for s_, vv in rep["by_sigma"].items() if vv["status"] == "converged"]
        print(f"\nnot confirmed yet for SIGMA {sig} ({n_done} single points finished)" + ("" if rep["pending_rungs"] else
              f"\n  -> extend the ladder: bam-prop kconv {prot['name']} --site {a.site} --out {out}_dense --ladder <denser spacings> (then --also {out}_dense)")
              + (f"\n  converged at SIGMA {', '.join(conv)}: re-run with --use-sigma <value> to adopt one (SIGMA is written into the protocol too)" if conv else ""))
        return 1
    try:
        KC.plot(rep, out / "kconv.png", chosen_sigma=sigma, chosen_kspacing=v["kspacing"]); print(f"figure: {out / 'kconv.png'}")
    except Exception as ex:
        print(f"(no figure: {ex})")
    ks, meshes = KC.stable_kspacing(v["kspacing"], a.cells, strain_grid=a.strain_grid) if a.cells else (v["kspacing"], {})
    print(f"\nconverged k-spacing {v['kspacing']:.3f} 1/A" + (f" -> {ks:.4f} so that cells {a.cells} A keep one mesh over +-{a.strain_grid:.0%}: {meshes}" if a.cells else ""))
    for w in v.get("warnings", []):
        print(f"WARNING {w}")
    if a.write:
        p = KC.write_back(a.write if isinstance(a.write, str) else data_path("dft", f"{prot['name']}.yaml"), ks, rep,
                          production=dict(cells_A=a.cells, strain_grid=a.strain_grid, meshes=meshes), test=test,
                          sigma=a.use_sigma if a.use_sigma is not None and abs(a.use_sigma - KC._protocol_sigma(prot)) > 1e-9 else None)
        print(f"protocol updated: {p} (kpoints.kspacing {ks:.4f}, SIGMA {sig}, confirmed: true)")
    else:
        print("add --write to record it in the protocol")
    return 0


def _register_student(ctx, teacher, name, out, pt, models_file):
    import yaml
    from .loop.calc import is_zbased
    ev = read_json(out / "distill_eval.json")
    if ev is None or not (out / "student.pkl").exists():
        raise SystemExit(f"distillation did not finish: see {out / 'distill.log'}")
    lc = read_json(out / "lmpcheck.json") if pt else None
    res = read_json(out / "resources.json", {}) or {}
    print(f"student vs teacher on {ev['n_valid']} held-out frames: force MAE {ev['force_mae_eV_A']:.4f} eV/A ({100 * ev['force_rel_err']:.1f} % of mean |F|), "
          f"energy MAE {ev['energy_mae_meV_atom']:.2f} meV/atom; params {ev['student_params']:,} vs teacher {ev['teacher_params']:,}; "
          f"labelling {ev['label_s']:.0f} s, training {ev['train_s'] / 60:.1f} min ({ev['nepoch']} epochs)"
          + (f"; GPU peak {res['gpu_peak_MiB'] / 1024:.1f} GB" if res.get("gpu_peak_MiB") else ""))
    if lc:
        print(f"LAMMPS vs python forces: rms mismatch {100 * lc['rel_rms_mismatch']:.2f} %, max |dF| {lc['max_abs_dF_eV_A']:.1e} eV/A")
    entry = dict(system=teacher["system"], description=f"Distilled student of {teacher['name']} (RACE {ev.get('cutoff', 5.0)} A cutoff, "
                 f"{ev['student_params']:,} parameters) on the structures of run '{ctx.cfg['name']}' + extras; distilled {now()}",
                 path=str(pt) if pt else str(out / "student.pkl"), pkl=str(out / "student.pkl"), backend=teacher["backend"] if teacher["backend"] == "ase" else "mliap",
                 species=list(teacher["species"]), applicability=f"[student of {teacher['name']}: same range, distilled on run '{ctx.cfg['name']}'] " + str(teacher.get("applicability", "")),
                 bias=[f"[inherited from {teacher['name']}] {b}" for b in teacher.get("bias", [])]
                      + [f"student fit error vs teacher: force MAE {ev['force_mae_eV_A']:.3f} eV/A ({100 * ev['force_rel_err']:.1f} % of mean |F|), "
                         f"energy MAE {ev['energy_mae_meV_atom']:.1f} meV/atom on {ev['n_valid']} held-out frames ({out / 'distill_eval.json'})"],
                 teacher=teacher["name"], student=True, export_args="--backend oeq", zbased=False,
                 train=dict(target=dict(train=str(out / "distill_train.traj"), valid=str(out / "distill_valid.traj")),
                            hyper=dict(learning_rate=0.0005, nepoch=300, nbatch=4, huber_delta=0.01, enr_lambda=10, frc_lambda=1, str_lambda=10)),
                 # committee of the uncertainty gate: the student is judged against its teacher (and vice versa, below)
                 uq=dict(members=[dict(path=str(Path(os.path.expanduser(str(teacher["pkl"]))).resolve()), zbased=bool(teacher.get("zbased") or is_zbased(teacher)))]
                         if teacher.get("pkl") else [], force_mae_ref_eV_A=float(ev["force_mae_eV_A"])),
                 provenance=dict(run=str(ctx.workdir), distill_eval={k: ev[k] for k in ("n_train", "n_valid", "label_s", "train_s", "nepoch")},
                                 resources=res, lmpcheck=lc, created=now()))
    for k in ("dft_protocol", "known_species", "trained_species", "reference", "head_e_corr"):
        if k in teacher and teacher[k] is not None:
            entry[k] = teacher[k]
    if teacher["backend"] == "ase":
        entry["head_e_corr"] = None                 # single-head student: its own energy reference
    if not models_file:
        print(yaml.safe_dump({"models": {name: entry}}, sort_keys=False, allow_unicode=True)); return 0
    from .registry import relative_paths
    mf = Path(models_file)
    cur = yaml.safe_load(mf.read_text()) if mf.exists() else {}
    cur = cur or {}
    old_pkl = ((cur.get("models") or {}).get(name) or {}).get("pkl")
    cur.setdefault("models", {})[name] = relative_paths(entry, mf)      # copy-able installation: paths relative to the yaml
    t = (cur.get("models") or {}).get(teacher["name"])
    if t is not None:                                                     # the teacher's committee now holds THIS student
        new_pkl = cur["models"][name]["pkl"]
        mem = [m_ for m_ in ((t.get("uq") or {}).get("members") or []) if (m_.get("path") if isinstance(m_, dict) else m_) not in (old_pkl, new_pkl)]
        t.setdefault("uq", {})["members"] = mem + [dict(path=new_pkl)]
        t["uq"].setdefault("force_mae_ref_eV_A", float(ev["force_mae_eV_A"]))
    mf.write_text(yaml.safe_dump(cur, sort_keys=False, allow_unicode=True))
    print(f"registered '{name}' in {mf}")
    return 0


def cmd_distill_register(a):
    ctx, runner, system = _build(workdir=a.workdir)
    out = Path(a.out).resolve() if a.out else (ctx.workdir / "distill")
    name = a.name or f"{ctx.model.get('base_name', ctx.model['name'])}_student"
    pt = out / f"{name}_mliap_oeq.pt"
    return _register_student(ctx, ctx.model, name, out, pt if pt.exists() else None, a.register or ctx.cfg.get("models_file"))


def cmd_models(a):
    models = load_models(a.models_file)
    for name, m in sorted(models.items()):
        print(f"{name:14s} [{m.get('system','?'):8s}] {m.get('backend','pair_bam'):8s} species={','.join(m.get('species', []))}  {m.get('description','')}")
        if a.verbose:
            print(f"{'':14s} path: {m.get('path')}")
            for b in m.get("bias", []):
                print(f"{'':14s} bias: {b}")
    return 0


def cmd_validate(a):
    try:
        cfg = load_config(a.config)
        model = _run_model(cfg, warn=False)
        site = load_site(cfg["site"])
        system = get_system(cfg["system"])(cfg, model)
        steps = system.steps()
    except (ConfigError, RegistryError) as e:
        print("INVALID:", e); return 1
    print(f"OK: {cfg['name']} ({cfg['system']}, model {model['name']}, site {site['name']}, executor {cfg['executor']})")
    real = (cfg.get("structure") or {}).get("realized")
    if real:
        from .config import suggest_supercell
        n = 4 * int(__import__("numpy").prod(cfg["structure"]["supercell"]))
        print(f"composition ({n}-atom cell): " + ", ".join(f"{el} {v['n']} atoms = {v['real_pct']:.2f} % (asked {v['target_pct']:g} %)" for el, v in real.items()))
        off = [el for el, v in real.items() if abs(v["real_pct"] - v["target_pct"]) > 0.1 * v["target_pct"]]
        if off:
            print(f"WARNING {', '.join(off)}: the cell is too small for that fraction (off by more than 10 %); "
                  f"supercell {suggest_supercell(cfg['structure']['substitute'])} gets within 5 %")
    if model.get("untrained_elements"):
        L = cfg.get("loop") or {}
        from .elements import warning_text
        print("WARNING " + warning_text(model).rsplit(". With loop", 1)[0] + "\n  -> " +
              ("the closed loop will ask for DFT labels containing them" if L.get("enabled") and "novelty" in L.get("triggers", []) else
               "enable the closed loop (loop.enabled, novelty trigger) to learn them"))
    print("steps: " + " -> ".join(s.name for s in steps))
    if a.show:
        print(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, indent=1, ensure_ascii=False))
    return 0


def cmd_example(a):
    print(example_text(a.system))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="bam-prop", description="BAM-torch MLP property pipelines (aluminum elastic constants, polymer density & properties, quinone CO2 binding)")
    sp = p.add_subparsers(dest="cmd", required=True)
    kd = sp.add_parser("distill", help="distil a student of the run's model on the structures the run visited, check it, register it")
    kd.add_argument("workdir"); kd.add_argument("--name"); kd.add_argument("--out"); kd.add_argument("--extra", nargs="*", help="traj/extxyz files to add a subset of")
    kd.add_argument("--n-extra", type=int, default=600); kd.add_argument("--max-frames", type=int, default=3000)
    kd.add_argument("--rattle", nargs="*", type=float, default=[0.02, 0.05]); kd.add_argument("--strain", nargs="*", type=float, default=[0.02])
    kd.add_argument("--nepoch", type=int, default=300, help="safety cap; the training stops 3 epochs after the last new low of the validation loss"); kd.add_argument("--nbatch", type=int, default=4); kd.add_argument("--cutoff", type=float, default=5.0)
    kd.add_argument("--str-lambda", dest="str_lambda", type=float, default=10.0,
                    help="weight of the teacher-stress term (periodic frames only). Elastic constants come from the stress: a student distilled on "
                         "energies and forces alone (0) reproduced the teacher's forces to 0.02 eV/A but its C11 came out 16 %% lower (2026-10-01)")
    kd.add_argument("--hidden-channels", dest="hidden_channels"); kd.add_argument("--nlayers", type=int); kd.add_argument("--max-ell", dest="max_ell", type=int)
    kd.add_argument("--enr-lambda", dest="enr_lambda", type=float, help="energy loss weight (template 1; binding energies need ~10)")
    kd.add_argument("--frc-lambda", dest="frc_lambda", type=float, help="force loss weight (template 10)"); kd.add_argument("--lr", dest="learning_rate", type=float)
    kd.add_argument("--walltime-h", dest="walltime_h", type=float, default=24); kd.add_argument("--seed", type=int, default=0)
    kd.add_argument("--register", help="models.yaml to add the student to (default: the run's models_file)"); kd.add_argument("--no-run", action="store_true")
    kd.set_defaults(f=cmd_distill)
    kr = sp.add_parser("distill-register", help="register a finished distillation (slurm sites)"); kr.add_argument("workdir"); kr.add_argument("--name"); kr.add_argument("--out"); kr.add_argument("--register")
    kr.set_defaults(f=cmd_distill_register)
    kc = sp.add_parser("kconv", help="converge the k-points of a VASP label protocol (E / pressure / C11 / C12 / C44 on a small test cell) and confirm it")
    kc.add_argument("protocol", help="name under bamprop/data/dft or a path"); kc.add_argument("--site", required=True, help="site YAML with a dft.vasp section")
    kc.add_argument("--out", help="ladder directory (default ./kconv_<protocol>)"); kc.add_argument("--executor", choices=["slurm", "local", "dry"])
    kc.add_argument("--element", default="Al"); kc.add_argument("--lattice", default="fcc"); kc.add_argument("--a", type=float, default=4.044, help="lattice constant of the test cell (A)")
    kc.add_argument("--strain", type=float, default=0.01, help="finite-difference strain (and engineering shear) for C11 / C12 / C44")
    kc.add_argument("--ladder", nargs="*", type=float, help="k-spacings (1/A), default 0.20 ... 0.05"); kc.add_argument("--sigma", nargs="*", type=float, help="SIGMA values (default: the protocol's)")
    kc.add_argument("--n-jobs", dest="n_jobs", type=int, default=3); kc.add_argument("--walltime-h", dest="walltime_h", type=float, default=12)
    kc.add_argument("--tol-c", dest="tol_c", type=float, default=5.0, help="C11 / C12 tolerance vs the densest rung (GPa; 5 = half of the 10 %% Cij target at 1 %% strain)")
    kc.add_argument("--tol-c44", dest="tol_c44", type=float, default=5.0); kc.add_argument("--tol-e", dest="tol_e", type=float, default=1.0, help="meV/atom")
    kc.add_argument("--tol-p", dest="tol_p", type=float, default=0.05, help="GPa (pressure of the reference cell)")
    kc.add_argument("--cells", nargs="*", type=float, help="production cell lengths (A) that must keep one mesh over the strain grid, e.g. 8.09 12.13")
    kc.add_argument("--strain-grid", dest="strain_grid", type=float, default=0.03)
    kc.add_argument("--also", nargs="*", help="other ladder directories of the same protocol to merge (denser rungs, other SIGMA values)")
    kc.add_argument("--use-sigma", dest="use_sigma", type=float, help="judge / adopt the ladder of this SIGMA instead of the protocol's (written into the protocol with --write)")
    kc.add_argument("--write", nargs="?", const=True, help="write kspacing + confirmed into the protocol YAML (optionally a path)")
    kc.set_defaults(f=cmd_kconv)
    r = sp.add_parser("run", help="start a run from a YAML config"); r.add_argument("config")
    r.add_argument("--dry-run", action="store_true", help="render inputs/job scripts only"); r.add_argument("--local", action="store_true", help="run jobs in the foreground (no SLURM)")
    r.add_argument("--auto-approve", dest="auto_approve", action="store_true", help="closed loop: approve the DFT labelling automatically (= loop.approve: auto; budget loop.approve_max_gpu_hours; remote VASP: loop.approve_max_cpu_hours)")
    r.add_argument("--foreground", action="store_true", help="keep polling in this terminal instead of a background watcher"); r.set_defaults(f=cmd_run)
    w = sp.add_parser("watch", help="(re)start the watcher for a run directory"); w.add_argument("workdir"); w.add_argument("--poll", type=int, default=300); w.add_argument("--once", action="store_true"); w.set_defaults(f=cmd_watch)
    s = sp.add_parser("status", help="show step/gate status"); s.add_argument("workdir"); s.set_defaults(f=cmd_status)
    t = sp.add_parser("retry", help="reset failed steps and resubmit"); t.add_argument("workdir"); t.add_argument("steps", nargs="*"); t.set_defaults(f=cmd_retry)
    rs = sp.add_parser("reset", help="re-run given steps (and their dependents) even if done"); rs.add_argument("workdir"); rs.add_argument("steps", nargs="+")
    rs.add_argument("--clean", action="store_true", help="delete the step directories first"); rs.add_argument("--no-resume", action="store_true"); rs.set_defaults(f=cmd_reset)
    sk = sp.add_parser("skip", help="mark failed optional steps as skipped and continue"); sk.add_argument("workdir"); sk.add_argument("steps", nargs="+"); sk.set_defaults(f=cmd_skip)
    an = sp.add_parser("analyze", help="re-run analysis + report on finished outputs"); an.add_argument("workdir"); an.set_defaults(f=cmd_analyze)
    rp = sp.add_parser("report", help="regenerate report.html / summary.md"); rp.add_argument("workdir"); rp.set_defaults(f=cmd_report)
    ap = sp.add_parser("approve", help="approve the DFT labelling requested by the learning loop"); ap.add_argument("workdir")
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask again"); ap.add_argument("--note", default="")
    ap.add_argument("--by", help="name of the person who approved (the web passes its user)"); ap.set_defaults(f=cmd_approve)
    dc = sp.add_parser("decline", help="decline the DFT labelling: stop the loop, keep the current result"); dc.add_argument("workdir")
    dc.add_argument("--by", help="name of the person who declined"); dc.set_defaults(f=cmd_decline)
    el = sp.add_parser("enable-loop", help="switch the learning loop on for a finished run (continues from its results)"); el.add_argument("workdir")
    el.add_argument("--loop", help='loop settings as JSON, e.g. \'{"triggers": ["novelty"], "approve": "manual"}\''); el.add_argument("--targets", help='accuracy targets as JSON, e.g. \'{"E_adiab": 10}\'')
    el.add_argument("--no-resume", action="store_true", help="only switch it on; continue later with `bam-prop watch`"); el.set_defaults(f=cmd_enable_loop)
    lp = sp.add_parser("loop", help="show the closed-loop state (decision, selection, approval, next model)"); lp.add_argument("workdir"); lp.set_defaults(f=cmd_loop)
    c = sp.add_parser("cancel", help="cancel running jobs and the watcher"); c.add_argument("workdir"); c.set_defaults(f=cmd_cancel)
    m = sp.add_parser("models", help="list registered models"); m.add_argument("--models-file"); m.add_argument("-v", "--verbose", action="store_true"); m.set_defaults(f=cmd_models)
    v = sp.add_parser("validate", help="check a config without running"); v.add_argument("config"); v.add_argument("--show", action="store_true"); v.set_defaults(f=cmd_validate)
    cd = sp.add_parser("check-dft", help="check the remote VASP computer of site.yaml (dft.vasp.remote): ssh, queue commands, VASP, POTCARs, work folder")
    cd.add_argument("--site", help="site file (default: site.yaml of this installation)"); cd.add_argument("--binary", default="std", choices=["std", "gam"])
    cd.add_argument("--species", nargs="+", default=["Al", "Mg", "Si"]); cd.add_argument("--protocol", default="al_pbe", help="DFT protocol (POTCAR flavours)")
    cd.set_defaults(f=cmd_check_dft)
    ck = sp.add_parser("check", help="check that this machine can run a config (python, BAM-torch, LAMMPS, model files, loop assets)"); ck.add_argument("config"); ck.set_defaults(f=cmd_check)
    e = sp.add_parser("example", help="print an example config"); e.add_argument("system", choices=["aluminum", "polymer", "quinone", "electrolyte"]); e.set_defaults(f=cmd_example)
    a = p.parse_args(argv)
    try:
        return a.f(a)
    except (ConfigError, RegistryError) as err:
        print("error:", err, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
