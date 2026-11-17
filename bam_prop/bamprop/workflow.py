"""Generic step/state machine: submit -> wait -> verify (gate) -> next; resumable via state.json."""
import time, traceback, os, sys
from pathlib import Path
from .util import read_json, write_json, now
from .executor import make_executor

PENDING, SUBMITTED, DONE, FAILED, DRY, SKIPPED = "pending", "submitted", "done", "failed", "dry", "skipped"
WAITING = "waiting"            # approval step: waits for `bam-prop approve <workdir>`
SATISFIED = (DONE, DRY, SKIPPED)


class Step:
    """One unit of work. kind='job' (renders a script and submits), 'python' (runs in the watcher) or
    'approval' (writes a request, then waits until a person approves it)."""

    def __init__(self, name, deps=(), kind="job", walltime_h=24, description="", dirname=None):
        self.name, self.deps, self.kind = name, list(deps), kind
        self.walltime_h, self.description = walltime_h, description
        self.dirname = dirname

    # --- to implement per step ---
    def prepare(self, ctx):
        """Write inputs; return path of the job script (kind=job) or None."""
        raise NotImplementedError

    def run(self, ctx):
        """kind=python only: do the work synchronously. Return dict (stored in state)."""
        return {}

    def already_done(self, ctx):
        """Return True if outputs already exist (resume support)."""
        return False

    def request(self, ctx):
        """kind=approval only: write whatever the person needs to read before approving."""

    def approved(self, ctx):
        """kind=approval only: True once the person approved."""
        return True

    def verify(self, ctx):
        """Return dict(pass=bool, checks=[{name, ok, level:'fail'|'warn'|'info', detail}])."""
        return {"pass": True, "checks": []}


def read_resources(st):
    """resources.json written by bamprop.resmon next to the job script (None for python steps / dry runs)."""
    sc = st.get("script")
    if not sc:
        return None
    return read_json(Path(sc).parent / "resources.json")


def resource_note(r):
    if not r:
        return ""
    parts = [f"{r.get('wall_s', 0) / 60:.1f} min"]
    if r.get("gpu_peak_MiB") is not None:
        parts.append(f"GPU peak {r['gpu_peak_MiB'] / 1024:.1f} GB")
    if r.get("host_peak_rss_MB"):
        parts.append(f"host RSS {r['host_peak_rss_MB'] / 1024:.1f} GB")
    if r.get("ms_per_step"):
        parts.append(f"LAMMPS {r['ms_per_step']:.1f} ms/step ({r['atoms']} atoms, {r['us_per_atom_step']:.2f} us/atom/step)")
    return "\n    - resources: " + ", ".join(parts)


def check(name, ok, detail="", level="fail"):
    return {"name": name, "ok": bool(ok), "level": level if not ok else "info", "detail": str(detail)}


def gate(checks):
    fails = [c for c in checks if not c["ok"] and c["level"] == "fail"]
    return {"pass": not fails, "checks": checks}


class Context:
    def __init__(self, cfg, model, site, workdir, executor):
        self.cfg, self.model, self.site, self.workdir, self.executor = cfg, model, site, Path(workdir), executor
        self.state_path = self.workdir / "state.json"
        self.state = read_json(self.state_path, {"steps": {}, "log": []})
        self.dry = executor.kind == "dry"

    def save(self):
        write_json(self.state_path, self.state)

    def log(self, msg):
        line = f"{now()} {msg}"
        self.state.setdefault("log", []).append(line)
        with open(self.workdir / "bamprop.log", "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def step_state(self, name):
        return self.state["steps"].setdefault(name, {"status": PENDING})

    def status_of(self, name):
        return self.state["steps"].get(name, {}).get("status", PENDING)

    def result_of(self, name):
        return self.state["steps"].get(name, {}).get("result", {})

    def subdir(self, *parts):
        d = self.workdir.joinpath(*parts)
        d.mkdir(parents=True, exist_ok=True)
        return d


class Runner:
    def __init__(self, ctx, steps, max_concurrent=4):
        self.ctx, self.steps = ctx, steps
        self.by_name = {s.name: s for s in steps}
        self.max_concurrent = max_concurrent
        for s in steps:
            for d in s.deps:
                if d not in self.by_name:
                    raise ValueError(f"step {s.name} depends on unknown step {d}")

    # ---------------- single pass ----------------
    def pass_once(self):
        ctx = self.ctx
        ex = ctx.executor
        changed = False
        # 1) check submitted jobs
        for s in self.steps:
            st = ctx.step_state(s.name)
            if st["status"] != SUBMITTED:
                continue
            if ex.is_active(st["jobid"]):
                continue
            final = ex.final_state(st["jobid"])
            st["slurm_state"] = final
            st["finished_at"] = now()
            try:
                v = s.verify(ctx)
            except Exception as e:
                v = gate([check("verify-exception", False, traceback.format_exc()[-800:])])
            if final not in ("COMPLETED", "UNKNOWN"):
                v["checks"].insert(0, check("scheduler-state", False, f"job ended with state {final}"))
                v["pass"] = False
            st["verify"] = v
            st["status"] = DONE if v["pass"] else FAILED
            st["resources"] = read_resources(st)
            ctx.log(f"step {s.name}: job {st['jobid']} finished ({final}) -> {'PASS' if v['pass'] else 'FAIL'}"
                    + resource_note(st["resources"])
                    + "".join(f"\n    - {c['name']}: {'ok' if c['ok'] else c['level'].upper()} {c['detail']}" for c in v['checks']))
            changed = True
        ctx.save()
        # 2) submit ready steps
        if any(ctx.status_of(s.name) == FAILED for s in self.steps):
            return changed
        active = sum(1 for s in self.steps if ctx.status_of(s.name) == SUBMITTED)
        for s in self.steps:
            st = ctx.step_state(s.name)
            if st["status"] not in (PENDING, WAITING):
                continue
            if not all(ctx.status_of(d) in SATISFIED for d in s.deps):
                continue
            if s.kind == "job" and active >= self.max_concurrent:
                continue
            try:
                if s.kind == "approval":
                    changed |= self._approval(s, st)
                    continue
                if not ctx.dry and s.already_done(ctx):
                    v = s.verify(ctx)
                    st.update(status=DONE if v["pass"] else FAILED, verify=v, jobid=st.get("jobid", "resumed"),
                              finished_at=now(), note="outputs already present (resumed)")
                    ctx.log(f"step {s.name}: outputs already present -> {'PASS' if v['pass'] else 'FAIL'}")
                    changed = True
                    continue
                if s.kind == "python":
                    if ctx.dry:
                        st.update(status=DRY)
                        ctx.log(f"step {s.name}: [dry] python step skipped")
                        continue
                    st.update(status=SUBMITTED, jobid="inline", submitted_at=now())
                    ctx.save()
                    res = s.run(ctx)
                    v = s.verify(ctx)
                    st.update(status=DONE if v["pass"] else FAILED, result=res, verify=v, finished_at=now())
                    ctx.log(f"step {s.name}: python step -> {'PASS' if v['pass'] else 'FAIL'}"
                            + "".join(f"\n    - {c['name']}: {'ok' if c['ok'] else c['level'].upper()} {c['detail']}" for c in v['checks']))
                    changed = True
                    continue
                script = s.prepare(ctx)
                jid = ex.submit(script.parent, script)
                st.update(status=DRY if ctx.dry else SUBMITTED, jobid=jid, submitted_at=now(), script=str(script))
                ctx.log(f"step {s.name}: submitted job {jid} ({script.parent})")
                active += 1
                changed = True
            except Exception as e:
                st.update(status=FAILED, verify=gate([check("prepare/submit", False, traceback.format_exc()[-1500:])]))
                ctx.log(f"step {s.name}: FAILED during prepare/submit: {e}")
                changed = True
            ctx.save()
        ctx.save()
        return changed

    def _approval(self, s, st):
        """Approval step: write the request once, then stay 'waiting' until the person approves."""
        ctx = self.ctx
        if ctx.dry:
            st.update(status=DRY)
            ctx.log(f"step {s.name}: [dry] approval step skipped")
            return True
        if st["status"] == PENDING:
            s.request(ctx)
            st.update(status=WAITING, requested_at=now())
            ctx.save()
            if hasattr(s, "auto_approve") and s.auto_approve(ctx):      # loop.approve: auto (within budget, runnable here)
                st["auto_approved"] = True
            else:
                ctx.log(f"step {s.name}: WAITING for approval -> `bam-prop approve {ctx.workdir}`")
            ctx.save()
        if not s.approved(ctx):
            return False
        v = s.verify(ctx)
        st.update(status=DONE if v["pass"] else FAILED, verify=v, jobid="approved", finished_at=now())
        ctx.log(f"step {s.name}: approved -> {'PASS' if v['pass'] else 'FAIL'}")
        ctx.save()
        return True

    def waiting(self):
        """True when the only thing left to do is wait for a person (no job running, nothing else ready)."""
        ctx = self.ctx
        if not any(ctx.status_of(s.name) == WAITING for s in self.steps):
            return False
        if any(ctx.status_of(s.name) == SUBMITTED for s in self.steps):
            return False
        return not any(ctx.status_of(s.name) == PENDING and all(ctx.status_of(d) in SATISFIED for d in s.deps)
                       for s in self.steps)

    def run_step(self, name):
        """Run exactly one step synchronously (local/dry executors): prepare -> run -> verify."""
        ctx = self.ctx
        s = self.by_name[name]
        st = ctx.step_state(name)
        if not all(ctx.status_of(d) in SATISFIED for d in s.deps):
            raise RuntimeError(f"{name}: dependencies not satisfied: {s.deps}")
        if s.kind == "approval":
            if st.get("status") not in (PENDING, WAITING):
                st.clear(); st["status"] = PENDING
            self._approval(s, st)
            return st["status"]
        st.clear(); st["status"] = SUBMITTED; st["submitted_at"] = now()
        ctx.save()
        try:
            if s.kind == "python":
                res = s.run(ctx)
                st["result"] = res; st["jobid"] = "inline"
            else:
                script = s.prepare(ctx)
                st["script"] = str(script)
                st["jobid"] = ctx.executor.submit(script.parent, script)
                st["slurm_state"] = ctx.executor.final_state(st["jobid"])
            v = s.verify(ctx)
            if st.get("slurm_state") not in (None, "COMPLETED", "UNKNOWN"):
                v["checks"].insert(0, check("exit-status", False, f"job ended with {st['slurm_state']}")); v["pass"] = False
        except Exception:
            v = gate([check("exception", False, traceback.format_exc()[-1500:])])
        st["verify"] = v; st["finished_at"] = now()
        st["resources"] = read_resources(st)
        st["status"] = DONE if v["pass"] else FAILED
        ctx.log(f"step {name}: {'PASS' if v['pass'] else 'FAIL'}" + "".join(f"\n    - {c['name']}: {'ok' if c['ok'] else c['level'].upper()} {c['detail']}" for c in v["checks"]))
        ctx.save()
        return st["status"]

    def all_done(self):
        return all(self.ctx.status_of(s.name) in SATISFIED for s in self.steps)

    def any_failed(self):
        return any(self.ctx.status_of(s.name) == FAILED for s in self.steps)

    def loop(self, poll=300, on_finish=None):
        ctx = self.ctx
        while True:
            self.pass_once()
            if self.any_failed():
                ctx.state["overall"] = "failed"
                ctx.save()
                ctx.log("workflow STOPPED: a step failed its gate. Inspect state.json, fix, then `bam-prop retry <workdir>`.")
                return False
            if self.all_done():
                ctx.state["overall"] = "done" if not ctx.dry else "dry"
                ctx.save()
                if on_finish and not ctx.dry:
                    on_finish(ctx)
                return True
            if self.waiting():
                ctx.state["overall"] = "waiting_approval"
                ctx.save()
                ctx.log(f"workflow PAUSED: waiting for approval. Read loop/APPROVAL_REQUEST.md, then `bam-prop approve {ctx.workdir}`.")
                if on_finish:
                    on_finish(ctx)
                return True
            if ctx.dry:
                # nothing will ever finish in dry mode; keep rendering what can be rendered
                if not self.pass_once():
                    ctx.state["overall"] = "dry"
                    ctx.save()
                    return True
                continue
            if ctx.executor.kind == "local":
                continue
            time.sleep(poll)

    def dependents(self, name):
        out = set()
        changed = True
        while changed:
            changed = False
            for s in self.steps:
                if s.name not in out and (name in s.deps or any(d in out for d in s.deps)):
                    out.add(s.name); changed = True
        return out

    def reset_steps(self, names, clean=False):
        """Mark steps (and everything depending on them) pending; optionally delete their directories."""
        import shutil
        todo = set(names)
        for n in list(names):
            todo |= self.dependents(n)
        for s in self.steps:
            if s.name in todo:
                st = self.ctx.step_state(s.name)
                if st.get("status") == SUBMITTED and self.ctx.executor.kind == "slurm":
                    self.ctx.executor.cancel(st.get("jobid"))
                if clean and s.dirname and (self.ctx.workdir / s.dirname).exists() and s.kind == "job":
                    shutil.rmtree(self.ctx.workdir / s.dirname)
                if hasattr(s, "clear"):
                    s.clear(self.ctx)                 # e.g. the approval step drops its APPROVED marker: new structures, new decision
                st.clear(); st["status"] = PENDING
        self.ctx.state.pop("overall", None)
        self.ctx.save()
        return sorted(todo)

    def skip_steps(self, names):
        """Mark failed/pending steps as skipped so the workflow can continue without them."""
        for s in self.steps:
            if s.name in names:
                st = self.ctx.step_state(s.name)
                if st.get("status") == SUBMITTED and self.ctx.executor.kind == "slurm":
                    self.ctx.executor.cancel(st.get("jobid"))
                st["status"] = SKIPPED
                st["note"] = "skipped by user"
        self.ctx.state.pop("overall", None)
        self.ctx.save()

    def reset_failed(self, names=None):
        for s in self.steps:
            st = self.ctx.step_state(s.name)
            if st["status"] == FAILED and (names is None or s.name in names):
                st.clear(); st["status"] = PENDING
        self.ctx.state.pop("overall", None)
        self.ctx.save()
