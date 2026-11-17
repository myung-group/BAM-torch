"""Interactive (Jupyter) driver: run a bam-prop workflow one step at a time on a workstation GPU.

    from bamprop.notebook import Session
    s = Session("al.yaml")          # executor forced to 'local' unless the config says otherwise
    s.steps()                        # table of steps and status
    s.run_next()                     # prepare + run + verify the next ready step (blocks until done)
    s.run_all()                      # everything remaining
    s.results(); s.report()          # numbers / inline report
"""
import os, sys, time, json, subprocess
from pathlib import Path
from .cli import _build, _finish
from .workflow import DONE, FAILED, PENDING, SUBMITTED, SKIPPED, SATISFIED
from .util import read_json


def _html(x):
    try:
        from IPython.display import display, HTML
        display(HTML(x))
    except Exception:
        print(x)


class Session:
    def __init__(self, config, executor="local", workdir=None):
        if workdir:
            self.ctx, self.runner, self.system = _build(workdir=workdir, executor_override=executor)
        else:
            self.ctx, self.runner, self.system = _build(cfg_path=config, executor_override=executor)
        self.workdir = self.ctx.workdir
        print(f"run '{self.ctx.cfg['name']}'  system={self.ctx.cfg['system']}  model={self.ctx.model['name']}  "
              f"executor={self.ctx.executor.kind}\nworkdir: {self.workdir}")

    # ---- inspection ----
    def steps(self):
        rows = []
        for s in self.runner.steps:
            st = self.ctx.step_state(s.name)
            v = st.get("verify", {})
            bad = "; ".join(f"{c['name']}: {c['detail']}" for c in v.get("checks", []) if not c["ok"])
            rows.append((s.name, st.get("status", PENDING), ", ".join(s.deps), s.description, bad))
        _html("<table><tr><th>step</th><th>status</th><th>depends on</th><th>what</th><th>gate notes</th></tr>" +
              "".join(f"<tr><td><b>{r[0]}</b></td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td><td style='color:#b26a00'>{r[4]}</td></tr>" for r in rows) + "</table>")
        return [r[:2] for r in rows]

    def ready(self):
        return [s for s in self.runner.steps if self.ctx.status_of(s.name) == PENDING
                and all(self.ctx.status_of(d) in SATISFIED for d in s.deps)]

    # ---- execution ----
    def run(self, name, force=False):
        """Run one named step synchronously and print its gate result.
        A step that already finished is NOT repeated (re-opening a notebook is safe); force=True resets it and what depends on it."""
        step = self.runner.by_name[name]
        if self.ctx.status_of(name) in ("done", "skipped") and not force:
            st = self.ctx.step_state(name)
            print(f"{name}: already {st['status']} - showing the stored gate result (run('{name}', force=True) repeats it)")
            self._print_gate(name, st, 0.0)
            return st["status"]
        if force and self.ctx.status_of(name) != "pending":
            self.runner.reset_steps([name], clean=True)
        if not all(self.ctx.status_of(d) in SATISFIED for d in step.deps):
            raise RuntimeError(f"{name}: dependencies not satisfied ({step.deps})")
        t0 = time.time()
        self.runner.run_step(name)
        st = self.ctx.step_state(name)
        self._print_gate(name, st, time.time() - t0)
        if self.runner.all_done():
            self._finish()
        return st.get("status")

    def run_next(self):
        r = self.ready()
        if not r:
            print("nothing ready", "(all done)" if self.runner.all_done() else "")
            if self.runner.all_done():
                self._finish()
            return None
        return self.run(r[0].name)

    def run_all(self):
        while True:
            r = self.ready()
            if not r:
                break
            self.run(r[0].name)
            if self.runner.any_failed():
                print("stopped: a step failed its gate (see s.steps()); fix and s.retry(<step>) or s.skip(<step>)")
                return False
        if self.runner.all_done():
            self._finish()
        elif self.runner.waiting():
            print("paused: waiting for your approval of the DFT labelling -> .loop()  .approval_request()  then .approve() or .decline()")
        return True

    def retry(self, name):
        self.runner.reset_failed([name])
        return self.run(name)

    def skip(self, name):
        self.runner.skip_steps([name])
        print(f"{name}: skipped")

    def reset(self, name, clean=True):
        print("reset:", self.runner.reset_steps([name], clean=clean))

    # ---- closed loop ----
    def loop(self):
        """Where the closed loop stands: verdict, why, selection, pending approval, next model."""
        from .cli import cmd_loop
        import argparse
        cmd_loop(argparse.Namespace(workdir=str(self.workdir)))

    def approval_request(self):
        f = self.workdir / "loop" / "APPROVAL_REQUEST.md"
        print(f.read_text() if f.exists() else "no approval request yet (run the steps up to 'select', then run('approve'))")

    def approve(self, note=""):
        """Approve the DFT labelling (the only decision a person makes in the loop), then continue with run_next()/run_all()."""
        import getpass
        from .util import now
        if self.ctx.status_of("approve") != "waiting":
            print(f"nothing to approve: step 'approve' is '{self.ctx.status_of('approve')}'"); return
        (self.workdir / "loop" / "APPROVED").write_text(f"approved by {getpass.getuser()} at {now()}" + (f" - {note}" if note else "") + "\n")
        return self.run("approve")

    def decline(self):
        names = [s.name for s in self.runner.steps]
        self.runner.skip_steps(names[names.index("approve"):])
        (self.workdir / "loop" / "DECLINED").write_text("declined\n")
        print("declined: nothing will be submitted; the result stays marked as not trusted")

    def _print_gate(self, name, st, dt):
        status = st.get("status")
        color = {"done": "#1a7f37", "failed": "#c1121f"}.get(status, "#b26a00")
        lines = "".join(f"<li>{'✅' if c['ok'] else ('⚠️' if c['level']=='warn' else '❌')} {c['name']}: {c['detail']}</li>"
                        for c in st.get("verify", {}).get("checks", []))
        _html(f"<b>{name}</b> → <span style='color:{color};font-weight:600'>{status}</span> ({dt/60:.1f} min)<ul>{lines}</ul>")

    def _finish(self):
        if not (self.workdir / "results.json").exists():
            self.system.analyze(self.ctx)
        _finish(self.ctx)

    # ---- results ----
    def results(self):
        r = read_json(self.workdir / "results.json")
        if r is None:
            print("no results yet"); return None
        return r

    def summary(self):
        p = self.workdir / "summary.md"
        print(p.read_text() if p.exists() else "no summary yet")

    def report(self):
        from .report import render_html, render_markdown
        render_html(self.workdir); render_markdown(self.workdir)
        _html((self.workdir / "report.html").read_text())

    def figures(self):
        try:
            from IPython.display import display, Image
            for k, p in (self.results() or {}).get("figures", {}).items():
                print(k); display(Image(filename=p))
        except Exception as e:
            print(e)
