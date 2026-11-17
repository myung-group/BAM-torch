"""Job executors: SLURM (production), local (run in foreground), dry (render only)."""
import os, subprocess, time
from pathlib import Path
from .util import sh, now


class Executor:
    kind = "base"

    def submit(self, workdir, script):
        raise NotImplementedError

    def is_active(self, jobid):
        return False

    def final_state(self, jobid):
        return "COMPLETED"

    def cancel(self, jobid):
        pass


class SlurmExecutor(Executor):
    kind = "slurm"

    def submit(self, workdir, script):
        r = sh(["sbatch", "--parsable", str(script)], cwd=str(workdir))
        if r.returncode != 0:
            raise RuntimeError(f"sbatch failed: {r.stderr.strip()}")
        return r.stdout.strip().split(";")[0]

    def is_active(self, jobid):
        r = sh(["squeue", "-h", "-j", str(jobid), "-o", "%i %T"])
        if r.returncode != 0:
            return False
        return any(line.split()[0] == str(jobid) for line in r.stdout.strip().splitlines() if line.strip())

    def state(self, jobid):
        """Return (state, elapsed) from squeue if active else sacct."""
        r = sh(["squeue", "-h", "-j", str(jobid), "-o", "%T %M"])
        if r.returncode == 0 and r.stdout.strip():
            s = r.stdout.strip().split()
            return s[0], (s[1] if len(s) > 1 else "")
        return self.final_state(jobid), ""

    def final_state(self, jobid):
        r = sh(["sacct", "-j", str(jobid), "-X", "-n", "-o", "State,Elapsed"])
        toks = r.stdout.split()
        return toks[0] if toks else "UNKNOWN"

    def cancel(self, jobid):
        sh(["scancel", str(jobid)])


class LocalExecutor(Executor):
    """Runs the job script synchronously with bash. Useful for a workstation or tests."""
    kind = "local"

    def __init__(self):
        self._states = {}
        self._n = 0

    def submit(self, workdir, script):
        self._n += 1
        jid = f"local{self._n}"
        logf = Path(workdir) / f"{Path(script).stem}.local.log"
        with open(logf, "w") as lf:
            r = subprocess.run(["bash", str(script)], cwd=str(workdir), stdout=lf, stderr=subprocess.STDOUT,
                               env=dict(os.environ, SLURM_SUBMIT_DIR=str(workdir)))
        self._states[jid] = "COMPLETED" if r.returncode == 0 else "FAILED"
        return jid

    def final_state(self, jobid):
        return self._states.get(jobid, "COMPLETED")


class DryExecutor(Executor):
    """Renders everything, submits nothing. Steps are marked 'dry' and never verified."""
    kind = "dry"

    def __init__(self):
        self._n = 0

    def submit(self, workdir, script):
        self._n += 1
        return f"dry{self._n}"


def make_executor(kind):
    return {"slurm": SlurmExecutor, "local": LocalExecutor, "dry": DryExecutor}[kind]()
