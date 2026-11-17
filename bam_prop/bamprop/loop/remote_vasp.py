"""VASP single points on another computer over SSH (site dft.vasp.remote, v1.2 2026-10-13).

The GPU computer (where bamprop runs) keeps the loop; a CPU computer with VASP does the labels, normally through its
job queue:

    dft:
      vasp:
        remote:
          host: 10.1.2.30                    # the VASP computer (ssh must work without a password: ssh-keygen + ssh-copy-id)
          user: vasp
          port: 22                           # optional
          workdir: /home/vasp/bamprop_vasp   # remote work folder (one sub-folder per run and selection)
          potcar_dir: /home/vasp/potpaw_PBE  # remote POTCARs (<dir>/<flavour>/POTCAR or <dir>/POTCAR_<flavour>), assembled there
          scheduler: pbs                     # pbs | slurm | sge | none (none: started directly with nohup, no queue)
          queue: normal                      # PBS / SGE queue, SLURM partition
          cores: 40                          # PBS ppn (or ncpus with pbs_select: true), SLURM --ntasks, SGE slots of `pe`
          walltime: "24:00:00"
          cmd_std: mpirun -np 40 vasp_std
          cmd_gam: mpirun -np 40 vasp_gam
          pbs_extra: []                      # optional: more "#PBS ..." lines (slurm_extra / sge_extra likewise)
          setup: []                          # optional: lines at the top of the job script (module load ..., source ...)
          max_parallel: 4                    # optional: queue jobs (waiting + running) at the same time
          # optional: nodes (1), account, mem, pe (SGE, mpi), pbs_select (PBS Pro select syntax), structures_per_job (1),
          #           potcar_map (default dft.vasp.potcar_map), env {VAR: value}, modules [..], ssh_key, poll_s (60)

The label job of each chunk runs `python -m bamprop.loop.remote_vasp <spec.json>` on the GPU computer. The driver
  1. uploads POSCAR/INCAR/KPOINTS (+ order.npy) of every unfinished folder to <workdir>/<run>/<sNNNN> (rsync, else tar over ssh),
  2. writes one queue job per group of structures_per_job folders and submits it (sbatch / qsub; scheduler none: nohup),
     keeping at most max_parallel jobs in the queue; the job id goes to <folder>/JOBID. bp_run.sh (inside the job) assembles
     the POTCAR there, runs VASP and leaves STARTED / ENDED marker files,
  3. polls the queue (squeue / qstat) and the markers, and copies OUTCAR / OSZICAR / out.txt of every ended folder back,
     where dft.collect reads them as usual.
Everything is resumable: finished folders (local OUTCAR) are skipped, and after a restart or a lost connection the jobs are
followed again through their recorded ids - nothing is uploaded or submitted twice. A job that left the queue without
finishing its folders (walltime, node failure, scancel) is submitted again up to max_attempts times.
`bam-prop cancel <workdir>` also cancels the remote jobs (scancel / qdel / kill).
"""
import hashlib, json, os, shlex, shutil, subprocess, sys, time
from pathlib import Path

UP_FILES = ("POSCAR", "INCAR", "KPOINTS", "order.npy", "POTCAR")
BACK_FILES = ("OUTCAR", "OSZICAR", "out.txt", "ENDED", "POTCAR_ERROR")
SCHEDULERS = ("slurm", "pbs", "sge", "none")
DEFAULTS = dict(port=22, scheduler="none", max_parallel=1, structures_per_job=1, poll_s=60, connect_timeout_s=20,
                offline_max_min=120, max_attempts=2)
JOB_DEFAULTS = dict(queue=None, nodes=1, cores=None, walltime="24:00:00", account=None, mem=None, pe="mpi", pbs_select=False, extra=[])
JOB_KEYS = ("queue", "nodes", "cores", "walltime", "walltime_h", "account", "mem", "pe", "pbs_select")
SUBMIT = {"slurm": "sbatch --parsable", "pbs": "qsub", "sge": "qsub -terse"}
CANCEL = {"slurm": "scancel", "pbs": "qdel", "sge": "qdel"}
QUERY = {"slurm": ("sbatch", "squeue", "scancel"), "pbs": ("qsub", "qstat", "qdel"), "sge": ("qsub", "qstat", "qdel")}

KEY_HELP = ("SSH must work without a password (unattended runs cannot ask for one). Once, in a terminal on this computer:\n"
            "    ssh-keygen -t ed25519            (press Enter at every question)\n"
            "    ssh-copy-id {target}{port_opt}     (type the VASP computer's password once)\n"
            "Then `ssh {target}{port_opt} echo ok` must print ok without asking for a password.")


class RemoteError(RuntimeError):
    pass


class Offline(RemoteError):
    """The connection failed (network / host down): the driver waits and tries again."""


def remote_cfg(vs, binary=None):
    """Normalized dft.vasp.remote block, or None when the site runs VASP locally."""
    r = (vs or {}).get("remote")
    if not r:
        return None
    if not isinstance(r, dict) or not r.get("host") or not r.get("workdir"):
        raise RemoteError("dft.vasp.remote needs host and workdir (address of the remote VASP computer and its work folder)")
    out = dict(DEFAULTS, **r)
    out["scheduler"] = str(out.get("scheduler") or "none").lower()
    if out["scheduler"] not in SCHEDULERS:
        raise RemoteError(f"dft.vasp.remote.scheduler  must be one of {' | '.join(SCHEDULERS)} (got: {out['scheduler']})")
    # job header: the flat keys of the site file (queue, cores, walltime, pbs_extra ...; the documented form) or a job: block
    job = dict(JOB_DEFAULTS, **(out.get("job") or {}))
    job.update({k: out[k] for k in JOB_KEYS if out.get(k) is not None})
    extra = out.get(f"{out['scheduler']}_extra")
    if extra:
        job["extra"] = list(job.get("extra") or []) + (list(extra) if isinstance(extra, (list, tuple)) else [str(extra)])
    out["job"] = job
    out["setup"] = [str(x) for x in (out.get("setup") or [])] if isinstance(out.get("setup"), (list, tuple)) else \
                   ([str(out["setup"])] if out.get("setup") else [])
    out["structures_per_job"] = max(1, int(out["structures_per_job"]))
    out.setdefault("potcar_map", (vs or {}).get("potcar_map") or {})
    out["env"] = dict(out.get("env") or {}); out["modules"] = list(out.get("modules") or [])
    if out.get("ssh_key"):
        out["ssh_key"] = os.path.expanduser(str(out["ssh_key"]))
    if binary:
        out["cmd"] = out.get(f"cmd_{binary}") or out.get("cmd")
        if not out["cmd"]:
            raise RemoteError(f"dft.vasp.remote  has no cmd_{binary} (e.g. cmd_{binary}: mpirun -np 40 vasp_{binary})")
    return out


def target(r):
    return f"{r['user']}@{r['host']}" if r.get("user") else str(r["host"])


def ssh_argv(r):
    """ssh without any prompt: BatchMode (no password / passphrase question), new host keys accepted once."""
    a = [r.get("ssh_bin") or "ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={int(r['connect_timeout_s'])}",
         "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4", "-o", "StrictHostKeyChecking=accept-new", "-p", str(int(r["port"]))]
    if r.get("ssh_key"):
        a += ["-i", r["ssh_key"]]
    return a


def sh_path(p):
    """A remote path for the remote shell: ~/x -> "$HOME"/x (quoted), anything else quoted."""
    p = str(p)
    if p == "~":
        return '"$HOME"'
    if p.startswith("~/"):
        return '"$HOME"/' + shlex.quote(p[2:])
    return shlex.quote(p)


def key_help(r):
    po = f" -p {r['port']}" if int(r["port"]) != 22 else ""
    return KEY_HELP.format(target=target(r), port_opt=po)


def classify(rc, err, r):
    """Raise the right error for a failed ssh: authentication -> RemoteError with the key how-to; network -> Offline."""
    e = (err or "").strip()
    if rc == 255:
        if any(s in e for s in ("Permission denied", "Host key verification failed", "Too many authentication failures",
                                "no such identity", "passphrase")):
            raise RemoteError(f"SSH login to the VASP computer ({target(r)}) failed: {e.splitlines()[-1] if e else 'permission denied'}\n" + key_help(r))
        raise Offline(f"cannot reach the VASP computer ({target(r)}): {e.splitlines()[-1] if e else 'ssh exit 255'} "
                      "(check the network, power and address/port (host, port))")
    return rc


def ssh_run(r, script, timeout=600, stdin_bytes=None, check=True):
    """Run a bash script on the remote computer (sent on stdin, so no quoting issues). Returns stdout."""
    # the remote login shell may be csh/zsh: the script always runs in bash (on stdin, or via bash -c when stdin carries data)
    argv = ssh_argv(r) + [target(r), "bash -s" if stdin_bytes is None else "bash -c " + shlex.quote(script)]
    try:
        p = subprocess.run(argv, input=(script.encode() if stdin_bytes is None else stdin_bytes), capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise Offline(f"no answer from the VASP computer ({target(r)}) ({timeout} s)")
    err = p.stderr.decode(errors="replace")
    classify(p.returncode, err, r)
    if check and p.returncode != 0:
        raise RemoteError(f"remote command failed (exit {p.returncode}) on {target(r)}: {err.strip()[-400:]}")
    return p.stdout.decode(errors="replace")


def _rsync_ok(r):
    if r.get("transfer") in ("tar", "rsync"):
        return r["transfer"] == "rsync"
    if not shutil.which("rsync"):
        r["transfer"] = "tar"; return False
    out = ssh_run(r, "command -v rsync >/dev/null && echo yes || echo no")
    r["transfer"] = "rsync" if out.strip().endswith("yes") else "tar"
    return r["transfer"] == "rsync"


def _rel(p):
    """rsync/scp style remote path: ~/x -> x (relative to the remote home)."""
    p = str(p)
    return p[2:] if p.startswith("~/") else ("." if p == "~" else p)


def upload(r, local_root, remote_root, names):
    """Copy the input files of folders `names` to remote_root/<name>/ and mark them UPLOADED."""
    files = [f"{n}/{f}" for n in names for f in UP_FILES if (Path(local_root) / n / f).exists()]
    if not files:
        return
    ssh_run(r, f"mkdir -p {sh_path(remote_root)}")
    if _rsync_ok(r):
        e = " ".join(shlex.quote(x) for x in ssh_argv(r))
        p = subprocess.run(["rsync", "-a", "-R", "--timeout=120", "-e", e, *files, f"{target(r)}:{_rel(remote_root)}/"],
                           cwd=str(local_root), capture_output=True, timeout=3600)
        if p.returncode != 0:
            classify(255 if p.returncode == 255 else p.returncode, p.stderr.decode(errors="replace"), r)
            raise Offline(f"rsync upload failed (exit {p.returncode}): {p.stderr.decode(errors='replace').strip()[-300:]}")
    else:
        tar = subprocess.run(["tar", "czf", "-", *files], cwd=str(local_root), capture_output=True, check=True).stdout
        ssh_run(r, f"tar xzf - -C {sh_path(remote_root)}", stdin_bytes=tar, timeout=3600)
    ssh_run(r, f"cd {sh_path(remote_root)} && touch " + " ".join(f"{shlex.quote(n)}/UPLOADED" for n in names))


def fetch(r, local_root, remote_root, names):
    """Copy OUTCAR / OSZICAR / out.txt / ENDED (/ POTCAR_ERROR) of ended folders back into the local folders."""
    if not names:
        return
    if _rsync_ok(r):
        e = " ".join(shlex.quote(x) for x in ssh_argv(r))
        src = [f"{target(r)}:{_rel(remote_root)}/./{n}/{f}" for n in names for f in BACK_FILES]
        p = subprocess.run(["rsync", "-a", "-R", "--timeout=300", "--ignore-missing-args", "-e", e, *src, "./"],
                           cwd=str(local_root), capture_output=True, timeout=7200)
        if p.returncode not in (0, 23, 24):
            classify(255 if p.returncode == 255 else p.returncode, p.stderr.decode(errors="replace"), r)
            raise Offline(f"rsync download failed (exit {p.returncode}): {p.stderr.decode(errors='replace').strip()[-300:]}")
        return
    lst = " ".join(shlex.quote(f"{n}/{f}") for n in names for f in BACK_FILES)
    script = f"cd {sh_path(remote_root)} && ls -d {lst} 2>/dev/null | tar czf - -T -"
    argv = ssh_argv(r) + [target(r), "bash -s"]
    p = subprocess.run(argv, input=script.encode(), capture_output=True, timeout=7200)
    classify(p.returncode, p.stderr.decode(errors="replace"), r)
    if p.returncode != 0 or not p.stdout:
        raise Offline(f"result download failed (exit {p.returncode})")
    subprocess.run(["tar", "xzf", "-", "-C", str(local_root)], input=p.stdout, check=True, capture_output=True)


def run_script_text(r):
    """bp_run.sh <folder>: POTCAR from the remote potcar_dir (POSCAR species line), VASP, ENDED with the exit code."""
    pdir = r.get("potcar_dir")
    cases = "".join(f"    {shlex.quote(str(el))}) fl={shlex.quote(str(fl))};;\n" for el, fl in (r.get("potcar_map") or {}).items())
    env = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in (r.get("env") or {}).items())
    mods = ""
    if r.get("modules"):
        mods = "source /etc/profile.d/modules.sh 2>/dev/null; source /etc/profile 2>/dev/null\nmodule load " + " ".join(shlex.quote(m) for m in r["modules"]) + "\n"
    pot = ""
    if pdir:
        pot = f"""if [ ! -s POTCAR ]; then
  PD={sh_path(pdir)}; : > POTCAR.tmp
  for el in $(sed -n 6p POSCAR); do
    case "$el" in
{cases}    *) fl="$el";;
    esac
    if [ -f "$PD/$fl/POTCAR" ]; then cat "$PD/$fl/POTCAR" >> POTCAR.tmp
    elif [ -f "$PD/POTCAR_$fl" ]; then cat "$PD/POTCAR_$fl" >> POTCAR.tmp
    else echo "POTCAR for $el ($fl) not found under $PD" > POTCAR_ERROR; echo 97 > ENDED; exit 97; fi
  done
  mv POTCAR.tmp POTCAR
fi
"""
    return f"""#!/bin/bash
# bamprop remote VASP runner: bash bp_run.sh <sNNNN>   (written by bamprop.loop.remote_vasp; runs inside the queue job)
cd "$1" || exit 1
[ -f ENDED ] && exit 0
date +%s > STARTED
{mods}{env}{pot}[ -s POTCAR ] || {{ echo "no POTCAR (set dft.vasp.remote.potcar_dir)" > POTCAR_ERROR; echo 98 > ENDED; exit 98; }}
{r['cmd']} > out.txt 2>&1
rc=$?
rm -f WAVECAR CHGCAR CHG vaspout.h5 PROCAR EIGENVAL DOSCAR vasprun.xml
echo $rc > ENDED
"""


def _hms(j):
    """walltime "HH:MM:SS" as given, or from walltime_h."""
    if j.get("walltime"):
        return str(j["walltime"])
    m = int(round(float(j.get("walltime_h") or 24) * 60))
    return f"{m // 60}:{m % 60:02d}:00"


def job_header(r, name, logname="job.log"):
    """Scheduler header lines of a queue job (from dft.vasp.remote.job)."""
    j, sch = r["job"], r["scheduler"]
    nodes, cores = int(j.get("nodes") or 1), j.get("cores")
    pre = {"slurm": "#SBATCH ", "pbs": "#PBS ", "sge": "#$ "}.get(sch, "# ")
    h = []
    if sch == "slurm":
        h += [f"--job-name={name}", f"--nodes={nodes}", "--output=job_%j.log"]
        if cores:
            h.append(f"--ntasks={int(cores)}")
        if j.get("queue"):
            h.append(f"--partition={j['queue']}")
        h.append(f"--time={_hms(j)}")
        if j.get("account"):
            h.append(f"--account={j['account']}")
        if j.get("mem"):
            h.append(f"--mem={j['mem']}")
    elif sch == "pbs":
        h += [f"-N {name}", "-j oe", f"-o {logname}"]
        if j.get("pbs_select"):
            h.append(f"-l select={nodes}" + (f":ncpus={int(cores)}:mpiprocs={int(cores)}" if cores else "") + (f":mem={j['mem']}" if j.get("mem") else ""))
        else:
            h.append(f"-l nodes={nodes}" + (f":ppn={int(cores)}" if cores else ""))
            if j.get("mem"):
                h.append(f"-l mem={j['mem']}")
        if j.get("queue"):
            h.append(f"-q {j['queue']}")
        h.append(f"-l walltime={_hms(j)}")
        if j.get("account"):
            h.append(f"-A {j['account']}")
    elif sch == "sge":
        h += [f"-N {name}", "-S /bin/bash", "-cwd", "-j y", f"-o {logname}"]
        if cores:
            h.append(f"-pe {j.get('pe') or 'mpi'} {int(cores)}")
        if j.get("queue"):
            h.append(f"-q {j['queue']}")
        h.append(f"-l h_rt={_hms(j)}")
        if j.get("account"):
            h.append(f"-P {j['account']}")
        if j.get("mem"):
            h.append(f"-l h_vmem={j['mem']}")
    lines = [pre + x for x in h] if sch != "none" else []
    for x in j.get("extra") or []:
        x = str(x).strip()
        lines.append(x if x.startswith("#") else pre + x)
    return lines


def job_text(r, rroot, names, name, logname="job.log"):
    """One queue job: the folders of `names` one after another."""
    body = list(r.get("setup") or []) + [f"cd {sh_path(rroot)} || exit 1"] + [f"bash ./bp_run.sh {shlex.quote(n)}" for n in names]
    return "\n".join(["#!/bin/bash"] + job_header(r, name, logname) + ["# bamprop remote VASP job (bamprop.loop.remote_vasp)"] + body) + "\n"


# per folder: done | failed <rc> | running <job> | queued <job> | lost <attempts> | ready
STATUS_SH = r"""cd {root} 2>/dev/null || exit 0
SCH={sch}
declare -A Q
qstate() {{   # queued | running | gone  (cached per job id)
  local id="$1" s
  [ -n "${{Q[$id]}}" ] && {{ echo "${{Q[$id]}}"; return; }}
  case "$SCH" in
    none) if kill -0 "${{id#pid:}}" 2>/dev/null; then s=running; else s=gone; fi;;
    slurm) s=$(squeue -h -j "$id" -o %T 2>/dev/null | head -1)
           case "$s" in PENDING|CONFIGURING|REQUEUED|RESV_DEL_HOLD|REQUEUE_HOLD|SUSPENDED) s=queued;; RUNNING|COMPLETING|STAGE_OUT) s=running;; *) s=gone;; esac;;
    pbs) s=$(qstat -f "$id" 2>/dev/null | awk '/job_state/ {{print $3; exit}}')
         case "$s" in Q|H|W|T|S) s=queued;; R|E|B) s=running;; *) s=gone;; esac;;
    sge) s=$(qstat 2>/dev/null | awk -v id="$id" '$1==id {{print $5; exit}}')
         case "$s" in *r*|*t*) s=running;; ?*) s=queued;; *) s=gone;; esac;;
  esac
  Q[$id]=$s; echo "$s"
}}
for d in s[0-9]*/; do
  d=${{d%/}}; [ -d "$d" ] || continue
  if [ -f "$d/ENDED" ]; then
    if tail -c 30000 "$d/OUTCAR" 2>/dev/null | grep -q "Total CPU time used"; then echo "$d done"; else echo "$d failed $(cat "$d/ENDED")"; fi
  elif [ -f "$d/JOBID" ]; then
    id=$(cat "$d/JOBID"); s=$(qstate "$id")
    if [ "$s" = gone ]; then echo "$d lost $(cat "$d/ATTEMPTS" 2>/dev/null || echo 1)"
    elif [ "$s" = running ] && [ -f "$d/STARTED" ]; then echo "$d running $id"
    else echo "$d queued $id"; fi
  elif [ -f "$d/UPLOADED" ]; then echo "$d ready"
  fi
done
"""


def status(r, remote_root):
    """{folder: (state, extra)}: done | failed rc | running job | queued job | lost attempts | ready (absent: not uploaded)."""
    out = ssh_run(r, STATUS_SH.format(root=sh_path(remote_root), sch=shlex.quote(r["scheduler"])))
    st = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 2 and p[0].startswith("s"):
            st[p[0]] = (p[1], p[2] if len(p) > 2 else "")
    return st


def submit(r, remote_root, names, tag):
    """Submit one job for these folders; their JOBID files get the id. Returns the job id."""
    name = f"bp_{tag}"[:15] if r["scheduler"] == "pbs" else f"bp_{tag}"[:40]
    jf = f"job_{names[0]}.sh"
    qn = " ".join(shlex.quote(n) for n in names)
    if r["scheduler"] == "none":
        run = f'id=pid:$(S=$(command -v setsid || true); nohup $S bash {shlex.quote(jf)} > {shlex.quote(jf[:-3])}.log 2>&1 < /dev/null & echo $!)'
    else:
        run = f"id=$({SUBMIT[r['scheduler']]} {shlex.quote(jf)}) || exit 3; id=${{id%%;*}}; id=$(echo $id | awk '{{print $NF}}')"
        if r["scheduler"] == "pbs":
            run = f"id=$(qsub {shlex.quote(jf)}) || exit 3; id=$(echo $id | tr -d ' ')"
    script = (f"cd {sh_path(remote_root)} || exit 1\ncat > {shlex.quote(jf)} <<'BP_JOB_EOF'\n{job_text(r, remote_root, names, name, jf[:-3] + '.log')}BP_JOB_EOF\n"
              f"for d in {qn}; do n=$(( $(cat $d/ATTEMPTS 2>/dev/null || echo 0) + 1 )); echo $n > $d/ATTEMPTS; rm -f $d/STARTED $d/JOBID; done\n"
              f"{run}\n[ -n \"$id\" ] || exit 3\nfor d in {qn}; do echo \"$id\" > $d/JOBID; done\necho \"BPJOB $id\"\n")
    out = ssh_run(r, script, check=False)
    jid = next((l.split()[1] for l in out.splitlines() if l.startswith("BPJOB ") and len(l.split()) > 1), None)
    if not jid:
        raise RemoteError(f"job submission failed ({r['scheduler']}: {SUBMIT.get(r['scheduler'], 'nohup')}) on {target(r)}: {out.strip()[-300:]}\n"
                          f"job script: {remote_root}/{jf} (check queue, cores and walltime_h in dft.vasp.remote.job)")
    return jid


def cancel(r, remote_root):
    """Cancel every queue job (or direct run) recorded under remote_root. Returns the ids."""
    cmd = CANCEL.get(r["scheduler"])
    kill = 'for id in $ids; do kill -TERM -- -"${id#pid:}" 2>/dev/null || kill -TERM "${id#pid:}" 2>/dev/null; done' if not cmd else \
           f"[ -n \"$ids\" ] && {cmd} $ids 2>/dev/null"
    out = ssh_run(r, f"cd {sh_path(remote_root)} 2>/dev/null || exit 0\n"
                     f"ids=$(for d in s[0-9]*/; do [ -f $d/JOBID ] && [ ! -f $d/ENDED ] && cat $d/JOBID; done | sort -u | tr '\\n' ' ')\n"
                     f"echo \"CANCEL $ids\"\n{kill}\n", check=False)
    line = next((l for l in out.splitlines() if l.startswith("CANCEL")), "CANCEL")
    return line.split()[1:]


def run_id(dft_dir, run_name):
    """Remote sub-folder of one selection: run name + hash of manifest.json (a new selection never reuses old results)."""
    m = Path(dft_dir) / "manifest.json"
    h = hashlib.sha1((m.read_bytes() if m.exists() else str(Path(dft_dir).resolve()).encode())).hexdigest()[:10]
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(run_name))[:60] or "run"
    return f"{safe}_{h}"


def check_remote(r, binary="std", species=("Al", "Mg", "Si")):
    """Rows (ok, what, detail) in Korean for `bam-prop check-dft` / `bam-prop check`: ssh without a password, scheduler
    commands, the VASP executable of cmd_<binary> (after setup / modules), POTCARs of the species, a writable work folder."""
    rows = []
    try:
        out = ssh_run(r, "echo BP_OK; uname -n; nproc", timeout=60)
        w = out.split()
        rows.append((out.startswith("BP_OK"), f"SSH login (no password): {target(r)}", f"{w[1]}, CPU {w[2]} cores" if len(w) >= 3 else ""))
    except RemoteError as e:
        rows.append((False, f"SSH login (no password): {target(r)}", str(e)))
        return rows
    pre = "".join(f"{x}\n" for x in (r.get("setup") or []))
    if r.get("modules"):
        pre += "source /etc/profile.d/modules.sh 2>/dev/null; source /etc/profile 2>/dev/null; module load " + " ".join(r["modules"]) + " 2>/dev/null\n"
    pre += "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in (r.get("env") or {}).items())
    if r["scheduler"] != "none":
        cmds = QUERY[r["scheduler"]]
        out = ssh_run(r, pre + "for c in " + " ".join(cmds) + "; do command -v $c >/dev/null || echo \"MISSING $c\"; done; echo END", timeout=60, check=False)
        miss = [l.split()[1] for l in out.splitlines() if l.startswith("MISSING")]
        rows.append((not miss, f"queue commands ({r['scheduler']}: {', '.join(cmds)})",
                     ("missing: " + ", ".join(miss) + " - check the scheduler type and that they are on PATH in a login shell") if miss else "found"))
    else:
        rows.append((True, "queue", "scheduler: none - run directly without a queue"))
    cmd = r.get(f"cmd_{binary}") or r.get("cmd") or ""
    words = shlex.split(cmd) if cmd else []
    exe = next((w for w in words if "vasp" in os.path.basename(w)), words[-1] if words else "")
    if exe:
        q = '"' + exe.replace('"', '\\"').replace("`", "") + '"'          # double quotes: $HOME / ${VAR} in the command expand as in the job
        out = ssh_run(r, f"{pre}command -v {q} || echo MISSING", timeout=60, check=False).strip()
        found = bool(out) and not out.endswith("MISSING")
        rows.append((found, f"VASP executable (cmd_{binary}: {cmd})", out.splitlines()[-1] if found else
                     f"'{exe}' not found - add module load etc. to setup or give the full path in cmd_{binary}"))
    else:
        rows.append((False, f"VASP command cmd_{binary}", "missing in site.yaml (e.g. mpirun -np 40 vasp_std)"))
    if r.get("potcar_dir"):
        pm = r.get("potcar_map") or {}
        fl = [str(pm.get(x, x)) for x in species]
        out = ssh_run(r, f'PD={sh_path(r["potcar_dir"])}; [ -d "$PD" ] || echo NODIR; for fl in {" ".join(shlex.quote(x) for x in fl)}; do '
                         f'[ -f "$PD/$fl/POTCAR" ] || [ -f "$PD/POTCAR_$fl" ] || echo "$fl"; done; echo END', timeout=60, check=False)
        toks = [x for x in out.split() if x != "END"]
        if "NODIR" in toks:
            rows.append((False, f"POTCAR folder {r['potcar_dir']}", "folder does not exist"))
        else:
            rows.append((not toks, f"POTCAR ({', '.join(fl)}) in {r['potcar_dir']}", ("missing: " + ", ".join(toks)) if toks else "all found"))
    else:
        rows.append((False, "POTCAR folder (potcar_dir)", "missing in site.yaml"))
    mk = ssh_run(r, f"mkdir -p {sh_path(r['workdir'])} && test -w {sh_path(r['workdir'])} && echo W", timeout=60, check=False)
    rows.append(("W" in mk, f"remote work folder writable {r['workdir']}", "yes" if "W" in mk else (mk.strip()[-200:] or "cannot create")))
    return rows


# ---------------------------------------------------------------- driver
def _progress(local_root, r, rid, st, todo, failed, jobs):
    from ..util import write_json
    from .dft import progress
    cnt = lambda k: sum(1 for n in todo if st.get(n, ("",))[0] == k)
    rs = dict(host=target(r), scheduler=r["scheduler"], folder=f"{r['workdir']}/{rid}", running=cnt("running"), queued=cnt("queued"),
              waiting=len(todo) - cnt("running") - cnt("queued"), failed=len(failed), jobs=sorted(set(jobs)),
              max_parallel=int(r["max_parallel"]), updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(Path(local_root) / "remote_status.json", rs)
    write_json(Path(local_root) / "progress.json", progress(Path(local_root).parent))


def drive(spec, log=print, sleep=time.sleep):
    """Label all folders of spec['folders'] on the remote computer; returns {'finished': n, 'failed': [..]}."""
    from .dft import finished
    r = dict(spec["remote"]); local = Path(spec["dft_dir"]); rid = spec["run_id"]
    rroot = f"{r['workdir'].rstrip('/')}/{rid}"
    cap = max(1, int(spec.get("parallel") or r["max_parallel"]))
    per = max(1, int(r["structures_per_job"]))
    names = list(spec["folders"])
    failed = [n for n in names if (local / n / "REMOTE_FAILED").exists()]
    todo = [n for n in names if not finished(local / n) and n not in failed]
    log(f"[remote] {target(r)}:{rroot}  scheduler {r['scheduler']}, {len(todo)} to label, {len(names) - len(todo) - len(failed)} already finished, "
        f"{len(failed)} failed earlier (delete <folder>/REMOTE_FAILED to try again), up to {cap} job(s) x {per} structure(s)")
    if not todo:
        return dict(finished=len(names) - len(failed), failed=failed)
    offline_since, st, jobs = None, {}, []
    ready_runner, t0 = False, time.time()
    while todo:
        cm = local / "REMOTE_CANCELLED"                 # bam-prop cancel: stop here, do not resubmit the cancelled jobs
        if cm.exists() and cm.stat().st_mtime >= t0 - 1:
            raise RemoteError(f"cancelled ({cm.read_text().strip()}) - to continue run `bam-prop retry <workdir>`")
        try:
            if not ready_runner:
                ssh_run(r, f"mkdir -p {sh_path(rroot)} && cat > {sh_path(rroot)}/bp_run.sh", stdin_bytes=run_script_text(r).encode())
                ready_runner = True
            st = status(r, rroot)
            ended = [n for n in todo if st.get(n, ("",))[0] in ("done", "failed")]
            if ended:
                fetch(r, local, rroot, ended)
                for n in ended:
                    if finished(local / n):
                        log(f"[remote] {n} finished")
                    else:
                        why = (local / n / "POTCAR_ERROR").read_text().strip() if (local / n / "POTCAR_ERROR").exists() else \
                              f"VASP ended (exit {st[n][1]}) without 'Total CPU time used' - see {n}/out.txt"
                        (local / n / "REMOTE_FAILED").write_text(why + "\n"); failed.append(n)
                        log(f"[remote] {n} FAILED: {why}")
                todo = [n for n in todo if n not in ended]
            for n in [n for n in todo if st.get(n, ("",))[0] == "lost"]:
                tries = int(st[n][1] or 1)
                if tries >= int(r["max_attempts"]):
                    (local / n / "REMOTE_FAILED").write_text(f"the queue job ended {tries} times without finishing this structure "
                                                            f"(walltime, node failure, cancelled?) - see {rroot}/{n} and job_*.log there\n")
                    failed.append(n); todo.remove(n); log(f"[remote] {n} FAILED: job gone {tries} times")
                else:
                    st[n] = ("ready", ""); log(f"[remote] {n}: job left the queue unfinished (attempt {tries}) - submitting again")
            new = [n for n in todo if n not in st]
            if new:
                upload(r, local, rroot, new)
                for n in new:
                    st[n] = ("ready", "")
                log(f"[remote] uploaded {len(new)} folder(s)")
            active = {st[n][1] for n in todo if st.get(n, ("",))[0] in ("running", "queued")}
            ready = [n for n in todo if st.get(n, ("",))[0] == "ready"]
            while ready and len(active) < cap:
                grp, ready = ready[:per], ready[per:]
                jid = submit(r, rroot, grp, f"{rid[:20]}_{grp[0]}")
                active.add(jid); jobs.append(jid)
                for n in grp:
                    st[n] = ("queued", jid)
                log(f"[remote] submitted {jid}: {', '.join(grp)}")
            _progress(local, r, rid, st, todo, failed, [st[n][1] for n in todo if st.get(n, ("",))[0] in ("running", "queued")])
            if offline_since:
                log(f"[remote] connection back after {(time.time() - offline_since) / 60:.0f} min"); offline_since = None
        except Offline as e:
            offline_since = offline_since or time.time()
            mins = (time.time() - offline_since) / 60
            log(f"[remote] {e} - retrying ({mins:.0f}/{r['offline_max_min']} min)")
            if mins > float(r["offline_max_min"]):
                raise RemoteError(f"stopping: the VASP computer ({target(r)}) was unreachable for {mins:.0f} min. Remote jobs may still be running: "
                                  f"after fixing the connection, `bam-prop retry <workdir>` resumes tracking the recorded job ids and skips finished ones") from e
        if todo:
            sleep(float(r["poll_s"]))
    return dict(finished=len(names) - len(failed), failed=failed)


def cancel_run(dft_dir, log=print):
    """`bam-prop cancel`: cancel the remote jobs of every remote_spec_*.json of this run (best effort)."""
    ids = []
    (Path(dft_dir) / "REMOTE_CANCELLED").write_text(f"cancelled at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    for f in sorted(Path(dft_dir).glob("remote_spec_*.json")):
        spec = json.loads(f.read_text()); r = spec["remote"]
        rroot = f"{r['workdir'].rstrip('/')}/{spec['run_id']}"
        try:
            got = cancel(r, rroot)
            ids += got
            log(f"remote VASP: cancelled {len(got)} job(s) on {target(r)} ({r['scheduler']}): {' '.join(got) or '-'}")
        except RemoteError as e:
            log(f"remote VASP: could not cancel on {target(r)}: {e}")
        break                          # every chunk shares the same remote folder
    return ids


def main(argv=None):
    argv = argv or sys.argv[1:]
    spec = json.loads(Path(argv[0]).read_text())
    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
    try:
        res = drive(spec, log=log)
    except RemoteError as e:
        log(f"[remote] ERROR: {e}")
        return 2
    log(f"[remote] done: {res['finished']} finished, {len(res['failed'])} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
