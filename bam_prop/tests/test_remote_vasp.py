"""Remote VASP over SSH + a job queue (dft.vasp.remote, v1.2): a fake ssh that runs the 'remote' commands on this machine,
a fake PBS (qsub / qstat / qdel), a fake vasp_std that copies a real Al OUTCAR - every scenario of the driver without a network."""
import json, os, stat, threading, time
from pathlib import Path
import pytest, yaml
from ase.io import read
from bamprop.cli import main
from bamprop.loop import dft as DFT, remote_vasp as RV

DATA = Path(__file__).parent / "data" / "remote_vasp"

FAKESSH = r"""#!/bin/bash
# fake ssh: drop the options, then run the remote command here (rsync uses it as its transport too)
while [ $# -gt 0 ]; do case "$1" in -o|-p|-i|-l) shift 2;; -*) shift;; *) break;; esac; done
host="$1"; shift
[ -f "$FAKECTL/denied" ] && { echo "$host: Permission denied (publickey,password)." >&2; exit 255; }
[ -f "$FAKECTL/offline" ] && { echo "ssh: connect to host $host port 22: Connection timed out" >&2; exit 255; }
echo "$*" >> "$FAKECTL/ssh.log"
exec bash -c "$*"
"""
QSUB = r"""#!/bin/bash
[ -f "$FAKECTL/qsub_fail" ] && { echo "qsub: Unknown queue" >&2; exit 1; }
mkdir -p "$FAKECTL/q"; n=$(( $(cat "$FAKECTL/q/seq" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAKECTL/q/seq"
id="$n.fakepbs"; echo Q > "$FAKECTL/q/$id"; cp "$1" "$FAKECTL/q/$id.sh"
setsid "$FAKEBIN/fakerun" "$id" "$1" > /dev/null 2>&1 < /dev/null &
echo $! > "$FAKECTL/q/$id.pid"
echo "$id"
"""
FAKERUN = r"""#!/bin/bash
id="$1"; while [ -f "$FAKECTL/hold" ]; do sleep 0.05; done
[ -f "$FAKECTL/q/$id" ] || exit 0
echo R > "$FAKECTL/q/$id"; bash "$2" > "$FAKECTL/q/$id.out" 2>&1; rm -f "$FAKECTL/q/$id"
"""
QSTAT = r"""#!/bin/bash
[ "$1" = -f ] || exit 0
[ -f "$FAKECTL/q/$2" ] || { echo "qstat: Unknown Job Id $2" >&2; exit 153; }
echo "Job Id: $2"; echo "    job_state = $(cat "$FAKECTL/q/$2")"
"""
QDEL = r"""#!/bin/bash
for id in "$@"; do echo "$id" >> "$FAKECTL/qdel.log"; kill -TERM -- -"$(cat "$FAKECTL/q/$id.pid")" 2>/dev/null; rm -f "$FAKECTL/q/$id"; done
"""
VASP = r"""#!/bin/bash
n=$(basename "$PWD")
grep -q "PAW_PBE Al" POTCAR || { echo "wrong POTCAR"; exit 2; }
[ -f "$FAKECTL/fail_$n" ] && { echo " running" > OUTCAR; exit 1; }
cp "$FAKE_OUTCAR" OUTCAR; echo " 1 F= -.3E+03" > OSZICAR; touch WAVECAR CHGCAR; echo "fake vasp ok"
"""


def _exe(p, txt):
    p.write_text(txt); p.chmod(p.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    b, ctl, rem = tmp_path / "bin", tmp_path / "ctl", tmp_path / "remote"
    for d in (b, ctl, rem / "potcars" / "Al_test"):
        d.mkdir(parents=True)
    for name, txt in (("fakessh", FAKESSH), ("qsub", QSUB), ("fakerun", FAKERUN), ("qstat", QSTAT), ("qdel", QDEL), ("vasp_std", VASP)):
        _exe(b / name, txt)
    (rem / "potcars" / "Al_test" / "POTCAR").write_text("  PAW_PBE Al 04Jan2001\n TITEL  = PAW_PBE Al 04Jan2001\nEnd of Dataset\n")
    monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKECTL", str(ctl)); monkeypatch.setenv("FAKEBIN", str(b)); monkeypatch.setenv("FAKE_OUTCAR", str(DATA / "OUTCAR"))
    r = RV.remote_cfg({"remote": dict(host="cpu1", user="vasp", workdir=str(rem / "work"), potcar_dir=str(rem / "potcars"), scheduler="pbs",
                                      queue="testq", cores=40, walltime="24:00:00", cmd_std="vasp_std", cmd_gam="vasp_gam",
                                      pbs_extra=["-l place=excl"], setup=["export BP_SETUP=1"], max_parallel=2, poll_s=0.05,
                                      ssh_bin=str(b / "fakessh")),
                       "potcar_map": {"Al": "Al_test"}}, "std")
    yield dict(r=r, ctl=ctl, rem=rem, tmp=tmp_path)
    (ctl / "hold").unlink(missing_ok=True)
    os.system(f"for f in {ctl}/q/*.pid; do kill -TERM -- -$(cat $f) 2>/dev/null; done")


def _dft_dir(tmp, n=3):
    a = read(str(DATA / "POSCAR"))
    d = tmp / "run" / "loop" / "dft"
    DFT.write_inputs(d, [a.copy() for _ in range(n)], DFT.load_protocol("al_pbe"), site=None, species_order=["Al", "Mg", "Si"])
    return d


def _spec(f, d, transfer=None, **over):
    r = dict(f["r"], **over)
    if transfer:
        r["transfer"] = transfer
    names = sorted(p.name for p in d.glob("s[0-9]*"))
    return dict(remote=r, dft_dir=str(d), run_id=RV.run_id(d, "al_run"), folders=names, parallel=r["max_parallel"])


def _wait_queue_empty(ctl, t=20):
    end = time.time() + t
    while time.time() < end and any(p.suffix == ".fakepbs" or p.name.endswith(".fakepbs") for p in (ctl / "q").glob("*.fakepbs")):
        time.sleep(0.05)


# ---------------------------------------------------------------- configuration
def test_site_keys_become_the_pbs_header():
    r = RV.remote_cfg({"remote": dict(host="h", workdir="/w", scheduler="pbs", queue="normal", cores=40, walltime="24:00:00",
                                      pbs_extra=["-l place=excl", "#PBS -V"], setup=["module load vasp/6.4"], cmd_std="mpirun -np 40 vasp_std")}, "std")
    h = RV.job_header(r, "bp_x", "job_s0000.log")
    assert h[:3] == ["#PBS -N bp_x", "#PBS -j oe", "#PBS -o job_s0000.log"]
    assert "#PBS -l nodes=1:ppn=40" in h and "#PBS -q normal" in h and "#PBS -l walltime=24:00:00" in h
    assert h[-2:] == ["#PBS -l place=excl", "#PBS -V"]
    txt = RV.job_text(r, "/w/run", ["s0000", "s0001"], "bp_x")
    assert txt.index("module load vasp/6.4") < txt.index("bash ./bp_run.sh s0000") < txt.index("bash ./bp_run.sh s0001")
    assert r["cmd"] == "mpirun -np 40 vasp_std" and r["max_parallel"] == 1 and r["port"] == 22
    sl = RV.remote_cfg({"remote": dict(host="h", workdir="/w", scheduler="slurm", queue="cpu", cores=40, walltime="2:00:00", slurm_extra=["--qos=long"])})
    hs = RV.job_header(sl, "bp_x")
    assert "#SBATCH --partition=cpu" in hs and "#SBATCH --ntasks=40" in hs and "#SBATCH --time=2:00:00" in hs and "#SBATCH --qos=long" in hs
    pro = RV.remote_cfg({"remote": dict(host="h", workdir="/w", scheduler="pbs", cores=40, pbs_select=True)})
    assert "#PBS -l select=1:ncpus=40:mpiprocs=40" in RV.job_header(pro, "x")
    with pytest.raises(RV.RemoteError):
        RV.remote_cfg({"remote": dict(host="h", workdir="/w", scheduler="lsf")})
    with pytest.raises(RV.RemoteError):
        RV.remote_cfg({"remote": dict(workdir="/w")})
    with pytest.raises(RV.RemoteError):
        RV.remote_cfg({"remote": dict(host="h", workdir="/w")}, "gam")          # no cmd_gam
    assert RV.remote_cfg({"cmd_std": "vasp_std"}) is None                       # local VASP: unchanged path


def test_remote_inputs_carry_no_local_potcar(tmp_path):
    pot = tmp_path / "pot" / "Al"; pot.mkdir(parents=True); (pot / "POTCAR").write_text(" TITEL  = PAW_PBE Al\nEnd of Dataset\n")
    a = read(str(DATA / "POSCAR"))
    prot = DFT.load_protocol("al_pbe")
    DFT.write_inputs(tmp_path / "loc", [a], prot, site={"dft": {"vasp": {"potcar_dir": str(tmp_path / "pot")}}})
    DFT.write_inputs(tmp_path / "rem", [a], prot, site={"dft": {"vasp": {"potcar_dir": str(tmp_path / "pot"), "remote": {"host": "h", "workdir": "/w"}}}})
    assert (tmp_path / "loc" / "s0000" / "POTCAR").exists() and not (tmp_path / "rem" / "s0000" / "POTCAR").exists()


# ---------------------------------------------------------------- the driver against the fake PBS
@pytest.mark.parametrize("transfer", ["rsync", "tar"])
def test_pbs_round_trip_labels_every_structure(fake, transfer):
    import shutil
    if transfer == "rsync" and not shutil.which("rsync"):
        pytest.skip("no rsync")
    d = _dft_dir(fake["tmp"], 3)
    seen = []
    def sleep(s):
        st = json.loads((d / "remote_status.json").read_text())
        seen.append((st["queued"], st["running"]))
        time.sleep(0.05)
    res = RV.drive(_spec(fake, d, transfer), log=lambda m: None, sleep=sleep)
    assert res == dict(finished=3, failed=[])
    assert all(DFT.finished(p) for p in d.glob("s[0-9]*"))
    frames, report = DFT.collect(d, DFT.load_protocol("al_pbe"))
    assert len(frames) == 3 and all(r["ok"] for r in report) and len(frames[0]) == 108
    assert max(q + r for q, r in seen) <= 2                                   # max_parallel queue jobs
    rroot = Path(fake["r"]["workdir"]) / RV.run_id(d, "al_run")
    job = (rroot / "job_s0000.sh").read_text()
    assert "#PBS -q testq" in job and "#PBS -l nodes=1:ppn=40" in job and "#PBS -l walltime=24:00:00" in job and "#PBS -l place=excl" in job
    assert "export BP_SETUP=1" in job
    assert "PAW_PBE Al" in (rroot / "s0000" / "POTCAR").read_text()               # assembled remotely through potcar_map
    assert not (rroot / "s0000" / "WAVECAR").exists() and (rroot / "s0000" / "JOBID").read_text().strip().endswith(".fakepbs")
    prog = json.loads((d / "progress.json").read_text())
    assert prog["n"] == 3 and prog["done"] == 3 and prog["remote"]["host"] == "vasp@cpu1" and prog["remote"]["scheduler"] == "pbs"
    assert DFT.progress(d.parent)["remote"]["failed"] == 0


def test_failed_vasp_and_lost_jobs(fake):
    d = _dft_dir(fake["tmp"], 3)
    ctl = fake["ctl"]
    (ctl / "fail_s0001").write_text("")
    (ctl / "hold").write_text("")
    calls = []
    def sleep(s):
        calls.append(1)
        if len(calls) == 1:                                   # every job waits in the queue: the web sees 'queued'
            st = json.loads((d / "remote_status.json").read_text())
            assert st["queued"] == 2 and st["running"] == 0
            ids = sorted(p.name for p in (ctl / "q").glob("*.fakepbs"))
            os.system(f"qdel {ids[0]}")                       # the first job leaves the queue unfinished (node failure / walltime)
            (ctl / "hold").unlink()
        time.sleep(0.05)
    logs = []
    res = RV.drive(_spec(fake, d), log=logs.append, sleep=sleep)
    assert res["finished"] == 2 and res["failed"] == ["s0001"]
    assert "Total CPU time" not in (d / "s0001" / "OUTCAR").read_text() and "exit 1" in (d / "s0001" / "REMOTE_FAILED").read_text()
    assert any("submitting again" in m for m in logs) and DFT.finished(d / "s0000")
    rroot = Path(fake["r"]["workdir"]) / RV.run_id(d, "al_run")
    assert (rroot / "s0000" / "ATTEMPTS").read_text().strip() == "2"
    # a later driver (bam-prop retry) keeps the failed one aside and has nothing to submit
    n = int((ctl / "q" / "seq").read_text())
    assert RV.drive(_spec(fake, d), log=lambda m: None, sleep=lambda s: None) == dict(finished=2, failed=["s0001"])
    assert int((ctl / "q" / "seq").read_text()) == n


def test_lost_too_often_is_a_failure(fake):
    d = _dft_dir(fake["tmp"], 1)
    ctl = fake["ctl"]; (ctl / "hold").write_text("")
    def sleep(s):
        for p in (ctl / "q").glob("*.fakepbs"):
            os.system(f"qdel {p.name}")
        time.sleep(0.05)
    res = RV.drive(_spec(fake, d, max_attempts=2), log=lambda m: None, sleep=sleep)
    assert res["failed"] == ["s0000"] and "2 times" in (d / "s0000" / "REMOTE_FAILED").read_text()


def test_restart_follows_the_recorded_jobs(fake):
    d = _dft_dir(fake["tmp"], 2)
    ctl = fake["ctl"]; (ctl / "hold").write_text("")
    class Killed(Exception):
        pass
    def sleep(s):
        raise Killed                                         # the driver dies right after submitting (PC reboot, watcher killed)
    with pytest.raises(Killed):
        RV.drive(_spec(fake, d), log=lambda m: None, sleep=sleep)
    n = int((ctl / "q" / "seq").read_text())
    assert n == 2 and not any(DFT.finished(p) for p in d.glob("s[0-9]*"))
    (ctl / "hold").unlink(); _wait_queue_empty(ctl)
    res = RV.drive(_spec(fake, d), log=lambda m: None, sleep=lambda s: time.sleep(0.05))
    assert res == dict(finished=2, failed=[]) and int((ctl / "q" / "seq").read_text()) == n      # nothing uploaded or submitted again


def test_connection_loss_pauses_then_continues(fake):
    d = _dft_dir(fake["tmp"], 1)
    ctl = fake["ctl"]
    (ctl / "offline").write_text("")
    calls, logs = [], []
    def sleep(s):
        calls.append(1)
        if len(calls) == 3:
            (ctl / "offline").unlink()
        time.sleep(0.05)
    assert RV.drive(_spec(fake, d), log=logs.append, sleep=sleep)["finished"] == 1
    assert any("retrying" in m for m in logs) and any("connection back" in m for m in logs)
    # gone for longer than offline_max_min: stop with a Korean how-to-resume message
    d2 = _dft_dir(fake["tmp"] / "b", 1)
    (ctl / "offline").write_text("")
    with pytest.raises(RV.RemoteError, match="bam-prop retry"):
        RV.drive(_spec(fake, d2, offline_max_min=0.0005), log=lambda m: None, sleep=lambda s: time.sleep(0.05))


def test_no_ssh_key_explains_the_key_setup(fake):
    d = _dft_dir(fake["tmp"], 1)
    (fake["ctl"] / "denied").write_text("")
    with pytest.raises(RV.RemoteError) as e:
        RV.drive(_spec(fake, d), log=lambda m: None, sleep=lambda s: None)
    assert "ssh-keygen" in str(e.value) and "ssh-copy-id vasp@cpu1" in str(e.value) and "password" in str(e.value)


def test_qsub_failure_is_reported(fake):
    d = _dft_dir(fake["tmp"], 1)
    (fake["ctl"] / "qsub_fail").write_text("")
    with pytest.raises(RV.RemoteError, match="job submission failed"):
        RV.drive(_spec(fake, d), log=lambda m: None, sleep=lambda s: None)


def test_cancel_deletes_the_queue_jobs_and_stops_the_driver(fake):
    d = _dft_dir(fake["tmp"], 2)
    ctl = fake["ctl"]; (ctl / "hold").write_text("")
    spec = _spec(fake, d)
    (d / "remote_spec_1.json").write_text(json.dumps(spec))
    def sleep(s):
        RV.cancel_run(d, log=lambda m: None)                 # what `bam-prop cancel` does
        time.sleep(0.05)
    with pytest.raises(RV.RemoteError, match="cancelled"):
        RV.drive(spec, log=lambda m: None, sleep=sleep)
    assert sorted((ctl / "qdel.log").read_text().split()) == ["1.fakepbs", "2.fakepbs"]
    assert not list((ctl / "q").glob("*.fakepbs"))
    # retry after the cancel: a new driver ignores the old cancel marker and submits again
    (ctl / "hold").unlink()
    time.sleep(1.1)
    assert RV.drive(spec, log=lambda m: None, sleep=lambda s: time.sleep(0.05))["finished"] == 2


def test_direct_run_without_a_queue(fake):
    d = _dft_dir(fake["tmp"], 2)
    res = RV.drive(_spec(fake, d, scheduler="none"), log=lambda m: None, sleep=lambda s: time.sleep(0.05))
    assert res == dict(finished=2, failed=[])
    rroot = Path(fake["r"]["workdir"]) / RV.run_id(d, "al_run")
    assert (rroot / "s0000" / "JOBID").read_text().startswith("pid:")


def test_new_selection_never_reuses_old_remote_results(fake):
    d = _dft_dir(fake["tmp"], 1)
    a = RV.run_id(d, "al_run")
    (d / "manifest.json").write_text((d / "manifest.json").read_text().replace('"n": 1', '"n": 1, "x": 2'))
    assert RV.run_id(d, "al_run") != a


# ---------------------------------------------------------------- check-dft / check / steps
def test_check_dft_lists_every_item_in_korean(fake, capsys, tmp_path):
    r = fake["r"]
    site = tmp_path / "site.yaml"
    remote = {k: r[k] for k in ("host", "user", "workdir", "potcar_dir", "scheduler", "queue", "cores", "walltime", "cmd_std", "cmd_gam", "ssh_bin")}
    site.write_text(yaml.safe_dump({"python": "python3", "dft": {"vasp": {"remote": remote, "potcar_map": {"Al": "Al_test", "Mg": "Al_test", "Si": "Al_test"}}}}))
    assert main(["check-dft", "--site", str(site)]) == 0
    out = capsys.readouterr().out
    for s in ("[OK] SSH login", "[OK] queue commands (pbs: qsub, qstat, qdel)", "[OK] VASP executable", "[OK] POTCAR", "[OK] remote work folder writable", "remote VASP ready"):
        assert s in out, s
    remote.update(scheduler="slurm", cmd_std="vasp_missing", setup=["export PATH=$FAKEBIN"])     # a computer without SLURM commands
    site.write_text(yaml.safe_dump({"python": "python3", "dft": {"vasp": {"remote": remote}}}))
    assert main(["check-dft", "--site", str(site)]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] queue commands (slurm" in out and "[FAIL] VASP executable" in out and "[FAIL] POTCAR" in out and "Mg_pv, Si" in out        # al_pbe flavours by default
    (fake["ctl"] / "denied").write_text("")
    assert main(["check-dft", "--site", str(site)]) == 1
    assert "ssh-copy-id" in capsys.readouterr().out


def test_label_step_drives_the_remote_computer(tmp_path):
    from test_loop import _files
    site, models = _files(tmp_path, pkl="/fake/al.pkl")
    s = yaml.safe_load(Path(site).read_text())
    s["dft"]["vasp"] = {"remote": dict(host="cpu1", user="vasp", workdir="/home/vasp/bp", potcar_dir="/home/vasp/pot", scheduler="pbs",
                                       queue="q", cores=40, walltime="24:00:00", cmd_std="mpirun -np 40 vasp_std", cmd_gam="mpirun -np 40 vasp_gam",
                                       max_parallel=4)}
    Path(site).write_text(yaml.safe_dump(s))
    c = tmp_path / "al.yaml"
    c.write_text(f"system: aluminum\nname: al_remote\nmodel: al_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 "structure: {type: fcc, supercell: [2,2,2]}\ntargets: {C12: 10}\nloop: {enabled: true, dft: {n_jobs: 2}}\n")
    assert main(["run", str(c)]) == 0
    d = tmp_path / "runs" / "al_remote" / "loop" / "dft"
    lab = (d / "job_label_2.sh").read_text()
    assert "-m bamprop.loop.remote_vasp remote_spec_2.json" in lab and "vasp_std" not in lab.split("set -o pipefail")[1].split("remote_vasp")[0]
    spec = json.loads((d / "remote_spec_2.json").read_text())
    assert spec["remote"]["cmd"] == "mpirun -np 40 vasp_std" and spec["remote"]["scheduler"] == "pbs" and spec["parallel"] == 4
    assert spec["remote"]["potcar_map"] == {"Mg": "Mg_pv"}              # the protocol's flavours when the site gives none


def test_approval_and_auto_approve_name_the_cpu_computer(tmp_path):
    from test_loop_review import _steps_ctx
    from bamprop.loop import steps as ST
    ctx, S = _steps_ctx(tmp_path / "a", loop={"approve": "auto", "approve_max_gpu_hours": 100})
    ctx.site["dft"] = {"vasp": {"remote": dict(host="cpu1", user="vasp", workdir="/w", scheduler="pbs", cmd_std="mpirun -np 40 vasp_std", max_parallel=3)}}
    prot = DFT.load_protocol("al_pbe")
    assert "CPU computer vasp@cpu1 over SSH" in ST.where_text(ctx, prot, 1) and "up to 3 job(s)" in ST.where_text(ctx, prot, 1)
    sel = ctx.workdir / "loop" / "03_select"; sel.mkdir(parents=True, exist_ok=True)
    cost = dict(gpu_hours=2.0, atoms_min=108, atoms_max=108, runs_on=dict(kind="remote", host="vasp@cpu1", max_parallel=3))
    (sel / "selection.json").write_text(json.dumps(dict(n_selected=4, n_uncertain=2, n_coverage=2, protocol="al_pbe",
                                                        cost=dict(cost, cpu_hours=150.0, wall_hours=50.0, gpu_hours=0.0))))
    (ctx.workdir / "loop" / "decision.json").write_text(json.dumps({"why": "x", "uncertainty": {"active": False, "uncertain_pct": None}}))
    S["approve"].request(ctx)
    req = (ctx.workdir / "loop" / "APPROVAL_REQUEST.md").read_text()
    assert "Where it runs: CPU computer vasp@cpu1" in req and "about 150.0 CPU-h (job hours on the CPU computer vasp@cpu1, ~50.0 h" in req
    assert "this GPU is not used" in req and "GPU-hours" not in req
    assert "Uncertain frames: not evaluated (the model has no committee)" in req and "None %" not in req
    assert S["approve"].auto_approve(ctx) is True                       # CPU budget: 150 <= approve_max_cpu_hours 200 (GPU budget not used)
    (ctx.workdir / "loop" / "APPROVED").unlink()
    ctx.cfg["loop"]["approve_max_cpu_hours"] = 100
    assert S["approve"].auto_approve(ctx) is False
    ok, why = ST.auto_approve_decision(ctx.cfg["loop"], json.loads((sel / "selection.json").read_text()), True)
    assert not ok and "150.0 CPU-h exceeds loop.approve_max_cpu_hours 100" in why


def test_select_raises_two_structures_to_three_and_costs_cpu_hours(tmp_path):
    from ase.build import bulk
    from bamprop.loop import frames as FR
    from test_loop_review import _steps_ctx
    ctx, S = _steps_ctx(tmp_path / "a", loop={"select": {"n_structures": 2, "min_dist_labelled_A": 0}})
    ctx.site["dft"] = {"vasp": {"remote": dict(host="cpu1", user="vasp", workdir="/w", scheduler="pbs", cmd_std="mpirun -np 40 vasp_std", max_parallel=2)}}
    pool = []
    for k in range(6):
        a = bulk("Al", "fcc", a=4.05, cubic=True).repeat(2); a.rattle(0.05, seed=k); pool.append(a)
    d = ctx.workdir / "loop" / "02_pool"; d.mkdir(parents=True, exist_ok=True)
    FR.write_extxyz(d / "pool.extxyz", pool)
    out = S["select"].run(ctx)
    assert out["n_requested"] == 3 and out["n_selected"] == 3                # 2 would fail merge only after the DFT (v1.3)
    assert out["cost"]["cpu_hours"] > 0 and out["cost"]["gpu_hours"] == 0.0 and out["cost"]["runs_on"]["host"] == "vasp@cpu1"
    assert "n_structures 2 raised to 3" in (ctx.workdir / "bamprop.log").read_text()
    g = S["select"].verify(ctx)
    assert g["pass"] and "CPU-h" in [c for c in g["checks"] if c["name"] == "structures"][0]["detail"]


def test_remote_cost_is_cpu_job_hours():
    from ase.build import bulk
    prot = DFT.load_protocol("al_pbe")
    fr = [bulk("Al", "fcc", a=4.05, cubic=True).repeat(3)] * 4                       # 108 atoms
    r = dict(max_parallel=2)
    c = DFT.estimate_cpu_cost(fr, prot, r)
    one = 30 * 1.08 ** 2.5 / 60
    assert abs(c["cpu_hours"] - 4 * one) < 1e-9 and abs(c["wall_hours"] - 2 * one) < 1e-9 and c["gpu_hours"] == 0.0
    assert abs(DFT.estimate_cpu_cost(fr, prot, dict(r, cost_min_per_100_atoms=60))["cpu_hours"] - 8 * one) < 1e-9   # site anchor wins
    assert DFT.cost_text({"gpu_hours": 1.84}) == "about 1.8 GPU-h"


def test_a_second_dft_block_in_site_yaml_is_merged(tmp_path):
    from bamprop.registry import load_site
    f = tmp_path / "site.yaml"
    f.write_text("python: python3\ndft:\n  pyscf:\n    python: /env/bin/python\n"
                 "dft:\n  vasp:\n    remote:\n      host: cpu1\n      workdir: /w\n      scheduler: pbs\n")
    s = load_site(str(f))
    assert s["dft"]["pyscf"]["python"] == "/env/bin/python" and s["dft"]["vasp"]["remote"]["host"] == "cpu1"


