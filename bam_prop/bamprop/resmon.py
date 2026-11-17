"""Resource monitor for one job: wall time, peak GPU memory and peak host memory of the job's own processes,
LAMMPS throughput from the logs it wrote. Standard library only; started in the background by every job script:

    python -m bamprop.resmon <job shell pid> resources.json [interval_s]

It samples until the job shell exits (or SIGTERM) and keeps rewriting resources.json, so a killed job still leaves
its last numbers. GPU memory is attributed per process (nvidia-smi --query-compute-apps) and only descendants of
the job shell are counted - a shared GPU does not inflate the number. Users asked for the memory footprint and
the time of every step (2026-10-01): this is where the numbers come from (`bam-prop status`, report).
"""
import json, os, re, subprocess, sys, time, glob, signal


def _children(pid):
    """All descendant pids of pid (via /proc)."""
    kids = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                st = f.read()
            ppid = int(st[st.rfind(")") + 2:].split()[1])
            kids.setdefault(ppid, []).append(int(p))
        except Exception:
            pass
    out, todo = set(), [pid]
    while todo:
        x = todo.pop()
        for c in kids.get(x, []):
            if c not in out:
                out.add(c); todo.append(c)
    return out


def _rss_mb(pids):
    tot = 0
    for p in pids:
        try:
            with open(f"/proc/{p}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        tot += int(line.split()[1]) // 1024
                        break
        except Exception:
            pass
    return tot


def _gpu_mb(pids):
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    tot = 0; seen = False
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in pids:
            try:
                tot += int(float(parts[1])); seen = True
            except ValueError:
                pass
    return tot if seen else 0


def lammps_throughput(folder):
    """Sum of 'Loop time of T on P procs for N steps with M atoms' lines in the LAMMPS logs of a folder."""
    T = N = 0.0; atoms = []
    for f in glob.glob(os.path.join(folder, "log.*")) + glob.glob(os.path.join(folder, "*.log")):
        try:
            with open(f, errors="ignore") as fh:
                for line in fh:
                    m = re.match(r"Loop time of ([\d.]+) on \d+ procs for (\d+) steps with (\d+) atoms", line)
                    if m and int(m.group(2)) > 0:
                        T += float(m.group(1)); N += int(m.group(2)); atoms.append(int(m.group(3)))
        except Exception:
            pass
    if N == 0:
        return None
    nat = max(atoms) if atoms else 0
    return dict(lammps_loop_s=round(T, 1), md_steps=int(N), atoms=nat, ms_per_step=round(1000 * T / N, 3),
                us_per_atom_step=round(1e6 * T / N / max(nat, 1), 3))


def main(argv):
    pid = int(argv[0]); out = argv[1]; dt = float(argv[2]) if len(argv) > 2 else 5.0
    t0 = time.time()
    peak_gpu = 0; peak_rss = 0; gpu_seen = False; n = 0
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *a: stop.__setitem__("flag", True))

    def write(final=False):
        res = dict(wall_s=round(time.time() - t0, 1), gpu_peak_MiB=peak_gpu if gpu_seen else None, host_peak_rss_MB=peak_rss,
                   samples=n, interval_s=dt, final=final, pid=pid)
        th = lammps_throughput(os.path.dirname(os.path.abspath(out)))
        if th:
            res.update(th)
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, out)

    while not stop["flag"] and os.path.exists(f"/proc/{pid}"):
        pids = _children(pid)
        g = _gpu_mb(pids)
        if g is not None:
            gpu_seen = True; peak_gpu = max(peak_gpu, g)
        peak_rss = max(peak_rss, _rss_mb(pids))
        n += 1
        if n % 6 == 0:
            write()
        time.sleep(dt)
    write(final=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
