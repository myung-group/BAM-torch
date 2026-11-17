import os, json, datetime, subprocess, re
from pathlib import Path


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def write_json(p, obj):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=_jsonable)
    os.replace(tmp, p)


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


def sh(cmd, cwd=None, check=False, timeout=None):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n{r.stderr}")
    return r


def data_path(*parts):
    """Path inside the installed package data directory."""
    return Path(__file__).parent / "data" / Path(*parts)


def template_path(name):
    return Path(__file__).parent / "templates" / name


def render(template_text, **kw):
    """Minimal {{key}} substitution (no jinja dependency). Missing keys raise."""
    def rep(m):
        k = m.group(1).strip()
        if k not in kw:
            raise KeyError(f"template key missing: {k}")
        return str(kw[k])
    return re.sub(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}", rep, template_text)


def log_has_error(logfile):
    p = Path(logfile)
    if not p.exists():
        return "log file missing"
    txt = p.read_text(errors="ignore")
    for pat in ("ERROR", "Traceback", "Segmentation fault", "CUDA out of memory", "Killed"):
        if pat in txt:
            i = txt.find(pat)
            return txt[i:i + 200].split("\n")[0]
    return None


def parse_lammps_thermo(logfile):
    """Return list of (columns, rows[np.ndarray]) for every thermo block in a LAMMPS log."""
    import numpy as np
    blocks, cols, rows = [], None, []
    with open(logfile, errors="ignore") as f:
        for line in f:
            s = line.split()
            if not s:
                continue
            if s[0] == "Step":
                if cols is not None and rows:
                    blocks.append((cols, np.array(rows)))
                cols, rows = s, []
                continue
            if cols is not None:
                if s[0] == "Loop":
                    blocks.append((cols, np.array(rows) if rows else np.zeros((0, len(cols)))))
                    cols, rows = None, []
                    continue
                if len(s) == len(cols):
                    try:
                        rows.append([float(x) for x in s])
                    except ValueError:
                        pass
    if cols is not None and rows:
        blocks.append((cols, np.array(rows)))
    return blocks
