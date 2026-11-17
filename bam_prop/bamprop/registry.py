"""Model registry + site (cluster) settings.

models.yaml : one entry per deployable MLP (path, backend, cutoff, species order, applicability notes).
sites/<name>.yaml : cluster paths, LAMMPS binaries per backend, modules/env, SLURM defaults.
"""
import os, copy
from pathlib import Path
import yaml
from .util import data_path


class RegistryError(KeyError):
    pass


def _load_yaml(p):
    with open(p) as f:
        return yaml.safe_load(f) or {}


def _deep_merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


class _MergeLoader(yaml.SafeLoader):
    """A key written twice in a site file is merged when both values are mappings: a second `dft:` block pasted under the
    installer's `dft: {pyscf: ...}` (the remote VASP how-to) must not silently drop the pyscf settings (v1.2)."""


def _merge_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    out = {}
    for kn, vn in node.value:
        k, v = loader.construct_object(kn, deep=True), loader.construct_object(vn, deep=True)
        out[k] = _deep_merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


_MergeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _merge_mapping)


def _load_site_yaml(p):
    with open(p) as f:
        return yaml.load(f, Loader=_MergeLoader) or {}


def _rel(value, base):
    """A path written in a registry file is relative to THAT file (so a folder can be copied anywhere). ~ and absolute paths stay."""
    if not value or not isinstance(value, str):
        return value
    v = os.path.expanduser(value)
    return v if os.path.isabs(v) else os.path.normpath(os.path.join(base, v))


def _map_paths(m, fn):
    """Apply fn to every file path of a registry entry (path, pkl, uq.members, train.foundation_model/target/replay)."""
    for k in ("path", "pkl"):
        if m.get(k):
            m[k] = fn(m[k])
    uq = m.get("uq") or {}
    if uq.get("members"):
        uq["members"] = [dict(x, path=fn(x["path"])) if isinstance(x, dict) else fn(x) for x in uq["members"]]
    tr = m.get("train") or {}
    if tr.get("foundation_model"):
        tr["foundation_model"] = fn(tr["foundation_model"])
    for h in ("target", "replay"):
        if isinstance(tr.get(h), dict):
            tr[h] = {k: fn(v) for k, v in tr[h].items()}
    return m


def _anchor_paths(m, base):
    return _map_paths(m, lambda v: _rel(v, base))


def pipeline_root(start):
    """The installation folder above `start` (the first one holding site.yaml), else `start` itself."""
    p = Path(start).resolve()
    for q in [p, *p.parents]:
        if (q / "site.yaml").exists():
            return q
    return p


def relative_paths(m, registry_file):
    """Inverse of _anchor_paths for writing: absolute paths inside the same installation as `registry_file` become
    relative to that file, so the folder can be copied to another computer (2026-10-12: a release unpacked on a PC
    still pointed at the absolute build-server paths and relax0K failed). Paths outside the installation stay absolute."""
    base = Path(registry_file).resolve().parent
    root = pipeline_root(base)

    def fn(v):
        if not isinstance(v, str) or not v:
            return v
        a = os.path.normpath(os.path.expanduser(v))
        if not os.path.isabs(a):
            return v
        try:
            Path(a).relative_to(root)
        except ValueError:
            try:
                Path(os.path.realpath(a)).relative_to(root)
                a = os.path.realpath(a)
            except ValueError:
                return v
        return os.path.relpath(a, base)
    return _map_paths(copy.deepcopy(m), fn)


def missing_model_files(m):
    """Files a resolved model entry needs before anything runs: the deployed file (path) and its checkpoint (pkl)."""
    return [f"{k}: {m[k]}" for k in ("path", "pkl") if m.get(k) and not os.path.exists(os.path.expanduser(str(m[k])))]


def load_models(extra=None):
    models = _load_yaml(data_path("models.yaml")).get("models", {})
    user = os.environ.get("BAMPROP_MODELS")
    for p in [user, extra]:
        if p and Path(p).exists():
            base = str(Path(p).resolve().parent)
            models.update({k: _anchor_paths(v, base) for k, v in (_load_yaml(p).get("models", {}) or {}).items()})
    return models


def get_model(name, extra=None):
    models = load_models(extra)
    if name not in models:
        raise RegistryError(f"model '{name}' not in registry. available: {', '.join(sorted(models))}")
    m = copy.deepcopy(models[name])
    m["name"] = name
    m.setdefault("backend", "pair_bam")
    m.setdefault("bias", [])
    m.setdefault("applicability", "")
    m.setdefault("reference", {})
    if m["backend"] not in ("pair_bam", "mliap", "ase"):
        raise RegistryError(f"model '{name}': backend must be mliap | pair_bam | ase (python calculator, path = checkpoint .pkl)")
    for k in ("path", "species", "system"):
        if k not in m:
            raise RegistryError(f"model '{name}': missing '{k}'")
    if m["backend"] == "pair_bam" and "cutoff" not in m:
        raise RegistryError(f"model '{name}': pair_bam backend needs 'cutoff'")
    m["path"] = os.path.expanduser(m["path"])
    if m.get("pkl"):
        m["pkl"] = os.path.expanduser(m["pkl"])
    return m


def _substitute(site):
    """`vars:` block of a site file -> ${NAME} placeholders everywhere else (values get ~ expanded; $PATH etc. are left alone).
    One short block at the top of site.yaml is then all a new machine has to edit."""
    import re
    vars_ = {k: os.path.expanduser(str(v)) for k, v in (site.pop("vars", None) or {}).items()}
    if not vars_:
        return site

    def sub(x):
        if isinstance(x, str):
            return re.sub(r"\$\{([A-Za-z0-9_]+)\}", lambda m: vars_.get(m.group(1), m.group(0)), x)
        if isinstance(x, list):
            return [sub(i) for i in x]
        if isinstance(x, dict):
            return {k: sub(v) for k, v in x.items()}
        return x
    out = sub(site)
    out["vars"] = vars_
    return out


def load_site(name_or_path):
    p = Path(os.path.expanduser(str(name_or_path)))
    if not p.exists():
        p = data_path("sites", f"{name_or_path}.yaml")
    if not p.exists():
        raise RegistryError(f"site '{name_or_path}' not found (looked for {p})")
    site = _substitute(_load_site_yaml(p))
    site["name"] = p.stem
    site.setdefault("file", str(p))
    site.setdefault("modules", [])
    site.setdefault("pre", [])
    site.setdefault("env", {})
    site.setdefault("slurm", {})
    site["slurm"].setdefault("partition", None)
    site["slurm"].setdefault("gres", "gpu:1")
    site["slurm"].setdefault("cpus", 8)
    site["slurm"].setdefault("mem", None)
    site["slurm"].setdefault("extra", [])
    site.setdefault("python", "python3")
    site.setdefault("lammps", {})
    for k in ("path", "python"):
        if k in site:
            site[k] = os.path.expanduser(site[k])
    return site


def lammps_backend(site, backend):
    lm = site["lammps"].get(backend)
    if not lm or "bin" not in lm:
        raise RegistryError(f"site '{site['name']}' has no LAMMPS binary for backend '{backend}'")
    lm = copy.deepcopy(lm)
    lm["bin"] = os.path.expanduser(lm["bin"])
    lm.setdefault("kokkos", backend == "mliap")
    lm.setdefault("args", "-k on g 1 -sf kk -pk kokkos neigh half newton on" if lm["kokkos"] else "")
    lm.setdefault("env", {})
    lm.setdefault("modules", [])
    return lm


def monitored(body, python):
    """Wrap a job body so bamprop.resmon samples wall time, peak GPU / host memory of the job's processes and the
    LAMMPS throughput into resources.json (read back into state.json by the watcher, shown by status / report)."""
    return "\n".join([f'"{python}" -m bamprop.resmon $$ resources.json 5 >/dev/null 2>&1 &', "RESMON_PID=$!",
                       body, "RESMON_RC=$?", "kill -TERM $RESMON_PID 2>/dev/null; wait $RESMON_PID 2>/dev/null", "exit $RESMON_RC"])


def env_block(site, lm):
    """Shell lines that set up modules and environment for a LAMMPS run on this site."""
    lines = list(site.get("pre", []))
    mods = list(site.get("modules", [])) + list(lm.get("modules", []))
    if mods:
        lines.append("source /etc/profile.d/modules.sh 2>/dev/null")
        lines.append("module purge")
        lines.append("module load " + " ".join(mods))
    env = dict(site.get("env", {}))
    env.update(lm.get("env", {}))
    if site.get("gpu") is not None:
        env.setdefault("CUDA_VISIBLE_DEVICES", str(site["gpu"]))
    for k, v in env.items():
        lines.append(f'export {k}="{v}"')     # kept literal: $PATH etc. expand on the compute node
    return "\n".join(lines)
