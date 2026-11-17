"""User config (YAML) loading, validation and defaults.

The user only touches this file. Everything model/site specific lives in the registry.
"""
import copy, os
from pathlib import Path
import numpy as np
import yaml

SYSTEMS = ("aluminum", "polymer", "quinone", "electrolyte")

AL_PROPERTIES = ("lattice", "elastic_0K", "elastic_finite_T")
POLY_PROPERTIES = ("density", "bulk_modulus", "static", "tg", "dynamics", "elastic")
QUINONE_PROPERTIES = ("vertical", "adiabatic")
ELECTROLYTE_PROPERTIES = ("conductivity",)

DEFAULTS = {
    "aluminum": {
        "temperature_K": 300.0,
        "properties": list(AL_PROPERTIES),
        "params": {
            "symmetry": "auto",           # auto | cubic | full
            "strains": [-0.010, -0.005, 0.005, 0.010],
            "timestep_ps": 0.002,
            "npt_equil_steps": 4000,
            "npt_avg_steps": 4000,
            "deform_equil_steps": 2000,
            "deform_prod_steps": 8000,
            "minimize": {"etol": 1e-12, "ftol": 1e-10, "maxiter": 5000, "maxeval": 50000},
            "seed": 12345,
            "walltime_h": {"relax0K": 6, "static0K": 24, "npt": 24, "deform": 24},
        },
    },
    "polymer": {
        "temperature_K": 300.0,
        "properties": ["density", "bulk_modulus"],
        "params": {
            "init_density": 0.30,
            "T_hi_K": 600.0,
            "nvt_ps": 100, "npt_ps": 200, "cool_ps": 200, "prod_ps": 500,
            "timestep_ps": 0.001,
            "dump_every_ps": 10,
            "restart_every_steps": 100000,
            "pressure_bar": 1.0,
            "tg": {"T_hi": None, "T_lo": None, "dT": 50, "ramp_ps": 20, "eq_ps": 30, "meas_ps": 80, "cell_atoms": 1700},
            "dynamics": {"T": None, "T_hi": None, "prod_ps": 1000, "cell_atoms": 1700, "nvt_ps": 20, "comp_ps": 60, "ramp_ps": 40, "eq_ps": 100},
            "elastic": {"strain": 0.01, "relax_ps": 5, "avg_ps": 20, "T": 300.0},
            "static": {"n_rdf_frames": 30, "n_ffv_frames": 5},
            "walltime_h": {"equil": 192, "tg": 72, "dynamics": 72, "elastic": 30},
        },
    },
}


DEFAULTS["quinone"] = {
    "properties": list(QUINONE_PROPERTIES),
    "params": {
        "optimizer": {"fmax_fire": 0.05, "fmax": 0.01, "max_fire": 300, "max_lbfgs": 1000},   # as in the adsorption-260803 validation
        "merge_tol_meV": 5.0,                  # relaxed structures closer than this (same skeleton) are one minimum
        "walltime_h": {"vertical": 4, "relax": 24},
    },
}


DEFAULTS["electrolyte"] = {
    "properties": ["conductivity"],
    "mobile_ion": "auto",                     # auto = first of Li, Na, K, Ag, Cu, Mg, Zn, Ca, F present
    "temperatures_K": [500.0, 600.0, 700.0, 800.0],
    "report_T_K": 300.0,                      # sigma is extrapolated (Arrhenius) to this temperature
    "params": {
        "cell": "auto",                       # auto (aniso for orthogonal cells, tri otherwise) | iso | aniso | tri
        "timestep_ps": 0.001,
        "npt_ps": 20, "nvt_ps": 10, "prod_ps": 200,
        "dump_every_ps": 0.1,                 # mobile-ion positions for the MSD
        "n_snapshots": 50,                    # all-atom snapshots of the production run (+10 from NPT): frames for a student (bam-prop distill)
        "msd_fit_range": [0.1, 1.0],          # fit window as fractions of the largest MSD lag (= half the production run)
        "n_blocks": 4,                        # error bar of D from block averages
        "min_msd_A2": 4.0,                    # below this the ions did not hop: the temperature is not used for Arrhenius
        "haven_ratio": 1.0,
        "ion_charge": None,                   # None = formal charge of the mobile ion
        "seed": 2468,
        "minimize": {"etol": 1e-10, "ftol": 1e-8, "maxiter": 5000, "maxeval": 50000},
        "walltime_h": {"relax": 6, "md": 72},
    },
}


class ConfigError(ValueError):
    pass


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def default_executor(site, base_dir=None):
    """slurm only when the site has a SLURM partition, else local (a single offline PC has no scheduler; a config without
    `executor:` used to default to slurm and failed there, ops_delivery_v2 4-1)."""
    try:
        from .registry import load_site
        s = str(site)
        if base_dir and ("/" in s or s.endswith((".yaml", ".yml"))):
            s = os.path.normpath(_resolve(s, base_dir))
        return "slurm" if (load_site(s).get("slurm") or {}).get("partition") else "local"
    except Exception:
        return "slurm"


def load_config(path):
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    cfg = validate(raw, base_dir=path.parent.resolve())   # absolute: steps run with cwd = workdir, so a relative base broke reference.table (2026-10-09)
    cfg["_config_path"] = str(path.resolve())
    # paths written in a config are relative to the config file, not to wherever the command is typed
    for key in ("models_file", "workdir"):
        if cfg.get(key):
            cfg[key] = os.path.normpath(_resolve(cfg[key], path.parent.resolve()))
    if "/" in str(cfg.get("site", "")) or str(cfg.get("site", "")).endswith((".yaml", ".yml")):     # a site FILE (not a built-in site name)
        cfg["site"] = os.path.normpath(_resolve(cfg["site"], path.parent.resolve()))
    if cfg.get("loop", {}).get("registry_file"):
        cfg["loop"]["registry_file"] = os.path.normpath(_resolve(cfg["loop"]["registry_file"], path.parent.resolve()))
    return cfg


def validate(raw, base_dir=None):
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping")
    system = raw.get("system")
    if system not in SYSTEMS:
        raise ConfigError(f"'system' must be one of {SYSTEMS}, got {system!r}")
    cfg = _merge(DEFAULTS[system], raw)
    cfg["system"] = system
    if not cfg.get("name"):
        raise ConfigError("'name' is required (used as run directory name)")
    if not cfg.get("model"):
        raise ConfigError("'model' is required (see `bam-prop models`)")
    cfg.setdefault("site", os.environ.get("BAMPROP_SITE", "local"))
    if not cfg.get("executor"):
        cfg["executor"] = default_executor(cfg["site"], base_dir)
    if cfg["executor"] not in ("slurm", "local", "dry"):
        raise ConfigError("executor must be slurm | local | dry")
    cfg.setdefault("workdir", None)
    cfg.setdefault("reference", {})
    cfg.setdefault("max_concurrent_jobs", 4)
    cfg.setdefault("poll_seconds", 300)
    _validate_loop(cfg, system)

    st = cfg.get("structure")
    if not isinstance(st, dict) or "type" not in st:
        raise ConfigError("'structure' mapping with 'type' is required")
    props = cfg["properties"]
    if isinstance(props, str):
        props = [props]
    cfg["properties"] = list(props)
    allowed = {"aluminum": AL_PROPERTIES, "polymer": POLY_PROPERTIES, "quinone": QUINONE_PROPERTIES,
               "electrolyte": ELECTROLYTE_PROPERTIES}[system]
    bad = [p for p in cfg["properties"] if p not in allowed]
    if bad:
        raise ConfigError(f"unknown properties {bad}; allowed: {allowed}")

    if system == "aluminum":
        _validate_al(cfg, base_dir)
    elif system == "polymer":
        _validate_poly(cfg, base_dir)
    elif system == "electrolyte":
        _validate_electrolyte(cfg, base_dir)
    else:
        _validate_quinone(cfg, base_dir)
    return cfg


TARGET_KEYS = {"aluminum": ("a", "C11", "C12", "C44", "C13", "C33", "C66", "K", "G", "E"), "polymer": ("density", "tg"),
               "quinone": ("E_adiab", "E_vert"), "electrolyte": ("sigma", "Ea")}    # quinone: MAE vs the DFT reference table as % of the mean |reference|
TRIGGERS = ("accuracy", "uncertainty", "novelty")


def _validate_loop(cfg, system):
    """Closed loop: accuracy targets (% error vs reference) + learning-loop settings (see loop/steps.py)."""
    from .loop.steps import LOOP_DEFAULTS
    tg = cfg.get("targets") or {}
    if not isinstance(tg, dict):
        raise ConfigError("'targets' must be a mapping property -> allowed |error| in percent")
    base = lambda k: k[:-3] if k.endswith("_0K") else k[:-2] if k.endswith("_T") else k      # quinone keys have '_' themselves
    bad = [k for k in tg if base(k) not in TARGET_KEYS[system]]
    if bad:
        raise ConfigError(f"unknown targets {bad}; allowed for {system}: {TARGET_KEYS[system]} (optionally with _0K / _T)")
    cfg["targets"] = {k: float(v) for k, v in tg.items()}
    raw = cfg.get("loop")
    if raw in (None, False):
        raw = {}
    if raw is True:
        raw = {"enabled": True}
    if not isinstance(raw, dict):
        raise ConfigError("'loop' must be a mapping (or true/false)")
    unknown = [k for k in raw if k not in LOOP_DEFAULTS and k not in ("registry_file", "auto_rerun")]
    if unknown:
        raise ConfigError(f"unknown loop settings {unknown}; known: {sorted(LOOP_DEFAULTS)}")
    if str(raw.get("approve", "manual")).lower() not in ("manual", "auto"):
        raise ConfigError(f"loop.approve must be manual or auto (got {raw.get('approve')!r})")
    L = _merge(LOOP_DEFAULTS, raw)
    if isinstance(raw.get("distill"), bool):
        L["distill"] = _merge(LOOP_DEFAULTS["distill"], {"enabled": raw["distill"]})
    bad = [t for t in L["triggers"] if t not in TRIGGERS]
    if bad:
        raise ConfigError(f"loop.triggers: unknown {bad} ({' | '.join(TRIGGERS)})")
    if L["enabled"] and "accuracy" in L["triggers"] and not cfg["targets"] and not any(t in L["triggers"] for t in ("uncertainty", "novelty")):
        raise ConfigError("loop.triggers=[accuracy] needs 'targets' (e.g. targets: {C12: 10})")
    if int(L["select"]["n_structures"]) < 2:
        raise ConfigError("loop.select.n_structures must be >= 2 (the selection uses at least 3: 1 validation + 2 new training labels)")
    cfg["loop"] = L


def _resolve(p, base_dir):
    p = Path(os.path.expanduser(str(p)))
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    return str(p)


def substitution_counts(n, fractions):
    """Atoms actually substituted (same rounding as builders.al_cell.substitute) and the realized percentage."""
    return {el: dict(n=int(round(f * n)), target_pct=100 * f, real_pct=100 * int(round(f * n)) / n) for el, f in fractions.items()}


def suggest_supercell(fractions, tol_rel=0.05, kmax=12):
    """Smallest k x k x k fcc supercell whose rounded counts are within tol_rel of every target fraction."""
    for k in range(2, kmax + 1):
        c = substitution_counts(4 * k ** 3, fractions)
        if all(v["n"] > 0 and abs(v["real_pct"] - v["target_pct"]) <= tol_rel * v["target_pct"] for v in c.values()):
            return [k, k, k]
    return [kmax] * 3


def _validate_al(cfg, base_dir):
    st = cfg["structure"]
    t = st["type"]
    if t == "fcc":
        st.setdefault("element", "Al")
        st.setdefault("a", 4.05)
        st.setdefault("supercell", [3, 3, 3])
        if len(st["supercell"]) != 3:
            raise ConfigError("structure.supercell must have 3 integers")
    elif t == "file":
        if "path" not in st:
            raise ConfigError("structure.type=file requires 'path'")
        st["path"] = _resolve(st["path"], base_dir)
        if not Path(st["path"]).exists():
            raise ConfigError(f"structure file not found: {st['path']}")
    else:
        raise ConfigError("aluminum structure.type must be fcc | file")
    sub = st.get("substitute")
    if sub:
        if not isinstance(sub, dict):
            raise ConfigError("structure.substitute must be a mapping element->fraction")
        st["substitute"] = {k: float(v) for k, v in sub.items() if k != "seed"}
        st["substitute_seed"] = int(sub.get("seed", 1))
        if t == "fcc":
            comp = substitution_counts(4 * int(np.prod(st["supercell"])), st["substitute"])
            st["realized"] = comp
            if sum(v["n"] for v in comp.values()) > 4 * int(np.prod(st["supercell"])):
                raise ConfigError("structure.substitute: the fractions add up to more than the whole cell")
            zero = [k for k, v in comp.items() if v["n"] == 0]
            if zero:
                raise ConfigError(f"structure.substitute: {', '.join(zero)} gives 0 atoms in a {4 * int(np.prod(st['supercell']))}-atom cell "
                                  f"(supercell {st['supercell']}); use a larger supercell (suggested {suggest_supercell(st['substitute'])}) or a larger fraction")
    p = cfg["params"]
    if p["symmetry"] not in ("auto", "cubic", "full"):
        raise ConfigError("params.symmetry must be auto | cubic | full")
    if len(p["strains"]) < 2:
        raise ConfigError("params.strains needs at least 2 values")
    if "elastic_finite_T" in cfg["properties"] and not isinstance(cfg["temperature_K"], (int, float)):
        raise ConfigError("temperature_K must be a number")


def _validate_poly(cfg, base_dir):
    st = cfg["structure"]
    t = st["type"]
    if t == "smiles":
        if "smiles" not in st:
            raise ConfigError("structure.type=smiles requires 'smiles' (full oligomer)")
    elif t == "repeat":
        for k in ("repeat", "dp"):
            if k not in st:
                raise ConfigError(f"structure.type=repeat requires '{k}'")
        st.setdefault("head", "")
        st.setdefault("tail", "")
        st["smiles"] = st["head"] + st["repeat"] * int(st["dp"]) + st["tail"]
    elif t == "unit":
        for k in ("unit", "dp"):
            if k not in st:
                raise ConfigError(f"structure.type=unit requires '{k}' (repeat unit with two attachment points, e.g. unit: '*CCO*', dp: 20)")
        from .chem_tools import oligomer_from_unit, ChemError
        try:
            st["smiles"] = oligomer_from_unit(st["unit"], st["dp"])
        except ChemError as e:
            raise ConfigError(f"structure.unit: {e}")
    elif t == "file":
        if "path" not in st:
            raise ConfigError("structure.type=file requires 'path'")
        st["path"] = _resolve(st["path"], base_dir)
        if not Path(st["path"]).exists():
            raise ConfigError(f"structure file not found: {st['path']}")
    else:
        raise ConfigError("polymer structure.type must be unit | smiles | repeat | file")
    if t != "file":
        if "n_chains" not in st and "target_atoms" not in st:
            st["target_atoms"] = 5000
        st.setdefault("n_conformers", 12)
        st.setdefault("seed", 4321)
    st.setdefault("family", "auto")
    if st["family"] not in ("auto", "aromatic", "aliphatic"):
        raise ConfigError("structure.family must be auto | aromatic | aliphatic")
    if "density" not in cfg["properties"]:
        cfg["properties"].insert(0, "density")
    # tg / dynamics need experimental Tg for temperature choice unless user gives them explicitly
    p = cfg["params"]
    if "tg" in cfg["properties"] and p["tg"]["T_hi"] is None:
        p["tg"]["T_hi"] = 650.0 if cfg.get("tg_exp_K", 300) >= 300 else 450.0
    if "tg" in cfg["properties"] and p["tg"]["T_lo"] is None:
        p["tg"]["T_lo"] = 250.0 if cfg.get("tg_exp_K", 300) >= 300 else 150.0
    if "tg" in cfg["properties"]:
        npts = int((float(p["tg"]["T_hi"]) - float(p["tg"]["T_lo"])) // float(p["tg"]["dT"])) + 1
        if npts < 6:
            raise ConfigError(f"params.tg gives only {npts} temperature points ((T_hi-T_lo)/dT+1); the bilinear Tg fit needs at least 6")
    if "dynamics" in cfg["properties"] and p["dynamics"]["T"] is None:
        tg = cfg.get("tg_exp_K")
        p["dynamics"]["T"] = float(cfg["temperature_K"]) if (tg is None or tg < cfg["temperature_K"]) else float(tg) + 130.0
    if "dynamics" in cfg["properties"] and p["dynamics"]["T_hi"] is None:
        p["dynamics"]["T_hi"] = max(450.0, p["dynamics"]["T"] + 100.0)


def _validate_quinone(cfg, base_dir):
    st = cfg["structure"]
    t = st["type"]
    if t == "smiles":
        if "smiles" not in st:
            raise ConfigError("structure.type=smiles requires 'smiles' (the neutral quinone; CO2 is attached to each distinct carbonyl O)")
    elif t == "file":
        if "path" not in st:
            raise ConfigError("structure.type=file requires 'path' (extxyz of Q(CO2) complexes, or a folder of <name>/complex.extxyz)")
        st["path"] = _resolve(st["path"], base_dir)
        if not Path(st["path"]).exists():
            raise ConfigError(f"structure path not found: {st['path']}")
    else:
        raise ConfigError("quinone structure.type must be smiles | file")
    ref = cfg.get("reference") or {}
    if ref.get("table"):
        ref["table"] = _resolve(ref["table"], base_dir)
        if not Path(ref["table"]).exists():
            raise ConfigError(f"reference.table not found: {ref['table']}")
    cfg["reference"] = ref


def _validate_electrolyte(cfg, base_dir):
    st = cfg["structure"]
    if st["type"] != "file":
        raise ConfigError("electrolyte structure.type must be file (an ordered crystal: CIF, POSCAR, extxyz or LAMMPS data)")
    if "path" not in st:
        raise ConfigError("structure.type=file requires 'path'")
    st["path"] = _resolve(st["path"], base_dir)
    if not Path(st["path"]).exists():
        raise ConfigError(f"structure file not found: {st['path']}")
    sc = st.get("supercell", "auto")
    if sc != "auto" and (not isinstance(sc, (list, tuple)) or len(sc) != 3 or any(int(x) < 1 for x in sc)):
        raise ConfigError("structure.supercell must be auto or 3 positive integers")
    st.setdefault("supercell", "auto")
    st.setdefault("min_atoms", 400)
    st.setdefault("min_width_A", 12.0)
    Ts = cfg["temperatures_K"]
    if isinstance(Ts, (int, float)):
        Ts = [Ts]
    try:
        Ts = sorted({float(t) for t in Ts})
    except (TypeError, ValueError):
        raise ConfigError("temperatures_K must be a list of numbers")
    if any(t <= 0 for t in Ts):
        raise ConfigError("temperatures_K must be positive")
    if len(Ts) < 2:
        raise ConfigError("temperatures_K needs at least 2 temperatures (Arrhenius fit); 3-5 between ~400 and ~900 K is typical")
    cfg["temperatures_K"] = Ts
    p = cfg["params"]
    if p["cell"] not in ("auto", "iso", "aniso", "tri"):
        raise ConfigError("params.cell must be auto | iso | aniso | tri")
    for k in ("timestep_ps", "npt_ps", "nvt_ps", "prod_ps", "dump_every_ps"):
        if float(p[k]) <= 0:
            raise ConfigError(f"params.{k} must be positive")
    if float(p["prod_ps"]) / float(p["dump_every_ps"]) < 100:
        raise ConfigError("params.prod_ps / params.dump_every_ps gives fewer than 100 frames for the MSD; lengthen prod_ps or dump more often")
    lo, hi = (float(x) for x in p["msd_fit_range"])
    if not (0 <= lo < hi <= 1):
        raise ConfigError("params.msd_fit_range must be [lo, hi] with 0 <= lo < hi <= 1")
    ref = cfg.get("reference") or {}
    bad = [k for k in ref if k not in ("sigma_mS_cm", "Ea_eV")]
    if bad:
        raise ConfigError(f"unknown reference keys {bad} (sigma_mS_cm at report_T_K, Ea_eV)")


def example_text(system):
    from .util import data_path
    p = data_path("examples", f"{system}.yaml")
    return p.read_text()
