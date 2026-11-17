"""DFT labelling for the learning loop: single-point inputs, job script, result collection.

A *protocol* (data/dft/<name>.yaml) fixes the electronic-structure settings so that new labels are
consistent with the data the model was trained on. Two codes:
  code: vasp   periodic cells (Al, polymer bulk) - POSCAR/INCAR/KPOINTS/POTCAR per folder, OUTCAR back
  code: pyscf  non-periodic molecules/ions (quinone-CO2) - geometry.extxyz + input.json per folder, result.json back,
               computed by gpu4pyscf through the self-contained pyscf_sp.py that is copied next to the folders
The *site* file says how the code is run there (dft.vasp / dft.pyscf).
"""
import os, shutil
from pathlib import Path
import numpy as np
import yaml
from ..util import data_path, write_json, read_json


class DFTError(RuntimeError):
    pass


def load_protocol(name_or_path):
    p = Path(os.path.expanduser(str(name_or_path)))
    if not p.exists():
        p = data_path("dft", f"{name_or_path}.yaml")
    if not p.exists():
        raise DFTError(f"DFT protocol '{name_or_path}' not found (looked for {p})")
    with open(p) as f:
        prot = yaml.safe_load(f)
    prot["name"] = p.stem
    prot.setdefault("code", "vasp")
    if prot["code"] == "vasp":
        prot.setdefault("binary", "std")
        prot.setdefault("kpoints", {"mode": "gamma"})
        prot.setdefault("cost_gpu_min_per_100_atoms", 10.0)
        # k-points are "confirmed" when they copy the training set (kppa / gamma protocols say so with
        # `confirmed: training-set`) or when `bam-prop kconv` has converged them (confirmed: true + kconv: record).
        # Unconfirmed k-points block the labelling step of the loop (loop.dft.require_confirmed_kpoints).
        prot["kpoints_confirmed"] = bool(prot["kpoints"].get("confirmed"))
    elif prot["code"] == "pyscf":
        prot.setdefault("binary", "gpu4pyscf")
        prot.setdefault("cost_gpu_min_per_structure", 2.0)
        prot.setdefault("spin", 0)
        if "pyscf" not in prot:
            raise DFTError(f"protocol {prot['name']}: code=pyscf needs a `pyscf:` settings block")
    else:
        raise DFTError(f"protocol {prot['name']}: code must be vasp or pyscf (got {prot['code']})")
    if prot["code"] == "pyscf":
        prot["kpoints_confirmed"] = True                # molecules: no Brillouin zone
    return prot


def kpoints_unconfirmed_message(prot, site_name=None):
    return (f"DFT protocol '{prot['name']}': k-points ({prot['kpoints']}) are not confirmed - the labels would carry an unknown "
            f"k-point error (stresses of a metal are off by tens of kB at coarse meshes). Run\n"
            f"    bam-prop kconv {prot['name']} --site <site.yaml> --write\n"
            f"(a k-spacing ladder on a small test cell, judged on E / pressure / C11 / C12 / C44; writes kpoints.kspacing + confirmed into the "
            f"protocol), or set loop.dft.require_confirmed_kpoints: false to label anyway.")


def site_dft(site, binary=None, code="vasp"):
    """How this site runs the labelling code: dft.vasp (cmd_std/cmd_gam, POTCARs) or dft.pyscf (python env with gpu4pyscf)."""
    if code == "pyscf":
        d = (site.get("dft") or {}).get("pyscf")
        if not d or not d.get("python"):
            raise DFTError(f"the site settings of this computer ({site.get('file') or site.get('name')}) have no gpu4pyscf python (dft.pyscf.python), "
                           "so the reference (DFT) labels cannot be computed here. Copy <workdir>/loop/dft to a computer with gpu4pyscf, "
                           "run `PYSCF_PYTHON=<python> bash run_all.sh`, copy the finished folder back and run `bam-prop retry <workdir>`. "
                           f"(site '{site.get('name')}' has no dft.pyscf.python)")
        d = dict(d); d["python"] = os.path.expanduser(str(d["python"]))
        return d
    d = (site.get("dft") or {}).get("vasp")
    if d and binary and isinstance(d.get(binary), dict):
        # per-binary override (e.g. the Al labels were made with another build than the polymer ones)
        over = d[binary]
        d = dict(d, **over)
        if "cmd" in over:
            d[f"cmd_{binary}"] = over["cmd"]
    if not d:
        raise DFTError(f"the site settings of this computer ({site.get('file') or site.get('name')}) have no VASP (dft.vasp), so the reference (DFT) "
                       "labels cannot be computed here (VASP is not bundled: commercial licence). Copy <workdir>/loop/dft to a computer with VASP, "
                       "add the POTCARs, run `bash run_all.sh`, copy the finished folder back and run `bam-prop retry <workdir>` "
                       f"(finished OUTCARs are read automatically). (site '{site.get('name')}' has no dft.vasp section)")
    return d


# ---------------------------------------------------------------- inputs
def kpoints_text(atoms, kp):
    mode = kp.get("mode", "gamma")
    if mode == "gamma":
        return "Gamma only\n0\nGamma\n1 1 1\n"
    if mode == "kppa":
        # same floor formula as pymatgen automatic_density used for the existing Al-Mg-Si labels
        kppa = float(kp["kppa"])
        abc = atoms.cell.lengths()
        mult = (kppa / len(atoms) * abc[0] * abc[1] * abc[2]) ** (1.0 / 3.0)
        nd = [int(np.floor(max(mult / l, 1.0))) for l in abc]
        return f"pymatgen with grid density = {kppa:g} / number of atoms\n0\nMonkhorst\n{nd[0]} {nd[1]} {nd[2]}\n"
    centre = "Gamma" if kp.get("centre", "gamma").lower().startswith("g") else "Monkhorst"
    if mode == "mesh":
        # one fixed mesh for every frame: strained copies of one cell must share it, or the k-point error
        # (tens of kB for a metal at coarse meshes) shows up as a fake anisotropic stress (2026-09-23)
        n = [int(v) for v in kp["mesh"]]
        return f"fixed mesh\n0\n{centre}\n{n[0]} {n[1]} {n[2]}\n"
    if mode == "kspacing":
        # VASP KSPACING rule (ceil) applied here so the mesh is visible in KPOINTS; ceil keeps +-3 % strains on one mesh
        ks = float(kp["kspacing"])
        n = [max(1, int(np.ceil(2 * np.pi * r / ks - 1e-9))) for r in atoms.cell.reciprocal().lengths()]
        return f"kspacing {ks:g} 1/A\n0\n{centre}\n{n[0]} {n[1]} {n[2]}\n"
    raise DFTError(f"unknown kpoints mode {mode}")


def _split_potcar(path):
    txt = Path(path).read_text()
    parts = [p + "End of Dataset\n" for p in txt.split("End of Dataset\n") if p.strip()]
    out = {}
    for p in parts:
        for line in p.splitlines():
            if "TITEL" in line:
                el = line.split("=")[1].split()[1].split("_")[0]
                out[el] = p
                break
    return out


def potcar_text(elements, vasp_site):
    """Concatenate per-element POTCARs in the POSCAR species order."""
    chunks = []
    table = {}
    for f in vasp_site.get("potcar_files", []) or []:
        table.update(_split_potcar(os.path.expanduser(f)))
    pdir = vasp_site.get("potcar_dir")
    for el in elements:
        if el in table:
            chunks.append(table[el]); continue
        if pdir:
            flavour = (vasp_site.get("potcar_map") or {}).get(el, el)      # e.g. Mg -> Mg_pv: must be the flavour of the existing labels
            for cand in (Path(os.path.expanduser(pdir)) / flavour / "POTCAR", Path(os.path.expanduser(pdir)) / f"POTCAR_{flavour}"):
                if cand.exists():
                    chunks.append(cand.read_text()); break
            else:
                raise DFTError(f"no POTCAR for {el} under {pdir}")
        else:
            raise DFTError(f"no POTCAR for {el}: set dft.vasp.potcar_dir or potcar_files in the site file")
    return "".join(chunks)


def _pyscf_input(atoms, protocol):
    q = atoms.info.get("charge")
    if q is None:
        if protocol.get("charge") == "fragments":
            raise DFTError(f"structure {atoms.get_chemical_formula()} carries no 'charge' (the protocol takes the total charge from every structure)")
        q = int(protocol.get("charge") or 0)
    return dict(charge=int(q), spin=int(atoms.info.get("spin", protocol.get("spin", 0))), settings=dict(protocol["pyscf"]))


def write_inputs(root, frames, protocol, site=None, species_order=None):
    """One folder per structure: POSCAR / INCAR / KPOINTS (+ POTCAR when the site can provide it) for code=vasp,
    geometry.extxyz + input.json (charge, spin, settings) for code=pyscf (plus pyscf_sp.py at the root)."""
    from ase.io import write
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    rows = []
    if protocol["code"] == "pyscf":
        shutil.copy(Path(__file__).with_name("pyscf_sp.py"), root / "pyscf_sp.py")
        for k, a in enumerate(frames):
            d = root / f"s{k:04d}"
            d.mkdir(exist_ok=True)
            b = a.copy(); b.calc = None
            b.set_cell(None); b.set_pbc(False)                # molecules: no box, as in the training data
            from .frames import scalar_info
            b.info = scalar_info(a.info)
            write(str(d / "geometry.extxyz"), b, format="extxyz")
            inp = _pyscf_input(a, protocol)
            write_json(d / "input.json", inp)
            row = {k2: v for k2, v in b.info.items()}
            row.update(dir=d.name, n_atoms=len(a), charge=inp["charge"], spin=inp["spin"], elements=sorted(set(a.get_chemical_symbols())))
            rows.append(row)
        write_json(root / "manifest.json", dict(protocol=protocol["name"], code="pyscf", n=len(rows), structures=rows))
        return rows
    vs = (site or {}).get("dft", {}).get("vasp") if site else None
    if vs is not None:            # POTCAR flavours: the protocol's (those of the training labels) unless the site overrides an element
        vs = dict(vs, potcar_map=dict(protocol.get("potcar_map") or {}, **(vs.get("potcar_map") or {})))
    if vs and vs.get("remote"):
        vs = None                           # remote VASP (dft.vasp.remote): the POTCAR is assembled on the VASP computer
    for k, a in enumerate(frames):
        d = root / f"s{k:04d}"
        d.mkdir(exist_ok=True)
        order = [s for s in (species_order or sorted(set(a.get_chemical_symbols()))) if s in set(a.get_chemical_symbols())]
        idx = [i for s in order for i in np.where(np.array(a.get_chemical_symbols()) == s)[0]]
        b = a[idx]
        write(str(d / "POSCAR"), b, format="vasp", direct=True, sort=False)
        (d / "INCAR").write_text(protocol["incar"])
        (d / "KPOINTS").write_text(kpoints_text(b, protocol["kpoints"]))
        np.save(d / "order.npy", np.array(idx))
        if vs:
            try:
                (d / "POTCAR").write_text(potcar_text(order, vs))
            except (DFTError, OSError):
                pass                        # reported by the label step; inputs stay usable elsewhere
        rows.append(dict(dir=d.name, n_atoms=len(a), elements=order, **{k2: v for k2, v in a.info.items()
                                                                         if isinstance(v, (int, float, str, bool))}))
    write_json(root / "manifest.json", dict(protocol=protocol["name"], n=len(rows), structures=rows))
    return rows


def write_run_all(root, protocol):
    """Portable runner for a site that is not driven by bamprop: `VASP_CMD="mpirun -np 1 vasp_std" bash run_all.sh`
    (code=vasp) or `PYSCF_PYTHON=/env/bin/python bash run_all.sh` (code=pyscf)."""
    f = Path(root) / "run_all.sh"
    if protocol["code"] == "pyscf":
        f.write_text(f"""#!/bin/bash
# gpu4pyscf single points for a bamprop learning loop (protocol {protocol['name']}). Finished folders (result.json) are skipped.
: "${{PYSCF_PYTHON:?set PYSCF_PYTHON to a python with gpu4pyscf-cuda12x, cupy, pyscf, ase}}"
for d in s[0-9]*/; do
  [ -f "$d/result.json" ] && continue
  ( cd "$d" && $PYSCF_PYTHON ../pyscf_sp.py . > out.txt 2>&1 )
  echo "$d done $(date +%T)"
done
""")
        os.chmod(f, 0o755)
        return f
    f.write_text(f"""#!/bin/bash
# DFT single points for a bamprop learning loop (protocol {protocol['name']}, needs vasp_{protocol['binary']}).
# Every folder needs a POTCAR in the element order of its POSCAR (line 6). Finished folders are skipped.
: "${{VASP_CMD:?set VASP_CMD, e.g. VASP_CMD='mpirun -np 1 vasp_{protocol['binary']}'}}"
for d in s[0-9]*/; do
  if grep -q "Total CPU time used" "$d/OUTCAR" 2>/dev/null; then continue; fi
  [ -f "$d/POTCAR" ] || {{ echo "$d: POTCAR missing"; continue; }}
  ( cd "$d" && $VASP_CMD > out.txt 2>&1; rm -f WAVECAR CHGCAR CHG vaspout.h5 PROCAR EIGENVAL DOSCAR vasprun.xml )
  echo "$d done $(date +%T)"
done
""")
    os.chmod(f, 0o755)
    return f


def host_mem_gb(protocol, n_atoms):
    """Host RAM (GB) one single point of n_atoms needs, from the protocol's measured anchor (host_mem_gb_ref at
    host_mem_ref_atoms, scaled ~N^host_mem_exponent); None when the protocol has no anchor."""
    ref = protocol.get("host_mem_gb_ref")
    if not ref or not n_atoms:
        return None
    return float(ref) * (float(n_atoms) / float(protocol.get("host_mem_ref_atoms", 100))) ** float(protocol.get("host_mem_exponent", 3))


def mem_available_gb(meminfo="/proc/meminfo"):
    """(MemAvailable, MemTotal) of this machine in GB, or (None, None)."""
    try:
        kv = {l.split(":")[0]: float(l.split()[1]) / 1024 ** 2 for l in open(meminfo) if l.split()[1:2]}
        return kv.get("MemAvailable"), kv.get("MemTotal")
    except (OSError, ValueError, IndexError):
        return None, None


def estimate_cpu_cost(frames, protocol, remote):
    """Remote VASP (dft.vasp.remote): CPU-computer job hours, the sum of the per-structure wall times of jobs of the site's size
    (same ~N^2.5 scaling). Anchor: remote.cost_min_per_100_atoms, else the protocol's cost_cpu_min_per_100_atoms, else 5x the
    GPU anchor. wall_hours: rough time to finish with max_parallel jobs at a time."""
    c = float(remote.get("cost_min_per_100_atoms") or protocol.get("cost_cpu_min_per_100_atoms")
              or 5.0 * float(protocol.get("cost_gpu_min_per_100_atoms") or 10.0))
    per = [c * (len(a) / 100.0) ** 2.5 / 60.0 for a in frames]
    par = max(1, int(remote.get("max_parallel") or 1))
    return dict(cpu_hours=sum(per), wall_hours=max(sum(per) / par, max(per, default=0.0)), gpu_hours=0.0)


def cost_text(cost):
    """'about 1.8 GPU-h', or for remote VASP 'about 12.0 CPU-h (job hours on the CPU computer u@h, ~3.0 h with 4 at a time)'."""
    cost = cost or {}
    if cost.get("cpu_hours") is not None:
        ro = cost.get("runs_on") or {}
        return (f"about {float(cost['cpu_hours']):.1f} CPU-h (job hours on the CPU computer {ro.get('host', '?')}, "
                f"~{float(cost.get('wall_hours') or 0):.1f} h with up to {ro.get('max_parallel', 1)} job(s) at a time; this GPU is not used)")
    return f"about {float(cost.get('gpu_hours') or 0):.1f} GPU-h"


def estimate_cost(frames, protocol):
    """Rough GPU-hours: cost scales ~N^2.5 from a per-100-atom anchor (k-point cost folded into the anchor);
    molecules (pyscf): ~N^2 from a per-structure anchor at 25 atoms. pyscf protocols with a memory anchor also give the
    host RAM of the largest structure (host_mem_gb_max)."""
    if protocol["code"] == "pyscf":
        c = float(protocol["cost_gpu_min_per_structure"])
        mins = sum(c * (len(a) / 25.0) ** 2 for a in frames)
        out = dict(gpu_hours=mins / 60.0, n_structures=len(frames), atoms_min=int(min(len(a) for a in frames)) if frames else 0,
                   atoms_max=int(max(len(a) for a in frames)) if frames else 0)
        mem = host_mem_gb(protocol, out["atoms_max"])
        if mem is not None:
            out["host_mem_gb_max"] = round(mem, 1)
        return out
    c = float(protocol["cost_gpu_min_per_100_atoms"])
    mins = sum(c * (len(a) / 100.0) ** 2.5 for a in frames)
    return dict(gpu_hours=mins / 60.0, n_structures=len(frames), atoms_min=int(min(len(a) for a in frames)) if frames else 0,
                atoms_max=int(max(len(a) for a in frames)) if frames else 0)


def run_script(protocol, vasp_site, chunk, n_chunks):
    """Bash body: run the code in every folder of this chunk, skipping finished ones (resumable)."""
    if protocol["code"] == "pyscf":
        py = vasp_site["python"]
        return f"""i=0
for d in s[0-9]*/; do
  i=$((i+1))
  [ $(( (i-1) % {n_chunks} )) -eq {chunk} ] || continue
  [ -f "$d/result.json" ] && continue
  ( cd "$d" && {py} ../pyscf_sp.py . > out.txt 2>&1 ) || echo "[label] $d: pyscf_sp exit $? (see $d/out.txt)"
  echo "[label] $d done $(date +%T)"
done
echo "LABEL_CHUNK_COMPLETE {chunk}"
"""
    binary = vasp_site.get(f"cmd_{protocol['binary']}") or vasp_site.get("cmd")
    if not binary:
        raise DFTError(f"site dft.vasp needs cmd_{protocol['binary']} (how to launch vasp_{protocol['binary']})")
    return f"""i=0
for d in s[0-9]*/; do
  i=$((i+1))
  [ $(( (i-1) % {n_chunks} )) -eq {chunk} ] || continue
  if grep -q "Total CPU time used" "$d/OUTCAR" 2>/dev/null; then continue; fi
  [ -f "$d/POTCAR" ] || {{ echo "[label] $d: POTCAR missing"; continue; }}
  ( cd "$d" && {binary} > out.txt 2>&1; rm -f WAVECAR CHGCAR CHG vaspout.h5 PROCAR EIGENVAL DOSCAR vasprun.xml )
  echo "[label] $d done $(date +%T)"
done
echo "LABEL_CHUNK_COMPLETE {chunk}"
"""


# ---------------------------------------------------------------- results
def _converged(outcar_text, nelm):
    if "Total CPU time used" not in outcar_text:
        return False, "not finished"
    import re
    its = re.findall(r"Iteration\s+1\(\s*(\d+)\)", outcar_text)
    if its and int(its[-1]) >= int(nelm):
        return False, f"SCF hit NELM={nelm}"
    return True, "ok"


def _ase_readable(outcar):
    """VASP >= 6.4 prints a 'SHA256 = <hash> Al/POTCAR' line after each POTCAR title (in OUTCAR and POTCAR);
    ase 3.25 parses it as a species and fails with KeyError('Al/<hash>'). Read a copy without those lines."""
    txt = Path(outcar).read_text(errors="ignore")
    if "SHA256" not in txt:
        return outcar
    # in its own folder: ase also looks at a sibling POTCAR for the species, whose header carries the same hash line
    clean = Path(outcar).parent / "ase_read" / "OUTCAR"
    clean.parent.mkdir(exist_ok=True)
    clean.write_text("\n".join(l for l in txt.splitlines() if not l.strip().startswith("SHA256")) + "\n")
    return clean


def finished(folder, protocol=None):
    """True when the single point in this folder has ended (not necessarily converged)."""
    folder = Path(folder)
    if protocol is not None and protocol["code"] == "pyscf":
        return (folder / "result.json").exists()
    oc = folder / "OUTCAR"
    return oc.exists() and "Total CPU time used" in oc.read_text(errors="ignore")[-4000:]


def _collect_pyscf(root, protocol, max_force=None):
    from ase.io import read
    from ase.calculators.singlepoint import SinglePointCalculator
    frames, report = [], []
    for d in sorted(p for p in Path(root).glob("s[0-9]*") if p.is_dir()):
        r = read_json(d / "result.json")
        if r is None:
            report.append(dict(dir=d.name, ok=False, why="no result.json")); continue
        if not r.get("converged"):
            report.append(dict(dir=d.name, ok=False, why=f"SCF not converged (max_cycle {r.get('settings', {}).get('max_cycle')})")); continue
        try:
            a = read(str(d / "geometry.extxyz"))
            a.calc = None
            f = np.asarray(r["forces_eV_A"], dtype=float)
            if f.shape != (len(a), 3):
                raise ValueError(f"forces shape {f.shape} for {len(a)} atoms")
            a.set_cell(None); a.set_pbc(False)
            from .frames import scalar_info
            a.info = scalar_info(a.info)
            a.info.update(dft_dir=d.name, charge=int(r["charge"]), spin=int(r.get("spin", 0)))
            a.calc = SinglePointCalculator(a, energy=float(r["energy_eV"]), forces=f)
            fmax = float(np.abs(f).max())
            if max_force and fmax > max_force:
                report.append(dict(dir=d.name, ok=False, why=f"max|F| {fmax:.1f} eV/A > {max_force}")); continue
            frames.append(a)
            report.append(dict(dir=d.name, ok=True, why="ok", n_atoms=len(a), e_per_atom=float(r["energy_eV"] / len(a)), fmax=fmax,
                               seconds=r.get("seconds")))
        except Exception as ex:
            report.append(dict(dir=d.name, ok=False, why=f"{type(ex).__name__}: {ex}"))
    return frames, report


def collect(root, protocol, max_force=None):
    """Read finished single points -> list of ase.Atoms with energy/forces(/stress) in the ORIGINAL atom order."""
    if protocol["code"] == "pyscf":
        return _collect_pyscf(root, protocol, max_force)
    from ase.io import read
    from ase.calculators.singlepoint import SinglePointCalculator
    root = Path(root)
    nelm = 200
    for line in protocol["incar"].splitlines():
        if line.strip().upper().startswith("NELM") and "=" in line and not line.strip().upper().startswith("NELMIN"):
            nelm = int(float(line.split("=")[1].split()[0]))
    frames, report = [], []
    for d in sorted(p for p in root.glob("s[0-9]*") if p.is_dir()):
        oc = d / "OUTCAR"
        if not oc.exists():
            report.append(dict(dir=d.name, ok=False, why="no OUTCAR")); continue
        ok, why = _converged(oc.read_text(errors="ignore"), nelm)
        if not ok:
            report.append(dict(dir=d.name, ok=False, why=why)); continue
        try:
            a = read(str(_ase_readable(oc)), index=-1, format="vasp-out")
            e, f = a.get_potential_energy(), a.get_forces()
            try:
                s = a.get_stress()
            except Exception:
                s = None
            order = np.load(d / "order.npy") if (d / "order.npy").exists() else np.arange(len(a))
            inv = np.argsort(order)
            b = a[inv]
            b.calc = SinglePointCalculator(b, energy=e, forces=f[inv], **({"stress": s} if s is not None else {}))
            fmax = float(np.abs(f).max())
            if max_force and fmax > max_force:
                report.append(dict(dir=d.name, ok=False, why=f"max|F| {fmax:.1f} eV/A > {max_force}")); continue
            b.info["dft_dir"] = d.name
            frames.append(b)
            report.append(dict(dir=d.name, ok=True, why="ok", n_atoms=len(b), e_per_atom=float(e / len(b)), fmax=fmax))
        except Exception as ex:
            report.append(dict(dir=d.name, ok=False, why=f"{type(ex).__name__}: {ex}"))
    return frames, report


def n_finished(root, protocol=None):
    return sum(finished(d, protocol) for d in Path(root).glob("s[0-9]*") if d.is_dir())


def progress(loop_root):
    """{n, done, ok[, remote]}: how many selected structures have a DFT result (pyscf result.json / VASP OUTCAR); `remote`
    (host, running, waiting, failed ...) when the labels run on another computer (remote_vasp writes remote_status.json)."""
    L = Path(loop_root)
    man = read_json(L / "dft" / "manifest.json")
    if not man:
        return None
    done = ok = 0
    for s in man.get("structures", []):
        d = L / "dft" / s.get("dir", "")
        r = read_json(d / "result.json")
        if r is not None:
            done += 1; ok += bool(r.get("converged", True))
        elif (d / "OUTCAR").exists():
            with open(d / "OUTCAR", "rb") as f:
                f.seek(0, 2); f.seek(max(0, f.tell() - 20000))
                if b"Total CPU time used" in f.read():
                    done += 1; ok += 1
    out = dict(n=man.get("n", len(man.get("structures", []))), done=done, ok=ok)
    rs = read_json(L / "dft" / "remote_status.json")
    if rs:
        out["remote"] = rs
    return out
