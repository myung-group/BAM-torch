"""k-point convergence of a VASP label protocol, judged on what the loop uses the labels for.

Energies converge long before stresses; elastic fine-tuning (al_pbe_elastic) is fed with strain frames, so the
quantities that must be converged are the stress of the reference cell and the elastic constants obtained from
finite stress differences of +-strain cells. A ladder of k-spacings is run on a small test cell (fcc primitive
cell by default, symmetry ON - the converged integral does not depend on ISYM, only its cost does), every rung
with four structures: ref, xx -strain, xx +strain, yz shear. All four share ONE mesh (taken from the reference
cell) so that the mesh cannot flip inside a finite difference.

Verdict: the densest rung is the reference. A rung is *converged* when E(sigma->0)/atom, pressure, C11, C12 and
C44 are all within tolerance of the reference. The chosen k-spacing is the coarsest rung from which every denser
rung is converged ("stays within tolerance from here on"); at least two denser rungs must exist, otherwise the
ladder has to be extended. The chosen spacing is then tightened so that the production cells keep one mesh
across the strain grid of the loop recipes (stable_kspacing) and written into the protocol as
`kpoints.kspacing` + `kpoints.confirmed` + a `kconv:` record (2026-10-05).
"""
import os, re
from datetime import date
from pathlib import Path
import numpy as np
from ..util import write_json, read_json
from . import dft as DFT

DEFAULT_LADDER = [0.20, 0.16, 0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05]
STRUCTS = ("ref", "xxm", "xxp", "yz")
EV_A3_TO_GPA = 160.21766208
# Tolerances (2026-10-05, agreed with the user: "not too strict"): the k-point error of a label may use up half of the
# pipeline's accuracy target (Cij 10 % in the design PPT) -> stress error <= 5 % of the 1-3 GPa stresses of the +-1-3 %
# strain frames, i.e. 0.05-0.15 GPa. At the 1 % finite-difference strain of the ladder a 0.05 GPa stress error shows up
# as 5 GPa in C11 / C12 / C44, so all three get 5 GPa; the reference-cell pressure gets 0.05 GPa; energies 1 meV/atom.
DEFAULT_TOL = {"c_GPa": 5.0, "c44_GPa": 5.0, "e_meV_atom": 1.0, "p_GPa": 0.05, "entropy_meV_atom": 1.0}


class KconvError(RuntimeError):
    pass


# ---------------------------------------------------------------- structures and meshes
def test_structures(element="Al", a=4.044, strain=0.01, lattice="fcc", cubic=False):
    """{name: Atoms}: reference cell, xx -/+ strain, yz shear (engineering gamma = strain, eps_yz = gamma/2)."""
    from ase.build import bulk
    ref = bulk(element, lattice, a=a, cubic=cubic)
    out = {"ref": ref}
    for name, F in (("xxm", np.diag([1 - strain, 1, 1])), ("xxp", np.diag([1 + strain, 1, 1])),
                    ("yz", np.array([[1, 0, 0], [0, 1, strain / 2], [0, strain / 2, 1]]))):
        b = ref.copy()
        b.set_cell(ref.cell[:] @ F.T, scale_atoms=True)
        out[name] = b
    return out


def mesh_for(atoms, kspacing):
    """Gamma-centred mesh of the VASP KSPACING rule (ceil), the same rule as dft.kpoints_text(mode=kspacing)."""
    return [max(1, int(np.ceil(2 * np.pi * r / float(kspacing) - 1e-9))) for r in atoms.cell.reciprocal().lengths()]


def stable_kspacing(kspacing, lengths, strain_grid=0.03, step=0.9995, floor=0.5):
    """Largest spacing <= kspacing for which every cell length L in `lengths`, stretched by -strain_grid..+strain_grid,
    keeps one mesh: ceil(2pi/(L(1-s) ks)) == ceil(2pi/(L(1+s) ks)). Returns (ks, {L: mesh}). Needed because the ceil
    rule flips the mesh inside a strain grid for some spacings (0.13 A^-1 flipped 6->7 at -2 % on the 32-atom Al cell)."""
    ks = float(kspacing)
    lengths = [float(L) for L in np.atleast_1d(lengths)]
    def n(L, k): return int(np.ceil(2 * np.pi / (L * k) - 1e-9))
    while ks > floor * float(kspacing):
        if all(n(L * (1 - strain_grid), ks) == n(L * (1 + strain_grid), ks) for L in lengths):
            return ks, {f"{L:.3f}": n(L, ks) for L in lengths}
        ks *= step
    raise KconvError(f"no k-spacing in [{floor * kspacing:.3f}, {kspacing:.3f}] keeps one mesh over +-{strain_grid:.0%} for cells {lengths}")


# ---------------------------------------------------------------- inputs
def _incar(protocol, sigma=None, isym=None):
    """Protocol INCAR with SIGMA replaced (ladder axis) and ISYM set (symmetry ON for the test: same converged value, 10-50x cheaper)."""
    out = []
    for line in protocol["incar"].splitlines():
        key = line.split("=")[0].strip().upper() if "=" in line else ""
        if key == "SIGMA" and sigma is not None:
            line = f"SIGMA  = {sigma}"
        if key == "ISYM" and isym is not None:
            line = f"ISYM   = {isym}"
        out.append(line)
    return "\n".join(out) + "\n"


def plan(protocol, structures, ladder=None, sigmas=None):
    """Rows (one VASP folder each): kspacing, sigma, structure, mesh (from the reference cell of that rung)."""
    ladder = sorted(set(float(k) for k in (ladder or DEFAULT_LADDER)), reverse=True)
    sigmas = [float(s) for s in (sigmas or [_protocol_sigma(protocol)])]
    rows, i = [], 0
    for s in sigmas:
        for ks in ladder:
            mesh = mesh_for(structures["ref"], ks)
            for name in STRUCTS:
                rows.append(dict(dir=f"s{i:04d}_ks{ks:.3f}_sg{s:g}_{name}", kspacing=ks, sigma=s, structure=name, mesh=mesh))
                i += 1
    return rows


def _protocol_sigma(protocol):
    for line in protocol["incar"].splitlines():
        if line.split("=")[0].strip().upper() == "SIGMA":
            return float(line.split("=")[1].split()[0])
    return 0.2


def write_inputs(root, protocol, rows, structures, site=None, isym=2):
    from ase.io import write
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    vs = DFT.site_dft(site, protocol["binary"]) if site else None
    problems = set()
    for r in rows:
        d = root / r["dir"]; d.mkdir(exist_ok=True)
        a = structures[r["structure"]]
        write(str(d / "POSCAR"), a, format="vasp", direct=True, sort=False)
        (d / "INCAR").write_text(_incar(protocol, sigma=r["sigma"], isym=isym))
        m = r["mesh"]
        (d / "KPOINTS").write_text(f"kconv ks {r['kspacing']:.3f} (mesh of the reference cell)\n0\nGamma\n{m[0]} {m[1]} {m[2]}\n")
        if vs:
            try:
                (d / "POTCAR").write_text(DFT.potcar_text(sorted(set(a.get_chemical_symbols())), vs))
            except (DFT.DFTError, OSError) as e:
                problems.add(str(e))             # inputs stay usable on a site that has the POTCARs; the caller decides whether to submit
    write_json(root / "manifest.json", dict(protocol=protocol["name"], code="vasp", n=len(rows), rows=rows,
                                            n_atoms=len(structures["ref"]), isym=isym, problems=sorted(problems)))
    return sorted(problems)


# ---------------------------------------------------------------- results
def parse_outcar(folder):
    """Energies (TOTEN, without entropy, sigma->0, entropy term), stress (ase sign, eV/A^3, Voigt xx yy zz yz xz xy),
    irreducible k-points, elapsed seconds. None when not finished."""
    oc = Path(folder) / "OUTCAR"
    if not oc.exists():
        return None
    txt = oc.read_text(errors="ignore")
    if "Total CPU time used" not in txt:
        return None
    def last(pattern, cast=float):
        m = re.findall(pattern, txt)
        return cast(m[-1]) if m else None
    e_free = last(r"free  energy\s+TOTEN\s*=\s*([-\d.Ee+]+)")
    e_wo = last(r"energy  without entropy\s*=\s*([-\d.Ee+]+)")
    e_s0 = last(r"energy\(sigma->0\)\s*=\s*([-\d.Ee+]+)")
    eentro = last(r"EENTRO\s*=\s*([-\d.Ee+]+)")
    kb = re.findall(r"in kB\s+([-\d.Ee+ ]+)", txt)
    stress = None
    if kb:
        v = [float(x) for x in kb[-1].split()[:6]]          # VASP order XX YY ZZ XY YZ ZX, pressure sign
        xx, yy, zz, xy, yz, zx = v
        stress = (-np.array([xx, yy, zz, yz, zx, xy]) * 0.1 / EV_A3_TO_GPA).tolist()   # ase: tension positive, Voigt xx yy zz yz xz xy
    m = re.search(r"NKPTS\s*=\s*(\d+)", txt)
    nk = int(m.group(1)) if m else None
    its = re.findall(r"Iteration\s+1\(\s*(\d+)\)", txt)
    return dict(e_free=e_free, e_wo_entropy=e_wo, e_sigma0=e_s0, eentro=eentro, stress=stress, nkpts=nk,
                elapsed_s=last(r"Elapsed time \(sec\):\s*([\d.]+)"), scf_iterations=int(its[-1]) if its else None)


def _elastic(res, strain, natoms):
    """C11, C12 from the xx +- strain pair, C44 from the yz shear (GPa); pressure of the reference cell (GPa)."""
    sp, sm, sy, s0 = (np.array(res[k]["stress"]) * EV_A3_TO_GPA for k in ("xxp", "xxm", "yz", "ref"))
    out = dict(C11=float((sp[0] - sm[0]) / (2 * strain)), C12=float((sp[1] - sm[1]) / (2 * strain)),
               C44=float(sy[3] / strain), P=float(-s0[:3].mean()),
               e_atom=float(res["ref"]["e_sigma0"] / natoms), entropy_meV_atom=float(abs(res["ref"]["eentro"]) * 1000 / natoms))
    out["B"] = (out["C11"] + 2 * out["C12"]) / 3
    return out


def analyze(root, strain=0.01, tol=None, extra_roots=()):
    """Per (sigma, kspacing) rung: converged quantities, verdict and the chosen spacing. Rungs with unfinished folders are skipped.
    extra_roots: further ladder directories of the same protocol (denser rungs, other SIGMA values) merged into one analysis."""
    root = Path(root)
    man = read_json(root / "manifest.json")
    if man is None:
        raise KconvError(f"{root} has no manifest.json (not a kconv directory)")
    tol = dict(DEFAULT_TOL, **(tol or {}))
    natoms = int(man["n_atoms"])
    by = {}
    for rt in [root] + [Path(x) for x in extra_roots]:
        m = man if rt == root else read_json(rt / "manifest.json")
        if m is None or m["protocol"] != man["protocol"] or int(m["n_atoms"]) != natoms:
            raise KconvError(f"{rt}: not a ladder of protocol {man['protocol']} with the same test cell")
        for r in m["rows"]:
            by.setdefault((r["sigma"], r["kspacing"]), {})[r["structure"]] = dict(r, root=str(rt))
    rungs, pending = [], 0
    for (sigma, ks), rows in sorted(by.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        res = {name: parse_outcar(Path(r["root"]) / r["dir"]) for name, r in rows.items()}
        if any(v is None or v["stress"] is None or v["e_sigma0"] is None for v in res.values()):
            pending += 1; continue
        q = _elastic(res, strain, natoms)
        q.update(sigma=sigma, kspacing=ks, mesh=rows["ref"]["mesh"], nkpts=res["ref"]["nkpts"],
                 seconds=float(sum((v["elapsed_s"] or 0) for v in res.values())))
        rungs.append(q)
    report = dict(root=str(root), protocol=man["protocol"], n_atoms=natoms, strain=strain, tol=tol, rungs=rungs, pending_rungs=pending, by_sigma={})
    for sigma in sorted(set(r["sigma"] for r in rungs)):
        rs = sorted([r for r in rungs if r["sigma"] == sigma], key=lambda r: r["kspacing"])      # dense -> coarse
        report["by_sigma"][f"{sigma:g}"] = _verdict(rs, tol)
    # the protocol's own sigma decides; other sigmas are informative
    return report


def _within(r, ref, tol):
    miss = []
    if abs(r["C11"] - ref["C11"]) > tol["c_GPa"]: miss.append(f"C11 {r['C11'] - ref['C11']:+.1f} GPa")
    if abs(r["C12"] - ref["C12"]) > tol["c_GPa"]: miss.append(f"C12 {r['C12'] - ref['C12']:+.1f} GPa")
    if abs(r["C44"] - ref["C44"]) > tol["c44_GPa"]: miss.append(f"C44 {r['C44'] - ref['C44']:+.1f} GPa")
    if abs(r["e_atom"] - ref["e_atom"]) * 1000 > tol["e_meV_atom"]: miss.append(f"E {1000 * (r['e_atom'] - ref['e_atom']):+.2f} meV/atom")
    if abs(r["P"] - ref["P"]) > tol["p_GPa"]: miss.append(f"P {r['P'] - ref['P']:+.2f} GPa")
    return miss


def _verdict(rs, tol):
    """rs sorted dense -> coarse. Chosen = coarsest rung such that it and every denser rung are within tol of the densest."""
    if len(rs) < 3:
        return dict(status="extend", why=f"only {len(rs)} finished rung(s); at least 3 are needed", rows=rs)
    ref = rs[0]
    rows = []
    for r in rs:
        miss = _within(r, ref, tol)
        rows.append(dict(r, converged=not miss, misses=miss))
    # walk from the dense end while converged
    chosen = None
    for row in rows[1:]:
        if row["converged"]:
            chosen = row
        else:
            break
    if chosen is None:
        return dict(status="extend", why=f"the two densest rungs (ks {rs[0]['kspacing']:.3f} / {rs[1]['kspacing']:.3f}) still differ: "
                                            + "; ".join(rows[1]["misses"]) + " - extend the ladder to denser meshes", rows=rows, reference=ref)
    if chosen is rows[1]:
        return dict(status="extend", why=f"convergence is only seen between the two densest rungs (ks {rs[0]['kspacing']:.3f} / {rs[1]['kspacing']:.3f}); "
                                            "one denser rung is needed to confirm it", rows=rows, reference=ref, candidate=chosen["kspacing"])
    warn = []
    if chosen["entropy_meV_atom"] > tol["entropy_meV_atom"]:
        warn.append(f"smearing entropy -TS {chosen['entropy_meV_atom']:.1f} meV/atom > {tol['entropy_meV_atom']}: the energy labels are the "
                    "energy(sigma->0) extrapolation (what ase reads from OUTCAR), forces / stress come from the smeared free energy (MP error ~sigma^4)")
    return dict(status="converged", kspacing=chosen["kspacing"], mesh=chosen["mesh"], rows=rows, reference=ref, warnings=warn,
                why=f"from ks {chosen['kspacing']:.3f} on, every denser rung stays within tolerance of ks {ref['kspacing']:.3f} "
                    f"(C11 {chosen['C11']:.1f}, C12 {chosen['C12']:.1f}, C44 {chosen['C44']:.1f} GPa)")


# ---------------------------------------------------------------- protocol write-back
def write_back(protocol_path, kspacing, report, production, test, sigma=None):
    """Set kpoints.kspacing + confirmed in the protocol YAML (text edit: the comments in these files are the documentation),
    set SIGMA in the INCAR block when the converged ladder is one of another smearing, and append/replace a `kconv:` record."""
    import yaml
    p = Path(os.path.expanduser(str(protocol_path)))
    txt = p.read_text()
    if sigma is not None:
        txt, n = re.subn(r"^(\s+SIGMA\s*=\s*)[-\d.Ee+]+(.*)$", lambda m: f"{m.group(1)}{sigma:g}   # set by bam-prop kconv {date.today().isoformat()}", txt, count=1, flags=re.M)
        if not n:
            raise KconvError(f"{p}: no SIGMA line in the INCAR block to update")
    m = re.search(r"^kpoints:.*$", txt, flags=re.M)
    if not m:
        raise KconvError(f"{p}: no `kpoints:` line to update")
    kp = yaml.safe_load(m.group(0).split("#")[0])["kpoints"]
    kp.update(mode="kspacing", kspacing=round(float(kspacing), 4), centre="gamma", confirmed=True)
    kp.pop("mesh", None); kp.pop("kppa", None)
    new = "kpoints: " + yaml.safe_dump(kp, default_flow_style=True, width=200).strip() + f"   # confirmed by bam-prop kconv {date.today().isoformat()} (see kconv: below)"
    txt = txt[:m.start()] + new + txt[m.end():]
    txt = re.sub(r"\n# ---- kconv record.*\Z", "\n", txt, flags=re.S).rstrip("\n") + "\n"
    sig = f"{sigma:g}" if sigma is not None else (f"{report['rungs'][0]['sigma']:g}" if report["rungs"] else None)
    v = report["by_sigma"].get(sig, {})
    rec = dict(date=date.today().isoformat(), test_cell=test, strain=report["strain"], tol=report["tol"], chosen_kspacing=round(float(kspacing), 4),
               sigma=float(sig) if sig else None,
               production_cells=production, reference_rung={k: v["reference"][k] for k in ("kspacing", "mesh", "C11", "C12", "C44", "P", "e_atom")} if v.get("reference") else None,
               rungs=[{k: r[k] for k in ("kspacing", "mesh", "C11", "C12", "C44", "P", "e_atom", "entropy_meV_atom", "seconds", "converged")} for r in v.get("rows", [])],
               why=v.get("why"), warnings=v.get("warnings", []))
    class _Plain(yaml.SafeDumper):           # no &id anchors for repeated mesh lists
        def ignore_aliases(self, data):
            return True
    def _round(o):
        if isinstance(o, float): return round(o, 4)
        if isinstance(o, dict): return {k: _round(v) for k, v in o.items()}
        if isinstance(o, list): return [_round(v) for v in o]
        return o
    txt += "\n# ---- kconv record (written by bam-prop kconv; the ladder folders hold the OUTCARs) ----\nkconv:\n" + \
           "\n".join("  " + l for l in yaml.dump(_round(rec), Dumper=_Plain, sort_keys=False, width=160, default_flow_style=None).splitlines()) + "\n"
    p.write_text(txt)
    return p


def plot(report, png, chosen_sigma=None, chosen_kspacing=None):
    """One panel each for C11/C12, C44 and E(sigma->0) against k-spacing, one line per SIGMA; the adopted (SIGMA, k-spacing)
    is marked, the other SIGMA ladders' own convergence points are not (they only show how smearing smooths the ladder)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    tol = report["tol"]
    for sig, v in report["by_sigma"].items():
        rows = v.get("rows") or []
        if not rows:
            continue
        ks = [r["kspacing"] for r in rows]
        bold = chosen_sigma is not None and abs(float(sig) - chosen_sigma) < 1e-9
        lw = 2.2 if bold else 1.0; al = 1.0 if bold else 0.55
        for ax, key, lab in zip(axes, ("C11", "C44", "e_atom"), ("C11 / C12 (GPa)", "C44 (GPa)", "E(sigma->0) (eV/atom)")):
            ax.plot(ks, [r[key] for r in rows], "o-", lw=lw, alpha=al, ms=4, label=f"{key} SIGMA {sig}" + (" (adopted)" if bold else ""))
            if key == "C11":
                ax.plot(ks, [r["C12"] for r in rows], "s--", lw=lw, alpha=al, ms=4, label=f"C12 SIGMA {sig}")
            ax.set_xlabel("k-spacing (1/A)"); ax.set_ylabel(lab); ax.invert_xaxis()
        if bold and v.get("reference"):
            ref = v["reference"]
            for ax, key, t in zip(axes, ("C11", "C44", "e_atom"), (tol["c_GPa"], tol["c44_GPa"], tol["e_meV_atom"] / 1000)):
                ax.axhspan(ref[key] - t, ref[key] + t, color="0.85", zorder=0)
            axes[0].axhspan(ref["C12"] - tol["c_GPa"], ref["C12"] + tol["c_GPa"], color="0.85", zorder=0)
    if chosen_kspacing is not None:
        for ax in axes:
            ax.axvline(chosen_kspacing, color="k", ls=":", lw=1.2)
    axes[0].legend(fontsize=7, ncol=2)
    axes[2].set_ylim(-3.7495, -3.7440)
    fig.suptitle(f"k-point ladder, protocol {report['protocol']} ({report['n_atoms']}-atom fcc test cell; grey band = tolerance around the densest rung"
                 + (f", dotted = adopted k-spacing {chosen_kspacing:.3f} 1/A at SIGMA {chosen_sigma:g}" if chosen_kspacing is not None else "") + ")", fontsize=10)
    fig.tight_layout(); fig.savefig(png, dpi=130); plt.close(fig)
    return png


def text_report(report):
    lines = [f"k-point convergence of protocol {report['protocol']} - test cell {report['n_atoms']} atom(s), strain {report['strain']}, "
             f"tolerances {report['tol']}"]
    for sig, v in report["by_sigma"].items():
        lines.append(f"SIGMA {sig}: {v['status']} - {v['why']}")
        lines.append(f"  {'ks':>6} {'mesh':>10} {'C11':>7} {'C12':>7} {'C44':>7} {'P':>7} {'E/atom':>11} {'-TS':>6} {'s':>7}  within tol")
        for r in v.get("rows", []):
            lines.append(f"  {r['kspacing']:6.3f} {'x'.join(map(str, r['mesh'])):>10} {r['C11']:7.1f} {r['C12']:7.1f} {r['C44']:7.1f} {r['P']:7.2f} "
                         f"{r['e_atom']:11.5f} {r['entropy_meV_atom']:6.2f} {r['seconds']:7.0f}  {'yes' if r.get('converged') else '; '.join(r.get('misses', []))}")
        for w in v.get("warnings", []):
            lines.append(f"  WARNING {w}")
    if report["pending_rungs"]:
        lines.append(f"{report['pending_rungs']} rung(s) not finished yet")
    return "\n".join(lines)
