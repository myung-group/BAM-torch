"""Solid-electrolyte (ionic conductivity) system: config, cell builder, dry run, MSD / Nernst-Einstein / Arrhenius analysis."""
import json
import numpy as np
import pytest
import yaml
from ase.build import bulk
from ase.io import write
from bamprop.config import load_config, ConfigError
from bamprop.cli import main
from bamprop.builders import electrolyte_cell as EC
from bamprop.analysis import electrolyte_cond as CD
from test_config_and_dry import _site


def _models(tmp):
    p = tmp / "models.yaml"
    p.write_text(yaml.safe_dump({"models": {"se_test": {"system": "electrolyte", "path": "/fake/se.pt", "backend": "mliap",
                                                         "species": ["Li", "P", "S", "Cl"]}}}))
    return str(p)


def _cif(tmp):
    p = tmp / "LiCl.cif"
    write(str(p), bulk("LiCl", "rocksalt", a=5.13, cubic=True))
    return p


def _cfg(tmp, extra=""):
    c = tmp / "se.yaml"
    c.write_text(f"system: electrolyte\nname: se_dry\nmodel: se_test\nsite: {_site(tmp)}\nmodels_file: {_models(tmp)}\nexecutor: dry\n"
                 f"structure: {{type: file, path: {_cif(tmp)}}}\n" + extra)
    return c


def test_config_defaults_and_errors(tmp_path):
    cfg = load_config(_cfg(tmp_path))
    assert cfg["temperatures_K"] == [500.0, 600.0, 700.0, 800.0] and cfg["structure"]["supercell"] == "auto"
    for bad in ("temperatures_K: [600]\n", "params: {cell: cubic}\n", "params: {prod_ps: 5, dump_every_ps: 0.1}\n",
                "reference: {conductivity: 1}\n", "targets: {conductivity: 50}\n"):
        with pytest.raises(ConfigError):
            load_config(_cfg(tmp_path, bad))


def test_auto_supercell_and_mobile_ion(tmp_path):
    a = EC.build_structure({"path": str(_cif(tmp_path)), "supercell": "auto", "min_atoms": 400, "min_width_A": 12.0})
    assert len(a) >= 400 and EC.widths(a.cell).min() >= 12.0
    assert EC.pick_mobile_ion(a.get_chemical_symbols()) == "Li"
    with pytest.raises(EC.StructureError):
        EC.pick_mobile_ion(a.get_chemical_symbols(), "Na")


def test_dry_run_writes_one_md_job_per_temperature(tmp_path):
    c = _cfg(tmp_path, "temperatures_K: [600, 800]\n")
    assert main(["run", str(c)]) == 0
    w = tmp_path / "runs" / "se_dry"
    st = json.loads((w / "state.json").read_text())
    assert set(st["steps"]) == {"relax0K", "md_600K", "md_800K", "analysis"}
    md = (w / "02_md_800K" / "in.md").read_text()
    assert "group           ion type 1" in md and "fix             ens all npt temp 800.0 800.0" in md and " aniso " in md
    assert "change_box      all x scale" in md and "prod_ion.lammpstrj id type xu yu zu" in md
    assert "run             200000" in md                     # 200 ps / 1 fs
    assert "box/relax aniso" in (w / "01_relax0K" / "in.relax0K").read_text()


def _random_walk_dump(path, D, n=64, nf=600, dt_frame=0.1, seed=1):
    """Gaussian random walk with diffusion coefficient D (A^2/ps), written as a LAMMPS 'id type xu yu zu' dump."""
    rng = np.random.default_rng(seed)
    pos = np.cumsum(rng.normal(0, np.sqrt(2 * D * dt_frame), (nf, n, 3)), axis=0)
    with open(path, "w") as f:
        for k in range(nf):
            f.write(f"ITEM: TIMESTEP\n{k * 100}\nITEM: NUMBER OF ATOMS\n{n}\nITEM: BOX BOUNDS pp pp pp\n0 20\n0 20\n0 20\n"
                    "ITEM: ATOMS id type xu yu zu\n")
            for i in range(n):
                f.write(f"{i + 1} 1 {pos[k, i, 0]:.5f} {pos[k, i, 1]:.5f} {pos[k, i, 2]:.5f}\n")


def test_msd_recovers_diffusion_coefficient(tmp_path):
    D = 0.05                                     # A^2/ps = 5e-6 cm^2/s
    _random_walk_dump(tmp_path / "d.lammpstrj", D)
    r = CD.analyze_T(tmp_path / "d.lammpstrj", 600.0, 8000.0, 0.001)
    assert r["dt_frame_ps"] == pytest.approx(0.1)
    assert r["D_A2_ps"] == pytest.approx(D, rel=0.15)
    assert r["diffusive"] and 0.85 < r["loglog_slope"] < 1.15
    # Nernst-Einstein by hand: 64 ions, 8000 A^3, 600 K
    sig = 64 * (1.602176634e-19) ** 2 * r["D_A2_ps"] * 1e-8 / (8000e-30 * 1.380649e-23 * 600) * 10
    assert r["sigma_mS_cm"] == pytest.approx(sig, rel=1e-9)


def test_arrhenius_fit_returns_input_activation_energy():
    Ea, A = 0.25, 5e4
    rows = [dict(T_K=T, diffusive=True, sigma_mS_cm=A / T * np.exp(-Ea / (CD.KB_EV * T)), D_cm2_s=1e-3 * np.exp(-Ea / (CD.KB_EV * T)))
            for T in (500.0, 600.0, 700.0, 800.0)]
    rows.append(dict(T_K=400.0, diffusive=False, sigma_mS_cm=1.0, D_cm2_s=1e-9))       # not diffusive: ignored
    a = CD.arrhenius(rows, 300.0)
    assert a["n_points"] == 4 and a["Ea_eV"] == pytest.approx(Ea, rel=1e-6) and a["Ea_D_eV"] == pytest.approx(Ea, rel=1e-6)
    assert a["sigma_report_mS_cm"] == pytest.approx(A / 300 * np.exp(-Ea / (CD.KB_EV * 300)), rel=1e-6)
    cmp = CD.compare(a, {"sigma_mS_cm": a["sigma_report_mS_cm"] * 2, "Ea_eV": 0.3})
    assert cmp["sigma"]["ratio"] == pytest.approx(0.5) and cmp["Ea"]["err_pct"] == pytest.approx(-100 / 6)
    assert "note" in CD.arrhenius(rows[:1])


def test_loop_frames_for_distillation(tmp_path):
    """`bam-prop distill` needs the run's snapshots: 0 K cell + NPT and production frames per temperature."""
    from bamprop.config import load_config
    from bamprop.registry import get_model
    from bamprop.systems import get_system
    from bamprop.workflow import Context
    from bamprop.executor import make_executor
    from bamprop.lammps import write_data
    c = _cfg(tmp_path, "temperatures_K: [600, 800]\n")
    cfg = load_config(c)
    model = get_model("se_test", cfg["models_file"])
    sysobj = get_system("electrolyte")(cfg, model)
    w = tmp_path / "w"; (w / "01_relax0K").mkdir(parents=True)
    atoms = sysobj.atoms()
    write_data(atoms, w / "01_relax0K" / "relaxed0K.data", model["species"])
    for T in (600, 800):
        d = w / f"02_md_{T}K"; d.mkdir()
        for fn, n in (("snap.lammpstrj", 3), ("snap_npt.lammpstrj", 2)):
            with open(d / fn, "w") as f:
                for k in range(n):
                    f.write(f"ITEM: TIMESTEP\n{k}\nITEM: NUMBER OF ATOMS\n{len(atoms)}\nITEM: BOX BOUNDS pp pp pp\n")
                    for L in atoms.cell.lengths():
                        f.write(f"0 {L}\n")
                    f.write("ITEM: ATOMS id type x y z\n")
                    for i, (s, p) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions)):
                        f.write(f"{i + 1} {model['species'].index(s) + 1} {p[0]} {p[1]} {p[2]}\n")
    ctx = Context(cfg, model, {"name": "t"}, w, make_executor("dry"))
    g = sysobj.loop_frames(ctx)
    assert set(g) == {"relaxed", "npt_600K", "md_600K", "npt_800K", "md_800K"}
    assert len(g["md_800K"]) == 3 and len(g["npt_600K"]) == 2
    assert sorted(set(g["md_600K"][0].get_chemical_symbols())) == ["Cl", "Li"] and len(g["relaxed"][0]) == len(atoms)


def test_loop_steps_and_hooks(tmp_path):
    """Closed loop: steps are appended, accuracy errors / convergence come from the results, the pool samples a DFT-sized cell."""
    from bamprop.config import load_config
    from bamprop.registry import get_model
    from bamprop.systems import get_system
    from bamprop.workflow import Context
    from bamprop.executor import make_executor
    c = _cfg(tmp_path, "temperatures_K: [600, 800]\nreference: {sigma_mS_cm: 3.0, Ea_eV: 0.25}\ntargets: {sigma: 50, Ea: 20}\n"
                       "loop: {enabled: true, triggers: [accuracy, uncertainty]}\n")
    cfg = load_config(c)
    model = get_model("se_test", cfg["models_file"])
    sysobj = get_system("electrolyte")(cfg, model)
    names = [s.name for s in sysobj.steps()]
    assert names[:4] == ["relax0K", "md_600K", "md_800K", "analysis"] and {"uq", "decide", "pool", "select", "finetune", "export", "rerun"} <= set(names)
    res = {"per_T": [dict(T_K=600.0, diffusive=True, msd_end_A2=20, loglog_slope=0.95, D_A2_ps=0.1, D_err_A2_ps=0.01),
                     dict(T_K=800.0, diffusive=True, msd_end_A2=40, loglog_slope=1.0, D_A2_ps=0.3, D_err_A2_ps=0.02)],
           "vs_reference": {"sigma": dict(calc=6.0, ref=3.0, err_pct=100.0, ratio=2.0), "Ea": dict(calc=0.2, ref=0.25, err_pct=-20.0)}}
    assert sysobj.loop_errors(res) == {"sigma": {"calc": 6.0, "ref": 3.0, "err_pct": 100.0}, "Ea": {"calc": 0.2, "ref": 0.25, "err_pct": -20.0}}
    assert sysobj.loop_unconverged(None, res) is None
    res["per_T"][0]["diffusive"] = False
    assert "only 1 of 2" in sysobj.loop_unconverged(None, res)
    w = tmp_path / "w"; d = w / "loop" / "02_pool"; d.mkdir(parents=True)
    ctx = Context(cfg, model, {"name": "t", "lammps": {"mliap": {"bin": "lmp", "args": ""}}}, w, make_executor("local"))

    class _Step:
        def _py(self, ctx):
            return "python3"
    try:
        body = sysobj.loop_pool(ctx, d, _Step())
    except Exception as e:                       # site without a lammps section in this unit test: inputs are still written
        body = str(e)
    small = json.loads((d / "small_cell.json").read_text())
    assert 40 <= small["n_atoms"] <= 64 and min(small["cell_lengths_A"]) >= 8.0      # rocksalt LiCl: 2x2x2 conventional cells
    inp = (d / "in.sample").read_text()
    for name in ("T600", "T800", "hot", "comp"):
        assert f"sample_{name}.lammpstrj" in inp
    assert "npt temp 950.0 950.0" in inp and "5000.0 5000.0" in inp


def test_local_vasp_uses_protocol_potcar_flavours(tmp_path):
    """Local VASP labels: the protocol's POTCAR map (Li -> Li_sv, as in MPtrj) applies unless the site overrides an element."""
    from ase.build import bulk as _bulk
    from bamprop.loop import dft as DFT
    pdir = tmp_path / "pot"
    for fl in ("Li_sv", "Li", "Cl", "Mg_pv"):
        (pdir / fl).mkdir(parents=True); (pdir / fl / "POTCAR").write_text(f"PAW_PBE {fl}\n End of Dataset\n")
    prot = DFT.load_protocol("se_pbe")
    site = {"dft": {"vasp": {"potcar_dir": str(pdir), "potcar_map": {"Mg": "Mg_pv"}}}}
    DFT.write_inputs(tmp_path / "lab", [_bulk("LiCl", "rocksalt", a=5.13)], prot, site)
    pot = next((tmp_path / "lab").rglob("POTCAR")).read_text()
    assert "PAW_PBE Li_sv" in pot and "PAW_PBE Cl" in pot
