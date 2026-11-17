import json, os, yaml
from pathlib import Path
import numpy as np
import pytest
from ase.build import bulk
from bamprop.cli import main
from bamprop.config import load_config, ConfigError
from bamprop.workflow import Step, Context, Runner, check, gate
from bamprop.executor import make_executor
from bamprop.loop import frames as FR, recipes as RC, dft as DFT
from bamprop.loop.uq_eval import disagreement, summarize

SITE = {"python": "python3", "scratch_root": None, "slurm": {"partition": "p", "gres": "gpu:1"},
        "lammps": {"mliap": {"bin": "/fake/lmp_kk", "kokkos": True, "env": {"PYTHONPATH": "/fake/BAM-torch"}}},
        "dft": {"vasp": {"cmd_std": "mpirun vasp_std", "cmd_gam": "mpirun vasp_gam", "slurm": {"cpus": 72}}}}


def _files(tmp, **model_extra):
    s = dict(SITE); s["scratch_root"] = str(tmp / "runs")
    (tmp / "site.yaml").write_text(yaml.safe_dump(s))
    al = {"system": "aluminum", "path": "/fake/al.pt", "backend": "mliap", "species": ["Al", "Mg", "Si"], "dft_protocol": "al_pbe"}
    al.update(model_extra)
    (tmp / "models.yaml").write_text(yaml.safe_dump({"models": {
        "al_test": al, "poly_test": {"system": "polymer", "path": "/fake/p.pt", "backend": "mliap", "species": ["H", "C", "O"], "dft_protocol": "poly_pbe_d3bj"}}}))
    return str(tmp / "site.yaml"), str(tmp / "models.yaml")


def test_loop_config_validation(tmp_path):
    c = tmp_path / "c.yaml"
    base = "system: aluminum\nname: t\nmodel: al_test\nstructure: {type: fcc}\n"
    c.write_text(base)
    assert load_config(c)["loop"]["enabled"] is False
    c.write_text(base + "targets: {C12: 10}\nloop: {enabled: true, dft: {n_jobs: 3}}\n")
    cfg = load_config(c)
    assert cfg["loop"]["dft"]["n_jobs"] == 3 and cfg["loop"]["uq"]["k_sigma"] == 3.0 and cfg["targets"] == {"C12": 10.0}
    for bad in ("targets: {density: 3}\n", "loop: {enabled: true, bogus: 1}\n", "loop: {triggers: [magic]}\n"):
        c.write_text(base + bad)
        with pytest.raises(ConfigError):
            load_config(c)


def test_loop_dry_run_renders_every_step(tmp_path):
    site, models = _files(tmp_path, pkl="/fake/al.pkl", uq={"members": ["/fake/student.pkl"], "force_mae_ref_eV_A": 0.02})
    c = tmp_path / "al.yaml"
    c.write_text(f"system: aluminum\nname: al_loop\nmodel: al_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 "structure: {type: fcc, supercell: [2,2,2]}\ntargets: {C12: 10}\nloop: {enabled: true, dft: {n_jobs: 2}, distill: true}\n")
    assert main(["run", str(c)]) == 0
    w = tmp_path / "runs" / "al_loop"
    st = json.loads((w / "state.json").read_text())
    assert [k for k in st["steps"]][-12:] == ["uq", "decide", "pool", "select", "approve", "label_1", "label_2", "merge", "finetune", "distill", "export", "rerun"]
    uq = (w / "loop" / "01_uq" / "job.sh").read_text()
    assert "bamprop.loop.uq_eval" in uq and "--models /fake/al.pkl /fake/student.pkl --zbased 0 0" in uq and "--threshold 0.060000" in uq
    assert 'PYTHONPATH="/fake/BAM-torch"' in uq
    lab = (w / "loop" / "dft" / "job_label_2.sh").read_text()
    assert "mpirun vasp_std" in lab and "% 2 )) -eq 1" in lab and "--cpus-per-task=72" in lab
    assert "snap_T_${mode}_${strain}.lammpstrj" in (w / "04_deform_T" / "in.deformT").read_text()
    assert "train_run finetune" in (w / "loop" / "05_finetune" / "job.sh").read_text()
    assert "create_lammps_mliap" in (w / "loop" / "07_export" / "job.sh").read_text()


def test_polymer_loop_dry_run_sampling_states(tmp_path):
    site, models = _files(tmp_path)
    c = tmp_path / "p.yaml"
    c.write_text(f"system: polymer\nname: peg_loop\nmodel: poly_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 "structure: {type: repeat, head: O, repeat: CCO, dp: 4, n_chains: 6}\nrho_exp: 1.12\nproperties: [density]\n"
                 "params: {prod_ps: 10, nvt_ps: 2, npt_ps: 2, cool_ps: 2}\ntargets: {density: 3}\nloop: true\n")
    assert main(["run", str(c)]) == 0
    inp = (tmp_path / "runs" / "peg_loop" / "loop" / "02_pool" / "in.sample").read_text()
    for name in ("sample_eq", "sample_hot", "sample_comp", "sample_rho090", "sample_rho110"):
        assert name + ".lammpstrj" in inp
    assert "x scale 1.035744" in inp                       # 0.90 x density -> box x (1/0.9)^(1/3)
    job = (tmp_path / "runs" / "peg_loop" / "loop" / "02_pool" / "job.sh").read_text()
    assert "bamprop.loop.frames collect --species H C O" in job and "vasp_gam" in (tmp_path / "runs" / "peg_loop" / "loop" / "dft" / "job_label_1.sh").read_text()


def test_fps_and_selection_prefers_uncertain_then_covers():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.05, (40, 2)), rng.normal(5, 0.05, (40, 2)), [[10.0, 10.0]]])
    idx = FR.fps(X, 3)
    assert 80 in idx and any(i < 40 for i in idx) and any(40 <= i < 80 for i in idx)       # one per cluster
    frames = []
    for k, s in enumerate(np.linspace(-0.03, 0.03, 30)):
        a = bulk("Al", cubic=True, a=4.05 * (1 + s)) * (2, 2, 2)
        a.rattle(0.01, seed=k); frames.append(a)
    scores = np.zeros(30); scores[[3, 4, 5]] = 1.0
    pick, why = FR.select(frames, scores, ["Al", "Mg", "Si"], 8, uncertain_fraction=0.5, threshold=0.5)
    assert len(pick) == len(set(pick)) == 8
    assert set(pick[:3]) == {3, 4, 5} and why[:3] == ["uncertain"] * 3 and why[3:] == ["coverage"] * 5
    assert 0 in pick or 29 in pick                                  # coverage reaches the extremes


def test_al_recipe_strains_the_relaxed_cell():
    a = bulk("Al", cubic=True, a=4.04) * (3, 3, 3)
    pool = RC.al_candidates(a, ["xx", "yy", "zz", "yz", "xz", "xy"], {"n_random": 5})
    assert len(pool) == 6 * 4 * 2 * 2 + 5 + 4 * 2
    big = [p for p in pool if p.info.get("recipe") == "strain_mode" and p.info["mode"] == "xx" and abs(p.info["strain"] - 0.02) < 1e-9 and p.info["rattle"] == 0.0][0]
    assert abs(big.cell.lengths()[0] / a.cell.lengths()[0] - 1.02) < 1e-9
    sh = [p for p in pool if p.info.get("recipe") == "strain_mode" and p.info["mode"] == "yz"][0]
    assert abs(sh.get_volume() / a.get_volume() - 1) < 1e-3       # pure shear keeps the volume


def test_committee_disagreement_and_ratio():
    f = np.zeros((10, 3)); g = f.copy(); g[:, 0] = 0.2
    sig = disagreement([f, g])
    assert np.allclose(sig, 0.2 / np.sqrt(2))
    s = summarize([{"sigma_rms": 0.01, "group": "a"}, {"sigma_rms": 0.2, "group": "b"}, {"sigma_rms": 0.3, "group": "b"}], threshold=0.06)
    assert s["uncertain_frames"] == 2 and abs(s["uncertain_pct"] - 66.666) < 0.01 and s["by_group"]["b"]["pct"] == 100.0


def test_dft_inputs_follow_the_protocol(tmp_path):
    prot = DFT.load_protocol("al_pbe")
    a = bulk("Al", cubic=True, a=4.05) * (3, 3, 3)
    a[0].symbol = "Si"; a[5].symbol = "Mg"
    # same floor formula as the existing 7107 labels (pymatgen automatic_density, kppa 858): 108-atom cell -> 1x1x1, primitive-size cell -> 5x5x5
    assert DFT.kpoints_text(a, prot["kpoints"]).splitlines()[-1] == "1 1 1"
    assert DFT.kpoints_text(bulk("Al", cubic=True, a=4.05), prot["kpoints"]).splitlines()[-1] == "5 5 5"
    assert DFT.kpoints_text(a, DFT.load_protocol("poly_pbe_d3bj")["kpoints"]).startswith("Gamma")
    rows = DFT.write_inputs(tmp_path / "dft", [a], prot, species_order=["Al", "Mg", "Si"])
    pos = (tmp_path / "dft" / "s0000" / "POSCAR").read_text().splitlines()
    assert pos[5].split() == ["Al", "Mg", "Si"] and pos[6].split() == ["106", "1", "1"]
    assert "ENCUT  = 520.0" in (tmp_path / "dft" / "s0000" / "INCAR").read_text()
    order = np.load(tmp_path / "dft" / "s0000" / "order.npy")
    assert order[-1] == 0 and order[-2] == 5                          # Si and Mg moved to the end; order.npy restores them
    assert "IVDW   = 12" in DFT.load_protocol("poly_pbe_d3bj")["incar"]
    cost = DFT.estimate_cost([a] * 100, prot)
    assert 5 < cost["gpu_hours"] < 30
    assert DFT._converged("Iteration    1(  12)\n Total CPU time used", 200) == (True, "ok")
    assert DFT._converged("Iteration    1( 200)\n Total CPU time used", 200)[0] is False
    with pytest.raises(DFT.DFTError):
        DFT.site_dft({"name": "nodft"})


class _Py(Step):
    def __init__(self, name, deps=()):
        super().__init__(name, deps=deps, kind="python")
    def run(self, ctx):
        (ctx.workdir / f"{self.name}.ran").write_text("x"); return {}


class _Ask(Step):
    def __init__(self, name, deps):
        super().__init__(name, deps=deps, kind="approval")
    def request(self, ctx):
        (ctx.workdir / "REQUEST").write_text("please")
    def approved(self, ctx):
        return (ctx.workdir / "APPROVED").exists()


def test_approval_step_pauses_until_a_person_approves(tmp_path):
    def build():
        ctx = Context({"name": "t"}, {}, {}, tmp_path, make_executor("local"))
        return ctx, Runner(ctx, [_Py("a"), _Ask("ask", ["a"]), _Py("b", ["ask"])])
    ctx, r = build()
    assert r.loop() is True
    assert ctx.state["overall"] == "waiting_approval" and ctx.status_of("ask") == "waiting"
    assert (tmp_path / "REQUEST").exists() and not (tmp_path / "b.ran").exists()      # nothing after the gate ran
    ctx, r = build()                                                                  # a new watcher still waits
    r.loop(); assert not (tmp_path / "b.ran").exists()
    (tmp_path / "APPROVED").write_text("ok")
    ctx, r = build()
    assert r.loop() is True and ctx.state["overall"] == "done" and (tmp_path / "b.ran").exists()


def test_cli_refuses_to_skip_an_approval(tmp_path):
    site, models = _files(tmp_path)
    c = tmp_path / "al.yaml"
    c.write_text(f"system: aluminum\nname: al_s\nmodel: al_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 "structure: {type: fcc, supercell: [2,2,2]}\ntargets: {C12: 10}\nloop: true\n")
    assert main(["run", str(c)]) == 0
    with pytest.raises(SystemExit):
        main(["skip", str(tmp_path / "runs" / "al_s"), "approve"])


def _decide(tmp_path, results, targets, model_extra=None, loop=None):
    from bamprop.loop.steps import loop_steps
    from bamprop.systems.aluminum import AluminumSystem
    tmp_path.mkdir(parents=True, exist_ok=True)
    site, models = _files(tmp_path, **(model_extra or {}))
    c = tmp_path / "al.yaml"
    c.write_text(yaml.safe_dump({"system": "aluminum", "name": "d", "model": "al_test", "site": site, "models_file": models,
                                 "structure": {"type": "fcc"}, "targets": targets, "loop": dict({"enabled": True}, **(loop or {}))}))
    cfg = load_config(c)
    from bamprop.registry import get_model
    model = get_model("al_test", models)
    w = tmp_path / "run"; w.mkdir(exist_ok=True)
    (w / "results.json").write_text(json.dumps(results))
    ctx = Context(cfg, model, {}, w, make_executor("local"))
    steps = loop_steps(AluminumSystem(cfg, model), cfg)
    dec = [s for s in steps if s.name == "decide"][0]
    return ctx, dec.run(ctx)


def _res(c12):
    return {"elastic_0K": {"vs_reference": {"C11": {"calc": 112.0, "ref": 114.0, "err_pct": -1.75},
                                             "C12": {"calc": c12, "ref": 62.0, "err_pct": 100 * (c12 - 62.0) / 62.0}}}}


def test_decide_trusted_blocked_and_finetune(tmp_path):
    ctx, d = _decide(tmp_path / "a", _res(60.0), {"C12": 10})
    assert d["verdict"] == "trusted" and ctx.status_of("pool") == "skipped" and ctx.status_of("rerun") == "skipped"
    ctx, d = _decide(tmp_path / "b", _res(38.7), {"C12": 10})
    assert d["verdict"] == "finetune" and "C12_0K: -37.6 %" in d["accuracy_misses"][0]        # labelling goes ahead ...
    assert any("foundation_model" in m for m in d["missing_assets"]) and "add:" in d["why"] and ctx.status_of("approve") == "pending"   # ... the gap is named
    from bamprop.registry import get_model
    ctx.model.pop("dft_protocol"); 
    assert [s_ for s_ in __import__("bamprop.loop.steps", fromlist=["x"]).loop_steps(__import__("bamprop.systems.aluminum", fromlist=["x"]).AluminumSystem(ctx.cfg, ctx.model), ctx.cfg) if s_.name == "decide"][0].run(ctx)["verdict"] == "finetune_blocked"
    t = tmp_path / "assets"; t.mkdir()
    for f in ("m.pkl", "f.pkl", "rt.traj", "rv.traj"):
        (t / f).write_text("x")
    extra = {"pkl": str(t / "m.pkl"), "train": {"foundation_model": str(t / "f.pkl"), "replay": {"train": str(t / "rt.traj"), "valid": str(t / "rv.traj")}}}
    ctx, d = _decide(tmp_path / "c", _res(38.7), {"C12": 10}, extra)
    assert d["verdict"] == "finetune" and d["triggers_fired"] == ["accuracy"] and ctx.status_of("pool") == "pending"
    ctx, d = _decide(tmp_path / "d", _res(38.7), {"C12": 10}, extra, loop={"iteration": 3})
    assert d["verdict"] == "stop_max_iterations"
    par = tmp_path / "parent"; par.mkdir(); (par / "results.json").write_text(json.dumps(_res(38.5)))
    ctx, d = _decide(tmp_path / "e", _res(38.7), {"C12": 10}, extra, loop={"iteration": 1, "parent": str(par)})
    assert d["verdict"] == "stop_no_progress"


def test_unreliable_committee_does_not_trigger_the_loop(tmp_path):
    from bamprop.loop.steps import committee_sane
    assert committee_sane({"sigma_rms_median": 0.02, "threshold_eV_A": 0.066}) and not committee_sane({"sigma_rms_median": 0.88, "threshold_eV_A": 0.066})
    (tmp_path / "x" / "run" / "loop" / "01_uq").mkdir(parents=True)
    (tmp_path / "x" / "run" / "loop" / "01_uq" / "uq.json").write_text(json.dumps(
        {"uncertain_pct": 100.0, "n_frames": 33, "threshold_eV_A": 0.066, "sigma_rms_median": 0.88, "by_group": {}}))
    ctx, d = _decide(tmp_path / "x", _res(60.0), {"C12": 10})
    assert d["verdict"] == "trusted" and d["uncertainty"]["active"] is False and "committee unreliable" in d["uncertainty"]["note"]


def test_loop_jobs_that_run_lammps_get_both_environments():
    from bamprop.loop.steps import _section
    site = {"python": "py", "lammps": {"mliap": {"env": {"PYTHONPATH": "/lmp/python:/bam", "OMP_NUM_THREADS": "1"}}},
            "train": {"env": {"PYTHONPATH": "/dev:/bam"}}}
    assert _section(site, "train")["env"] == {"PYTHONPATH": "/dev:/bam"}
    assert _section(site, "train", with_lammps=True)["env"] == {"PYTHONPATH": "/dev:/bam:/lmp/python", "OMP_NUM_THREADS": "1"}
    assert site["train"]["env"] == {"PYTHONPATH": "/dev:/bam"}                       # site dict untouched


def test_site_dft_per_binary_override_and_potcar_split(tmp_path):
    site = {"name": "m", "dft": {"vasp": {"env": {"OMP_NUM_THREADS": "72"}, "std": {"modules": ["a"], "cmd": "run_std"}, "gam": {"modules": ["b"], "cmd": "run_gam"}}}}
    assert DFT.site_dft(site, "std")["cmd_std"] == "run_std" and DFT.site_dft(site, "std")["modules"] == ["a"]
    assert DFT.site_dft(site, "gam")["cmd_gam"] == "run_gam" and DFT.site_dft(site, "gam")["env"] == {"OMP_NUM_THREADS": "72"}
    pot = tmp_path / "POTCAR"
    pot.write_text("  PAW_PBE Al 04Jan2001\n   TITEL  = PAW_PBE Al 04Jan2001\n data\nEnd of Dataset\n  PAW_PBE Mg_pv 13Apr2007\n   TITEL  = PAW_PBE Mg_pv 13Apr2007\n data2\nEnd of Dataset\n")
    txt = DFT.potcar_text(["Mg", "Al"], {"potcar_files": [str(pot)]})
    assert txt.index("Mg_pv") < txt.index("PAW_PBE Al") and txt.count("End of Dataset") == 2
    with pytest.raises(DFT.DFTError):
        DFT.potcar_text(["Si"], {"potcar_files": [str(pot)]})
    for fl in ("Mg", "Mg_pv"):
        (tmp_path / "lib" / fl).mkdir(parents=True); (tmp_path / "lib" / fl / "POTCAR").write_text(f"   TITEL  = PAW_PBE {fl} x\nEnd of Dataset\n")
    assert "Mg_pv" in DFT.potcar_text(["Mg"], {"potcar_dir": str(tmp_path / "lib"), "potcar_map": {"Mg": "Mg_pv"}})
    assert "Mg_pv" not in DFT.potcar_text(["Mg"], {"potcar_dir": str(tmp_path / "lib")})


def test_zbased_species_convention_is_carried_into_every_python_job(tmp_path):
    from bamprop.loop.calc import is_zbased, stored_table_is_identity
    from bamprop.loop.steps import committee_args
    poly = {"pkl": "/m/model.pkl", "export_args": "--backend oeq --zbased", "uq": {"members": ["/m/student.pkl", {"path": "/m/seed2.pkl", "zbased": True}]}}
    assert is_zbased(poly) and not is_zbased({"export_args": "--backend oeq --head target"}) and not is_zbased(dict(poly, zbased=False))
    assert committee_args(poly) == "--models /m/model.pkl /m/student.pkl /m/seed2.pkl --zbased 1 0 1"
    assert stored_table_is_identity({"uniq_element": {z: z for z in range(0, 89)}})
    assert not stored_table_is_identity({"uniq_element": {z: z - 1 for z in range(1, 119)}})          # already fixed -> never shifted twice
    assert not stored_table_is_identity({"uniq_element": {12: 0, 13: 1, 14: 2}})


def test_whole_molecule_clusters_from_a_periodic_cell():
    from ase import Atoms
    from bamprop.loop.frames import molecules_whole, cut_clusters
    # two ethane-like molecules in a 10 A box, one of them split across the boundary
    L = 10.0
    def ethane(origin):
        c1 = np.array(origin); c2 = c1 + [1.53, 0, 0]
        hs = [c1 + v for v in ([-0.6, 0.9, 0], [-0.6, -0.6, 0.7], [-0.6, -0.6, -0.7])] + [c2 + v for v in ([0.6, 0.9, 0], [0.6, -0.6, 0.7], [0.6, -0.6, -0.7])]
        return ["C", "C"] + ["H"] * 6, [c1, c2] + hs
    s1, p1 = ethane([9.4, 5.0, 5.0])          # C2 sits at x = 10.93 -> wraps to 0.93
    s2, p2 = ethane([3.0, 5.0, 8.0])
    a = Atoms(s1 + s2, positions=np.array(p1 + p2), cell=[L, L, L], pbc=True)
    a.wrap()
    assert a.positions[1, 0] < 1.0                                        # really split
    pos, mols = molecules_whole(a)
    assert len(mols) == 2 and sorted(len(m) for m in mols) == [8, 8]
    m = [x for x in mols if 0 in x][0]
    assert np.ptp(pos[m], axis=0).max() < 3.0                             # the split molecule is whole again
    a.info = {"group": "eq", "source": "sample_eq.lammpstrj"}
    cl = cut_clusters(a, n_clusters=2, r_include=6.0, max_atoms=16, min_atoms=8, pad=10.0, rng=np.random.default_rng(1))
    assert len(cl) == 2 and all(len(c) == 16 for c in cl) and all(c.info["n_molecules"] == 2 for c in cl)
    c = cl[0]
    assert not c.pbc.any() and c.cell.lengths()[0] > 10 and c.info["group"] == "eq_cluster" and c.info["charge"] == 0
    # both molecules intact and placed next to each other (no image 10 A away)
    from ase.neighborlist import natural_cutoffs, neighbor_list
    i, j = neighbor_list("ij", c, natural_cutoffs(c, mult=1.2))
    assert len(i) == 2 * (7 * 2)                                          # 7 bonds per ethane, counted both ways
    assert np.ptp(c.positions, axis=0).max() < 12.0
    from ase.io import read
    FR.write_extxyz(str(Path(__file__).parent / "_rt.extxyz"), cl)
    rt = read(str(Path(__file__).parent / "_rt.extxyz"), index=":")
    FR.write_extxyz(str(Path(__file__).parent / "_rt.extxyz"), rt)                # second pass: values are numpy scalars now
    rt2 = read(str(Path(__file__).parent / "_rt.extxyz"), index=":")
    (Path(__file__).parent / "_rt.extxyz").unlink()
    assert rt2[0].info["n_molecules"] == 2 and rt2[0].info["charge"] == 0 and rt2[0].info["group"] == "eq_cluster"   # ints survive a re-write
    small = cut_clusters(a, n_clusters=1, r_include=6.0, max_atoms=8, min_atoms=8, rng=np.random.default_rng(2))
    assert len(small) == 1 and len(small[0]) == 8 and small[0].info["n_molecules"] == 1


def test_polymer_loop_with_a_molecular_protocol_cuts_clusters(tmp_path):
    site, models = _files(tmp_path)
    m = yaml.safe_load(Path(models).read_text())
    m["models"]["poly_test"].update(dft_protocol="poly_wb97mv", pkl="/fake/p.pkl")
    Path(models).write_text(yaml.safe_dump(m))
    c = tmp_path / "p.yaml"
    c.write_text(f"system: polymer\nname: pc\nmodel: poly_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 "structure: {type: repeat, head: O, repeat: CCO, dp: 9, n_chains: 4}\ntargets: {density: 3}\n"
                 "loop: {enabled: true, select: {cluster: {max_atoms: 200, r_include_A: 3.5}}}\n")
    assert main(["run", str(c)]) == 0
    w = tmp_path / "runs" / "pc"
    job = (w / "loop" / "02_pool" / "job.sh").read_text()
    assert "--out pool_periodic.extxyz" in job and "frames clusters --inp pool_periodic.extxyz --out pool.extxyz" in job
    assert "--r-include 3.5 --max-atoms 200" in job
    lab = (w / "loop" / "dft" / "job_label_1.sh").read_text()
    assert "pyscf_sp.py" in lab and "vasp" not in lab.split("ulimit")[1]
    # the periodic protocol keeps the old path
    m["models"]["poly_test"]["dft_protocol"] = "poly_pbe_d3bj"; Path(models).write_text(yaml.safe_dump(m))
    c2 = tmp_path / "p2.yaml"; c2.write_text(c.read_text().replace("name: pc", "name: pv"))
    assert main(["run", str(c2)]) == 0
    job = (tmp_path / "runs" / "pv" / "loop" / "02_pool" / "job.sh").read_text()
    assert "--out pool.extxyz" in job and "clusters" not in job


def test_finetune_mode_defaults_to_student_when_one_exists(tmp_path):
    from bamprop.loop.steps import finetune_mode
    site, models = _files(tmp_path, pkl="/fake/al.pkl")
    m = yaml.safe_load(Path(models).read_text())
    m["models"]["al_kid"] = {"system": "aluminum", "path": "/fake/kid.pt", "pkl": "/fake/kid.pkl", "backend": "mliap", "species": ["Al", "Mg", "Si"],
                             "student": True, "teacher": "al_test"}
    Path(models).write_text(yaml.safe_dump(m))
    c = tmp_path / "al.yaml"
    c.write_text(yaml.safe_dump({"system": "aluminum", "name": "d", "model": "al_test", "site": site, "models_file": models,
                                 "structure": {"type": "fcc"}, "targets": {"C12": 10}, "loop": {"enabled": True}}))
    cfg = load_config(c)
    from bamprop.registry import get_model
    ctx = Context(cfg, get_model("al_test", models), {}, tmp_path / "run", make_executor("local"))
    assert cfg["loop"]["finetune"]["mode"] == "auto" and finetune_mode(ctx) == "student" and cfg["loop"]["finetune"]["student"] == "al_kid"
    ctx2 = Context(cfg, get_model("poly_test", models), {}, tmp_path / "run2", make_executor("local"))
    cfg["loop"]["finetune"]["student"] = None
    assert finetune_mode(ctx2) == "teacher"                                    # no student for this model: teacher multihead
    cfg["loop"]["finetune"]["mode"] = "teacher"
    assert finetune_mode(ctx) == "teacher"                                     # explicit setting wins


def test_distill_frames_and_resource_monitor(tmp_path):
    from bamprop.loop import distill_set as DS
    from bamprop import resmon
    from bamprop.loop.steps import job_script as loop_job
    from bamprop.lammps import job_script as lmp_job
    cell = bulk("Al", cubic=True, a=4.05) * (2, 2, 2); cell.info = {"group": "npt"}
    mol = bulk("Al", cubic=True, a=4.05); mol.set_cell(None); mol.set_pbc(False); mol.info = {"group": "relax"}
    groups = {"npt": [cell.copy() for _ in range(10)], "relax": [mol.copy() for _ in range(10)], "empty": []}
    from ase.io import write
    write(str(tmp_path / "extra.extxyz"), [cell.copy() for _ in range(5)])
    frames, summary = DS.build(groups, extras=[str(tmp_path / "extra.extxyz")], n_extra=3, max_frames=100, rattles=(0.03,), strains=(0.02,))
    assert summary["npt"] == 10 and summary["relax"] == 10 and summary["extra:extra"] == 3
    aug = {k: v for k, v in summary.items() if "+" in k}
    assert sum(aug.values()) == 20 and set(aug) == {"npt+rattle", "npt+strain", "relax+rattle"}      # copies capped at the base count; molecules are not strained
    st = [a for a in frames if a.info.get("augment") == "strain"][0]
    assert abs(st.cell.volume / cell.cell.volume - 1) < 0.1 and st.cell.volume != cell.cell.volume
    few, _ = DS.build(groups, max_frames=12)
    assert len(few) <= 12
    (tmp_path / "log.md").write_text("x\nLoop time of 10.0 on 1 procs for 2000 steps with 108 atoms\nLoop time of 5.0 on 1 procs for 1000 steps with 108 atoms\n")
    th = resmon.lammps_throughput(str(tmp_path))
    assert th["md_steps"] == 3000 and abs(th["ms_per_step"] - 5.0) < 1e-6 and th["atoms"] == 108
    site = {"python": "/env/bin/python", "slurm": {"partition": None, "gres": "gpu:1", "cpus": 8, "mem": None, "extra": []}, "pre": [], "modules": [], "env": {},
            "lammps": {"mliap": {"bin": "/l/lmp", "env": {}}}}
    s1 = loop_job(site, {"python": "/env/bin/python", "env": {}, "modules": [], "slurm": {}}, "j", "/w", "echo hi", 1, "local")
    s2 = lmp_job(site, {"backend": "mliap"}, "j", "/w", "echo hi", executor="local")
    for s in (s1, s2):
        assert "-m bamprop.resmon $$ resources.json" in s and "kill -TERM $RESMON_PID" in s and s.index("resmon") < s.index("echo hi")


def test_auto_approve_policy():
    from bamprop.loop.steps import auto_approve_decision, LOOP_DEFAULTS
    sel = {"n_selected": 40, "protocol": "al_pbe_elastic", "cost": {"gpu_hours": 1.2}}
    assert LOOP_DEFAULTS["approve"] == "manual"
    assert auto_approve_decision(dict(LOOP_DEFAULTS), sel, True)[0] is False                      # manual by default
    ok, why = auto_approve_decision(dict(LOOP_DEFAULTS, approve="auto"), sel, True)
    assert ok and "1.2 GPU-h" in why
    assert auto_approve_decision(dict(LOOP_DEFAULTS, approve="auto"), sel, False, "no VASP")[0] is False       # cannot run here
    assert auto_approve_decision(dict(LOOP_DEFAULTS, approve="auto", approve_max_gpu_hours=1.0), sel, True)[0] is False   # over budget
    assert auto_approve_decision(dict(LOOP_DEFAULTS, approve="auto", approve_max_gpu_hours=0), sel, True)[0] is True      # 0 = no limit
    assert auto_approve_decision(dict(LOOP_DEFAULTS, approve="auto"), {"n_selected": 0}, True)[0] is False
    from bamprop.config import validate, ConfigError
    import pytest as _pt
    base = {"system": "aluminum", "name": "t", "model": "al_test", "structure": {"type": "fcc"}, "targets": {"C12": 10}}
    assert validate(dict(base, loop={"enabled": True, "approve": "auto"}))["loop"]["approve"] == "auto"
    with _pt.raises(ConfigError):
        validate(dict(base, loop={"enabled": True, "approve": "yes"}))


def test_decide_novelty_for_elements_outside_the_fine_tuning_data(tmp_path):
    t = tmp_path / "assets"; t.mkdir()
    for f in ("m.pkl", "f.pkl", "rt.traj", "rv.traj"):
        (t / f).write_text("x")
    extra = {"pkl": str(t / "m.pkl"), "train": {"foundation_model": str(t / "f.pkl"), "replay": {"train": str(t / "rt.traj"), "valid": str(t / "rv.traj")}},
             "untrained_elements": ["Cu"]}
    ctx, d = _decide(tmp_path / "n", _res(60.0), {"C12": 10}, extra)              # accuracy met, but Cu was never fine-tuned on
    assert d["verdict"] == "finetune" and d["triggers_fired"] == ["novelty"] and "Cu" in d["why"]
    ctx, d = _decide(tmp_path / "m", _res(60.0), {"C12": 10}, extra, loop={"triggers": ["accuracy"]})
    assert d["verdict"] == "trusted"                                               # novelty trigger switched off


def test_quinone_target_names_with_underscore():
    from bamprop.config import _validate_loop, ConfigError
    cfg = {"targets": {"E_adiab": 5, "E_vert": "5"}, "loop": {"enabled": True}}
    _validate_loop(cfg, "quinone")
    assert cfg["targets"] == {"E_adiab": 5.0, "E_vert": 5.0}
    cfg = {"targets": {"C12_0K": 10}, "loop": {}}
    _validate_loop(cfg, "aluminum")
    try:
        _validate_loop({"targets": {"E_bogus": 5}, "loop": {}}, "quinone")
        assert False
    except ConfigError:
        pass


def test_registry_writes_installation_paths_relative(tmp_path):
    from bamprop.registry import relative_paths, _anchor_paths
    (tmp_path / "site.yaml").write_text("{}")
    mf = tmp_path / "aluminum" / "models.yaml"; mf.parent.mkdir()
    pt = tmp_path / "aluminum" / "distill" / "al_v2" / "s.pt"
    e = dict(path=str(pt), pkl=str(tmp_path / "quinone" / "q.pkl"), uq=dict(members=[{"path": "/elsewhere/m.pkl"}, str(pt)]),
             train=dict(target=dict(train=str(pt), valid=None), foundation_model="/elsewhere/f.pkl"), applicability=str(pt))
    r = relative_paths(e, mf)
    assert r["path"] == "distill/al_v2/s.pt" and r["pkl"] == "../quinone/q.pkl" and r["train"]["target"]["train"] == "distill/al_v2/s.pt"
    assert r["uq"]["members"][0]["path"] == "/elsewhere/m.pkl" and r["uq"]["members"][1] == "distill/al_v2/s.pt"
    assert r["train"]["foundation_model"] == "/elsewhere/f.pkl" and r["applicability"] == str(pt) and e["path"] == str(pt)
    assert _anchor_paths(r, str(mf.parent))["path"] == os.path.normpath(str(pt))      # round trip


def test_run_stops_early_when_the_model_file_is_missing(tmp_path):
    from bamprop.cli import _require_model_files
    m = dict(name="x", path=str(tmp_path / "none.pt"), pkl=str(tmp_path / "none.pkl"), backend="mliap")
    with pytest.raises(SystemExit, match="not found on this computer"):
        _require_model_files({"executor": "local"}, m)
    _require_model_files({"executor": "dry"}, m)
    (tmp_path / "none.pt").write_text("")
    _require_model_files({"executor": "local"}, m)                       # only the loop needs the pkl


def test_release_relpaths_rewrites_only_path_values():
    from bamprop.relpaths import rewrite
    t = ("models:\n  a:\n    path: /r/aluminum/d/x.pt  # c\n    pkl: '/r/aluminum/d/x.pkl'\n    description: see /r/aluminum/d/e.json\n"
         "    uq:\n      members:\n      - /r/quinone/m.pkl\n      - /other/m.pkl\n    train:\n      target:\n        train: /r/aluminum/t.traj\n")
    out, n = rewrite(t, "aluminum/models.yaml", ["/r"])
    assert n == 4 and "path: d/x.pt  # c" in out and "pkl: d/x.pkl" in out and "- ../quinone/m.pkl" in out
    assert "see /r/aluminum/d/e.json" in out and "- /other/m.pkl" in out and "train: t.traj" in out


def test_student_register_keeps_every_dft_round_and_the_teacher_committee(tmp_path):
    """Round 2: the run's model is ft1 (a student with a parent); it trained on 04_dataset/target_* (round-1 + round-2
    labels). The ft2 entry must keep that cumulative set (round 3 merges onto it) and use the TEACHER in its committee."""
    from bamprop.loop.steps import Export, trained_dft_sets
    from bamprop.registry import get_model
    site, models = _files(tmp_path, pkl=str(tmp_path / "teacher.pkl"))
    m = yaml.safe_load(Path(models).read_text())
    m["models"]["al_kid"] = {"system": "aluminum", "path": "/fake/kid.pt", "pkl": "/fake/kid.pkl", "backend": "mliap", "species": ["Al", "Mg", "Si"],
                             "student": True, "teacher": "al_test", "train": {"target": {"train": "/fake/distill_train.traj", "valid": "/fake/distill_valid.traj"}}}
    m["models"]["al_kid_ft1"] = dict(m["models"]["al_kid"], path="/fake/ft1.pt", pkl="/fake/ft1.pkl", parent="al_kid", base_name="al_kid", version=1,
                                     export_args="--backend oeq --head replay", multihead=True,
                                     train={"target": {"train": "/r1/new_train.traj", "valid": "/r1/new_valid.traj"}})
    Path(models).write_text(yaml.safe_dump(m))
    c = tmp_path / "al.yaml"
    c.write_text(yaml.safe_dump({"system": "aluminum", "name": "d_it1", "model": "al_kid_ft1", "site": site, "models_file": models,
                                 "structure": {"type": "fcc"}, "targets": {"C12": 10}, "loop": {"enabled": True, "iteration": 1}}))
    cfg = load_config(c)
    run = tmp_path / "run"; L = run / "loop"
    (L / "05_finetune").mkdir(parents=True); (L / "04_dataset").mkdir()
    d4 = L / "04_dataset"
    (L / "05_finetune" / "spec_finetune.json").write_text(json.dumps(dict(method="student_multihead", dft_cumulative=True,
        target=dict(train=str(d4 / "target_train.traj"), valid=str(d4 / "target_valid.traj")))))
    assert trained_dft_sets(L, True)["train"] == str(d4 / "target_train.traj")
    ctx = Context(cfg, get_model("al_kid_ft1", models), {}, run, make_executor("local"))
    ex = dict(name="al_kid_ft2", pkl=str(L / "ft2.pkl"), pt=str(L / "ft2.pt"), finetuned_student=True, multihead=True, head="target")
    Export(None, [])._register(ctx, ex)
    e = yaml.safe_load((L / "models_next.yaml").read_text())["models"]["al_kid_ft2"]
    reg = lambda p: os.path.normpath(os.path.join(L, p))            # written relative to models_next.yaml
    assert reg(e["train"]["target"]["train"]) == str(d4 / "target_train.traj")
    assert reg(e["uq"]["members"][0]["path"]) == str(tmp_path / "teacher.pkl") and e["parent"] == "al_kid_ft1"
    assert e["export_args"] == "--backend oeq --head target"
    # round 1 (no parent, no spec): the new labels only
    (L / "05_finetune" / "spec_finetune.json").unlink()
    assert trained_dft_sets(L, False)["train"] == str(d4 / "new_train.traj")


def test_has_stress_looks_past_the_first_frames(tmp_path):
    from ase.io.trajectory import Trajectory
    from ase.calculators.singlepoint import SinglePointCalculator
    from bamprop.loop.steps import _has_stress
    t = Trajectory(str(tmp_path / "x.traj"), "w")
    for i in range(6):
        a = bulk("Al", "fcc", a=4.05)
        a.calc = SinglePointCalculator(a, energy=-3.0, forces=np.zeros((1, 3)), **({"stress": np.zeros(6)} if i == 5 else {}))
        t.write(a)
    t.close()
    assert _has_stress(tmp_path / "x.traj") and not _has_stress(tmp_path / "missing.traj")


def test_export_replaces_the_parents_head():
    from bamprop.loop.steps import export_head_args
    assert export_head_args("--backend oeq --head replay", "target") == "--backend oeq --head target"
    assert export_head_args("--backend oeq --head=target --zbased", None) == "--backend oeq --zbased"


def test_select_drops_structures_labelled_in_earlier_rounds(tmp_path):
    from ase.io import write
    from bamprop.loop.steps import labelled_paths
    base = bulk("Al", "fcc", a=4.05, cubic=True) * (2, 2, 2)
    old = [RC._strained(base, np.eye(3) * 0.01, 0.0, np.random.default_rng(0), {})]
    again = old[0].copy(); again.positions += 0.004; again.positions[0] -= again.cell[0]   # same structure, another periodic image
    new = RC._strained(base, np.eye(3) * -0.02, 0.0, np.random.default_rng(0), {})
    d = FR.dist_to_labelled([again, new, bulk("Cu", "fcc", a=3.6)], old)
    assert d[0] < 0.01 and d[1] > 0.05 and d[2] == float("inf")
    # parent chain: it2 -> it1 -> it0, each with its round's new labels
    runs = []
    for i in range(3):
        r = tmp_path / f"run_it{i}"; (r / "loop" / "04_dataset").mkdir(parents=True)
        write(str(r / "loop" / "04_dataset" / "new_train.traj"), old)
        (r / "config_used.json").write_text(json.dumps({"loop": {"parent": f"../run_it{i - 1}"} if i else {}}))
        runs.append(r)
    ctx = Context({"loop": {"parent": str(runs[1])}}, {"name": "s", "student": True}, {}, runs[2], make_executor("local"))
    p = labelled_paths(ctx)
    assert p == [str(runs[1] / "loop/04_dataset/new_train.traj"), str(runs[0] / "loop/04_dataset/new_train.traj")]


def test_al_recipe_changes_with_the_iteration_seed():
    base = bulk("Al", "fcc", a=4.05, cubic=True)
    a = RC.al_candidates(base, ["xx"], {"seed": 11}); b = RC.al_candidates(base, ["xx"], {"seed": 11 + 1009})
    rnd = [i for i, x in enumerate(a) if x.info["recipe"] == "strain_random"]
    assert all(np.abs(a[i].cell.array - b[i].cell.array).max() > 1e-6 for i in rnd)


def test_pool_seed_mixes_run_and_iteration():
    s = {RC.pool_seed(11, n, i) for n in ("al_loop", "al_loop_it1", "other") for i in (0, 1, 2)}
    assert len(s) == 9 and RC.pool_seed(11, "al_loop", 1) == RC.pool_seed(11, "al_loop", 1)


def test_loop_training_is_capped_only_by_the_safety_nepoch():
    from bamprop.loop.steps import loop_nepoch
    assert loop_nepoch({"hyper": {}}) == 300 and loop_nepoch({}) == 300 and loop_nepoch({"hyper": {"nepoch": 1}}) == 1
