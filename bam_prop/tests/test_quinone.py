import json, yaml
from pathlib import Path
import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from bamprop.cli import main
from bamprop.config import load_config, ConfigError
from bamprop.builders import quinone_complex as QC
from bamprop.analysis import quinone_eads as QA

PBQ = "O=C1C=CC(=O)C=C1"


def _files(tmp):
    (tmp / "site.yaml").write_text(yaml.safe_dump({"python": "python3", "scratch_root": str(tmp / "runs"), "slurm": {"partition": "p", "gres": "gpu:1"},
                                                   "train": {"python": "/env/bin/python", "env": {"PYTHONPATH": "/fake/BAM-torch"}}}))
    (tmp / "models.yaml").write_text(yaml.safe_dump({"models": {"q_test": {"system": "quinone", "path": "/fake/q.pkl", "backend": "ase", "head_e_corr": 0,
                                                                          "species": ["H", "C", "O"], "reference": {"co2_free_dft_eV": -5132.73}}}}))
    return str(tmp / "site.yaml"), str(tmp / "models.yaml")


def test_builder_makes_one_bound_carbonate_and_split_conserves_atoms():
    built = QC.build_from_smiles(PBQ, orientations=QC.ORIENTATIONS[:1])
    assert len(built) == 1                                   # the two carbonyl O of p-benzoquinone are symmetry equivalent
    many = QC.build_from_smiles(PBQ)
    assert 3 <= len(many) <= len(QC.ORIENTATIONS) and len({n for n, _ in many}) == len(many) and all(n.startswith("site1_") for n, _ in many)
    assert all(QC.count_carbonates(c) == 1 for _, c in many)
    cx = built[0][1]
    assert cx.get_chemical_formula() == "C7H4O4" and QC.n_fragments(cx) == 1 and QC.count_carbonates(cx) == 1
    q, co2, g = QC.split_fragments(cx)
    assert q.get_chemical_formula() == "C6H4O2" and co2.get_chemical_formula() == "CO2"     # bridging O stays with the quinone
    assert abs(g["d_CO2"] - 1.48) < 0.02 and abs(g["oco_angle_deg"] - 130.0) < 1.0
    assert len(QC.build_from_smiles("O=C1C=CC(=O)C(C)=C1", orientations=QC.ORIENTATIONS[:1])) == 2   # methyl breaks the symmetry -> two sites


def test_verdicts_and_graph_hash():
    cx = QC.build_from_smiles(PBQ, orientations=QC.ORIENTATIONS[:1])[0][1]
    assert QC.classify(cx, cx)[0] == "bound"
    g = QC.carbonate_geometry(cx)
    far = cx.copy()
    idx = [g["carbonate_C"]] + g["terminal_O"]
    shift = far.positions[g["carbonate_C"]] - far.positions[g["bridge_O"]]
    far.positions[idx] += 3.0 * shift / np.linalg.norm(shift)
    v, m = QC.classify(cx, far)
    assert v == "desorbed" and m["n_frag"] == 2
    lost = cx.copy(); del lost[[i for i, s in enumerate(lost.get_chemical_symbols()) if s == "H"][0]]
    assert QC.classify(cx, lost)[0] == "reaction"
    rattled = cx.copy(); rattled.rattle(0.02, seed=1)
    assert QC.wl_hash(rattled) == QC.wl_hash(cx) != QC.wl_hash(far)
    with pytest.raises(ValueError):
        QC.split_fragments(far)                              # a free CO2 is not a binding-energy input


def test_energy_assembly_offsets_minima_and_accuracy():
    meta = [dict(name=f"s{k}", formula_quinone="C6H4O2", natoms_complex=15, d_CO2=1.5, wl_hash_quinone="q", wl_hash_complex="c", known_species=True) for k in range(4)]
    ev = {f"s{k}": dict(e_complex=-100.0 - 3.0 - 0.01 * k, e_quinone=-60.0, e_co2=-40.0, fmax_complex=1.0, force_mae_vs_label=0.02) for k in range(4)}
    rx = {"__co2_free__": {"e_final": -41.0}}
    for k, e in enumerate([-103.500, -103.502, -103.900, -103.0]):
        rx[f"s{k}"] = dict(e_complex=e, e_quinone=-60.2, verdict="bound" if k < 3 else "desorbed", converged=True, d_CO2=1.46, steps=50, rmsd_heavy_vs_start=0.1)
    ref = {f"s{k}": {"e_vert_dft": -3.2 - 0.01 * k, "e_adiab_dft": v} for k, v in enumerate([-1.50, -1.50, -1.90, ""])}
    out = QA.assemble(meta, ev, rx, co2_free_dft_eV=-42.0, reference=ref, merge_tol_eV=0.005)
    s0 = out["structures"][0]
    assert abs(s0["e_vert"] + 3.0) < 1e-9 and abs(s0["e_adiab"] - (-103.5 + 60.2 + 41.0)) < 1e-9
    assert abs(s0["e_adiab_co2ref"] - (s0["e_adiab"] + 1.0)) < 1e-9 and abs(out["co2_free"]["offset_eV"] - 1.0) < 1e-9
    assert "e_adiab" not in out["structures"][3] and out["verdicts"] == {"bound": 3, "desorbed": 1}
    assert [m["n_structures"] for m in out["minima"]] == [1, 2]                  # -2.700 alone, the two within 2 meV merged
    a = out["accuracy"]["e_vert"]
    assert abs(a["bias"] - 0.2) < 1e-9 and a["mae_offset_removed"] < 1e-9 and a["same_sign"] == 4
    assert abs(out["accuracy"]["e_adiab"]["bias"] - (-0.8)) < 2e-3 and out["accuracy"]["force_mae_eV_A"] == 0.02


def test_quinone_dry_run_and_config_rules(tmp_path):
    site, models = _files(tmp_path)
    c = tmp_path / "q.yaml"
    c.write_text(f"system: quinone\nname: pbq\nmodel: q_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\nstructure: {{type: smiles, smiles: '{PBQ}'}}\n")
    assert main(["validate", str(c)]) == 0 and main(["run", str(c)]) == 0
    w = tmp_path / "runs" / "pbq"
    assert set(json.loads((w / "state.json").read_text())["steps"]) == {"vertical", "relax", "analysis"}
    inp = json.loads((w / "01_inputs" / "inputs.json").read_text())["structures"]
    assert len(inp) >= 3 and inp[0]["formula_quinone"] == "C6H4O2" and (w / "01_inputs" / "site1_a" / "co2.extxyz").exists()
    spec = json.loads((w / "03_relax" / "spec_relax.json").read_text())
    assert spec["pkl"] == "/fake/q.pkl" and spec["head_e_corr"] == 0 and spec["zbased"] is False and spec["optimizer"]["fmax"] == 0.01
    job = (w / "03_relax" / "job.sh").read_text()
    assert "/env/bin/python -m bamprop.quinone_run relax spec_relax.json" in job and 'PYTHONPATH="/fake/BAM-torch"' in job and "--gres=gpu:1" in job
    c.write_text(c.read_text() + "loop: true\n")
    assert load_config(c)["loop"]["enabled"] is True and "novelty" in load_config(c)["loop"]["triggers"]
    c.write_text(c.read_text() + "targets: {C12: 5}\n")
    with pytest.raises(ConfigError):
        load_config(c)                                       # quinone targets are E_adiab / E_vert
    # file input: a structure with a free CO2 is skipped, elements outside the model are refused
    cx = QC.build_from_smiles(PBQ, orientations=QC.ORIENTATIONS[:1])[0][1]
    free = cx + Atoms("CO2", positions=[[20, 0, 0], [21.16, 0, 0], [18.84, 0, 0]])
    write(str(tmp_path / "in.extxyz"), [cx, free])
    c.write_text(f"system: quinone\nname: fromfile\nmodel: q_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\nstructure: {{type: file, path: in.extxyz}}\nproperties: [vertical]\n")
    assert main(["run", str(c)]) == 0
    meta = json.loads((tmp_path / "runs" / "fromfile" / "01_inputs" / "inputs.json").read_text())
    assert len(meta["structures"]) == 1 and len(meta["skipped"]) == 1 and "connected" in meta["skipped"][0]["why"]


def _loop_files(tmp):
    """Site + registry of a quinone model with every closed-loop asset (fake files)."""
    a = tmp / "assets"; a.mkdir(exist_ok=True)
    for f in ("q.pkl", "found.pkl", "rt.traj", "rv.traj", "tt.traj", "tv.traj"):
        (a / f).write_text("x")
    (tmp / "site.yaml").write_text(yaml.safe_dump({"python": "python3", "scratch_root": str(tmp / "runs"), "slurm": {"partition": "p", "gres": "gpu:1"},
                                                   "train": {"python": "/env/bin/python", "env": {"PYTHONPATH": "/fake/BAM-torch"}},
                                                   "dft": {"pyscf": {"python": "/pyscf/bin/python", "env": {"GPU4PYSCF_MEM_CAP_GB": "24"}}}}))
    (tmp / "models.yaml").write_text(yaml.safe_dump({"models": {"q_loop": {
        "system": "quinone", "path": str(a / "q.pkl"), "pkl": str(a / "q.pkl"), "backend": "ase", "head_e_corr": 0, "multihead": True,
        "species": ["H", "C", "O"], "reference": {"co2_free_dft_eV": -5132.73}, "dft_protocol": "quinone_wb97mv", "known_species": ["180c5118c27a"],
        "uq": {"members": [], "force_mae_ref_eV_A": 0.0165},
        "train": {"foundation_model": str(a / "found.pkl"), "target": {"train": str(a / "tt.traj"), "valid": str(a / "tv.traj")},
                  "replay": {"train": str(a / "rt.traj"), "valid": str(a / "rv.traj")}, "hyper": {"nepoch": 2}}}}}))
    return str(tmp / "site.yaml"), str(tmp / "models.yaml")


def test_quinone_loop_dry_run_renders_pyscf_labelling_and_python_export(tmp_path):
    site, models = _loop_files(tmp_path)
    c = tmp_path / "ql.yaml"
    c.write_text(f"system: quinone\nname: ql\nmodel: q_loop\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 f"structure: {{type: smiles, smiles: '{PBQ}', orientations: 1}}\nloop: {{enabled: true, triggers: [accuracy, novelty], dft: {{n_jobs: 1}}}}\n")
    assert main(["run", str(c)]) == 0
    w = tmp_path / "runs" / "ql"
    st = json.loads((w / "state.json").read_text())["steps"]
    assert list(st)[:3] == ["vertical", "relax", "analysis"] and list(st)[3:] == ["uq", "decide", "pool", "select", "approve", "label_1", "merge", "finetune", "export", "rerun"]
    lab = (w / "loop" / "dft" / "job_label_1.sh").read_text()
    assert "/pyscf/bin/python ../pyscf_sp.py ." in lab and 'result.json' in lab and 'GPU4PYSCF_MEM_CAP_GB="24"' in lab
    ft = json.loads((w / "loop" / "05_finetune" / "spec_finetune.json").read_text())
    assert ft["init_from"] == "current" and ft["foundation_model"].endswith("q.pkl")       # already multihead: continue, do not re-expand the readouts
    assert "train_run pycheck" in (w / "loop" / "07_export" / "job.sh").read_text()
    ex = json.loads((w / "loop" / "07_export" / "export.json").read_text())
    assert ex["backend"] == "ase" and ex["pt"] == ex["pkl"] and ex["name"] == "q_loop_ft1"


def test_pyscf_protocol_inputs_and_collection(tmp_path):
    from bamprop.loop import dft as DFT
    prot = DFT.load_protocol("quinone_wb97mv")
    assert prot["code"] == "pyscf" and prot["pyscf"]["xc"] == "wb97m-v" and prot["pyscf"]["basis"] == "def2-tzvpd"
    cx = QC.build_from_smiles(PBQ, orientations=QC.ORIENTATIONS[:1])[0][1]
    cx.set_cell([30, 30, 30]); cx.center(); cx.info = {"charge": -2, "group": "minimum", "wl_quinone": "abc"}
    co2 = QC.free_co2(); co2.info = {"charge": 0, "group": "co2_free"}
    rows = DFT.write_inputs(tmp_path / "dft", [cx, co2], prot)
    assert [r["charge"] for r in rows] == [-2, 0] and (tmp_path / "dft" / "pyscf_sp.py").exists()
    inp = json.loads((tmp_path / "dft" / "s0000" / "input.json").read_text())
    assert inp["charge"] == -2 and inp["spin"] == 0 and inp["settings"]["auxbasis"] == "def2-universal-jkfit" and inp["settings"]["grid"] == [99, 590]
    from ase.io import read
    g = read(str(tmp_path / "dft" / "s0000" / "geometry.extxyz"))
    assert not g.pbc.any() and g.cell.volume == 0 and g.info["wl_quinone"] == "abc"          # the box used for descriptors is gone
    bare = cx.copy(); bare.info = {}
    with pytest.raises(DFT.DFTError):
        DFT.write_inputs(tmp_path / "dft2", [bare], prot)                                    # every structure must state its charge
    script = DFT.run_script(prot, {"python": "/pyscf/bin/python"}, 0, 1)
    assert "/pyscf/bin/python ../pyscf_sp.py ." in script and "result.json" in script
    DFT.write_run_all(tmp_path / "dft", prot)
    assert "PYSCF_PYTHON" in (tmp_path / "dft" / "run_all.sh").read_text()
    assert DFT.n_finished(tmp_path / "dft", prot) == 0
    f0 = np.zeros((len(cx), 3)); f0[0, 0] = 0.5
    (tmp_path / "dft" / "s0000" / "result.json").write_text(json.dumps(dict(converged=True, energy_eV=-1234.5, forces_eV_A=f0.tolist(), charge=-2, spin=0, seconds=3.0)))
    (tmp_path / "dft" / "s0001" / "result.json").write_text(json.dumps(dict(converged=False, energy_eV=-5132.0, forces_eV_A=np.zeros((3, 3)).tolist(), charge=0, spin=0)))
    assert DFT.n_finished(tmp_path / "dft", prot) == 2
    frames, report = DFT.collect(tmp_path / "dft", prot, max_force=30)
    assert len(frames) == 1 and [r["ok"] for r in report] == [True, False] and "not converged" in report[1]["why"]
    a = frames[0]
    assert a.get_potential_energy() == -1234.5 and a.get_forces()[0, 0] == 0.5 and a.info["charge"] == -2 and a.info["wl_quinone"] == "abc" and not a.pbc.any()
    cost = DFT.estimate_cost([cx, co2], prot)
    assert 0 < cost["gpu_hours"] < 0.2


class _Ctx:
    def __init__(self, workdir, cfg):
        self.workdir, self.cfg, self.dry, self.lines = workdir, cfg, False, []
    def log(self, m):
        self.lines.append(m)


def test_quinone_loop_hooks_errors_triggers_and_pool(tmp_path):
    from bamprop.systems.quinone import QuinoneSystem
    from ase.io import read, write
    from ase.io.trajectory import Trajectory
    model = {"name": "q", "species": ["H", "C", "O"], "known_species": ["180c5118c27a"], "trained_species": ["zzz"]}
    cfg = {"loop": {"select": {"n_structures": 6, "max_atoms_dft": 450, "recipe": {"rattles": [0.03], "scan_d_A": [1.8, 2.4]}}, "iteration": 0}}
    q = QuinoneSystem(cfg, model)
    # accuracy errors and the novelty trigger from a results dict
    res = {"structures": [dict(name="a", formula_quinone="C6H4O2", wl_hash_quinone="180c5118c27a", e_adiab=-2.0, e_adiab_dft=-1.8, e_vert=-3.0, e_vert_dft=-2.5),
                          dict(name="b", formula_quinone="C7H6O2", wl_hash_quinone="new1", e_adiab=-1.5, e_adiab_dft=-1.4)],
           "accuracy": {"e_adiab": {"n": 2, "mae": 0.15, "bias": -0.15}, "e_vert": {"n": 1, "mae": 0.5, "bias": -0.5}}}
    err = q.loop_errors(res)
    assert set(err) == {"E_adiab"} and abs(err["E_adiab"]["err_pct"] - 100 * 0.15 / 1.6) < 1e-9 and err["E_adiab"]["n"] == 2   # E_vert: a single pair is no statistic
    trig = q.loop_triggers(None, res)
    assert "C7H6O2" in trig["novelty"] and "C6H4O2" not in trig["novelty"]
    res["structures"][1]["wl_hash_quinone"] = "zzz"
    assert q.loop_triggers(None, res)["novelty"] is None                                        # fine-tuned-on skeletons count as known
    assert QuinoneSystem(cfg, {"species": ["H", "C", "O"]}).loop_triggers(None, res)["novelty"] is None   # no species list: trigger inactive
    # a fake run directory -> candidate pool with charges, groups and a CO2 scan
    w = tmp_path / "run"
    built = QC.build_from_smiles(PBQ, orientations=QC.ORIENTATIONS[:2])
    metas = []
    for name, cx in built:
        (w / "01_inputs" / name).mkdir(parents=True)
        write(str(w / "01_inputs" / name / "complex.extxyz"), cx)
        sd = w / "03_relax" / "structures" / name; sd.mkdir(parents=True)
        t = Trajectory(str(sd / "complex_opt.traj"), "w")
        for k in range(4):
            b = cx.copy(); b.rattle(0.01 * k, seed=k); t.write(b)
        t.close()
        write(str(sd / "complex_final.extxyz"), cx)
        qn, _, _ = QC.split_fragments(cx)
        write(str(sd / "quinone_final.extxyz"), qn)
        metas.append(dict(name=name, wl_hash_quinone=QC.wl_hash(qn)))
    (w / "01_inputs" / "inputs.json").write_text(json.dumps({"structures": metas}))
    ctx = _Ctx(w, cfg)
    fr = q.loop_frames(ctx)
    assert len(fr["start"]) == 2 and len(fr["relax_path"]) == 8 and len(fr["final"]) == 2 and all(a.cell.volume > 0 for a in fr["start"])
    d = w / "loop" / "02_pool"; d.mkdir(parents=True)
    body = q.loop_pool(ctx, d, None)
    pool = read(str(d / "pool.extxyz"), index=":")
    groups = {}
    for a in pool:
        groups[a.info["group"]] = groups.get(a.info["group"], 0) + 1
    assert "candidate structures" in body and groups["scan"] == 4 and groups["minimum"] == 2 and groups["quinone_minimum"] == 2 and groups["co2_free"] == 1
    assert {a.info["charge"] for a in pool if a.info["group"].startswith("co2")} == {0} and {a.info["charge"] for a in pool if a.info["group"] == "scan"} == {-2}
    sc = [a for a in pool if a.info["group"] == "scan" and a.info["d_CO2"] == 2.4][0]
    g = QC.carbonate_geometry(sc)                                                             # CO2 moved along the bridge bond, geometry still parsable
    assert g is None or abs(g["d_CO2"] - 2.4) < 0.05
    assert all(a.info.get("wl_quinone") for a in pool if a.info["group"] not in ("co2_free", "co2_rattle"))
    # registry bookkeeping after a round: the labelled skeletons become 'trained'
    (w / "loop" / "04_dataset").mkdir(parents=True)
    t = Trajectory(str(w / "loop" / "04_dataset" / "new_train.traj"), "w")
    for a in pool[:3]:
        t.write(a)
    t.close()
    entry = {"bias": []}
    q.loop_register(ctx, entry)
    assert entry["trained_species"] == sorted({a.info["wl_quinone"] for a in pool[:3]}) and "never validated" in entry["bias"][0]
