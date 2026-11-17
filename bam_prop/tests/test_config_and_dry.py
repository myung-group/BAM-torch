import os, textwrap, yaml, json
from pathlib import Path
import pytest
from bamprop.config import load_config, ConfigError
from bamprop.registry import get_model, load_site
from bamprop.cli import main

SITE = {"python": "python3", "scratch_root": None, "slurm": {"partition": "p", "gres": "gpu:1"},
        "lammps": {"pair_bam": {"bin": "/fake/lmp_bam", "kokkos": False}, "mliap": {"bin": "/fake/lmp_kk", "kokkos": True}}}


def _site(tmp):
    p = tmp / "site.yaml"; s = dict(SITE); s["scratch_root"] = str(tmp / "runs"); p.write_text(yaml.safe_dump(s)); return str(p)


def _models(tmp):
    p = tmp / "models.yaml"
    p.write_text(yaml.safe_dump({"models": {
        "al_test": {"system": "aluminum", "path": "/fake/al.pt", "backend": "mliap", "species": ["Al", "Mg", "Si"]},
        "poly_test": {"system": "polymer", "path": "/fake/poly.pt", "backend": "mliap", "species": ["H", "C", "O"]}}}))
    return str(p)


def test_config_defaults_and_errors(tmp_path):
    c = tmp_path / "c.yaml"
    c.write_text("system: aluminum\nname: t\nmodel: al_test\nstructure: {type: fcc}\n")
    cfg = load_config(c)
    assert cfg["properties"] == ["lattice", "elastic_0K", "elastic_finite_T"]
    assert cfg["structure"]["supercell"] == [3, 3, 3]
    c.write_text("system: aluminum\nname: t\nmodel: al_test\nstructure: {type: fcc}\nproperties: [bogus]\n")
    with pytest.raises(ConfigError):
        load_config(c)
    c.write_text("system: polymer\nname: t\nmodel: poly_test\nstructure: {type: repeat, repeat: CCO, dp: 3, head: O}\nproperties: [tg]\ntg_exp_K: 213\n")
    cfg = load_config(c)
    assert cfg["structure"]["smiles"] == "O" + "CCO" * 3
    assert cfg["properties"][0] == "density"
    assert cfg["params"]["tg"]["T_hi"] == 450.0


def test_aluminum_dry_run(tmp_path, capsys):
    site = _site(tmp_path); models = _models(tmp_path)
    c = tmp_path / "al.yaml"
    c.write_text(f"system: aluminum\nname: al_dry\nmodel: al_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 "structure: {type: fcc, element: Al, a: 4.05, supercell: [2,2,2]}\ntemperature_K: 300\n")
    assert main(["run", str(c)]) == 0
    w = tmp_path / "runs" / "al_dry"
    st = json.loads((w / "state.json").read_text())
    assert st["overall"] == "dry"
    assert set(st["steps"]) == {"relax0K", "static0K", "npt_T", "deform_T_xx", "deform_T_yz", "analysis"}
    job = (w / "02_static0K" / "job.sh").read_text()
    assert "#SBATCH --partition=p" in job and job.count("-in in.deform0K") == 8      # 2 modes x 4 strains
    assert "pair_style      mliap unified /fake/al.pt 0" in (w / "01_relax0K" / "in.relax0K").read_text()
    assert "box/relax iso" in (w / "01_relax0K" / "in.relax0K").read_text()
    dj = (w / "04_deform_T" / "job_yz.sh").read_text()
    assert "awk -v s=-0.01 -v l=$LZ" in dj                  # shear tilt uses reference length
    assert (w / "01_relax0K" / "initial.data").exists()


def test_aluminum_alloy_full_symmetry(tmp_path):
    site = _site(tmp_path); models = _models(tmp_path)
    c = tmp_path / "al.yaml"
    c.write_text(f"system: aluminum\nname: al_sub\nmodel: al_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 "structure: {type: fcc, element: Al, a: 4.05, supercell: [3,3,3], substitute: {Mg: 0.05, Si: 0.05, seed: 3}}\n")
    assert main(["run", str(c)]) == 0
    w = tmp_path / "runs" / "al_sub"
    st = json.loads((w / "state.json").read_text())
    assert "deform_T_xy" in st["steps"] and "box/relax tri" in (w / "01_relax0K" / "in.relax0K").read_text()
    data = (w / "01_relax0K" / "initial.data").read_text()
    assert "3 atom types" in data


def test_polymer_dry_run(tmp_path):
    site = _site(tmp_path); models = _models(tmp_path)
    c = tmp_path / "p.yaml"
    c.write_text(f"system: polymer\nname: peg_dry\nmodel: poly_test\nsite: {site}\nmodels_file: {models}\nexecutor: dry\n"
                 "structure: {type: repeat, head: O, repeat: CCO, dp: 4, n_chains: 6}\ntemperature_K: 298\nrho_exp: 1.12\ntg_exp_K: 213\n"
                 "properties: [density, static, tg, dynamics, elastic]\nparams: {prod_ps: 10, nvt_ps: 2, npt_ps: 2, cool_ps: 2}\n")
    assert main(["run", str(c)]) == 0
    w = tmp_path / "runs" / "peg_dry"
    st = json.loads((w / "state.json").read_text())
    assert set(st["steps"]) == {"equil", "static", "tg", "dynamics", "elastic", "analysis"}
    man = json.loads((w / "01_equil" / "manifest.json").read_text())
    assert man["n_mol"] == 6 and man["family"] == "aliphatic"
    inp = (w / "01_equil" / "in.equil").read_text()
    assert "pair_style      mliap unified /fake/poly.pt 0" in inp and "pair_coeff      * * H C O" in inp
    assert "run             10000" in inp   # prod 10 ps at 1 fs
    assert "-k on g 1 -sf kk" in (w / "01_equil" / "job.sh").read_text()
    assert (w / "02_tg" / "in.tg").read_text().count("file rho_") == 7   # 450 -> 150 K by 50
    assert "stress_yzm.dat" in (w / "04_elastic" / "in.el").read_text()


def test_paths_in_a_config_are_relative_to_the_config_file(tmp_path, monkeypatch):
    site = _site(tmp_path); _models(tmp_path)
    (tmp_path / "configs").mkdir(); (tmp_path / "elsewhere").mkdir()
    c = tmp_path / "configs" / "al.yaml"
    c.write_text(f"system: aluminum\nname: rel\nmodel: al_test\nsite: {site}\nmodels_file: ../models.yaml\nworkdir: ../runs_here/rel\nexecutor: dry\n"
                 "structure: {type: fcc, supercell: [2,2,2]}\nproperties: [lattice]\n")
    monkeypatch.chdir(tmp_path / "elsewhere")                      # typed from an unrelated directory
    assert main(["run", str(c)]) == 0
    w = tmp_path / "runs_here" / "rel"
    assert (w / "state.json").exists()
    assert json.loads((w / "config_used.json").read_text())["models_file"] == "../../models.yaml"      # stored relative to the run folder
    assert main(["status", str(w)]) == 0                           # later commands find the registry again


def test_a_copied_tree_still_works(tmp_path):
    """registry paths relative to the registry file, site file relative to the config with ${VARS}, run folders portable."""
    import shutil
    from bamprop.registry import get_model, load_site
    root = tmp_path / "pipeline"; (root / "aluminum" / "configs").mkdir(parents=True); (root / "aluminum" / "models").mkdir()
    (root / "aluminum" / "models" / "al.pt").write_text("x")
    (root / "aluminum" / "models.yaml").write_text(yaml.safe_dump({"models": {"al_rel": {"system": "aluminum", "path": "models/al.pt", "pkl": "models/al.pkl", "backend": "mliap",
        "species": ["Al", "Mg", "Si"], "uq": {"members": ["models/student.pkl"]}, "train": {"foundation_model": "../shared/f.pkl", "replay": {"train": "data/r.traj", "valid": "~/abs.traj"}}}}}))
    (root / "site.yaml").write_text("vars: {LAMMPS: ~/somewhere/lmp, BAM_TORCH: /opt/BAM-torch}\npython: python3\nslurm: {partition: p}\n"
                                    "lammps: {mliap: {bin: '${LAMMPS}', kokkos: true, env: {PYTHONPATH: '${BAM_TORCH}:$PYTHONPATH'}}}\n")
    c = root / "aluminum" / "configs" / "al.yaml"
    c.write_text("system: aluminum\nname: port\nmodel: al_rel\nsite: ../../site.yaml\nmodels_file: ../models.yaml\nworkdir: ../runs/port\nexecutor: dry\n"
                 "structure: {type: fcc, supercell: [2,2,2]}\nproperties: [lattice]\n")
    m = get_model("al_rel", str(root / "aluminum" / "models.yaml"))
    assert m["path"] == str(root / "aluminum" / "models" / "al.pt") and m["train"]["foundation_model"] == str(root / "shared" / "f.pkl")
    assert m["uq"]["members"] == [str(root / "aluminum" / "models" / "student.pkl")] and m["train"]["replay"]["valid"] == os.path.expanduser("~/abs.traj")
    site = load_site(str(root / "site.yaml"))
    assert site["lammps"]["mliap"]["bin"] == os.path.expanduser("~/somewhere/lmp") and site["lammps"]["mliap"]["env"]["PYTHONPATH"] == "/opt/BAM-torch:$PYTHONPATH"
    assert main(["run", str(c)]) == 0
    used = json.loads((root / "aluminum" / "runs" / "port" / "config_used.json").read_text())
    assert used["models_file"] == "../../models.yaml" and used["site"] == "../../../site.yaml"          # nothing absolute is stored
    moved = tmp_path / "elsewhere" / "copy"; moved.parent.mkdir(); shutil.copytree(root, moved)
    shutil.rmtree(root)                                                                                  # the original is gone
    assert main(["status", str(moved / "aluminum" / "runs" / "port")]) == 0
    c2 = moved / "aluminum" / "configs" / "al.yaml"
    c2.write_text(c2.read_text().replace("name: port", "name: port2").replace("runs/port", "runs/port2"))
    assert main(["run", str(c2)]) == 0                                                                   # and the copy runs from its new place
    inp = (moved / "aluminum" / "runs" / "port2" / "01_relax0K" / "in.relax0K").read_text()
    assert str(moved / "aluminum" / "models" / "al.pt") in inp and str(root) + "/" not in inp
