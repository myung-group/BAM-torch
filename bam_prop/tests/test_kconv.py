import shutil
from pathlib import Path
import numpy as np
import pytest
from bamprop.cli import main
from bamprop.loop import kconv as KC, dft as DFT
from bamprop.util import data_path, read_json

SITE = {"python": "python3", "slurm": {"partition": "p", "gres": "gpu:1", "cpus": 8, "mem": None, "extra": []},
        "dft": {"vasp": {"cmd_std": "echo vasp_std", "cmd_gam": "echo vasp_gam", "slurm": {"cpus": 72}}}, "name": "t", "modules": [], "pre": [], "env": {}}
GPA = KC.EV_A3_TO_GPA


def _outcar(e_atom, natoms, stress_gpa, nk=100, eentro=-0.0003, elapsed=12.0):
    """Minimal OUTCAR text with the lines kconv.parse_outcar reads. stress_gpa: ase sign (tension > 0), Voigt xx yy zz yz xz xy."""
    s = -np.array(stress_gpa) * 10.0                       # VASP 'in kB' (pressure sign)
    xx, yy, zz, yz, xz, xy = s
    e = e_atom * natoms
    return (f"   k-points           NKPTS = {nk}   k-points in BZ     NKDIM = {nk}\n"
            "----- Iteration    1(   9)  ---\n"
            f"  FORCE on cell =-STRESS in cart. coord.  units (eV):\n  in kB  {xx:12.5f}{yy:12.5f}{zz:12.5f}{xy:12.5f}{yz:12.5f}{xz:12.5f}\n"
            f"  free  energy   TOTEN  =  {e:.8f} eV\n\n  energy  without entropy=  {e - eentro:.8f}  energy(sigma->0) =  {e - eentro / 2:.8f}\n"
            f"  EENTRO =  {eentro:.8f}\n"
            f"                  Total CPU time used (sec):  {elapsed:.3f}\n                         Elapsed time (sec):  {elapsed:.3f}\n")


def _fake_ladder(root, prot, ladder, c_true=(108.0, 61.0, 32.0), noise=lambda ks: 40.0 * ks ** 2, strain=0.01):
    """Write a ladder whose elastic constants approach c_true with an error that shrinks with the k-spacing (noise(ks) in GPa)."""
    st = KC.test_structures("Al", 4.044, strain)
    rows = KC.plan(prot, st, ladder=ladder)
    KC.write_inputs(root, prot, rows, st)
    for r in rows:
        err = noise(r["kspacing"]) * (1 if int(round(r["kspacing"] * 100)) % 2 else -1)     # sign alternates along the ladder (0.05 +, 0.06 -, 0.07 +, ...)
        c11, c12, c44 = (c + err for c in c_true)
        p0 = 0.02 + err / 100
        if r["structure"] == "ref":
            s = [-p0, -p0, -p0, 0, 0, 0]
        elif r["structure"] == "xxp":
            s = [-p0 + c11 * strain, -p0 + c12 * strain, -p0 + c12 * strain, 0, 0, 0]
        elif r["structure"] == "xxm":
            s = [-p0 - c11 * strain, -p0 - c12 * strain, -p0 - c12 * strain, 0, 0, 0]
        else:
            s = [-p0, -p0, -p0, c44 * strain, 0, 0]
        (Path(root) / r["dir"] / "OUTCAR").write_text(_outcar(-3.74 + err * 1e-5, 1, s, nk=int(1 / r["kspacing"] ** 3)))
    return rows


def test_structures_and_mesh_rule():
    st = KC.test_structures("Al", 4.044, 0.01)
    assert set(st) == set(KC.STRUCTS) and len(st["ref"]) == 1
    assert np.isclose(st["xxp"].cell.volume / st["ref"].cell.volume, 1.01, atol=1e-6)
    assert np.isclose(st["yz"].cell.volume, st["ref"].cell.volume, rtol=1e-4)      # shear: volume preserved to first order
    # primitive fcc: |b| = 2 pi sqrt(3) / a = 2.69 1/A -> ceil(2.69 / 0.14) = 20
    assert KC.mesh_for(st["ref"], 0.14) == [20, 20, 20]
    from ase.build import bulk
    conv = bulk("Al", "fcc", a=4.044, cubic=True)
    # the same rule as dft.kpoints_text(mode=kspacing)
    assert KC.mesh_for(conv, 0.14) == [int(x) for x in DFT.kpoints_text(conv, {"mode": "kspacing", "kspacing": 0.14}).splitlines()[-1].split()]


def test_stable_kspacing_keeps_one_mesh_over_the_strain_grid():
    ks, meshes = KC.stable_kspacing(0.13, [8.088], strain_grid=0.03)
    assert ks <= 0.13 and len(meshes) == 1
    n = lambda L, k: int(np.ceil(2 * np.pi / (L * k) - 1e-9))
    assert n(8.088 * 0.97, ks) == n(8.088 * 1.03, ks)
    # 0.14 on the 32-atom cell already satisfies it (6x6x6 from 7.85 to 8.33 A) -> unchanged
    assert KC.stable_kspacing(0.14, [8.088])[0] == 0.14


def test_parse_outcar_and_elastic(tmp_path):
    (tmp_path / "OUTCAR").write_text(_outcar(-3.7, 1, [1.0, 0.5, 0.5, 0.2, 0.0, 0.0], nk=77))
    r = KC.parse_outcar(tmp_path)
    assert r["nkpts"] == 77 and np.isclose(r["e_free"], -3.7)
    assert np.allclose(np.array(r["stress"]) * GPA, [1.0, 0.5, 0.5, 0.2, 0.0, 0.0], atol=1e-6)
    assert KC.parse_outcar(tmp_path / "nowhere") is None


def test_analyze_converges_and_writes_back(tmp_path):
    prot = DFT.load_protocol("al_pbe_elastic")
    ladder = [0.20, 0.16, 0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05]
    _fake_ladder(tmp_path / "lad", prot, ladder)
    sig = f"{KC._protocol_sigma(prot):g}"          # the protocol's SIGMA (0.4 since kconv wrote it on 2026-10-05)
    rep = KC.analyze(tmp_path / "lad", strain=0.01)
    v = rep["by_sigma"][sig]
    assert v["status"] == "converged", v["why"]
    # error 40 ks^2 GPa: 0.08 -> 0.26, 0.10 -> 0.4, 0.12 -> 0.58 ... 0.20 -> 1.6; all within 3 GPa, but the energy criterion
    # (err * 1e-5 eV/atom -> 1e-2 meV) never bites, so the coarsest rung passes too: the chosen one is the coarsest, 0.20
    assert v["kspacing"] == pytest.approx(0.20)
    ref = v["reference"]
    assert abs(ref["C11"] - 108) < 0.2 and abs(ref["C12"] - 61) < 0.2 and abs(ref["C44"] - 32) < 0.2
    txt = KC.text_report(rep); assert "converged" in txt and "C11" in txt
    # a ladder whose error does not die out -> extend
    _fake_ladder(tmp_path / "bad", prot, ladder, noise=lambda ks: 8.0)
    assert KC.analyze(tmp_path / "bad")["by_sigma"][sig]["status"] == "extend"
    # write-back on a copy of the protocol: kspacing + confirmed + kconv record, comments kept
    p = tmp_path / "al_pbe_elastic.yaml"; shutil.copy(data_path("dft", "al_pbe_elastic.yaml"), p)
    KC.write_back(p, 0.0995, rep, production={"cells_A": [8.088]}, test={"element": "Al"})
    new = DFT.load_protocol(p)
    assert new["kpoints_confirmed"] and new["kpoints"]["kspacing"] == pytest.approx(0.0995) and new["kconv"]["chosen_kspacing"] == pytest.approx(0.0995)
    assert "Why a second Al protocol" in p.read_text() and len(new["kconv"]["rungs"]) == len(ladder)
    KC.write_back(p, 0.09, rep, production={}, test={})                     # idempotent: one record
    assert p.read_text().count("\nkconv:\n") == 1 and DFT.load_protocol(p)["kpoints"]["kspacing"] == pytest.approx(0.09)


def test_confirmed_flags_and_loop_gate(tmp_path):
    assert DFT.load_protocol("al_pbe")["kpoints_confirmed"]                 # copies the training set
    assert DFT.load_protocol("poly_pbe_d3bj")["kpoints_confirmed"]
    assert DFT.load_protocol("quinone_wb97mv")["kpoints_confirmed"]        # molecules
    from bamprop.loop.steps import LOOP_DEFAULTS, missing_assets
    assert LOOP_DEFAULTS["dft"]["require_confirmed_kpoints"] is True
    unc = tmp_path / "unc.yaml"; shutil.copy(data_path("dft", "al_pbe_elastic.yaml"), unc)
    t = unc.read_text(); import re
    unc.write_text(re.sub(r"^kpoints:.*$", "kpoints: {mode: kspacing, kspacing: 0.14}", t, flags=re.M))
    miss = missing_assets({"pkl": __file__, "train": {"foundation_model": __file__, "replay": {"train": __file__, "valid": __file__}}, "dft_protocol": str(unc)})
    assert any("k-points not confirmed" in m for m in miss)
    msg = DFT.kpoints_unconfirmed_message(DFT.load_protocol(unc))
    assert "bam-prop kconv" in msg


def test_cli_kconv_dry_submission(tmp_path, monkeypatch):
    import yaml
    (tmp_path / "site.yaml").write_text(yaml.safe_dump(SITE))
    out = tmp_path / "lad"
    rc = main(["kconv", "al_pbe_elastic", "--site", str(tmp_path / "site.yaml"), "--out", str(out), "--executor", "dry", "--ladder", "0.2", "0.1", "0.05", "--n-jobs", "2"])
    assert rc == 0
    man = read_json(out / "manifest.json")
    assert man["n"] == 12 and (out / "job_kconv_1.sh").exists() and (out / "job_kconv_2.sh").exists()
    d = out / man["rows"][0]["dir"]
    assert (d / "POSCAR").exists() and "ISYM   = 2" in (d / "INCAR").read_text() and (d / "KPOINTS").read_text().splitlines()[-1] == "14 14 14"
    assert "LABEL_CHUNK_COMPLETE" in (out / "job_kconv_1.sh").read_text()
    # second call analyses: nothing finished -> not confirmed, exit 1
    assert main(["kconv", "al_pbe_elastic", "--site", str(tmp_path / "site.yaml"), "--out", str(out)]) == 1
    # a training-set protocol refuses
    with pytest.raises(SystemExit):
        main(["kconv", "al_pbe", "--site", str(tmp_path / "site.yaml"), "--out", str(tmp_path / "x")])


def test_analyze_merges_extra_ladders_and_writes_sigma(tmp_path):
    prot = DFT.load_protocol("al_pbe_elastic")
    _fake_ladder(tmp_path / "a", prot, [0.20, 0.16, 0.14, 0.12, 0.10])
    _fake_ladder(tmp_path / "b", prot, [0.08, 0.07, 0.06])            # denser rungs in another directory
    sig = f"{KC._protocol_sigma(prot):g}"
    alone = KC.analyze(tmp_path / "a")["by_sigma"][sig]
    merged = KC.analyze(tmp_path / "a", extra_roots=[tmp_path / "b"])
    v = merged["by_sigma"][sig]
    assert len(v["rows"]) == 8 and v["reference"]["kspacing"] == pytest.approx(0.06) and alone["reference"]["kspacing"] == pytest.approx(0.10)
    with pytest.raises(KC.KconvError):
        KC.analyze(tmp_path / "a", extra_roots=[tmp_path / "nowhere"])
    # another SIGMA ladder -> adopting it writes SIGMA into the INCAR block
    p = tmp_path / "prot.yaml"; shutil.copy(data_path("dft", "al_pbe_elastic.yaml"), p)
    KC.write_back(p, 0.07, merged, production={}, test={}, sigma=0.3)
    new = DFT.load_protocol(p)
    assert KC._protocol_sigma(new) == pytest.approx(0.3) and new["kconv"]["sigma"] == pytest.approx(0.3) and new["kpoints_confirmed"]
    assert "&id" not in p.read_text()
