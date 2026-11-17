import numpy as np, tempfile, os
from bamprop.analysis import elastic as EL


def synth_results(C, strains, modes, path, noise=0.0):
    rng = np.random.default_rng(0)
    with open(path, "w") as f:
        for i, m in enumerate(EL.MODES):
            if m not in modes:
                continue
            for e in strains:
                eps = np.zeros(6); eps[i] = e
                sigma = C @ eps                    # GPa
                P = -sigma / EL.BAR2GPA + rng.normal(0, noise, 6)   # bar
                f.write("DATA %s %g %s\n" % (m, e, " ".join(f"{x:.6f}" for x in P)))


def test_cubic_recovery():
    C = EL.build_cubic(110.0, 60.0, 30.0)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.txt")
        synth_results(C, [-0.01, -0.005, 0.005, 0.01], ["xx", "yz"], p)
        r = EL.analyze(p, "cubic")
    assert abs(r["C11"] - 110) < 1e-6 and abs(r["C12"] - 60) < 1e-6 and abs(r["C44"] - 30) < 1e-6
    assert r["born_stable"]
    assert abs(r["K"] - (110 + 120) / 3) < 1e-6
    assert 0 < r["nu"] < 0.5


def test_full_recovery_orthorhombic():
    C = np.diag([120.0, 110.0, 100.0, 30.0, 32.0, 34.0])
    C[0, 1] = C[1, 0] = 55; C[0, 2] = C[2, 0] = 50; C[1, 2] = C[2, 1] = 45
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.txt")
        synth_results(C, [-0.01, -0.005, 0.005, 0.01], EL.MODES, p, noise=50.0)
        r = EL.analyze(p, "full")
    Cf = np.array(r["C_GPa"])
    assert np.allclose(Cf, C, atol=1.5), Cf
    assert r["symmetry"] == "full" and r["born_stable"]
    cmp = EL.compare(r, {"C11": 120, "C44": 30})
    assert abs(cmp["C11"]["err_pct"]) < 2


def test_unstable_detected():
    C = EL.build_cubic(80.0, 90.0, -2.0)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.txt")
        synth_results(C, [-0.01, 0.01], ["xx", "yz"], p)
        r = EL.analyze(p, "cubic")
    assert not r["born_stable"]
