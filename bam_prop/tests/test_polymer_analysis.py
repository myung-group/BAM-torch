import numpy as np, tempfile, os
from pathlib import Path
from bamprop.analysis import polymer_tg as PT, polymer_elastic as PE, polymer_density as PD


def test_tg_bilinear(tmp_path):
    # glass slope -3e-4, melt slope -7e-4, kink at 350 K
    for T in range(150, 651, 50):
        rho = 1.30 - 3e-4 * (T - 350) if T < 350 else 1.30 - 7e-4 * (T - 350)
        (tmp_path / f"rho_{T:03d}.dat").write_text(f"# x\n1000 {rho:.6f} 1000.0\n")
    r = PT.fit(str(tmp_path), tg_exp=300)
    assert abs(r["Tg_MD_K"] - 350) < 3 and r["clear"] and abs(r["offset_K"] - 50) < 3
    PT.plot(r, tmp_path / "tg.png"); assert (tmp_path / "tg.png").exists()


def test_polymer_elastic_isotropic(tmp_path):
    C11, C12, C44, eps = 8.0, 4.0, 2.0, 0.01
    def write(name, P):
        (tmp_path / f"stress_{name}.dat").write_text("# step pxx pyy pzz pxy pxz pyz\n" + " ".join(["0"] + [f"{x:.4f}" for x in P]) + "\n")
    write("ref", np.zeros(6))
    for k, ax in enumerate("xyz"):
        for sgn, lab in ((1, "p"), (-1, "m")):
            P = np.zeros(6)
            for j in range(3):
                P[j] = -(C11 if j == k else C12) * sgn * eps / PE.BAR2GPA
            write(f"{ax}{lab}", P)
    for sh in ("xy", "xz", "yz"):
        for sgn, lab in ((1, "p"), (-1, "m")):
            P = np.zeros(6); P[PE.COL["p" + sh] - 1] = -C44 * sgn * eps / PE.BAR2GPA
            write(f"{sh}{lab}", P)
    r = PE.analyze(str(tmp_path), eps)
    assert abs(r["C11_GPa"] - C11) < 1e-6 and abs(r["C12_GPa"] - C12) < 1e-6 and abs(r["C44_GPa"] - C44) < 1e-6
    assert abs(r["K_GPa"] - (C11 + 2 * C12) / 3) < 1e-6


def test_density_stats_from_log(tmp_path):
    log = ["Step Temp PotEng TotEng Press Volume Density"]
    rng = np.random.default_rng(1)
    for s in range(0, 100000, 200):
        log.append(f"{s} {300 + rng.normal(0, 2):.2f} -1 -1 {rng.normal(1, 100):.1f} {50000 + rng.normal(0, 30):.2f} {1.35 + rng.normal(0, 0.001):.5f}")
    log.append("Loop time of 1 on 1 procs")
    p = tmp_path / "log.equil"; p.write_text("\n".join(log) + "\n")
    st = PD.density_stats(p, rho_exp=1.335)
    assert abs(st["rho_gcc"] - 1.35) < 0.002 and st["converged"] and st["within_10pct"] and st["bulk_modulus"]["K_GPa"] > 0
