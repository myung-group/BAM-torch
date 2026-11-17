"""Check / repair the per-element reference energies (E0) inside an exported ML-IAP model (`*_mliap_oeq.pt`).

Older copies of bam_torch.lammps.lammps_mliap_bam read the checkpoint's `enr_avg_per_element` as keyed by atomic
number. It is keyed by the checkpoint's species index (uniq_element[Z]); for MPtrj-family checkpoints species = Z - 1, so
every element received the E0 of the next element (Al got the Si value): a constant energy offset per element. Forces, stresses and dynamics are unaffected; absolute
energies, and energy differences between compositions, are not. This module recomputes the table from the checkpoint with
the same rule the fixed exporter uses and rewrites the file when it differs.

    python -m bamprop.mliap_e0 fix --pkl model.pkl --pt model_mliap_oeq.pt [--check-only]
"""
import argparse, shutil, sys
from pathlib import Path

from ase.data import atomic_numbers


def _load_payload(pt):
    import torch
    import bam_torch.lammps.lammps_mliap_bam as M
    orig = M.rebuild_from_state
    M.rebuild_from_state = lambda payload, *a, **k: payload
    try:
        p = torch.load(str(pt), map_location="cpu", weights_only=False)
    finally:
        M.rebuild_from_state = orig
    if not isinstance(p, dict) or "enr" not in p or "elements" not in p:
        raise SystemExit(f"{pt}: not a weight-embedded ML-IAP export (no E0 table in the payload)")
    return p, orig


def expected_e0(payload, ck):
    """E0 per species index of the export, the way the python calculator applies them: the checkpoint table is keyed by
    the checkpoint's species index, species = uniq_element[Z] (identity for Z-based checkpoints, Z-1 for MPtrj ones)."""
    raw = ck.get("enr_avg_per_element") or {}
    heads = payload.get("heads")
    if heads:
        phe = (ck.get("per_head_enr_avg") or {}).get(payload.get("head_idx", 0))
        if phe:
            raw = phe.get("enr_avg_per_element", raw)
    raw = {int(k): float(v) for k, v in raw.items()}
    uniq = {int(z): int(s) for z, s in (ck.get("uniq_element") or {}).items()}
    if not uniq:
        raise SystemExit("checkpoint has no uniq_element: cannot tell how its E0 table is keyed")
    want = {}
    for s, e in enumerate(payload["elements"]):
        z = atomic_numbers.get(e)
        if z is None or e == "X" or z not in uniq:
            continue
        want[s] = raw.get(uniq[z], 0.0)
    return want, any(uniq[z] != z for z in uniq)


def fix(pkl, pt, check_only=False, tol=1e-6):
    import torch
    payload, rebuild = _load_payload(pt)
    ck = torch.load(str(pkl), map_location="cpu", weights_only=False)
    want, by_species = expected_e0(payload, ck)
    have = {int(k): float(v) for k, v in payload["enr"].items()}
    bad = {s: (have.get(s, 0.0), v) for s, v in want.items() if abs(have.get(s, 0.0) - v) > tol}
    print(f"[mliap-e0] {pt}: checkpoint species {'= Z - 1' if by_species else '= Z'}; "
          f"{len(want)} species, {len(bad)} wrong")
    for s, (h, w) in sorted(bad.items())[:10]:
        print(f"[mliap-e0]   {payload['elements'][s]:>2s}: {h:.6f} -> {w:.6f} eV")
    if not bad or check_only:
        return len(bad)
    new = dict(have); new.update(want)
    payload["enr"] = new

    class _W:
        def __reduce__(self):
            return (rebuild, (payload,))
    bak = Path(str(pt) + ".e0bug.bak")
    if not bak.exists():
        shutil.copy2(pt, bak)
    tmp = Path(str(pt) + ".tmp")
    torch.save(_W(), str(tmp))
    tmp.replace(pt)
    print(f"[mliap-e0] rewritten (original kept as {bak.name})")
    return len(bad)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bamprop.mliap_e0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fix", help="check the E0 table of an export against its checkpoint; rewrite it if wrong")
    f.add_argument("--pkl", required=True); f.add_argument("--pt", required=True)
    f.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    n = fix(a.pkl, a.pt, check_only=a.check_only)
    return 1 if (a.check_only and n) else 0


if __name__ == "__main__":
    sys.exit(main())
