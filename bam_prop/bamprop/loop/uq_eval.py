"""Committee force disagreement on a set of frames (runs inside a GPU job).

    python -m bamprop.loop.uq_eval --frames pool.extxyz --models teacher.pkl student.pkl --out uq.json

Per atom  sigma_i = sample std over the committee of the force vector, per frame the RMS and max over atoms.
With two members (teacher + distilled student) sigma_i = |F_t - F_s| / sqrt(2).
Only forces are compared: committee members may use different energy references.
"""
import argparse, json, sys, time
import numpy as np


def _forces(calc, atoms):
    try:
        import torch
        from torch_geometric.loader import DataLoader
        from bam_torch.utils.utils import get_graphset_to_predict
        data = get_graphset_to_predict([atoms.copy()], calc.json_data["cutoff"], calc.uniq_element,
                                       calc.json_data["regress_forces"])
        data = next(iter(DataLoader(data))).to(calc.device)
        preds = calc.model(data, backprop=False)
        return preds["forces"].detach().cpu().numpy().astype(float)
    except ImportError:
        a = atoms.copy(); a.calc = calc
        return np.asarray(a.get_forces(), dtype=float)


def disagreement(force_sets):
    """force_sets: list (members) of (N,3). Returns per-atom sigma (N,)."""
    F = np.asarray(force_sets, dtype=float)
    if F.shape[0] < 2:
        raise ValueError("committee needs at least two members")
    dev = F - F.mean(0)
    return np.sqrt((dev ** 2).sum(-1).sum(0) / (F.shape[0] - 1))


def summarize(per_frame, threshold):
    rms = np.array([f["sigma_rms"] for f in per_frame], dtype=float)
    unc = rms > threshold
    by_source = {}
    for f, u in zip(per_frame, unc):
        b = by_source.setdefault(f.get("group", "all"), [0, 0])
        b[0] += 1; b[1] += int(u)
    return dict(n_frames=int(len(rms)), threshold_eV_A=float(threshold),
                uncertain_frames=int(unc.sum()), uncertain_pct=float(100.0 * unc.mean()) if len(rms) else 0.0,
                sigma_rms_mean=float(rms.mean()) if len(rms) else 0.0, sigma_rms_median=float(np.median(rms)) if len(rms) else 0.0, sigma_rms_max=float(rms.max()) if len(rms) else 0.0,
                by_group={k: dict(n=v[0], uncertain=v[1], pct=100.0 * v[1] / max(v[0], 1)) for k, v in by_source.items()})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True)
    p.add_argument("--models", nargs="+", required=True, help="committee checkpoints (.pkl), first = deployed model")
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, required=True, help="eV/A; frame is uncertain when sigma_rms exceeds it")
    p.add_argument("--zbased", nargs="*", type=int, default=None, help="per model 1/0: checkpoint uses 0-based z-table species (omol/opoly)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    from ase.io import read
    from .calc import load_calculator
    frames = read(a.frames, index=":")
    zb = list(a.zbased or []) + [0] * len(a.models)
    calcs = [load_calculator(m, zbased=bool(z), device=a.device) for m, z in zip(a.models, zb)]
    print(f"[uq] {len(frames)} frames, committee of {len(calcs)}", flush=True)
    per_frame, t0 = [], time.time()
    for k, at in enumerate(frames):
        fs = [_forces(c, at) for c in calcs]
        sig = disagreement(fs)
        fmag = np.linalg.norm(fs[0], axis=1)
        per_frame.append(dict(index=k, n_atoms=len(at), sigma_rms=float(np.sqrt((sig ** 2).mean())), sigma_max=float(sig.max()),
                              force_rms=float(np.sqrt((fmag ** 2).mean())), group=str(at.info.get("group", at.info.get("source", "all"))),
                              source=str(at.info.get("source", ""))))
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(frames)}  {time.time() - t0:.0f}s", flush=True)
    out = summarize(per_frame, a.threshold)
    out["members"] = list(a.models)
    out["frames"] = per_frame
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[uq] uncertain {out['uncertain_frames']}/{out['n_frames']} ({out['uncertain_pct']:.1f} %) above {a.threshold:.4f} eV/A", flush=True)
    print("UQ_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
