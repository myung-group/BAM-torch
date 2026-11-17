"""Exact single-head -> multi-head conversion of a BAM (RACEUnified) checkpoint.

The multihead trainer's own expansion of a single-head foundation (multihead_trainer._load_from_state_dict) lays the
readout weights out in the wrong order and scales the last layer by 1/sqrt(MLP/heads): the converted model starts with
almost zero forces (measured 2026-09-20, force slope 0.00-0.04) and has to re-learn its readouts. Here every head starts
as an exact copy of the single head instead:

    readout linear_1  (e3nn 0e->0e weight, view [mul_in, MLP])   -> [mul_in, MLP*H]: the same block for every head
    readout linear_2  (view [MLP, 1])                            -> [MLP*H, H]: block-diagonal, x sqrt(H)
                       e3nn normalises a path by 1/sqrt(fan_in) and fan_in grows MLP -> MLP*H; mask_head zeroes the
                       hidden units of the other heads, so head h only sees its own block
    readout bias / output masks                                  -> repeated per head
    everything else (embedding, interactions, products)          -> copied

The weights are taken after the EMA is applied (what the calculator uses), and the new checkpoint carries no EMA state.
`check_conversion` compares energies and forces of the two checkpoints on real frames.
"""
import copy
import math


def is_multihead(ckpt):
    return bool(((ckpt.get("input.json") or {}).get("multihead") or {}).get("datasets"))


def _deployed_state(pkl):
    """State dict the calculator evaluates (EMA weights applied when the checkpoint has them)."""
    from .calc import load_calculator
    calc = load_calculator(pkl, device="cpu")
    return {k: v.detach().cpu().clone() for k, v in calc.model.state_dict().items()}


def convert_to_multihead(pkl, out, heads=("target", "replay")):
    """Write a checkpoint with len(heads) heads that all reproduce the single-head model `pkl`. Returns `out`.
    A checkpoint that already is multi-head is returned unchanged (its own path)."""
    import torch
    ck = torch.load(pkl, map_location="cpu", weights_only=False)
    if is_multihead(ck):
        return pkl
    H = len(heads)
    # keep the checkpoint's own layout (a student trained with OpenEquivariance stores its tensor products differently
    # from the e3nn model the calculator builds) and take the EMA-applied values wherever name and shape agree
    sd = {k: v.detach().cpu().clone() for k, v in ck["params"].items()}
    for k, v in _deployed_state(pkl).items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v
    new = {}
    for n, p in sd.items():
        if not n.startswith("readouts."):
            new[n] = p
        elif n.endswith("linear_1.weight"):
            mlp = sd[n.replace("linear_1.weight", "linear_1.output_mask")].numel()
            new[n] = p.view(-1, mlp).repeat(1, H).flatten()
        elif n.endswith("linear_2.weight"):
            mlp = sd[n.replace("linear_2.weight", "linear_1.output_mask")].numel()
            if p.numel() != mlp:
                raise ValueError(f"{n}: expected a single 0e output ({mlp} weights), got {p.numel()}")
            w = torch.zeros(mlp * H, H, dtype=p.dtype)
            for h in range(H):
                w[h * mlp:(h + 1) * mlp, h] = p.view(mlp) * math.sqrt(H)
            new[n] = w.flatten()
        elif n.endswith("output_mask") or n.endswith("bias"):
            new[n] = p.repeat(H) if p.numel() else p
        else:
            raise ValueError(f"unknown readout parameter {n}: cannot convert to multi-head")
    out_ck = {k: v for k, v in ck.items() if k not in ("ema_state", "ema_params", "opt_state", "scheduler")}
    out_ck["params"] = new
    inp = copy.deepcopy(ck["input.json"])
    inp["multihead"] = {"enabled": True, "head_index_policy": "order_only", "use_batch_scale_shift": True,
                        "datasets": [{"name": h, "head_idx": i} for i, h in enumerate(heads)]}
    inp["lammps_head"] = heads[0]
    mlp = next(sd[n].numel() for n in sd if n.startswith("readouts.") and n.endswith("linear_1.output_mask"))
    if mlp != int(inp.get("features_dim", mlp)):
        inp["readout_mlp_dim"] = mlp          # per-head readout width (BAM-torch multihead_trainer / mh_evaluator read it)
    out_ck["input.json"] = inp
    vss = ck.get("valid_scale_shift")
    if isinstance(vss, dict):
        out_ck["per_head_scale_shift"] = {i: [float(v) for v in vss.values()] for i in range(H)}
    out_ck["per_head_enr_avg"] = {i: {"name": h, "enr_avg_per_element": dict(ck["enr_avg_per_element"])} for i, h in enumerate(heads)}
    out_ck["converted_from"] = str(pkl)
    torch.save(out_ck, out)
    return out


def check_conversion(old_pkl, new_pkl, frames, zbased=False):
    """(max |dE| eV, max |dF| eV/A) between the two checkpoints (head 0 of the new one) on `frames`."""
    import numpy as np
    from .calc import load_calculator
    a_old, a_new = load_calculator(old_pkl, zbased=zbased), load_calculator(new_pkl, zbased=zbased)
    de = df = 0.0
    for a in frames:
        x, y = a.copy(), a.copy()
        x.calc, y.calc = a_old, a_new
        de = max(de, abs(x.get_potential_energy() - y.get_potential_energy()))
        df = max(df, float(np.abs(x.get_forces() - y.get_forces()).max()))
    return de, df


def head_e0s(ck, names):
    """{new head name: (E0 table, old head index, old head name)} for a starting checkpoint that already is multi-head and
    stores per_head_enr_avg; {} otherwise (single-head / converted checkpoints: every head uses the top-level table).
    The trainer hands the TOP-LEVEL enr_avg_per_element (= head 0, the target) to every head with use_foundation_e0s, so a
    replay head of an already multi-head teacher got the target's references (a hybrid-DFT target head next to a PBE replay head: per-element references
    two orders of magnitude apart -> replay energy loss ~3e7, cluster benchmark 2026-10-27).
    New heads are matched to old heads by name, else by position."""
    if not is_multihead(ck):
        return {}
    ph = ck.get("per_head_enr_avg") or {}
    old = {}
    for k, v in ph.items():
        try:
            old[int(k)] = v
        except (TypeError, ValueError):
            continue
    if not old:
        return {}
    ds = (ck.get("input.json") or {}).get("multihead", {}).get("datasets") or []
    by_name = {}
    for i, v in sorted(old.items()):
        n = v.get("name") or (ds[i].get("name") if i < len(ds) else None)
        if n and n not in by_name:
            by_name[n] = i
    out = {}
    for j, n in enumerate(names):
        i = by_name.get(n, j if j in old else None)
        if i is None:
            continue
        out[n] = (dict(old[i]["enr_avg_per_element"]), i, old[i].get("name"))
    return out


def e0_residual(frames, e0, uniq_element):
    """Median |(E - sum of per-element references) / N| in eV/atom: a few eV/atom at most when the references belong to
    the same level of theory as the energies, hundreds when they do not (wB97M-V references on PBE energies ~1000)."""
    import numpy as np
    r = []
    for a in frames:
        try:
            ref = sum(float(e0[uniq_element[int(z)]]) for z in a.numbers)
            r.append(abs((a.get_potential_energy() - ref) / len(a)))
        except (KeyError, TypeError, RuntimeError):
            continue
    return float(np.median(r)) if r else None
