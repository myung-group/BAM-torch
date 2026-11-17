"""One place to build a python calculator from a BAM checkpoint - including the species convention.

Checkpoints trained on omol/opoly-style data use 0-based z-table species (H=0, C=5, O=7). Their stored
`uniq_element` is the identity map, so a plain RACECalculator loads fine and returns *meaningless forces*
(about 1.5 eV/A error) without any warning. `zbased=True` applies the fix established in the vault note 2c:
uniq_element = {z: z-1} and the per-element reference energies re-keyed the same way.
The LAMMPS side of the same convention is `create_lammps_mliap --zbased`.
"""
import copy


def is_zbased(model_entry):
    """Registry entry -> bool (explicit `zbased:` wins, otherwise inferred from the export arguments)."""
    if "zbased" in model_entry:
        return bool(model_entry["zbased"])
    return "--zbased" in str(model_entry.get("export_args", ""))


def stored_table_is_identity(ckpt):
    ue = ckpt.get("uniq_element")
    try:
        return ue[1] == 1 and ue[6] == 6
    except (KeyError, IndexError, TypeError):
        return False


def set_head(calc, idx):
    """Run a multi-head checkpoint through head `idx` (RACECalculator itself always uses head 0)."""
    import torch
    fwd = calc.model.forward

    def forward(data, *a, **k):
        data["head"] = torch.full((int(data["batch"].max()) + 1,), int(idx), dtype=torch.long, device=data["batch"].device)
        return fwd(data, *a, **k)
    calc.model.forward = forward
    calc.head = int(idx)
    return calc


def load_calculator(pkl, zbased=False, device="cuda", head_e_corr=None, head=None):
    """head_e_corr: multi-head checkpoints - use the scale/shift energy correction of this head (mean of
    per_head_scale_shift[head]) instead of the default pooled value. Forces are unaffected; energies of structures
    then sit on the same axis as the head's own validation (quinone study: pooled default was 0.79 eV lower).
    head: head index to run; None = the checkpoint's `deploy_head` (written by the loop's evaluate step), else head 0."""
    from bam_torch.tase.base_calculator import RACECalculator
    calc = RACECalculator(model=pkl, device=device)
    if head is None:
        head = calc.model_ckpt.get("deploy_head")
    if head:
        set_head(calc, head)
        if head_e_corr is None:
            head_e_corr = head
    if head_e_corr is not None and "per_head_scale_shift" in calc.model_ckpt:
        pss = calc.model_ckpt["per_head_scale_shift"][int(head_e_corr)]
        calc.e_corr = sum(map(float, pss)) / len(pss)
        calc.element_wise = False
    if zbased and stored_table_is_identity(calc.model_ckpt):      # a checkpoint fine-tuned from a z-fixed foundation already stores {z: z-1}
        raw = calc.model_ckpt["enr_avg_per_element"]
        calc.uniq_element = {z: z - 1 for z in range(1, 119)}
        calc.enr_avg_per_element = {z - 1: v for z, v in raw.items() if z >= 1}
    return calc


def write_zfix_checkpoint(pkl, out):
    """Copy of a z-based checkpoint whose stored species table is already {z: z-1}.
    Trainers/evaluators that take the z-table from the checkpoint (multihead fine-tuning) then map atoms correctly."""
    import torch
    ck = torch.load(pkl, map_location="cpu", weights_only=False)
    ck = dict(ck)
    if stored_table_is_identity(ck):           # only once: a checkpoint already fine-tuned from a z-fixed one stores {z: z-1}
        ck["uniq_element"] = {z: z - 1 for z in range(1, 119)}         # and its E0 keys are already shifted (review_final 4)
        ck["enr_avg_per_element"] = {z - 1: v for z, v in ck["enr_avg_per_element"].items() if z >= 1}
        if isinstance(ck.get("per_head_enr_avg"), dict):        # a multi-head teacher: every head's table, the same way
            ck["per_head_enr_avg"] = {h: dict(v, enr_avg_per_element={z - 1: e for z, e in v["enr_avg_per_element"].items() if z >= 1})
                                      for h, v in ck["per_head_enr_avg"].items()}
    torch.save(ck, out)
    return out
