"""Model-side work of the learning loop. Runs inside GPU jobs (needs bam_torch); never imported by the watcher.

    python -m bamprop.loop.train_run finetune  spec.json     multihead fine-tuning (target + replay)
    python -m bamprop.loop.train_run evaluate  spec.json     old vs new model on the label sets -> ft_eval.json
    python -m bamprop.loop.train_run distill   spec.json     teacher labelling + student training + evaluation
    python -m bamprop.loop.train_run lmpcheck  spec.json     LAMMPS mliap forces vs python forces for one frame
    python -m bamprop.loop.train_run student_finetune spec.json   fine-tune a distilled student on DFT labels (small GPU)
    python -m bamprop.loop.train_run pycheck  spec.json     python-calculator models (no LAMMPS): new vs parent checkpoint on labelled frames

The network architecture is never typed by hand: it is copied from the input.json stored inside the checkpoint
that is being fine-tuned, so a new model can always be exported and deployed like its parent.
"""
import json, os, sys, glob, time, copy, shutil
import numpy as np
from .ft_settings import LOOP_SCHEDULER, MIN_LR_FACTOR


def _load(path):
    with open(path) as f:
        return json.load(f)


def _ckpt_input(pkl):
    import torch
    ck = torch.load(pkl, map_location="cpu", weights_only=False)
    return copy.deepcopy(ck["input.json"])


def _forward(calc, atoms):
    import torch
    from torch_geometric.loader import DataLoader
    from bam_torch.utils.utils import get_graphset_to_predict
    data = get_graphset_to_predict([atoms.copy()], calc.json_data["cutoff"], calc.uniq_element, calc.json_data["regress_forces"])
    data = next(iter(DataLoader(data))).to(calc.device)
    p = calc.model(data, backprop=False)
    return float(p["energy"].detach().cpu().flatten()[0]), p["forces"].detach().cpu().numpy().astype(float)


def _forward_efs(calc, atoms):
    """energy (raw), forces, Voigt stress (eV/A^3, same layout as ase get_stress) of one frame."""
    import torch
    from torch_geometric.loader import DataLoader
    from bam_torch.utils.utils import get_graphset_to_predict
    data = get_graphset_to_predict([atoms.copy()], calc.json_data["cutoff"], calc.uniq_element, calc.json_data["regress_forces"])
    data = next(iter(DataLoader(data))).to(calc.device)
    p = calc.model(data, backprop=False)
    s = p.get("stress")
    return (float(p["energy"].detach().cpu().flatten()[0]), p["forces"].detach().cpu().numpy().astype(float),
            None if s is None else s.detach().cpu().numpy().astype(float).reshape(6))


CHOICE_FILE = "checkpoint_choice.json"
START_MODEL = "ckpt_start_model.pkl"
CHOICE_LABEL = {"trainer_best": "trainer best (lowest total validation loss)", "monitor_best": "epoch with the lowest validation loss of the deployed head",
             "start_model": "starting model (no validation improvement)", "latest": "last epoch (legacy)"}


MIN_TARGET_VALID = 3      # = steps.MIN_VALID


def _epoch_of(path):
    import re
    m = re.search(r"epoch_(\d+)", os.path.basename(path))
    return (int(m.group(1)) if m else -1, path)          # numeric: epoch_100 after epoch_99


def set_aside_old_checkpoints(run_dir="."):
    """A retry in the same finetune folder must not hand on the previous attempt's best/latest (review_final 5): move every
    trainer checkpoint and the previous choice to checkpoints/previous_<time>/ before training (kept, not deleted)."""
    from .early_stop import MONITOR_BEST
    ck = os.path.join(run_dir, "checkpoints")
    old = glob.glob(os.path.join(ck, "ckpt_best_epoch_*.pkl")) + glob.glob(os.path.join(ck, "ckpt_latest_epoch_*.pkl")) + \
          [p for p in (os.path.join(ck, MONITOR_BEST), os.path.join(ck, START_MODEL)) if os.path.exists(p)]
    if os.path.exists(os.path.join(run_dir, CHOICE_FILE)):
        os.remove(os.path.join(run_dir, CHOICE_FILE))
    if not old:
        return None
    dst = os.path.join(ck, "previous_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(dst, exist_ok=True)
    for p in old:
        shutil.move(p, os.path.join(dst, os.path.basename(p)))
    print(f"[finetune] {len(old)} checkpoint(s) of an earlier attempt moved to {dst} (not used for this attempt)", flush=True)
    return dst


def _trainer_best(run_dir):
    best = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "ckpt_best_epoch_*.pkl")), key=_epoch_of)
    return best[-1] if best else None


def _checkpoint_candidates(run_dir, deployed_head=False):
    ck = os.path.join(run_dir, "checkpoints")
    if not deployed_head:
        yield "trainer_best", _trainer_best(run_dir)
    from .early_stop import MONITOR_BEST
    yield "monitor_best", os.path.join(ck, MONITOR_BEST)
    yield "start_model", os.path.join(ck, START_MODEL)


def choose_checkpoint(run_dir, allow_latest=True, deployed_head=False):
    """(path, source) of the checkpoint a fine-tuning hands on, in this order (v1.1, 2026-10-13):
    trainer_best  - the trainer's ckpt_best_* (its total validation loss beat the initial test),
    monitor_best  - the epoch with the lowest validation loss of the deployed head that beats the starting model
                    (early_stop.Monitor; the multihead trainer writes no 'best' when the replay head starts almost optimal),
    start_model   - nothing improved: the starting model itself (cmd_finetune copies it into checkpoints/),
    latest        - (allow_latest) runs made before v1.1: the last epoch.
    deployed_head: the early stop monitored the deployed head (head_0_loss / sum_head_losses) - the trainer's best is
    chosen by the TOTAL validation loss (replay included) and is skipped, so the choice follows the recorded metric
    (v1.4, cluster benchmark 2026-10-27: metric head_0_loss recorded, the total-loss epoch deployed)."""
    for src, path in _checkpoint_candidates(run_dir, deployed_head):
        if path and os.path.exists(path):
            return path, src
    if allow_latest:
        c = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "ckpt_latest_epoch_*.pkl")), key=_epoch_of)
        if c:
            return c[-1], "latest"
    return None, None


def best_checkpoint(run_dir, allow_latest=True):
    """Path of choose_checkpoint(); checkpoint_choice.json (written by cmd_finetune) wins when present."""
    rec = _load(os.path.join(run_dir, CHOICE_FILE)) if os.path.exists(os.path.join(run_dir, CHOICE_FILE)) else {}
    p = rec.get("path")
    if p:
        p = p if os.path.isabs(p) else os.path.join(run_dir, p)
        if os.path.exists(p):
            return p
    return choose_checkpoint(run_dir, allow_latest)[0]


# ---------------------------------------------------------------- fine-tuning
def finetune_settings(spec):
    """Training settings of this fine-tuning (loop/ft_settings.py): the research input.json of spec['research_from']
    (default: the checkpoint the architecture comes from), spec['hyper'] = explicit overrides, spec['auto'] = loop-made values."""
    from .ft_settings import resolve
    if spec.get("_settings"):
        return spec["_settings"]
    src = spec.get("research_from") or spec["arch_from"]
    try:
        research = _ckpt_input(src)
    except Exception as e:
        print(f"[finetune] research input.json of {src} not readable ({e}): common research values", flush=True)
        research = None
    return resolve(research, spec.get("hyper"), spec.get("auto"), research_from=src)


def build_finetune_input(spec):
    """input.json for the multihead trainer: architecture from the parent checkpoint, training settings from the research
    input.json (finetune_settings), data from spec."""
    inp = _ckpt_input(spec["arch_from"])
    st = finetune_settings(spec)
    hp = st["hyper"]
    inp["trainer"] = "mh"
    inp["device"] = "gpu"
    inp["gpu-parallel"] = bool(spec.get("gpu_parallel", False))
    inp["nbatch"] = int(hp["nbatch"])
    nn = inp.setdefault("NN", {})
    nn.update({"restart": False, "fname_pkl": "model_ft.pkl", "foundation_model": spec["foundation_model"],
               "learning_rate": float(hp["learning_rate"]), "nepoch": int(st["nepoch"]),
               "optimizer": hp["optimizer"], "weight_decay": float(hp.get("weight_decay", 0.0)), "ema": True,
               "ema_decay": float(hp["ema_decay"]), "grad_clip": float(hp["grad_clip"]), "nsave": int(hp.get("nsave", 5)),
               "enr_lambda": float(hp["enr_lambda"]), "frc_lambda": float(hp["frc_lambda"]),
               "str_lambda": float(hp["str_lambda"]), "keep_epoch_ckpts": False,
               "loss_config": {"energy_loss": "huber", "force_loss": "huber", "stress_loss": "huber",
                               "huber_delta": float(hp["huber_delta"])}})
    if hp.get("energy_grad_loss", True):
        nn["energy_grad_loss"] = True
        nn["energy_grad_mult"] = hp.get("energy_grad_mult", 10)
    else:
        nn.pop("energy_grad_loss", None)
    inp["scheduler"] = dict(st["scheduler"])
    t, r = spec["target"], spec["replay"]
    inp["fname_traj"] = inp["ntrain"] = t["train"]
    inp["nvalid"] = t["valid"]
    inp["multihead"] = {"enabled": True, "head_index_policy": "order_only", "use_batch_scale_shift": True, "datasets": [
        {"name": "target", "head_idx": 0, "ntrain": t["train"], "nvalid": t["valid"], "use_foundation_e0s": bool(spec.get("target_foundation_e0s", False)),
         "loss_weight": float(hp["target_weight"])},
        {"name": "replay", "head_idx": 1, "ntrain": r["train"], "nvalid": r["valid"], "use_foundation_e0s": True,
         "loss_weight": float(hp["replay_weight"])}]}
    inp["lammps_head"] = "target"
    inp["log_length"] = "simple"; inp["log_interval"] = 1
    heads = ["loss", "head_0_loss", "head_0_loss_e", "head_0_loss_f", "head_1_loss", "head_1_loss_e", "head_1_loss_f"]
    inp["log_config"] = {"step": ["date", "epoch"], "train": heads, "valid": heads, "lr": ["lr"]}
    inp["train"] = {"fname_log": "loss_train.out"}
    inp.setdefault("predict", {})["evaluate_tag"] = False
    inp.pop("smoke_test", None)
    return inp


def _subsample(path, n, out, seed=0):
    """Random subset of a trajectory (written next to the run) - keeps a fine-tuning round affordable on one GPU."""
    from ase.io.trajectory import Trajectory
    src = Trajectory(path)
    if not n or len(src) <= int(n):
        return path
    idx = sorted(np.random.default_rng(seed).choice(len(src), size=int(n), replace=False))
    t = Trajectory(out, "w")
    for i in idx:
        t.write(src[int(i)])
    t.close()
    print(f"[finetune] {path}: {len(src)} -> {len(idx)} frames ({out})", flush=True)
    return os.path.abspath(out)


def _align_target_energy(spec, model_pkl, head_e_corr=None):
    """Few new DFT labels cannot fit per-element reference energies: keep the model's own (use_foundation_e0s) and move the
    DFT energies onto its axis with ONE constant per atom (mean of (E_dft - E_model)/N over the target training frames).
    head_e_corr: multi-head starting model - energies on the axis of its target head."""
    from ase.io import read
    from ase.io.trajectory import Trajectory
    from ase.calculators.singlepoint import SinglePointCalculator
    from .calc import load_calculator
    calc = load_calculator(model_pkl, zbased=bool(spec.get("zbased")), head_e_corr=head_e_corr)
    tr = read(spec["target"]["train"], index=":")
    d = []
    for a in tr:
        b = a.copy(); b.calc = calc
        d.append((a.get_potential_energy() - b.get_potential_energy()) / len(a))
    shift = float(np.mean(d))
    print(f"[finetune] target energies: DFT - model reference {shift * 1000:+.1f} meV/atom (spread {np.std(d) * 1000:.1f}), removed", flush=True)
    out = {}
    for name in ("train", "valid"):
        t = Trajectory(f"target_{name}_aligned.traj", "w")
        for a in read(spec["target"][name], index=":"):
            r = a.calc.results
            b = a.copy()
            b.calc = SinglePointCalculator(b, energy=a.get_potential_energy() - shift * len(a), forces=a.get_forces(),
                                           **({"stress": a.get_stress()} if "stress" in r else {}))
            t.write(b)
        t.close()
        out[name] = os.path.abspath(f"target_{name}_aligned.traj")
    with open("energy_alignment.json", "w") as f:
        json.dump(dict(shift_eV_per_atom=shift, spread_eV_per_atom=float(np.std(d)), n=len(d)), f, indent=1)
    return out


E0_WARN, E0_STOP = 1.0, 5.0           # eV/atom: median |E - sum E0| / N of a foundation-E0 head before training


def _per_head_dataloader(orig, head_e0):
    """get_dataloader_multihead that gives every head its OWN foundation E0 table (head_e0: name -> table): the trainer's
    passes the top-level table to all of them. Each head is built by the original function, then the loaders are merged
    the way it merges them."""
    def wrapped(datasets_config, cutoff, nbatch, regress_forces=True, max_neigh=None, foundation_enr_avg=None,
                foundation_uniq_element=None, rank=0, world_size=1, smoke_config=None):
        import random, torch
        from torch_geometric.loader import DataLoader
        from torch.utils.data.distributed import DistributedSampler
        tr_g, va_g, ph_e0, g_ue, g_e0 = {}, {}, {}, None, None
        for i, ds in enumerate(datasets_config):
            e0 = head_e0.get(ds.get("name"), foundation_enr_avg)
            _, _, pt, pv, ue, ea, pe = orig([ds], cutoff, nbatch, regress_forces, max_neigh, e0, foundation_uniq_element,
                                            rank, world_size, smoke_config=smoke_config)
            for src, dst in ((pt, tr_g), (pv, va_g)):
                gs = list(src[0].dataset) if 0 in src else []
                for g in gs:
                    g.head = torch.tensor([i], dtype=torch.long)
                    g.config_head = torch.tensor([i], dtype=torch.long)
                if gs:
                    dst[i] = gs
            if 0 in pe:
                ph_e0[i] = dict(pe[0], name=ds.get("name", f"head_{i}"))
            if i == 0:
                g_ue, g_e0 = ue, ea

        def loader(gs, shuffle):
            s = DistributedSampler(gs, num_replicas=world_size, rank=rank) if world_size > 1 else None
            return DataLoader(gs, nbatch, shuffle=shuffle and s is None, drop_last=False, pin_memory=True, sampler=s)
        pt, pv = {}, {}
        for h in sorted(set(tr_g) | set(va_g)):
            random.shuffle(tr_g.get(h, []))
            pt[h], pv[h] = loader(tr_g.get(h, []), True), loader(va_g.get(h, []), False)
        all_t = [g for h in sorted(tr_g) for g in tr_g[h]]
        all_v = [g for h in sorted(va_g) for g in va_g[h]]
        random.shuffle(all_t)
        return loader(all_t, True), loader(all_v, False), pt, pv, g_ue, g_e0, ph_e0
    return wrapped


def _check_foundation_e0(inp, found_ck, head_e0, log=lambda m: print(m, flush=True)):
    """Before training: every head that takes the foundation's E0 must have energies on the axis of that table (a target
    E0 on PBE replay energies made the replay loss ~3e7 and spoilt the target head, cluster benchmark 2026-10-27). Raises when it
    is off by more than E0_STOP eV/atom."""
    from ase.io import read
    from .multihead import e0_residual
    top, ue = found_ck.get("enr_avg_per_element") or {}, found_ck.get("uniq_element") or {}
    out = {}
    for ds in inp["multihead"]["datasets"]:
        if not ds.get("use_foundation_e0s"):
            continue
        name = ds["name"]
        e0 = head_e0[name][0] if name in head_e0 else top
        try:
            frames = read(ds["ntrain"], index=":200")
        except Exception as e:
            log(f"[finetune] E0 check of head {name}: data not readable ({e})")
            continue
        r = e0_residual(frames, e0, ue)
        r_top = e0_residual(frames, top, ue) if name in head_e0 else r
        out[name] = dict(residual_eV_atom=r, top_level_residual_eV_atom=r_top,
                         source=(f"per_head_enr_avg[{head_e0[name][1]}] ({head_e0[name][2]})" if name in head_e0 else "top-level"))
        if r is None:
            continue
        msg = (f"[finetune] E0 check of head {name}: median |E - sum E0|/N = {r:.3g} eV/atom with {out[name]['source']}"
               + (f" (top-level table: {r_top:.3g})" if name in head_e0 and r_top is not None else ""))
        log(msg)
        if r > E0_STOP:
            raise RuntimeError(f"head {name}: its energies do not match the starting model's reference energies "
                               f"({r:.3g} eV/atom > {E0_STOP}); different DFT level or a wrong head E0 - training stopped")
        if r > E0_WARN:
            log(f"[finetune] WARNING head {name}: reference energies off by {r:.3g} eV/atom (> {E0_WARN})")
    return out


def cmd_finetune(spec):
    """Multihead fine-tuning: head 0 = target (DFT labels), head 1 = replay (the data the model already knew).
    A single-head starting model is converted exactly first (loop/multihead.py) and the converted weights are put back
    after the trainer has built its model: the trainer's own expansion would start from almost zero forces."""
    import torch
    from .multihead import convert_to_multihead, is_multihead, check_conversion
    from .ft_settings import summary_line
    # training settings first (research input.json of the original checkpoint, before any conversion) - first log line
    settings = finetune_settings(spec)
    print("[finetune] " + summary_line(settings), flush=True)
    with open("finetune_settings.json", "w") as f:
        json.dump(settings, f, indent=1, default=str)
    if os.path.exists("spec_finetune.json"):
        try:
            sp = _load("spec_finetune.json"); sp["settings"] = settings
            with open("spec_finetune.json", "w") as f:
                json.dump(sp, f, indent=1, default=str)
        except Exception:
            pass
    spec = dict(spec, _settings=settings)
    set_aside_old_checkpoints(".")             # left by an earlier attempt in this folder
    sub = spec.get("subsample") or {}
    if sub:
        spec = dict(spec, replay=dict(train=_subsample(spec["replay"]["train"], sub.get("replay"), "replay_train_sub.traj", 1),
                                      valid=_subsample(spec["replay"]["valid"], max(1, int(sub["replay"]) // 10) if sub.get("replay") else None, "replay_valid_sub.traj", 2)),
                    target=dict(train=_subsample(spec["target"]["train"], sub.get("target"), "target_train_sub.traj", 3), valid=spec["target"]["valid"]))
    if spec.get("zbased"):
        # the trainer takes the species table from the foundation checkpoint: hand it one with the z-1 table
        from .calc import write_zfix_checkpoint
        spec = dict(spec, foundation_model=write_zfix_checkpoint(spec["foundation_model"], os.path.abspath("foundation_zfix.pkl")))
    found = spec["foundation_model"]
    exact = None
    if not is_multihead(torch.load(found, map_location="cpu", weights_only=False)):
        exact = convert_to_multihead(found, os.path.abspath("init_multihead.pkl"))
        from ase.io import read
        probe = read(spec["target"]["valid"], index=":3")
        de, df = check_conversion(found, exact, probe, zbased=False)
        print(f"[finetune] {found} converted to 2 heads (init_multihead.pkl): head 0 vs original max|dE| {de:.1e} eV, max|dF| {df:.1e} eV/A", flush=True)
        if df > 1e-3:
            raise RuntimeError(f"multi-head conversion is not exact (max |dF| {df:.3g} eV/A)")
        spec = dict(spec, foundation_model=exact, arch_from=exact)
    found_ck = torch.load(spec["foundation_model"], map_location="cpu", weights_only=False)
    from .multihead import head_e0s
    head_e0 = head_e0s(found_ck, ["target", "replay"])
    if spec.get("align_target_energy"):
        spec = dict(spec, target=_align_target_energy(spec, spec["foundation_model"],
                                                      head_e_corr=head_e0["target"][1] if exact is None and "target" in head_e0 else None))
    inp = build_finetune_input(spec)
    with open("input.json", "w") as f:
        json.dump(inp, f, indent=2)
    top = found_ck.get("enr_avg_per_element") or {}
    head_e0 = {n: v for n, v in head_e0.items() if v[0] != top}       # single-head / converted: nothing to change
    e0_rec = _check_foundation_e0(inp, found_ck, head_e0)
    with open("head_e0.json", "w") as f:
        json.dump(dict(e0_rec, per_head_from_start_model={n: dict(old_head=v[1], name=v[2]) for n, v in head_e0.items()}), f, indent=1)
    from bam_torch.training import TRAINER_REGISTRY
    if head_e0:
        import bam_torch.training.multihead_trainer as MT
        print("[finetune] the starting model is multi-head: " + ", ".join(
            f"head {n} takes the E0 of its head {v[1]} ({v[2]})" for n, v in head_e0.items()), flush=True)
        orig_loader = MT.get_dataloader_multihead
        MT.get_dataloader_multihead = _per_head_dataloader(orig_loader, {n: v[0] for n, v in head_e0.items()})
        try:
            tr = TRAINER_REGISTRY["mh"](inp, rank=0, world_size=1)
        finally:
            MT.get_dataloader_multihead = orig_loader
    else:
        tr = TRAINER_REGISTRY["mh"](inp, rank=0, world_size=1)
    if exact:
        # the trainer copied the foundation with its own readout expansion (and dropped the readout biases): use the exact
        # weights, then start the EMA from them
        model = tr.model.module if getattr(tr, "ddp", False) else tr.model
        params = torch.load(exact, map_location="cpu", weights_only=False)["params"]
        cur = model.state_dict()
        fit = {k: v for k, v in params.items() if k in cur and cur[k].shape == v.shape}
        bad = [k for k in params if k not in fit and (k.startswith("readouts.") or k in dict(model.named_parameters()))]
        if bad:
            raise RuntimeError(f"converted weights do not fit the trainer's model: {bad[:5]}")
        model.load_state_dict(fit, strict=False)
        tr.ema = tr.configure_exponential_moving_average()
        print(f"[finetune] exact multi-head weights loaded ({len(params)} tensors)", flush=True)
    from .early_stop import train as train_es, HEADS_KEY
    metric = None
    try:
        from ase.io import read
        n_tv = len(read(spec["target"]["valid"], index=":"))
    except Exception:
        n_tv = None
    if n_tv is not None and n_tv < MIN_TARGET_VALID:
        # a 1-2 frame target validation set cannot pick an epoch on its own (quinone student 2026-10-13: 1 frame, the chosen
        # epoch doubled the force error on the base set): every head's validation loss decides, unweighted
        metric = HEADS_KEY
        print(f"[finetune] only {n_tv} target validation frame(s) (< {MIN_TARGET_VALID}): the checkpoint is chosen by the sum of every "
              f"head's validation loss (target + replay), not by the target head alone", flush=True)
    es = train_es(tr, settings["early_stop"], "finetune", metric=metric)
    choice = record_checkpoint_choice(".", spec["foundation_model"], es)
    best = choice["path"]
    print(f"[finetune] checkpoint: {best} ({choice['source']}: {choice.get('label') or ''})", flush=True)
    print("FINETUNE_COMPLETE" if best else "FINETUNE_NO_CHECKPOINT", flush=True)
    return 0 if best else 1


def record_checkpoint_choice(run_dir, start_model, es=None):
    """Pick the checkpoint (choose_checkpoint), copy the starting model in when nothing improved, write checkpoint_choice.json
    and add it to spec_finetune.json."""
    from .early_stop import TARGET_KEY, HEADS_KEY
    es = es or {}
    deployed = es.get("metric") in (TARGET_KEY, HEADS_KEY)
    path, src = choose_checkpoint(run_dir, allow_latest=False, deployed_head=deployed)
    if path is None and start_model and os.path.exists(start_model):
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
        path, src = os.path.join(run_dir, "checkpoints", START_MODEL), "start_model"
        shutil.copyfile(start_model, path)
        print("[finetune] WARNING the validation loss of the deployed head never beat the starting model: the starting model is kept", flush=True)
    if path is None:
        path, src = choose_checkpoint(run_dir, allow_latest=True)          # last resort: no starting model file either
        if path:
            print("[finetune] WARNING no improved checkpoint and no starting model file: using the latest checkpoint", flush=True)
    label = CHOICE_LABEL.get(src)
    if src == "monitor_best" and es and es.get("metric") == "sum_head_losses":
        label = "epoch with the lowest summed validation loss of all heads (target validation frames < 3)"
    rec = dict(path=os.path.relpath(path, run_dir) if path else None, source=src, label=label,
               best_epoch=es.get("best_epoch") if src == "monitor_best" else None, metric=es.get("metric"),
               start_model=start_model, epochs_run=es.get("epochs_run"))
    if src == "trainer_best":
        e = _epoch_of(path)[0]
        rec["best_epoch"] = e if e >= 0 else None
        rec["metric"] = "loss"                        # the trainer's best is the total validation loss
    tb = _trainer_best(run_dir)
    if deployed and tb:                               # for the record only: not the deployed head's choice
        rec["trainer_best_epoch_total_loss"] = _epoch_of(tb)[0]
    with open(os.path.join(run_dir, CHOICE_FILE), "w") as f:
        json.dump(rec, f, indent=1)
    sp_path = os.path.join(run_dir, "spec_finetune.json")
    if os.path.exists(sp_path):
        try:
            sp = _load(sp_path); sp["checkpoint_choice"] = rec
            with open(sp_path, "w") as f:
                json.dump(sp, f, indent=1, default=str)
        except Exception:
            pass
    return dict(rec, path=path)


# ---------------------------------------------------------------- evaluation
def _total_energy(calc, atoms, raw):
    """Network output + per-element reference energies + scale/shift correction (what RACECalculator.calculate does)."""
    species = [calc.uniq_element[int(z)] for z in atoms.numbers]
    node_avg = float(sum(calc.enr_avg_per_element[int(s)] for s in species))
    e_corr = float(sum(float(calc.e_corr[int(s)]) for s in species)) if calc.element_wise else float(calc.e_corr)
    return raw + node_avg + e_corr


def _errors(calc, frames):
    """Energy (shape, after a constant shift), force and - when the frames carry one - stress errors (GPa). Strain frames of a
    perfect crystal have ~zero forces, so for elastic labels the stress error is the one that means something (Al, 2026-10-06)."""
    e_m, e_r, df, ds, n_at = [], [], [], [], []
    for a in frames:
        has_s = a.calc is not None and "stress" in a.calc.results
        e, f, st = _forward_efs(calc, a)
        e = _total_energy(calc, a, e)
        e_m.append(e / len(a)); e_r.append(a.get_potential_energy() / len(a))
        df.append((f - a.get_forces()).ravel()); n_at.append(len(a))
        if has_s and st is not None and a.pbc.all():
            ds.append((np.asarray(st) - np.asarray(a.get_stress())).ravel() * 160.21766208)
    e_m, e_r = np.array(e_m), np.array(e_r)
    shift = (e_r - e_m).mean()                       # energy reference differs between heads/codes: compare shapes
    d = np.concatenate(df)
    out = dict(n=len(frames), energy_mae_meV_atom=float(np.abs(e_m + shift - e_r).mean() * 1000),
               force_mae_eV_A=float(np.abs(d).mean()), force_rmse_eV_A=float(np.sqrt((d ** 2).mean())))
    if ds:
        sd = np.concatenate(ds)
        out.update(n_stress=len(ds), stress_mae_GPa=float(np.abs(sd).mean()), stress_rmse_GPa=float(np.sqrt((sd ** 2).mean())))
    return out


def cmd_evaluate(spec):
    from ase.io import read
    from .calc import load_calculator
    run_dir = spec.get("run_dir", ".")
    new = spec.get("new_model") or best_checkpoint(run_dir)
    out = {"old_model": spec["old_model"], "new_model": new, "sets": {}}
    if not spec.get("new_model") and os.path.exists(os.path.join(run_dir, CHOICE_FILE)):
        out["checkpoint_choice"] = _load(os.path.join(run_dir, CHOICE_FILE))
    elif not spec.get("new_model"):
        out["checkpoint_choice"] = dict(path=new, source=choose_checkpoint(run_dir)[1])
    calcs = {"old": load_calculator(spec["old_model"], zbased=spec.get("zbased_old", spec.get("zbased", False))),
             "new": load_calculator(new, zbased=spec.get("zbased_new", False))}
    heads = spec.get("compare_heads")         # student multihead: score every head, deploy the best one (see below)
    if heads:
        calcs["new"] = load_calculator(new, zbased=spec.get("zbased_new", False), head=0)    # explicit: ignore a deploy_head of an earlier run
        for i in range(1, len(heads)):
            calcs[f"head{i}"] = load_calculator(new, zbased=spec.get("zbased_new", False), head=i)
    for name, path in spec["sets"].items():
        frames = read(path, index=":")
        nmax = int(spec.get("max_frames", 300))
        if len(frames) > nmax:
            frames = [frames[i] for i in np.linspace(0, len(frames) - 1, nmax).round().astype(int)]
        out["sets"][name] = {k: _errors(c, frames) for k, c in calcs.items()}
        o, n = out["sets"][name]["old"], out["sets"][name]["new"]
        print(f"[eval] {name}: force MAE {o['force_mae_eV_A']:.4f} -> {n['force_mae_eV_A']:.4f} eV/A, "
              f"energy MAE {o['energy_mae_meV_atom']:.2f} -> {n['energy_mae_meV_atom']:.2f} meV/atom", flush=True)
    if heads:
        # Every head is scored and recorded; the TARGET head (DFT level) is deployed - the replay head's readout only fits teacher
        # labels, so it carries the DFT correction only through the shared backbone (user decision 2026-10-12).
        # deploy_head_policy "best" = lowest new-label error among heads within the base-degradation limit (kept for diagnosis).
        S = out["sets"]
        key = lambda s, h: S[s]["new" if h == 0 else f"head{h}"]["force_mae_eV_A"]
        lim = float(spec.get("max_base_degradation_pct", 20.0))
        worse = {h: 100 * (key("base_valid", h) / max(S["base_valid"]["old"]["force_mae_eV_A"], 1e-12) - 1) if "base_valid" in S else 0.0
                 for h in range(len(heads))}
        ok = [h for h in worse if worse[h] <= lim]
        if spec.get("deploy_head_policy", "target") == "best":
            best = min(ok, key=lambda h: key("new_labels", h) if "new_labels" in S else worse[h]) if ok else min(worse, key=worse.get)
        else:
            best = 0
        out["head_scores"] = {heads[h]: {s: key(s, h) for s in S} for h in range(len(heads))}
        out["deploy_head"], out["deploy_head_name"] = best, heads[best]
        for s in S:                                          # "new" = the deployed head, so the gates judge what is used
            S[s]["head0"] = S[s]["new"]
            S[s]["new"] = S[s]["head0" if best == 0 else f"head{best}"]
        print(f"[eval] deployed head: {heads[best]} (index {best}); base change per head: "
              + ", ".join(f"{heads[h]} {worse[h]:+.1f} %" for h in worse), flush=True)
        import torch
        ck = torch.load(new, map_location="cpu", weights_only=False)
        if int(ck.get("deploy_head") or 0) != best:
            # head 0 = no key (load_calculator's default); a deploy_head left by an earlier evaluation must not survive
            if best:
                ck["deploy_head"] = best
            else:
                ck.pop("deploy_head", None)
            tmp = f"{new}.tmp{os.getpid()}"
            torch.save(ck, tmp)
            os.replace(tmp, new)              # atomic: a reader never sees a half-written checkpoint
    with open(spec.get("out", "ft_eval.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("EVAL_COMPLETE", flush=True)
    return 0


# ---------------------------------------------------------------- distillation
def cmd_distill(spec):
    """Teacher-labelled student (speed only: the student inherits every bias of the teacher)."""
    import torch
    from ase.io import read
    from ase.io.trajectory import Trajectory
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.neighborlist import neighbor_list
    from .calc import load_calculator
    teacher = load_calculator(spec["teacher"], zbased=spec.get("zbased_teacher", False), head_e_corr=spec.get("head_e_corr"))
    frames = read(spec["frames"], index=":")
    t_label0 = time.time()
    E, F, N = [], [], []
    labelled = []
    S = []
    for a in frames:
        raw, f, st = _forward_efs(teacher, a)
        if not (a.pbc.all() and a.cell.volume > 0):
            st = None            # molecules / clusters: no stress label (the graph builder gives them a 30 A box and a stress
                                 # attached to the frame would then fail ase's calculator state check, 2026-10-01)
        b = a.copy(); b.calc = SinglePointCalculator(b, energy=_total_energy(teacher, a, raw), forces=f, **({"stress": st} if st is not None else {}))
        labelled.append(b); E.append(raw); F.append(torch.tensor(f, dtype=torch.float32)); N.append(len(a))
        S.append(None if st is None else torch.tensor(st, dtype=torch.float32))
    idx = np.random.default_rng(7).permutation(len(labelled)); nv = max(1, len(labelled) // 10)
    parts = {"valid": sorted(idx[:nv]), "train": sorted(idx[nv:])}
    for name, ids in parts.items():
        t = Trajectory(f"distill_{name}.traj", "w")
        for i in ids:
            t.write(labelled[i])
        t.close()
        pt = {"energy": torch.tensor([E[i] for i in ids], dtype=torch.float32), "forces": [F[i] for i in ids],
              "n_atoms": torch.tensor([N[i] for i in ids], dtype=torch.long)}
        if all(S[i] is not None for i in ids):
            pt["stress"] = [S[i] for i in ids]
        torch.save(pt, f"distill_{name}_teacher.pt")
    scfg = spec.get("student", {})
    cutoff = float(scfg.get("cutoff", 5.0))
    nn_avg = float(np.mean([len(neighbor_list("i", labelled[i], cutoff)) / len(labelled[i]) for i in parts["train"][::max(1, len(parts["train"]) // 100)]]))
    inp = _load(spec["student_template"])
    inp.update({"fname_traj": "distill_train.traj", "ntrain": "distill_train.traj", "nvalid": "distill_valid.traj",
                "cutoff": cutoff, "avg_num_neighbors": round(nn_avg, 2), "nbatch": int(scfg.get("nbatch", inp.get("nbatch", 8)))})
    for k in ("hidden_channels", "nlayers", "max_ell", "features_dim"):
        if k in scfg:
            inp[k] = scfg[k]
    inp["NN"]["nepoch"] = int(scfg.get("nepoch") or 300)              # safety cap: the early stop (patience 3) ends the training
    for k in ("enr_lambda", "frc_lambda", "learning_rate"):
        if scfg.get(k) is not None:
            inp["NN"][k] = float(scfg[k])
    if scfg.get("learning_rate") is not None:
        inp.setdefault("scheduler", {})["lr_init"] = float(scfg["learning_rate"])
    inp["NN"]["str_lambda"] = float(scfg.get("str_lambda", inp["NN"].get("str_lambda", 0.0)))
    # plateau: the learning rate goes down first (patience 1, floor 1e-3 x initial), then the early stop (patience 3 after it)
    sc = inp.setdefault("scheduler", {"scheduler": "ReduceLROnPlateau"})
    sc["patience"] = int(scfg.get("patience", LOOP_SCHEDULER["patience"]))
    sc["min_lr"] = float(sc.get("lr_init", inp["NN"].get("learning_rate", 1e-3))) * MIN_LR_FACTOR
    inp["NN"]["distill"] = {"teacher_ckpt": spec["teacher"], "teacher_pt_train": "distill_train_teacher.pt",
                            "teacher_pt_valid": "distill_valid_teacher.pt", "lambda_dft": 0.0}
    with open("input.json", "w") as f:
        json.dump(inp, f, indent=2)
    t_label = time.time() - t_label0
    print(f"[distill] teacher labelled {len(labelled)} frames in {t_label:.0f} s", flush=True)
    from bam_torch.training import TRAINER_REGISTRY
    t_train0 = time.time()
    tr = TRAINER_REGISTRY["distill"](inp, rank=0, world_size=1)
    from .early_stop import train as train_es
    es = train_es(tr, scfg.get("early_stop", True), "distill")
    t_train = time.time() - t_train0
    student = inp["NN"]["fname_pkl"]
    refit_element_shift(student, "distill_train.traj")
    sc = load_calculator(student)
    valid = read("distill_valid.traj", index=":")
    res = _errors(sc, valid)                          # vs teacher labels
    fmag = float(np.mean([np.abs(a.get_forces()).mean() for a in valid]))
    res["force_rel_err"] = res["force_mae_eV_A"] / max(fmag, 1e-12)
    res.update(n_train=len(parts["train"]), n_valid=len(parts["valid"]), label_s=round(t_label, 1), train_s=round(t_train, 1),
               nepoch=int(inp["NN"]["nepoch"]), epochs_run=es.get("epochs_run"), student_params=int(sum(p.numel() for p in sc.model.parameters())),
               teacher_params=int(sum(p.numel() for p in teacher.model.parameters())), cutoff=cutoff)
    with open("distill_eval.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"[distill] student vs teacher: force MAE {res['force_mae_eV_A']:.4f} eV/A ({100 * res['force_rel_err']:.1f} % of mean |F|)", flush=True)
    print("DISTILL_COMPLETE", flush=True)
    return 0


def refit_element_shift(pkl, train_traj, n_fit=3000, ridge=1e-3):
    """Replace the trainer's per-element energy shift (valid_scale_shift = calculator e_corr) by a ridge least-squares fit on
    the training frames. The trainer fits it on the validation set alone, which is degenerate when compositions are
    collinear: the quinone student_v3 got H +15.8 / C -13.0 / S +41.8 eV and its binding energies were off by eV
    although the network itself was fine (2026-10-02). Keeps a copy <pkl>.preshift."""
    import shutil, torch
    from ase.io import read
    from .calc import load_calculator
    shutil.copy(pkl, pkl + ".preshift")
    s = load_calculator(pkl)
    n = len(read(train_traj, index=":"))
    fr = read(train_traj, index=f"::{max(1, n // n_fit)}")
    X, y = [], []
    for a in fr:
        raw, _ = _forward(s, a)
        nav = sum(s.enr_avg_per_element[s.uniq_element[int(z)]] for z in a.numbers)
        X.append(np.bincount([s.uniq_element[int(z)] for z in a.numbers], minlength=89)); y.append(a.get_potential_energy() - raw - nav)
    X = np.array(X, float); y = np.array(y); cols = np.where(X.sum(0) > 0)[0]
    A = X[:, cols].T @ X[:, cols]
    c = np.linalg.solve(A + ridge * A + 1e-6 * np.eye(len(cols)), X[:, cols].T @ y)
    shift = {int(k): 0.0 for k in range(89)}
    for k, v in zip(cols, c):
        shift[int(k)] = float(v)
    ck = torch.load(pkl, map_location="cpu", weights_only=False)
    ck["valid_scale_shift"] = {k: torch.tensor(v) for k, v in shift.items()}      # dict species-index -> shift (what RACECalculator indexes)
    ck["train_scale_shift"] = {k: torch.tensor(v) for k, v in shift.items()}
    torch.save(ck, pkl)
    print(f"[distill] per-element energy shift re-fitted on {len(fr)} training frames: " + ", ".join(f"{k}:{v:+.3f}" for k, v in shift.items() if v), flush=True)


# ---------------------------------------------------------------- student fine-tuning (small GPU path)
def cmd_student_finetune(spec):
    """Fine-tune a distilled student directly on the new DFT labels (the teacher is never trained: 17M parameters
    need ~35 GB, the 1.4M student fits a 16 GB card).

    target  = the DFT frames of this round (energies moved onto the teacher's reference: one constant per atom)
    reg     = optional teacher-labelled frames as a regulariser. They are NOT the same as the multihead replay:
              the teacher labels the very region the DFT is correcting, so the default is none and, when given,
              they should be frames the DFT set does not cover (loss weight lambda_dft on DFT vs 1-lambda_dft).
    warm start: student weights (EMA) + fresh optimizer at a low learning rate - a plain `restart` would also
              restore the old optimizer/scheduler state and its end-of-training learning rate.
    """
    import shutil, torch
    from ase.io import read
    from ase.io.trajectory import Trajectory
    from ase.calculators.singlepoint import SinglePointCalculator
    from .calc import load_calculator
    hp = spec.get("hyper", {})
    teacher = load_calculator(spec["teacher_pkl"], zbased=spec.get("zbased_teacher", False))
    ck = torch.load(spec["student_pkl"], map_location="cpu", weights_only=False)

    def teacher_label(a):
        raw, f, st = _forward_efs(teacher, a)
        return raw, _total_energy(teacher, a, raw), f, st

    sets = {}
    n_dft_stress = 0
    for name in ("train", "valid"):
        dft = read(spec["dft_" + name], index=":")
        rows = []
        for a in dft:
            raw, e_t, f_t, s_t = teacher_label(a)
            has_s = a.calc is not None and "stress" in a.calc.results
            n_dft_stress += int(has_s)
            rows.append((a, a.get_potential_energy(), a.get_forces(), a.get_stress() if has_s else None, raw, f_t, s_t, e_t, True))
        sets[name] = rows
    # DFT and teacher energies sit on different references; one constant per atom (pure element sets) aligns them
    shift = float(np.mean([(e_dft - e_t) / len(a) for a, e_dft, _, _, _, _, _, e_t, _ in sets["train"]]))
    print(f"[student-ft] DFT - teacher energy reference: {shift * 1000:+.1f} meV/atom (removed)", flush=True)
    reg = spec.get("reg_frames")
    n_reg = 0
    if reg:
        frames = read(reg, index=":")
        # The regulariser must lie OUTSIDE the region the DFT corrects: teacher labels of the same kind of structure re-impose
        # the teacher's error (al_loop_it1, 2026-10-06: 500 teacher-labelled pure-Al strain/rattle frames pulled the
        # model back, DFT stress MAE 0.034 -> 0.092 GPa). Drop regulariser frames of the same region as any DFT frame:
        # periodic cells -> same element set (the elastic response of that crystal), molecules -> same formula.
        dft_all = [r[0] for rows in sets.values() for r in rows]
        bulk_sets = {frozenset(a.get_chemical_symbols()) for a in dft_all if a.pbc.all()}
        mol_formulas = {a.get_chemical_formula() for a in dft_all if not a.pbc.all()}
        def same_region(a):
            return frozenset(a.get_chemical_symbols()) in bulk_sets if a.pbc.all() else a.get_chemical_formula() in mol_formulas
        n_all = len(frames)
        frames = [a for a in frames if not same_region(a)]
        print(f"[student-ft] regulariser: {n_all} frames, {n_all - len(frames)} dropped as the DFT-corrected region "
              f"(bulk element sets {sorted(''.join(sorted(s_)) for s_ in bulk_sets)}, molecules {sorted(mol_formulas)})", flush=True)
        nmax = int(spec.get("reg_max", 500))
        if len(frames) > nmax:
            frames = [frames[i] for i in np.random.default_rng(5).choice(len(frames), nmax, replace=False)]
        # Regulariser frames go to the TRAINING set only: the validation loss - which picks the best checkpoint - must measure
        # the fit to the DFT labels, not to 50 teacher-labelled alloy frames (al_loop_it1 round 2: with regulariser
        # frames in the validation set the "best" checkpoint had a 3-7x worse DFT stress than the starting model). The DFT
        # frames are repeated so that they weigh at least as much as the regulariser in every epoch.
        for a in frames:
            raw, e_t, f_t, s_t = teacher_label(a)
            if n_dft_stress == 0:
                s_t = None          # molecules: no DFT frame has a stress, so no regulariser frame may carry one either (the trainer
                                    # calls get_stress() on every frame as soon as one has it; quinone 2026-10-06)
            sets["train"].append((a, e_t, f_t, s_t, raw, f_t, s_t, e_t, False))   # label = teacher
            n_reg += 1
        n_dft_train = sum(1 for r in sets["train"] if r[8])
        rep = int(np.ceil(n_reg / max(n_dft_train, 1))) if n_dft_train else 1
        if rep > 1:
            sets["train"] = sets["train"] + [r for r in sets["train"] if r[8]] * (rep - 1)
            print(f"[student-ft] DFT training frames repeated x{rep} to balance {n_reg} regulariser frames", flush=True)
    for name, rows in sets.items():
        t = Trajectory(f"student_ft_{name}.traj", "w"); E, F, S, N = [], [], [], []
        for a, e, f, s_lab, raw, f_t, s_t, e_t, is_dft in rows:
            b = a.copy()
            b.calc = SinglePointCalculator(b, energy=e - shift * len(a) if is_dft else e, forces=f,
                                           **({"stress": s_lab} if s_lab is not None else {}))
            t.write(b); E.append(raw); F.append(torch.tensor(f_t, dtype=torch.float32)); N.append(len(a))
            S.append(torch.tensor(s_t if s_t is not None else np.zeros(6), dtype=torch.float32))
        t.close()
        pt = {"energy": torch.tensor(E, dtype=torch.float32), "forces": F, "n_atoms": torch.tensor(N, dtype=torch.long)}
        if all(r[6] is not None for r in rows):
            pt["stress"] = S
        torch.save(pt, f"student_ft_{name}_teacher.pt")
        print(f"[student-ft] {name}: {len(rows)} frames", flush=True)
    print(f"[student-ft] DFT frames {len(sets['train']) + len(sets['valid']) - n_reg} ({n_dft_stress} with stress), "
          f"regulariser frames {n_reg}", flush=True)

    inp = copy.deepcopy(ck["input.json"])
    inp.update({"trainer": "distill", "device": "gpu", "gpu-parallel": False, "fname_traj": "student_ft_train.traj",
                "ntrain": "student_ft_train.traj", "nvalid": "student_ft_valid.traj", "nbatch": int(hp.get("nbatch", 4))})
    nn = inp["NN"]
    nn.update({"restart": False, "fname_pkl": "student_ft.pkl", "learning_rate": float(hp.get("learning_rate", 5e-4)),
               "nepoch": int(hp.get("nepoch", 300)), "nsave": 1, "ema": True, "ema_decay": float(hp.get("ema_decay", 0.99)),
               "enr_lambda": float(hp.get("enr_lambda", nn.get("enr_lambda", 1))), "frc_lambda": float(hp.get("frc_lambda", nn.get("frc_lambda", 10))),
               "str_lambda": float(hp.get("str_lambda", 0.0))})
    nn["loss_config"] = {"energy_loss": "huber", "force_loss": "huber", "stress_loss": "huber", "huber_delta": float(hp.get("huber_delta", 0.01))}
    if nn["str_lambda"] and n_dft_stress == 0:
        print("[student-ft] WARNING str_lambda > 0 but no DFT frame carries a stress label", flush=True)
    cols = ["loss", "loss_e", "loss_f", "loss_s", "loss_e_t", "loss_f_t", "loss_s_t"]
    inp["log_config"] = {"step": ["date", "epoch"], "train": cols, "valid": cols, "lr": ["lr"]}
    nn["distill"] = {"teacher_ckpt": spec["teacher_pkl"], "teacher_pt_train": "student_ft_train_teacher.pt",
                     "teacher_pt_valid": "student_ft_valid_teacher.pt", "lambda_dft": float(spec.get("lambda_dft", 1.0))}
    inp["scheduler"] = {"scheduler": "ReduceLROnPlateau", "lr_gamma": 0.1, "decay_factor": 0.7, "max_steps": 30,
                        "warmup_steps": int(hp.get("warmup_steps", 3)), "warmup_factor": 0.2,
                        "patience": int(hp.get("patience", LOOP_SCHEDULER["patience"])), "threshold": 1e-6,
                        "min_lr": float(nn["learning_rate"]) * MIN_LR_FACTOR}     # plateau: lower the lr first, then the early stop
    inp["log_length"] = "simple"; inp["log_interval"] = 1
    inp["train"] = {"fname_log": "loss_train.out"}
    inp.setdefault("predict", {})["evaluate_tag"] = False
    with open("input.json", "w") as f:
        json.dump(inp, f, indent=2)

    from bam_torch.training import TRAINER_REGISTRY
    tr = TRAINER_REGISTRY["distill"](inp, rank=0, world_size=1)
    # warm start with the student's EMA weights (what the deployed student uses), fresh optimizer / EMA
    from torch_ema import ExponentialMovingAverage
    tr.model.load_state_dict(ck["params"])
    if ck.get("ema_state") and ck["ema_state"].get("shadow_params"):
        old_ema = ExponentialMovingAverage(tr.model.parameters(), decay=ck["ema_state"].get("decay", 0.999))
        old_ema.load_state_dict(ck["ema_state"])
        old_ema.copy_to(tr.model.parameters())        # shadow list is aligned with model.parameters(), not the state_dict
    if tr.ema is not None:
        tr.ema = ExponentialMovingAverage(tr.model.parameters(), decay=nn["ema_decay"])
    t0 = time.time()
    from .early_stop import train as train_es
    train_es(tr, hp.get("early_stop", True), "student-ft")
    out = "student_ft.pkl"
    ok = os.path.exists(out) and os.path.getmtime(out) >= t0 - 1
    if ok:
        os.makedirs("checkpoints", exist_ok=True)
        shutil.copy(out, os.path.join("checkpoints", "ckpt_best_epoch_ft.pkl"))     # where best_checkpoint() looks
    print(f"[student-ft] checkpoint: {out if ok else 'NONE (validation never improved on the starting student)'}", flush=True)
    print("FINETUNE_COMPLETE" if ok else "FINETUNE_NO_CHECKPOINT", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- LAMMPS vs python
def cmd_lmpcheck(spec):
    """Compare forces.dump written by a `run 0` of the exported model with the python calculator on the same frame."""
    from ase.io import read
    from .calc import load_calculator
    at = read(spec["frame"])
    _, f_ref = _forward(load_calculator(spec["pkl"], zbased=spec.get("zbased", False)), at)
    rows = [l.split() for l in open(spec["dump"])][9:]
    f = np.array([[float(x) for x in r[1:4]] for r in sorted(rows, key=lambda r: int(r[0]))])
    rms = lambda x: float(np.sqrt((np.asarray(x) ** 2).mean()))
    res = dict(n_atoms=len(at), max_abs_dF_eV_A=float(np.abs(f - f_ref).max()), mean_abs_F_eV_A=float(np.abs(f_ref).mean()),
               rms_dF_eV_A=rms(f - f_ref), rms_F_eV_A=rms(f_ref), rel_rms_mismatch=rms(f - f_ref) / max(rms(f_ref), 1e-12))
    with open(spec.get("out", "lmpcheck.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[lmpcheck] max|dF| = {res['max_abs_dF_eV_A']:.2e} eV/A (mean|F| {res['mean_abs_F_eV_A']:.3f}), rms dF / rms F = {100 * res['rel_rms_mismatch']:.2f} %", flush=True)
    print("LMPCHECK_COMPLETE", flush=True)
    return 0


def cmd_pycheck(spec):
    """A model that is deployed through its python calculator has no LAMMPS export: check that the new checkpoint loads,
    gives finite energies/forces on the labelled structures, and report how far its forces moved from the parent's."""
    from ase.io import read
    from .calc import load_calculator
    frames = read(spec["frames"], index=":")
    frames = frames[:int(spec.get("max_frames", 5))]
    kw = dict(zbased=spec.get("zbased", False), head_e_corr=spec.get("head_e_corr"))
    old, new = load_calculator(spec["old_pkl"], **kw), load_calculator(spec["new_pkl"], **kw)
    dF, F, E = [], [], []
    for a in frames:
        b = a.copy(); b.calc = None
        e0, f0 = _forward(old, b); e1, f1 = _forward(new, b)
        dF.append((f1 - f0).ravel()); F.append(f0.ravel()); E += [e0, e1]
    dF, F = np.concatenate(dF), np.concatenate(F)
    rms = lambda x: float(np.sqrt((np.asarray(x) ** 2).mean()))
    res = dict(n_frames=len(frames), finite=bool(np.all(np.isfinite(dF)) and np.all(np.isfinite(E))), max_abs_dF_eV_A=float(np.abs(dF).max()),
               rms_dF_eV_A=rms(dF), rms_F_parent_eV_A=rms(F), rel_rms_change=rms(dF) / max(rms(F), 1e-12))
    with open(spec.get("out", "pycheck.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[pycheck] {len(frames)} frames: finite={res['finite']}, rms dF / rms F_parent = {100 * res['rel_rms_change']:.1f} %", flush=True)
    print("PYCHECK_COMPLETE", flush=True)
    return 0 if res["finite"] else 1


def main(argv=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # the trainers enable deterministic algorithms; must be set before the first CUDA call
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print(__doc__); return 2
    cmd, spec = argv[0], _load(argv[1])
    return {"finetune": cmd_finetune, "evaluate": cmd_evaluate, "distill": cmd_distill, "lmpcheck": cmd_lmpcheck,
            "student_finetune": cmd_student_finetune, "pycheck": cmd_pycheck}[cmd](spec)


if __name__ == "__main__":
    sys.exit(main())
