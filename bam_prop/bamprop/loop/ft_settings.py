"""Training settings of a loop fine-tuning, taken from the RESEARCH input.json (user decision 2026-10-13).

The reference is the input.json stored in the checkpoint of the model's own research training (teacher fine-tuning: the
deployed model itself; student fine-tuning: its teacher): NN (optimizer, lr, EMA, loss weights, huber, energy-grad loss),
scheduler, nbatch and the multihead head weights. A research input without a multihead block (e.g. a polymer
foundation trained with the mp trainer at lr 1e-2 from scratch) is no fine-tuning recipe: the common research values
below are used instead (the production alloy and molecule models were fine-tuned with exactly these).

Only what running the loop needs is changed: nepoch = safety cap (the early stop ends the training), the scheduler's
plateau patience 1 (torch: lowered after the 2nd epoch without improvement) with a learning-rate floor of 1e-3 x the initial one (LOOP_SCHEDULER: a plateau lowers the learning rate
first, the early stop then gives every reduction 3 epochs - the one exception to the research values), the data paths,
str_lambda 0 when no frame carries a stress (`auto`), file names. Values written explicitly in the registry
train.hyper or in loop.finetune.hyper still win (experiments). Every value is recorded with its source.
"""
import copy

SAFETY_NEPOCH = 300
LOOP_SCHEDULER = {"patience": 1}          # user decision 2026-10-13: lr down after the 2nd epoch without improvement (torch: bad > patience); research value 20
MIN_LR_FACTOR = 1e-3                      # learning-rate floor = initial x 1e-3
EARLY_STOP = {"patience": 3, "min_rel_improvement": 0.0}

# common research fine-tuning recipe (the multihead fine-tuning input.json of the production models)
RESEARCH_DEFAULTS = {
    "learning_rate": 1e-4, "optimizer": "AdamW", "weight_decay": 0.0, "ema_decay": 0.999, "grad_clip": 1.0,
    "enr_lambda": 10.0, "frc_lambda": 1.0, "str_lambda": 10.0, "huber_delta": 0.01,
    "energy_grad_loss": True, "energy_grad_mult": 10, "nbatch": 8, "target_weight": 10.0, "replay_weight": 1.0,
}
SCHEDULER_DEFAULTS = {"scheduler": "ReduceLROnPlateau", "lr_gamma": 0.1, "decay_factor": 0.9, "max_steps": 30,
                      "warmup_steps": 10, "warmup_factor": 0.2, "patience": 20, "threshold": 1e-10}
# flat hyper keys that address the scheduler (kept for the existing spec / registry `hyper:` names)
SCHED_KEYS = ("lr_gamma", "decay_factor", "max_steps", "warmup_steps", "warmup_factor", "patience", "threshold", "min_lr")
NN_KEYS = ("learning_rate", "optimizer", "weight_decay", "ema_decay", "grad_clip", "enr_lambda", "frc_lambda", "str_lambda",
           "energy_grad_loss", "energy_grad_mult")


def from_research(inp):
    """(flat settings, scheduler) of a research input.json, or None when it is not a multihead fine-tuning recipe."""
    if not isinstance(inp, dict) or not (inp.get("multihead") or {}).get("enabled"):
        return None
    nn = inp.get("NN") or {}
    flat = {k: nn[k] for k in NN_KEYS if nn.get(k) is not None}
    hd = (nn.get("loss_config") or {}).get("huber_delta")
    if hd is not None:
        flat["huber_delta"] = hd
    if inp.get("nbatch") is not None:
        flat["nbatch"] = inp["nbatch"]
    ds = sorted((inp["multihead"].get("datasets") or []), key=lambda d: d.get("head_idx", 0))
    for name, d in zip(("target_weight", "replay_weight"), ds):
        if d.get("loss_weight") is not None:
            flat[name] = d["loss_weight"]
    sched = {k: v for k, v in (inp.get("scheduler") or {}).items() if k != "lr_init"}
    return flat, sched


def resolve(research_inp, overrides=None, auto=None, research_from=None):
    """-> dict(hyper=flat settings, scheduler=..., nepoch=..., early_stop=..., sources={key: research|default|override|auto|safety},
    research_from=..., research_used=bool)."""
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    r = from_research(research_inp)
    base, sched, src0 = (dict(RESEARCH_DEFAULTS), dict(SCHEDULER_DEFAULTS), "default")
    sources = {}
    if r:
        flat, rs = r
        for k in RESEARCH_DEFAULTS:
            sources[k] = "research" if k in flat else "default"
        base.update(flat)
        sched = dict(SCHEDULER_DEFAULTS, **rs) if rs.get("scheduler") else dict(SCHEDULER_DEFAULTS)
        for k in SCHED_KEYS:
            sources["scheduler." + k] = "research" if k in rs else "default"
    else:
        sources = {k: src0 for k in RESEARCH_DEFAULTS}
        sources.update({"scheduler." + k: src0 for k in SCHED_KEYS})
    for k, v in LOOP_SCHEDULER.items():
        sched[k] = v; sources["scheduler." + k] = "loop"
    for k, v in (auto or {}).items():
        base[k] = v; sources[k] = "auto"
    for k, v in overrides.items():
        if k in SCHED_KEYS:
            sched[k] = v; sources["scheduler." + k] = "override"
        elif k in ("nepoch", "early_stop"):
            continue
        else:
            base[k] = v; sources[k] = "override"
    nepoch = int(overrides.get("nepoch") or SAFETY_NEPOCH)
    sources["nepoch"] = "override" if overrides.get("nepoch") else "safety"
    es = overrides.get("early_stop", dict(EARLY_STOP))
    sources["early_stop"] = "override" if "early_stop" in overrides else "loop"
    sched["lr_init"] = float(base["learning_rate"])
    if "min_lr" not in overrides:
        sched["min_lr"] = float(base["learning_rate"]) * MIN_LR_FACTOR; sources["scheduler.min_lr"] = "loop"
    else:
        sched["min_lr"] = float(overrides["min_lr"]); sources["scheduler.min_lr"] = "override"
    return dict(hyper=base, scheduler=sched, nepoch=nepoch, early_stop=copy.deepcopy(es), sources=sources,
                research_from=research_from, research_used=bool(r))


def summary_line(s):
    """One line for finetune.log (Korean: the customer reads it)."""
    h, src = s["hyper"], s["sources"]
    ov = sorted(k for k, v in src.items() if v == "override")
    au = sorted(k for k, v in src.items() if v == "auto")
    head = (f"research settings (input.json of {s['research_from']})" if s["research_used"]
            else f"no multihead settings in the research input.json: common research defaults ({s['research_from'] or '-'})")
    return (f"{head}: lr {h['learning_rate']:g}, {h['optimizer']}, EMA {h['ema_decay']:g}, weights E/F/S {h['enr_lambda']:g}/{h['frc_lambda']:g}/"
            f"{h['str_lambda']:g}, head target/replay {h['target_weight']:g}/{h['replay_weight']:g}, nbatch {h['nbatch']}, "
            f"lr schedule {s['scheduler'].get('scheduler')}: reduce after plateau {int(s['scheduler'].get('patience', 0)) + 1} epochs (floor {s['scheduler'].get('min_lr', 0):g}), "
            f"nepoch {s['nepoch']} (cap), "
            f"early stop {s['early_stop']}" + (f" | explicit overrides: {', '.join(ov)}" if ov else "") + (f" | auto: {', '.join(au)}" if au else ""))
