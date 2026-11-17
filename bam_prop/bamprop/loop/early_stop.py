"""Early stopping for the BAM-torch trainers, without touching BAM-torch (their loops always run `nepoch` epochs).

Rule (user decision 2026-10-13), on the per-epoch validation loss (EMA weights, what the trainer logs):
  a plateau first lowers the learning rate (ReduceLROnPlateau patience 1 = after 2 epochs without improvement), then it stops when
  `patience` (3) epochs have passed without a new low, counted from the later of the lowest loss and the last learning-rate
  reduction (every reduction gets 3 epochs to produce a new low). At the learning-rate floor no reduction comes any more,
  so it is plain patience 3. `nepoch` is only a safety cap (300).
  Optional extra rule (off by default, min_rel_improvement > 0): the best loss of the last `window` epochs improves on the
  best loss before them by less than min_rel_improvement (the 2026-10-12 default was 0.1 %; the user removed it).
The trainer instance is wrapped: its validation call records the loss, and the next training epoch raises
EarlyStopped, so every checkpoint the trainer writes at the end of an epoch is already on disk.

Monitored loss (v1.1, 2026-10-13): the multihead trainer's validation of the DEPLOYED head (head 0 = target,
`head_0_loss`) when it reports one, else the total. The total mixes in the replay head, which keeps making tiny new lows
while the target head overfits (quinone refit: target min at epoch 3, total kept "improving" in its 8th digit on PEG).
Monitor best (v1.1): at every new low of the monitored loss that also beats the starting model's value (initial test),
the checkpoint the trainer wrote for that epoch (ckpt_latest_*) is copied to checkpoints/ckpt_monitor_best.pkl. The
multihead trainer writes its own 'best' only when the TOTAL loss beats its initial test, which a student whose replay head
starts almost optimal never does - the fallback then was the latest = most overfitted epoch (quinone: epoch 8 deployed,
general force error 0.034 -> 0.058 eV/A). train_run.choose_checkpoint picks monitor best -> start model when the deployed head is monitored (v1.4: the trainer's
best follows the total loss and is skipped then), trainer best -> monitor best -> start model otherwise.

hyper: early_stop: true (default: patience 3) | false | {patience, min_rel_improvement, window, min_epochs}
"""
import json
import math
import os
import shutil

DEFAULTS = {"patience": 3, "min_rel_improvement": 0.0, "window": 3, "min_epochs": 0}
SAFETY_NEPOCH = 300          # epoch cap of every training the loop starts: the early stop ends it, not a short nepoch
MONITOR_BEST = "ckpt_monitor_best.pkl"
TARGET_KEY = "head_0_loss"   # multihead validation of head 0 (target = the deployed head)
HEADS_KEY = "sum_head_losses"  # every head, unweighted (used when the target validation set is tiny)
import re
HEAD_RE = re.compile(r"head_\d+_loss")


class EarlyStopped(Exception):
    pass


def config(value):
    """hyper['early_stop'] -> settings dict, or None when switched off."""
    if value is None or value is True:
        return dict(DEFAULTS)
    if value is False or str(value).lower() in ("false", "off", "none", "0", "no"):
        return None
    if isinstance(value, dict):
        if not value.get("enabled", True):
            return None
        c = dict(DEFAULTS)
        c.update({k: v for k, v in value.items() if k in DEFAULTS})
        return c
    return dict(DEFAULTS)


def should_stop(losses, window=3, min_rel_improvement=0.0, patience=3, min_epochs=0, reductions=()):
    """Reason string when training should stop after the last loss in `losses`, else None.
    reductions: indices (0-based) of the first epoch trained at each reduced learning rate."""
    L = [float(x) for x in losses]
    n = len(L)
    if n < max(int(min_epochs), 2):
        return None
    ib = min(range(n), key=L.__getitem__)
    ref = max([ib] + [int(r) - 1 for r in reductions if int(r) - 1 < n])
    if n - 1 - ref >= int(patience):
        why = f"since epoch {ib + 1} (valid loss {L[ib]:.6g})" if ref == ib else f"since the learning-rate reduction after epoch {ref + 1}"
        return f"no new low for {n - 1 - ref} epochs {why}"
    if float(min_rel_improvement) <= 0 or n < int(window) + 1:
        return None
    ref, cur = min(L[:-int(window)]), min(L[-int(window):])
    rel = (ref - cur) / abs(ref) if ref else 0.0
    if rel < float(min_rel_improvement):
        return f"last {window} epochs improved the valid loss by {100 * rel:.3f} % (< {100 * float(min_rel_improvement):.3g} %)"
    return None


class Monitor:
    """Attach to a trainer before trainer.train(); see the module docstring."""

    def __init__(self, trainer, cfg, log=lambda m: print(m, flush=True), metric=None):
        """metric: None = head_0_loss when the trainer validates per head, else the total loss;
        HEADS_KEY = unweighted sum of every head's validation loss (fewer than 3 target validation frames: the replay
        head's data then takes part in choosing the checkpoint, ops_final 6-2)."""
        self.cfg, self.log, self.tr, self.want = cfg, log, trainer, metric
        self.losses, self.lrs, self.reductions, self.reason = [], [], [], None
        self.total, self.metric, self.initial, self._init = [], None, None, None
        self.best_epoch, self.best_loss, self.best_path, self._pending = None, None, None, False
        per_head = hasattr(trainer, "validate_per_head")          # MultiheadTrainer validates outside train_one_epoch
        self.per_head = per_head
        toe = trainer.train_one_epoch

        def train_one_epoch(*a, **k):
            mode = k.get("mode", a[0] if a else "train")
            if mode == "test" and not self.losses:                 # initial test = the starting model
                out = toe(*a, **k)
                self._init = self._value(out)
                self._init_nh = getattr(self, "_last_nh", None)
                return out
            if mode == "train" and self.losses:
                self.save_best()                                    # the trainer has written last epoch's checkpoint by now
                # decided here, after the trainer's scheduler step of the last epoch: a learning-rate reduction made at
                # the plateau is seen before the patience runs out
                lr = self._lr()
                if lr is not None and self.lrs and self.lrs[-1] is not None and lr < self.lrs[-1] * (1 - 1e-9):
                    ib = min(range(len(self.losses)), key=self.losses.__getitem__)
                    # a reduction counts (restarts the patience) only after a new low: one reduction gets `patience` epochs,
                    # further reductions inside that window do not extend it (scheduler patience 1 lowers every 2 epochs)
                    if not self.reductions or ib >= self.reductions[-1]:
                        self.reductions.append(len(self.losses))
                if self.reason is None:
                    self.reason = should_stop(self.losses, reductions=self.reductions, **self.cfg)
                if self.reason:
                    raise EarlyStopped(self.reason)
            out = toe(*a, **k)
            if mode == "valid" and not per_head:
                self._record(out)
            return out
        trainer.train_one_epoch = train_one_epoch
        if per_head:
            vph = trainer.validate_per_head

            def validate_per_head(*a, **k):
                out = vph(*a, **k)
                self._record(out)
                return out
            trainer.validate_per_head = validate_per_head

    def _lr(self):
        try:
            return float(self.tr.optimizer.param_groups[0]["lr"])
        except Exception:
            return None

    def _value(self, out):
        """(target head loss or None, total loss or None) of a validation result."""
        def num(k):
            try:
                v = float(out[k])
                return v if math.isfinite(v) else None
            except Exception:
                return None
        if self.want == HEADS_KEY and self.per_head:
            hs = [num(k) for k in out if HEAD_RE.fullmatch(str(k))] if hasattr(out, "keys") else []
            self._last_nh = len(hs)
            return (sum(hs) if hs and None not in hs else None), num("loss")
        return (num(TARGET_KEY) if self.per_head else None), num("loss")

    def _record(self, out):
        tgt, tot = self._value(out)
        if self.metric is None:                                    # fixed at the first validation
            self.metric = (HEADS_KEY if self.want == HEADS_KEY else TARGET_KEY) if tgt is not None else "loss"
            if self._init is not None:
                self.initial = self._init[1] if self.metric == "loss" else self._init[0]
                if self.metric == HEADS_KEY and getattr(self, "_init_nh", None) != getattr(self, "_last_nh", None):
                    self.initial = None                             # the initial test reported other heads: not comparable
        v = tot if self.metric == "loss" else tgt
        if v is None:
            return
        if (self.best_loss is None or v < self.best_loss) and (self.initial is None or v < self.initial):
            self.best_epoch, self.best_loss, self._pending = len(self.losses) + 1, v, True
        self.losses.append(v)
        self.total.append(tot)
        self.lrs.append(self._lr())                                 # the learning rate this epoch was trained with

    def save_best(self):
        """Copy the checkpoint the trainer wrote for the monitor's best epoch (its latest one) to ckpt_monitor_best.pkl."""
        if not self._pending:
            return
        self._pending = False
        src = getattr(self.tr, "_latest_ckpt_path", None)
        if not src or not os.path.exists(src):
            return
        dst = os.path.join(os.path.dirname(src), MONITOR_BEST)
        tmp = dst + f".tmp{os.getpid()}"
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        self.best_path = dst
        self.log(f"  monitor best: epoch {self.best_epoch} ({self.metric} {self.best_loss:.6g}) -> {dst}")

    def summary(self, nepoch, stopped):
        return dict(enabled=True, stopped=bool(stopped), epochs_run=len(self.losses), nepoch=int(nepoch),
                    reason=self.reason if stopped else None, valid_loss=self.losses, lr=self.lrs,
                    lr_reduced_at_epoch=[r + 1 for r in self.reductions], settings=self.cfg,
                    metric=self.metric, total_valid_loss=self.total, initial_loss=self.initial,
                    best_epoch=self.best_epoch, best_loss=self.best_loss, monitor_best=self.best_path)


def _flush_base_checkpoint(tr):
    """BaseTrainer saves its best checkpoint only every `nsave` epochs: write a pending one now (same code as its loop)."""
    import torch
    if getattr(tr, "l_ckpt_saved", True) or not hasattr(tr, "ckpt"):
        return
    dev = getattr(tr, "device", "cpu")
    mean = lambda v: torch.stack(v).mean() if len(v) > 0 else torch.tensor(0.0, device=dev)
    tr.ckpt["train_scale_shift"] = {k: mean(v) for k, v in tr.ckpt["train_scale_shift"].items()}
    tr.ckpt["valid_scale_shift"] = {k: mean(v) for k, v in tr.ckpt["valid_scale_shift"].items()}
    tr.ckpt["valid_scale_shift_origin"] = torch.tensor(tr.ckpt["valid_scale_shift_origin"]).mean()
    torch.save(tr.ckpt, tr.json_data["NN"]["fname_pkl"])
    tr.l_ckpt_saved = True


def train(tr, value, tag="train", out="early_stop.json", metric=None):
    """tr.train() with early stopping (value = hyper['early_stop']). Writes `out` with the loss history."""
    cfg = config(value)
    nepoch = tr.json_data["NN"]["nepoch"]
    if cfg is None:
        tr.train()
        res = dict(enabled=False)
    else:
        mon = Monitor(tr, cfg, metric=metric)
        stopped = False
        try:
            tr.train()
        except EarlyStopped:
            stopped = True
            if not hasattr(tr, "validate_per_head"):
                _flush_base_checkpoint(tr)
        mon.save_best()                                             # the best was the last epoch trained
        res = mon.summary(nepoch, stopped)
        print(f"[{tag}] early stop after epoch {res['epochs_run']}/{nepoch}: {mon.reason}" if stopped
              else f"[{tag}] early stop not triggered ({res['epochs_run']}/{nepoch} epochs)", flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return res
