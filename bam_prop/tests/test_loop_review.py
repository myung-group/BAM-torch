"""Closed-loop review checks (selection masks, checkpoints, base guard, verdicts, labelling resources)."""

import json, os, tarfile
from pathlib import Path
import numpy as np
import pytest, yaml
from ase.build import bulk
from bamprop.loop import steps as ST
from bamprop.loop import train_run as TR

CFG = "system: aluminum\nname: {name}\nmodel: al_test\nstructure: {{type: fcc}}\n"


def test_select_scores_keep_the_same_mask_as_the_candidates(monkeypatch):
    a = bulk("Al", "fcc", a=4.05, cubic=True) * (2, 2, 2)
    b = a.copy(); b.rattle(0.1, seed=1)
    c = a.copy(); c.rattle(0.1, seed=2)
    pool = [a, b, c]
    monkeypatch.setattr(ST, "labelled_frames", lambda ctx: [a.copy()])          # frame 0 was labelled in an earlier round
    logs = []
    ctx = type("C", (), {"log": staticmethod(logs.append)})()
    uq = {"frames": [{"sigma_rms": 0.1}, {"sigma_rms": 9.0}, {"sigma_rms": 5.0}]}
    cand, scores, n_dup, _ = ST.candidates(ctx, pool, {"max_atoms_dft": 450, "min_dist_labelled_A": 0.02}, uq)
    assert n_dup == 1 and len(cand) == len(scores) == 2
    assert list(scores) == [9.0, 5.0] and cand[0] is b and cand[1] is c


def test_retry_sets_the_previous_attempts_checkpoints_aside(tmp_path):
    ck = tmp_path / "checkpoints"; ck.mkdir()
    (ck / "ckpt_best_epoch_04.pkl").write_text("old best"); (ck / "ckpt_latest_epoch_09.pkl").write_text("old latest")
    (tmp_path / TR.CHOICE_FILE).write_text("{}")
    dst = TR.set_aside_old_checkpoints(str(tmp_path))
    assert dst and sorted(os.listdir(dst)) == ["ckpt_best_epoch_04.pkl", "ckpt_latest_epoch_09.pkl"]
    assert TR.choose_checkpoint(str(tmp_path)) == (None, None) and not (tmp_path / TR.CHOICE_FILE).exists()


def test_checkpoints_sort_by_epoch_number(tmp_path):
    ck = tmp_path / "checkpoints"; ck.mkdir()
    for e in (99, 100):
        (ck / f"ckpt_best_epoch_{e}.pkl").write_text(str(e))
    p, src = TR.choose_checkpoint(str(tmp_path))
    assert src == "trainer_best" and p.endswith("epoch_100.pkl")


def _steps_ctx(tmp_path, loop=None, targets=None):
    from test_loop import _decide
    from bamprop.loop.steps import loop_steps
    from bamprop.systems.aluminum import AluminumSystem
    ctx, d = _decide(tmp_path, {"elastic_0K": {"vs_reference": {"C12": {"calc": 60.0, "ref": 62.0, "err_pct": -3.2}}}}, targets or {"C12": 10}, loop=loop)
    return ctx, {s.name: s for s in loop_steps(AluminumSystem(ctx.cfg, ctx.model), ctx.cfg)}


def test_base_guard_keeps_the_starting_model(tmp_path):
    ctx, S = _steps_ctx(tmp_path / "a")
    d = ctx.workdir / "loop" / "05_finetune"; d.mkdir(parents=True)
    (d / "finetune.log").write_text("FINETUNE_COMPLETE\n"); (d / "evaluate.log").write_text("EVAL_COMPLETE\n")
    (d / "checkpoint_choice.json").write_text(json.dumps({"source": "monitor_best", "best_epoch": 30}))
    ev = {"sets": {"new_labels": {"old": {"force_mae_eV_A": 0.449}, "new": {"force_mae_eV_A": 0.146}},
                   "base_valid": {"old": {"force_mae_eV_A": 0.044}, "new": {"force_mae_eV_A": 0.093}}}}
    (d / "ft_eval.json").write_text(json.dumps(ev))
    g = S["finetune"].verify(ctx)
    bad = [c for c in g["checks"] if c["name"] == "base-not-degraded"][0]
    assert not g["pass"] and not bad["ok"] and bad["level"] == "fail" and "NOT deployed" in bad["detail"]
    ctx.cfg["loop"]["finetune"]["base_guard"] = False
    ctx.cfg["loop"]["finetune"]["require_improvement"] = False
    g = S["finetune"].verify(ctx)
    assert g["pass"] and [c for c in g["checks"] if c["name"] == "base-not-degraded"][0]["level"] == "warn"


def test_tiny_target_validation_set_chooses_by_every_head():
    from bamprop.loop import early_stop as ES

    class T:
        json_data = {"NN": {"nepoch": 6}}
        _latest_ckpt_path = None

        def __init__(self):
            self.e = 0
            self.h0 = [0.40, 0.30, 0.20, 0.10, 0.05, 0.04]     # the 1-frame target head keeps "improving" (overfit)
            self.h1 = [1.00, 0.90, 1.50, 2.00, 2.50, 3.00]     # while the replay / base head gets worse after epoch 2

        def train_one_epoch(self, mode="train", **k):
            if mode == "train":
                self.e += 1
                return {"loss": 1.0}
            return {"loss": 9.9, "head_0_loss": 0.5, "head_1_loss": 1.2}

        def validate_per_head(self, epoch=0):
            i = self.e - 1
            return {"loss": 10 * self.h0[i] + self.h1[i], "head_0_loss": self.h0[i], "head_1_loss": self.h1[i]}

        def train(self):
            self.train_one_epoch(mode="test")
            for e in range(6):
                self.train_one_epoch(mode="train", epoch=e)
                self.validate_per_head(epoch=e)

    t = T(); m = ES.Monitor(t, dict(ES.DEFAULTS, patience=99), metric=ES.HEADS_KEY); t.train()
    assert m.metric == ES.HEADS_KEY and m.best_epoch == 2 and m.initial == 1.7
    t = T(); m = ES.Monitor(t, dict(ES.DEFAULTS, patience=99)); t.train()
    assert m.metric == ES.TARGET_KEY and m.best_epoch == 6


def test_verdict_warns_when_the_uncertainty_trigger_is_off(tmp_path):
    (tmp_path / "w" / "run" / "loop" / "01_uq").mkdir(parents=True)
    (tmp_path / "w" / "run" / "loop" / "01_uq" / "uq.json").write_text(json.dumps(
        {"uncertain_pct": 100.0, "n_frames": 6, "threshold_eV_A": 0.132, "sigma_rms_median": 0.2, "by_group": {}}))
    ctx, S = _steps_ctx(tmp_path / "w", loop={"triggers": ["accuracy", "novelty"]})
    d = json.loads((ctx.workdir / "loop" / "decision.json").read_text())
    assert d["verdict"] == "trusted_warn" and "uncertainty trigger OFF (100.0 %" in d["why"] and "below the limit" not in d["why"]
    from bamprop.report import VERDICT_TEXT
    assert VERDICT_TEXT["trusted_warn"][0] == "warn"


def test_unconverged_property_run_asks_for_a_longer_run(tmp_path, monkeypatch):
    from bamprop.systems.aluminum import AluminumSystem
    from bamprop.systems.polymer import PolymerSystem
    monkeypatch.setattr(AluminumSystem, "loop_unconverged", lambda self, ctx, res: "density still drifting", raising=False)
    from test_loop import _decide, _res
    ctx, d = _decide(tmp_path / "u", _res(38.7), {"C12": 10})
    assert d["verdict"] == "rerun_longer" and "run it longer" in d["why"] and ctx.status_of("pool") == "skipped"
    # polymer: -61 % density of a 5 ps run
    w = tmp_path / "p"; (w / "01_equil").mkdir(parents=True)
    (w / "01_equil" / "density.json").write_text(json.dumps({"converged": True, "half_means": [0.43, 0.44]}))
    P = object.__new__(PolymerSystem)
    ctx2 = type("C", (), {"workdir": w})()
    assert "-61 %" in P.loop_unconverged(ctx2, {"density": {"rho_gcc": 0.438, "rho_exp": 1.124, "err_pct": -61.0}})
    assert P.loop_unconverged(ctx2, {"density": {"rho_gcc": 1.10, "rho_exp": 1.124, "err_pct": -2.1}}) is None


def test_host_memory_is_checked_before_pyscf_labelling(monkeypatch):
    from bamprop.loop import dft as DFT
    from bamprop.loop.steps import host_memory_check, auto_approve_decision, LOOP_DEFAULTS
    prot = DFT.load_protocol("poly_wb97mv")
    assert abs(DFT.host_mem_gb(prot, 132) - 138) < 1 and DFT.host_mem_gb(prot, 264) > 1000
    assert LOOP_DEFAULTS["select"]["cluster"]["max_atoms"] == 140
    frames = [bulk("Al", "fcc", a=4.05, cubic=True) * (4, 4, 4)]                     # 256 atoms
    sel = {"n_selected": 1, "protocol": "poly_wb97mv", "cost": DFT.estimate_cost(frames, prot)}
    monkeypatch.setattr(DFT, "mem_available_gb", lambda: (55.0, 62.0))
    ctx = type("C", (), {"executor": type("E", (), {"kind": "local"})(), "site": {}})()
    ok, why = host_memory_check(ctx, sel)
    assert not ok and "NOT ENOUGH" in why and "55 GB free of 62 GB" in why
    ok, why2 = auto_approve_decision(dict(LOOP_DEFAULTS, approve="auto"), sel, True, "", ok, why)
    assert not ok and why2 == why
    small = {"n_selected": 3, "cost": DFT.estimate_cost([bulk("Al", "fcc", a=4.05, cubic=True)], prot)}
    assert host_memory_check(ctx, small)[0]
    ctx.executor.kind = "slurm"                                                    # remote nodes: only when the site says
    assert host_memory_check(ctx, sel) == (True, host_memory_check(ctx, sel)[1]) and "not checked" in host_memory_check(ctx, sel)[1]
    ctx.site = {"dft": {"pyscf": {"host_mem_gb": 2000}}}
    assert host_memory_check(ctx, sel)[0]


def test_teacher_str_lambda_auto_looks_at_the_replay_set_too(tmp_path):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from ase.build import molecule
    mol = molecule("H2O"); mol.calc = SinglePointCalculator(mol, energy=-1.0, forces=np.zeros((3, 3)))
    cry = bulk("Al", "fcc", a=4.05); cry.calc = SinglePointCalculator(cry, energy=-3.0, forces=np.zeros((1, 3)), stress=np.zeros(6))
    write(str(tmp_path / "t.traj"), [mol]); write(str(tmp_path / "r.traj"), [cry])
    assert not ST._has_stress(tmp_path / "t.traj") and ST._has_stress(tmp_path / "r.traj")
    src = Path(ST.__file__).read_text()
    assert "and not _has_stress(tt) and not replay_stress" in src
