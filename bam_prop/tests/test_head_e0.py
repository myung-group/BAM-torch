"""v1.4 (cluster benchmark 2026-10-27): fine-tuning an already multi-head teacher, and the checkpoint choice.
1. the replay head must start from ITS per-head E0 (per_head_enr_avg), not the top-level table (= target head);
2. the chosen checkpoint follows the recorded metric (deployed head), not the trainer's total-loss best."""
import json
from pathlib import Path
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from bamprop.loop import early_stop as ES
from bamprop.loop import train_run as TR
from bamprop.loop.multihead import head_e0s, e0_residual

UE = {1: 0, 6: 5, 8: 7}                                   # z-based (0-based) species table (H=0, C=5, O=7)
TGT = {0: -15.0, 5: -1000.0, 7: -2000.0}               # synthetic hybrid-DFT-like references (top-level = head 0)
REP = {0: -3.0, 5: -8.0, 7: -5.0}                         # synthetic PBE-like references (head 1)


def _teacher(names=("target", "replay")):
    return {"input.json": {"multihead": {"datasets": [{"name": n, "head_idx": i} for i, n in enumerate(names)]}},
            "uniq_element": UE, "enr_avg_per_element": dict(TGT),
            "per_head_enr_avg": {0: {"name": names[0], "enr_avg_per_element": dict(TGT)},
                                 1: {"name": names[1], "enr_avg_per_element": dict(REP)}}}


def _frames(e0, n=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        a = Atoms("CO2H2" if i % 2 else "C2O", positions=rng.random((5 if i % 2 else 3, 3)) * 3, cell=[20.0] * 3)
        e = sum(e0[UE[int(z)]] for z in a.numbers) + rng.normal(0, 0.2) * len(a)
        a.calc = SinglePointCalculator(a, energy=e, forces=np.zeros((len(a), 3)))
        out.append(a)
    return out


def test_replay_head_of_a_multihead_teacher_takes_its_own_e0():
    h = head_e0s(_teacher(), ["target", "replay"])
    assert h["replay"][0] == REP and h["replay"][1:] == (1, "replay")
    assert h["target"][0] == TGT and h["target"][1] == 0
    assert head_e0s(_teacher(("quinone", "mptrj")), ["target", "replay"])["replay"][0] == REP    # other names: by position
    single = {"input.json": {}, "enr_avg_per_element": dict(REP), "uniq_element": UE}
    assert head_e0s(single, ["target", "replay"]) == {}                                        # Al / student: top-level


def test_e0_check_stops_a_target_table_on_pbe_replay_energies(tmp_path):
    pbe = _frames(REP)
    assert e0_residual(pbe, REP, UE) < 0.5 and e0_residual(pbe, TGT, UE) > 500
    write(tmp_path / "replay.traj", pbe)
    inp = {"multihead": {"datasets": [{"name": "target", "use_foundation_e0s": False, "ntrain": "x"},
                                      {"name": "replay", "use_foundation_e0s": True, "ntrain": str(tmp_path / "replay.traj")}]}}
    ck, logs = _teacher(), []
    with pytest.raises(RuntimeError, match="reference energies"):
        TR._check_foundation_e0(inp, ck, {}, log=logs.append)                   # the old behaviour: top-level table
    rec = TR._check_foundation_e0(inp, ck, head_e0s(ck, ["target", "replay"]), log=logs.append)
    assert rec["replay"]["residual_eV_atom"] < 0.5 and rec["replay"]["top_level_residual_eV_atom"] > 500
    assert "per_head_enr_avg[1]" in rec["replay"]["source"]
    al = {"enr_avg_per_element": dict(REP), "uniq_element": UE}                # Al teacher: top-level is PBE
    assert TR._check_foundation_e0(inp, al, {}, log=logs.append)["replay"]["residual_eV_atom"] < 0.5


def test_zfix_shifts_every_heads_table():
    torch = pytest.importorskip("torch")
    from bamprop.loop.calc import write_zfix_checkpoint
    import tempfile, os
    ck = {"uniq_element": {z: z for z in range(119)}, "enr_avg_per_element": {1: -1.0, 6: -8.0},
          "per_head_enr_avg": {0: {"name": "target", "enr_avg_per_element": {1: -15.0, 6: -1000.0}},
                               1: {"name": "replay", "enr_avg_per_element": {1: -1.0, 6: -8.0}}}}
    d = tempfile.mkdtemp()
    torch.save(ck, os.path.join(d, "a.pkl"))
    write_zfix_checkpoint(os.path.join(d, "a.pkl"), os.path.join(d, "b.pkl"))
    b = torch.load(os.path.join(d, "b.pkl"), weights_only=False)
    assert b["per_head_enr_avg"][1]["enr_avg_per_element"] == {0: -1.0, 5: -8.0}
    assert b["per_head_enr_avg"][0]["name"] == "target" and b["enr_avg_per_element"] == {0: -1.0, 5: -8.0}


def test_per_head_loader_gives_each_head_its_table(tmp_path):
    """Real bam_torch get_dataloader_multihead (CPU): the replay graphs are built with the replay table."""
    pytest.importorskip("torch_geometric")
    MT = pytest.importorskip("bam_torch.training.multihead_trainer")
    tgt, rep = _frames(TGT, seed=1), _frames(REP, seed=2)
    for n, fr in (("t", tgt), ("r", rep)):
        write(tmp_path / f"{n}_train.traj", fr[:4]); write(tmp_path / f"{n}_valid.traj", fr[4:])
    cfg = [{"name": "target", "head_idx": 0, "ntrain": str(tmp_path / "t_train.traj"), "nvalid": str(tmp_path / "t_valid.traj"),
            "use_foundation_e0s": False, "loss_weight": 1.0},
           {"name": "replay", "head_idx": 1, "ntrain": str(tmp_path / "r_train.traj"), "nvalid": str(tmp_path / "r_valid.traj"),
            "use_foundation_e0s": True, "loss_weight": 0.5}]
    full_ue = {z: z - 1 for z in range(1, 119)}
    seen = []
    orig = MT.get_dataloader_multihead

    def spy(ds, *a, **k):
        seen.append((ds[0]["name"], a[4]))
        return orig(ds, *a, **k)
    wrapped = TR._per_head_dataloader(spy, {"replay": REP})
    tl, vl, pt, pv, ue, e0, ph = wrapped(cfg, 5.0, 2, True, None, dict(TGT), full_ue, 0, 1, smoke_config={})
    assert seen == [("target", TGT), ("replay", REP)]
    assert e0[5] != REP[5] and ph[1]["enr_avg_per_element"] == REP and ph[1]["name"] == "replay"
    assert sorted(pt) == [0, 1] and len(pt[1].dataset) == 4 and len(pv[0].dataset) == 2
    assert {int(g.head) for g in pt[1].dataset} == {1} and {int(g.head) for g in pt[0].dataset} == {0}
    assert len(tl.dataset) == 8 and len(vl.dataset) == 4
    assert all(float(g.weight) == 0.5 for g in pt[1].dataset)


# ---------------------------------------------------------------- 2: the choice follows the recorded metric
def test_trainer_total_best_is_not_deployed_when_the_target_head_is_monitored(tmp_path, monkeypatch):
    from test_ckpt_choice import _MHCk
    monkeypatch.chdir(tmp_path)
    # target head lowest at epoch 2, the total (replay-dominated) beats the initial test later (epoch 5)
    target = [0.45, 0.30, 0.35, 0.40, 0.42, 0.44, 0.46]
    total = [10.0, 9.95, 9.9, 9.8, 9.7, 9.6, 9.5]
    tr = _MHCk(target + [0.5] * 23, total + [9.4] * 23, init=(0.5, 9.85))
    res = ES.train(tr, True, "t")
    assert res["metric"] == "head_0_loss" and res["best_epoch"] == 2
    assert list(Path("checkpoints").glob("ckpt_best_*"))                      # the trainer did write a total-loss best
    c = TR.record_checkpoint_choice(".", None, res)
    assert c["source"] == "monitor_best" and c["metric"] == "head_0_loss" and c["best_epoch"] == 2
    assert Path(c["path"]).read_text() == "epoch 2" and TR.best_checkpoint(".").endswith(ES.MONITOR_BEST)
    rec = json.load(open(TR.CHOICE_FILE))
    assert rec["trainer_best_epoch_total_loss"] >= 4 and rec["source"] == "monitor_best"


def test_deployed_head_never_improved_keeps_the_start_model_even_with_a_total_best(tmp_path, monkeypatch):
    from test_ckpt_choice import _MHCk
    monkeypatch.chdir(tmp_path)
    tr = _MHCk([0.6, 0.7, 0.8, 0.9] + [1.0] * 26, [9.0] * 30, init=(0.5, 9.85))   # total best, target head worse
    res = ES.train(tr, True, "t")
    (tmp_path / "start.pkl").write_text("start")
    c = TR.record_checkpoint_choice(".", str(tmp_path / "start.pkl"), res)
    assert c["source"] == "start_model" and Path(c["path"]).read_text() == "start"


def test_total_loss_runs_keep_the_trainer_best(tmp_path):
    ck = tmp_path / "checkpoints"; ck.mkdir()
    (ck / ES.MONITOR_BEST).write_text("m"); (ck / "ckpt_best_epoch_05.pkl").write_text("b")
    rec = TR.record_checkpoint_choice(str(tmp_path), None, {"metric": "loss"})
    assert rec["source"] == "trainer_best" and rec["metric"] == "loss" and rec["best_epoch"] == 5
    assert TR.choose_checkpoint(str(tmp_path), deployed_head=True)[1] == "monitor_best"


def test_cmd_finetune_of_a_multihead_teacher_swaps_the_replay_e0(tmp_path, monkeypatch):
    """cmd_finetune glue (fakes as in test_ft_settings): the trainer is built while the per-head loader is in place,
    the original loader is back afterwards, and head_e0.json records the replay head's table."""
    import sys, types, copy, os
    import torch
    import ase.io
    from test_ft_settings import AL
    monkeypatch.chdir(tmp_path)
    teacher = _teacher()
    teacher["input.json"] = dict(copy.deepcopy(AL), multihead=teacher["input.json"]["multihead"])
    teacher["params"] = {}
    monkeypatch.setattr(torch, "load", lambda p, **k: copy.deepcopy(teacher))
    pbe = _frames(REP)
    monkeypatch.setattr(ase.io, "read", lambda *a, **k: pbe)
    monkeypatch.setattr(TR, "_ckpt_input", lambda p: copy.deepcopy(AL))
    seen = {}
    MT = types.ModuleType("bam_torch.training.multihead_trainer")
    orig = MT.get_dataloader_multihead = lambda *a, **k: None

    class FakeMH:
        def __init__(self, inp, rank=0, world_size=1):
            self.json_data, self.epochs = inp, 0
            seen["loader"] = sys.modules["bam_torch.training.multihead_trainer"].get_dataloader_multihead
        def train_one_epoch(self, mode="train", **k):
            self.epochs += mode == "train"
            return {"loss": 1.0}
        def validate_per_head(self, epoch=0):
            return {"loss": 1.0, "head_0_loss": [0.5, 0.4, 0.45, 0.5, 0.6][min(self.epochs - 1, 4)]}
        def train(self):
            os.makedirs("checkpoints", exist_ok=True)
            for e in range(self.json_data["NN"]["nepoch"]):
                self.train_one_epoch(mode="train")
                self.validate_per_head()
    tmod = types.ModuleType("bam_torch.training"); tmod.TRAINER_REGISTRY = {"mh": FakeMH}; tmod.multihead_trainer = MT
    bmod = types.ModuleType("bam_torch"); bmod.training = tmod
    monkeypatch.setitem(sys.modules, "bam_torch", bmod)
    monkeypatch.setitem(sys.modules, "bam_torch.training", tmod)
    monkeypatch.setitem(sys.modules, "bam_torch.training.multihead_trainer", MT)
    spec = dict(arch_from="t.pkl", foundation_model="t.pkl", target=dict(train="t.traj", valid="v.traj"),
                replay=dict(train="r.traj", valid="rv.traj"), hyper={}, auto={})
    TR.cmd_finetune(spec)
    assert seen["loader"] is not orig and MT.get_dataloader_multihead is orig
    rec = json.load(open("head_e0.json"))
    assert rec["per_head_from_start_model"] == {"replay": {"old_head": 1, "name": "replay"}}
    assert rec["replay"]["residual_eV_atom"] < 0.5
