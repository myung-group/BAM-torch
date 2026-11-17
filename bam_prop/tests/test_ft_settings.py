"""Loop fine-tuning settings come from the research input.json (user decision 2026-10-13)."""
import copy
from bamprop.loop import ft_settings as FS
from bamprop.loop import train_run as TR

AL = {"NN": {"learning_rate": 2e-4, "optimizer": "AdamW", "weight_decay": 0.0, "ema_decay": 0.999, "grad_clip": 1.0, "nepoch": 77,
             "enr_lambda": 10.0, "frc_lambda": 1.0, "str_lambda": 10.0, "energy_grad_loss": True, "energy_grad_mult": 10,
             "loss_config": {"huber_delta": 0.01}, "fname_pkl": "/lab/path.pkl"},
      "scheduler": {"scheduler": "ReduceLROnPlateau", "lr_gamma": 0.1, "decay_factor": 0.9, "max_steps": 30, "warmup_steps": 10,
                    "warmup_factor": 0.2, "patience": 20, "threshold": 1e-10, "lr_init": 2e-4},
      "nbatch": 8, "trainer": "mh",
      "multihead": {"enabled": True, "datasets": [{"name": "target", "head_idx": 0, "loss_weight": 7.0},
                                                  {"name": "replay", "head_idx": 1, "loss_weight": 1.0}]}}
POLY = {"NN": {"learning_rate": 0.01, "nepoch": 100}, "scheduler": {"scheduler": "ReduceLROnPlateau", "patience": 2}, "nbatch": 8, "trainer": "mp"}


def test_research_input_is_inherited():
    s = FS.resolve(AL, research_from="al.pkl")
    h = s["hyper"]
    assert s["research_used"] and h["learning_rate"] == 2e-4 and h["target_weight"] == 7.0 and h["ema_decay"] == 0.999
    assert s["sources"]["learning_rate"] == "research" and s["sources"]["target_weight"] == "research"
    assert s["scheduler"]["patience"] == 1 and s["scheduler"]["lr_init"] == 2e-4
    assert s["nepoch"] == 300 and s["sources"]["nepoch"] == "safety" and s["early_stop"] == {"patience": 3, "min_rel_improvement": 0.0}
    assert "research settings" in FS.summary_line(s)


def test_explicit_values_win_and_auto_stress():
    s = FS.resolve(AL, {"target_weight": 2, "ema_decay": 0.99, "patience": 8, "nepoch": 1}, {"str_lambda": 0.0}, research_from="al.pkl")
    h, src = s["hyper"], s["sources"]
    assert h["target_weight"] == 2 and h["ema_decay"] == 0.99 and s["scheduler"]["patience"] == 8 and s["nepoch"] == 1
    assert src["target_weight"] == src["scheduler.patience"] == src["nepoch"] == "override" and src["learning_rate"] == "research"
    assert h["str_lambda"] == 0.0 and src["str_lambda"] == "auto"
    assert FS.resolve(AL, {"str_lambda": 5.0}, {"str_lambda": 0.0})["hyper"]["str_lambda"] == 5.0          # explicit beats auto


def test_research_input_without_multihead_falls_back_to_common_values():
    s = FS.resolve(POLY, research_from="poly.pkl")
    assert not s["research_used"] and s["hyper"]["learning_rate"] == 1e-4 and s["hyper"]["target_weight"] == 10.0
    assert s["scheduler"]["patience"] == 1 and set(s["sources"][k] for k in FS.RESEARCH_DEFAULTS) == {"default"}
    assert "common research defaults" in FS.summary_line(s)
    assert not FS.resolve(None)["research_used"]


def test_build_finetune_input_uses_the_research_settings(monkeypatch):
    arch = {"NN": {"learning_rate": 0.5}, "nbatch": 2, "cutoff": 5.0}
    monkeypatch.setattr(TR, "_ckpt_input", lambda p: copy.deepcopy(AL if p == "teacher.pkl" else arch))
    spec = dict(arch_from="student.pkl", research_from="teacher.pkl", foundation_model="student.pkl", hyper={"target_weight": 2},
                auto={"str_lambda": 0.0}, target=dict(train="t.traj", valid="v.traj"), replay=dict(train="r.traj", valid="rv.traj"))
    inp = TR.build_finetune_input(spec)
    nn = inp["NN"]
    assert nn["learning_rate"] == 2e-4 and nn["nepoch"] == 300 and nn["str_lambda"] == 0.0 and inp["nbatch"] == 8 and inp["cutoff"] == 5.0
    assert [d["loss_weight"] for d in inp["multihead"]["datasets"]] == [2.0, 1.0] and inp["scheduler"]["patience"] == 1
    # an old spec without research_from: the research input of arch_from (backward compatible keys)
    spec2 = dict(spec); spec2.pop("research_from"); spec2["arch_from"] = "teacher.pkl"
    assert TR.build_finetune_input(spec2)["NN"]["learning_rate"] == 2e-4


def test_cmd_finetune_runs_end_to_end_from_a_single_head_model(tmp_path, monkeypatch):
    """Regression (2026-10-13): the exact-weights reload reused the settings variable and the early-stop call failed with
    KeyError 'early_stop' for every fine-tuning that starts from a single-head model (the default student path).
    The pieces had tests, cmd_finetune itself never ran in a test (it needs torch + bam_torch + a GPU), so a name clash
    between two blocks of the same function went unnoticed. Here every external piece is faked and the whole path runs."""
    import sys, types, json, os
    import numpy as np
    import torch
    import ase.io
    from bamprop.loop import multihead as MH
    monkeypatch.chdir(tmp_path)
    w = {"readouts.0.w": np.zeros((2, 2)), "body.w": np.zeros(3)}
    monkeypatch.setattr(torch, "load", lambda p, **k: {"params": dict(w), "input.json": copy.deepcopy(AL)})
    monkeypatch.setattr(MH, "is_multihead", lambda ck: False)
    monkeypatch.setattr(MH, "convert_to_multihead", lambda src, out: out)
    monkeypatch.setattr(MH, "check_conversion", lambda *a, **k: (0.0, 0.0))
    monkeypatch.setattr(ase.io, "read", lambda *a, **k: [])
    monkeypatch.setattr(TR, "_ckpt_input", lambda p: copy.deepcopy(AL))
    seen = {}

    class Model:
        def state_dict(self): return dict(w)
        def named_parameters(self): return list(w.items())
        def load_state_dict(self, d, strict=True): seen["loaded"] = sorted(d)

    class FakeMH:
        def __init__(self, inp, rank=0, world_size=1):
            self.json_data, self.model, self.ema, self.epochs = inp, Model(), None, 0
            seen["inp"] = inp
        def configure_exponential_moving_average(self): return "ema"
        def train_one_epoch(self, mode="train", data_loader=None, epoch=0):
            if mode == "train":
                self.epochs += 1
            return {"loss": 1.0}
        def validate_per_head(self, epoch=0):
            return {"loss": [1.0, 0.5, 0.6, 0.7, 0.8][min(self.epochs - 1, 4)]}
        def train(self):
            os.makedirs("checkpoints", exist_ok=True)
            open("checkpoints/ckpt_latest_epoch_01.pkl", "w").close()
            for e in range(self.json_data["NN"]["nepoch"]):
                self.train_one_epoch(mode="train", epoch=e)
                self.validate_per_head(epoch=e)
    mod = types.ModuleType("bam_torch.training"); mod.TRAINER_REGISTRY = {"mh": FakeMH}
    monkeypatch.setitem(sys.modules, "bam_torch", types.ModuleType("bam_torch"))
    monkeypatch.setitem(sys.modules, "bam_torch.training", mod)
    (tmp_path / "spec_finetune.json").write_text("{}")
    spec = dict(arch_from="student.pkl", research_from="teacher.pkl", foundation_model="student.pkl",
                target=dict(train="t.traj", valid="v.traj"), replay=dict(train="r.traj", valid="rv.traj"), hyper={}, auto={"str_lambda": 0.0})
    assert TR.cmd_finetune(spec) == 0
    es = json.load(open("early_stop.json"))
    assert es["stopped"] and es["epochs_run"] == 5 and seen["loaded"] == sorted(w)          # stopped 3 epochs after the low
    assert seen["inp"]["NN"]["nepoch"] == 300 and seen["inp"]["NN"]["str_lambda"] == 0.0
    assert json.load(open("spec_finetune.json"))["settings"]["research_used"] and os.path.exists("finetune_settings.json")


def test_loop_scheduler_exception():
    s = FS.resolve(AL, research_from="al.pkl")
    assert s["scheduler"]["patience"] == 1 and s["sources"]["scheduler.patience"] == "loop"
    assert abs(s["scheduler"]["min_lr"] - 2e-7) < 1e-15 and s["scheduler"]["decay_factor"] == 0.9     # research decay kept
    assert FS.resolve(AL, {"patience": 5})["scheduler"]["patience"] == 5                              # explicit still wins
    assert "plateau 2 epochs" in FS.summary_line(s)
