"""v1.1 (2026-10-13): checkpoint choice after a fine-tuning and the minimum validation set of a round."""
import json, os
from pathlib import Path
import yaml
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from bamprop.loop import early_stop as ES
from bamprop.loop import train_run as TR


class _MHCk:
    """MultiheadTrainer-like: per-head validation (total + head_0_loss), latest checkpoint every epoch (the previous one
    removed), 'best' only when the TOTAL loss beats the initial test."""
    def __init__(self, target, total, init=(0.5, 9.9), nepoch=30):
        self.target, self.total, self.init = list(target), list(total), init
        self.json_data = {"NN": {"nepoch": nepoch}}
        self.epochs, self._latest_ckpt_path = 0, None

    def train_one_epoch(self, mode="train", data_loader=None, epoch=0):
        if mode == "train":
            self.epochs += 1
            return {"loss": 1.0}
        return {"loss": self.init[1], "head_0_loss": self.init[0]}       # initial test (mixed loader)

    def validate_per_head(self, epoch=0):
        i = self.epochs - 1
        return {"loss": self.total[i], "head_0_loss": self.target[i]}

    def train(self):
        os.makedirs("checkpoints", exist_ok=True)
        best = self.train_one_epoch(mode="test")["loss"]
        for e in range(self.json_data["NN"]["nepoch"]):
            self.train_one_epoch(mode="train", epoch=e)
            v = self.validate_per_head(epoch=e)["loss"]
            if v < best:
                best = v
                for f in Path("checkpoints").glob("ckpt_best_*"):
                    f.unlink()
                Path(f"checkpoints/ckpt_best_epoch_{e + 1:02d}.pkl").write_text(f"best {e + 1}")
            if self._latest_ckpt_path:
                os.remove(self._latest_ckpt_path)
            self._latest_ckpt_path = f"checkpoints/ckpt_latest_epoch_{e + 1:02d}.pkl"
            Path(self._latest_ckpt_path).write_text(f"epoch {e + 1}")


def test_monitor_follows_the_target_head_and_keeps_its_best_epoch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # quinone refit: the target head is lowest at epoch 3 and then overfits, the total (replay-dominated) creeps down
    target = [0.45, 0.40, 0.37, 0.38, 0.39, 0.40, 0.41, 0.42]
    total = [10.0 - 1e-8 * i for i in range(30)]                    # never beats the initial test 9.9 -> no trainer best
    tr = _MHCk(target + [0.5] * 22, total)
    res = ES.train(tr, True, "t")
    assert res["metric"] == "head_0_loss" and res["stopped"] and res["epochs_run"] == 6     # 3 epochs after the low
    assert res["best_epoch"] == 3 and Path("checkpoints/ckpt_monitor_best.pkl").read_text() == "epoch 3"
    assert res["initial_loss"] == 0.5 and len(res["total_valid_loss"]) == 6
    assert not list(Path("checkpoints").glob("ckpt_best_*"))
    c = TR.record_checkpoint_choice(".", str(tmp_path / "start.pkl"), res)
    assert c["source"] == "monitor_best" and c["best_epoch"] == 3 and c["path"].endswith("ckpt_monitor_best.pkl")
    assert TR.best_checkpoint(".").endswith("ckpt_monitor_best.pkl")
    assert json.load(open("checkpoint_choice.json"))["source"] == "monitor_best"


def test_best_of_the_last_epoch_is_saved_too(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tr = _MHCk([0.4, 0.3, 0.2], [10.0] * 3, nepoch=3)
    res = ES.train(tr, True, "t")
    assert not res["stopped"] and res["best_epoch"] == 3 and Path("checkpoints/ckpt_monitor_best.pkl").read_text() == "epoch 3"


def test_no_improvement_keeps_the_starting_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tr = _MHCk([0.6, 0.55, 0.7, 0.8, 0.9] + [1.0] * 25, [10.0] * 30)     # never below the initial 0.5
    res = ES.train(tr, True, "t")
    assert res["best_epoch"] is None and not Path("checkpoints/ckpt_monitor_best.pkl").exists()
    (tmp_path / "start.pkl").write_text("start")
    c = TR.record_checkpoint_choice(".", str(tmp_path / "start.pkl"), res)
    assert c["source"] == "start_model" and Path(c["path"]).read_text() == "start"
    assert TR.best_checkpoint(".").endswith(TR.START_MODEL)


def test_choice_order_trainer_best_first(tmp_path):
    ck = tmp_path / "checkpoints"; ck.mkdir()
    (ck / "ckpt_latest_epoch_08.pkl").write_text("x")
    assert TR.choose_checkpoint(str(tmp_path)) == (str(ck / "ckpt_latest_epoch_08.pkl"), "latest")     # runs before v1.1
    assert TR.choose_checkpoint(str(tmp_path), allow_latest=False) == (None, None)
    (ck / TR.START_MODEL).write_text("x")
    assert TR.choose_checkpoint(str(tmp_path))[1] == "start_model"
    (ck / ES.MONITOR_BEST).write_text("x")
    assert TR.choose_checkpoint(str(tmp_path))[1] == "monitor_best"
    (ck / "ckpt_best_epoch_05.pkl").write_text("x")
    assert TR.choose_checkpoint(str(tmp_path)) == (str(ck / "ckpt_best_epoch_05.pkl"), "trainer_best")
    rec = TR.record_checkpoint_choice(str(tmp_path), None, {})
    assert rec["best_epoch"] == 5 and TR.best_checkpoint(str(tmp_path)) == str(ck / "ckpt_best_epoch_05.pkl")


def test_single_head_trainer_monitors_the_total():
    class T:
        def train_one_epoch(self, mode="train", **k):
            return {"loss": 1.0}
    m = ES.Monitor(T(), ES.config(True))
    m._record({"loss": 0.3, "head_0_loss": 0.1})
    assert m.metric == "loss" and m.losses == [0.3]


# ------------------------------------------------------------------ minimum validation set
def test_valid_count():
    from bamprop.loop.steps import valid_count
    assert [valid_count(n) for n in (0, 1, 2, 3, 4, 5, 10, 30, 40, 100)] == [0, 0, 1, 1, 2, 3, 3, 3, 4, 10]


def _frames(n, seed=0):
    out = []
    for i in range(n):
        a = bulk("Al", "fcc", a=4.05, cubic=True)
        a.rattle(0.01, seed=seed + i)
        a.calc = SinglePointCalculator(a, energy=-3.7 * len(a) + 0.001 * i, forces=a.positions * 0, stress=[0.0] * 6)
        out.append(a)
    return out


def _merge_ctx(tmp_path, parent, n_base_train, n_base_valid):
    from bamprop.config import load_config
    from bamprop.registry import get_model
    from bamprop.workflow import Context
    from bamprop.executor import make_executor
    (tmp_path / "site.yaml").write_text(yaml.safe_dump({"python": "python3", "slurm": {"partition": "p"}}))
    write(tmp_path / "bt.traj", _frames(n_base_train, 100)); write(tmp_path / "bv.traj", _frames(n_base_valid, 200))
    kid = {"system": "aluminum", "path": "/fake/kid.pt", "pkl": "/fake/kid.pkl", "backend": "mliap", "species": ["Al"], "student": True,
           "teacher": "al_t", "dft_protocol": "al_pbe", "train": {"target": {"train": str(tmp_path / "bt.traj"), "valid": str(tmp_path / "bv.traj")}}}
    if parent:
        kid["parent"] = "al_t"
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {
        "al_t": {"system": "aluminum", "path": "/fake/t.pt", "pkl": "/fake/t.pkl", "backend": "mliap", "species": ["Al"], "dft_protocol": "al_pbe"},
        "al_kid": kid}}))
    c = tmp_path / "c.yaml"
    c.write_text(yaml.safe_dump({"system": "aluminum", "name": "m", "model": "al_kid", "site": str(tmp_path / "site.yaml"),
                                 "models_file": str(tmp_path / "models.yaml"), "structure": {"type": "fcc"}, "targets": {"C12": 10},
                                 "loop": {"enabled": True, "iteration": 1}}))
    cfg = load_config(c)
    return Context(cfg, get_model("al_kid", str(tmp_path / "models.yaml")), {}, tmp_path / "run", make_executor("local"))


def test_merge_tops_the_validation_set_up_from_earlier_dft(tmp_path, monkeypatch):
    from bamprop.loop import steps as S
    monkeypatch.setattr(S, "protocol_of", lambda ctx: {"code": "vasp"})
    monkeypatch.setattr(S.DFT, "collect", lambda *a, **k: (_frames(3), [{"ok": True}] * 3))
    ctx = _merge_ctx(tmp_path, parent=True, n_base_train=10, n_base_valid=1)
    (ctx.workdir).mkdir(parents=True, exist_ok=True)
    r = S.Merge(None, []).run(ctx)
    d = ctx.workdir / "loop" / "04_dataset"
    assert r["n_new_valid"] == 1 and r["n_new_train"] == 2 and r["n_valid_from_base_train"] == 1
    assert len(read(d / "target_valid.traj", ":")) == 3 and len(read(d / "target_train.traj", ":")) == 9 + 2
    assert r["n_valid_used"] == 3 and "warning" not in r


def test_merge_warns_about_a_tiny_validation_set(tmp_path, monkeypatch):
    from bamprop.loop import steps as S
    monkeypatch.setattr(S, "protocol_of", lambda ctx: {"code": "vasp"})
    monkeypatch.setattr(S.DFT, "collect", lambda *a, **k: (_frames(3), [{"ok": True}] * 3))
    ctx = _merge_ctx(tmp_path, parent=False, n_base_train=10, n_base_valid=1)     # first round: base = distillation set, untouched
    ctx.workdir.mkdir(parents=True, exist_ok=True)
    r = S.Merge(None, []).run(ctx)
    assert r["n_valid_from_base_train"] == 0 and r["n_valid_used"] == 1 and "validation frame" in r["warning"]
    g = S.Merge(None, []).verify(ctx)
    assert g["pass"] and any(c["name"] == "validation-size" and c["level"] == "warn" for c in g["checks"])


def test_merge_messages_say_why_and_never_contradict_a_pass(tmp_path, monkeypatch):
    from bamprop.loop import steps as S
    monkeypatch.setattr(S, "protocol_of", lambda ctx: {"code": "vasp"})
    monkeypatch.setattr(S.DFT, "collect", lambda *a, **k: (_frames(2), [{"ok": True}] * 2))
    ctx = _merge_ctx(tmp_path, parent=True, n_base_train=10, n_base_valid=1)
    ctx.workdir.mkdir(parents=True, exist_ok=True)
    S.Merge(None, []).run(ctx)
    g = {c["name"]: c for c in S.Merge(None, []).verify(ctx)["checks"]}
    assert not g["new-labels"]["ok"] and "at least 2 new training labels are needed (select 3+ structures" in g["new-labels"]["detail"]
    assert g["validation-set"]["ok"] and "empty" not in g["validation-set"]["detail"] and "validation frame(s)" in g["validation-set"]["detail"]
