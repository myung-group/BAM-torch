import json
from bamprop.loop import early_stop as ES


def test_config():
    assert ES.config(True) == ES.DEFAULTS and ES.config(None) == ES.DEFAULTS
    assert ES.config(False) is None and ES.config("off") is None and ES.config({"enabled": False}) is None
    assert ES.config({"patience": 5})["patience"] == 5 and ES.DEFAULTS["patience"] == 3 and ES.DEFAULTS["min_rel_improvement"] == 0


def test_should_stop_rules():
    assert ES.should_stop([1.0, 0.9, 0.8]) is None                       # too few epochs
    assert ES.should_stop([1.0, 0.8, 0.6, 0.4, 0.2]) is None             # still improving
    assert "no new low" in ES.should_stop([1.0, 0.5, 0.6, 0.55, 0.52])   # 3 epochs since the minimum
    assert ES.should_stop([1.0, 0.5, 0.4999, 0.49995, 0.4998]) is None   # default: tiny gains are still new lows, keep going
    assert "improved" in ES.should_stop([1.0, 0.5, 0.4999, 0.49995, 0.4998], min_rel_improvement=1e-3)   # optional rule
    assert ES.should_stop([1.0, 0.5, 0.49, 0.6, 0.48], min_rel_improvement=1e-3) is None   # new low, 4 % better
    assert ES.should_stop([1.0, 0.5, 0.5, 0.5, 0.5], min_epochs=10) is None
    assert ES.should_stop([1.0, 0.9, 0.95, 0.96]) is None and ES.should_stop([1.0, 0.9, 0.95, 0.96, 0.97])   # 3 epochs after the low


class _Base:
    """Mimics BaseTrainer.train: train/valid via train_one_epoch, checkpoint every nsave epochs."""
    def __init__(self, valid, nepoch=20, nsave=5):
        self.valid, self.json_data = list(valid), {"NN": {"nepoch": nepoch, "nsave": nsave, "fname_pkl": "x.pkl"}}
        self.epochs = 0; self.l_ckpt_saved = True

    def train_one_epoch(self, mode="train", data_loader=None, epoch=0):
        if mode == "train":
            self.epochs += 1
            return {"loss": 1.0}
        if mode == "valid":
            return {"loss": self.valid[self.epochs - 1]}
        return {"loss": 9.9}

    def train(self):
        self.train_one_epoch(mode="test")
        for _ in range(self.json_data["NN"]["nepoch"]):
            self.train_one_epoch(mode="train")
            self.train_one_epoch(mode="valid")


class _MH(_Base):
    def validate_per_head(self, epoch=0):
        return {"loss": self.valid[self.epochs - 1]}

    def train(self):
        self.train_one_epoch(mode="test", epoch=0)
        for e in range(self.json_data["NN"]["nepoch"]):
            self.train_one_epoch(mode="train", epoch=e)
            self.validate_per_head(epoch=e)


def test_trainer_stops_and_records(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    curve = [1.0, 0.6, 0.5, 0.55, 0.52, 0.51] + [0.4] * 14
    for cls in (_Base, _MH):
        tr = cls(curve)
        res = ES.train(tr, True, "t")
        assert res["stopped"] and res["epochs_run"] == 6 and tr.epochs == 6
        assert json.load(open("early_stop.json"))["valid_loss"] == curve[:6]
    tr = _MH(curve)
    res = ES.train(tr, False, "t")
    assert tr.epochs == 20 and res == {"enabled": False}
    tr = _Base([1.0 - 0.1 * i for i in range(8)], nepoch=8)
    res = ES.train(tr, {"patience": 3}, "t")
    assert not res["stopped"] and tr.epochs == 8


def test_reduction_gives_three_more_epochs():
    L = [1.0, 0.5, 0.6, 0.6, 0.6]                       # plateau: patience would end it here ...
    assert ES.should_stop(L) and ES.should_stop(L, reductions=[5]) is None      # ... but the lr was just lowered
    assert ES.should_stop(L + [0.55, 0.56], reductions=[5]) is None
    assert "learning-rate reduction" in ES.should_stop(L + [0.55, 0.56, 0.57], reductions=[5])


class _Sched(_MH):
    """MultiheadTrainer-like loop with a ReduceLROnPlateau (torch semantics: lower after more than `patience` bad epochs)."""
    def __init__(self, valid, nepoch=40, patience=1, factor=0.5, min_lr=1e-7):
        super().__init__(valid, nepoch)
        self.optimizer = type("O", (), {"param_groups": [{"lr": 1e-4}]})()
        self.best, self.bad, self.p, self.f, self.min_lr = float("inf"), 0, patience, factor, min_lr

    def train(self):
        self.train_one_epoch(mode="test", epoch=0)
        for e in range(self.json_data["NN"]["nepoch"]):
            self.train_one_epoch(mode="train", epoch=e)
            v = self.validate_per_head(epoch=e)["loss"]
            if v < self.best:
                self.best, self.bad = v, 0
            else:
                self.bad += 1
            if self.bad > self.p:
                g = self.optimizer.param_groups[0]; g["lr"] = max(g["lr"] * self.f, self.min_lr); self.bad = 0


def test_plateau_lowers_lr_first_then_stops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # low at epoch 2, 2 epochs without improvement -> lr lowered after epoch 4, epochs 5-7 without a new low -> stop after 7
    # (the scheduler lowers again after epoch 6; that does not extend the 3 epochs)
    tr = _Sched([1.0, 0.5, 0.6, 0.6, 0.6, 0.55, 0.56, 0.57] + [0.4] * 32)
    res = ES.train(tr, True, "t")
    assert res["stopped"] and res["epochs_run"] == 7 and res["lr_reduced_at_epoch"] == [5]
    # the lowered lr finds a new low at epoch 7 -> goes on; the next plateau lowers it after epoch 9, 3 epochs -> stop after 12
    tr = _Sched([1.0, 0.5, 0.6, 0.6, 0.6, 0.55, 0.45, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5] + [0.1] * 30)
    res = ES.train(tr, True, "t")
    assert res["stopped"] and res["lr_reduced_at_epoch"] == [5, 10] and res["epochs_run"] == 12
    # at the learning-rate floor no reduction comes: plain patience 3
    tr = _Sched([1.0, 0.5, 0.6, 0.6, 0.6, 0.6] + [0.1] * 30, min_lr=1e-4)
    res = ES.train(tr, True, "t")
    assert res["stopped"] and res["epochs_run"] == 5 and res["lr_reduced_at_epoch"] == []
