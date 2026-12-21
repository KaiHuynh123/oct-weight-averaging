"""CPU tests for the training code (tiny net, synthetic data)."""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from octsoup import augment, distill, engine, metrics, soup, train_fold
from octsoup.config import CLASSES, MEMBER_KEYS, MODEL_KEYS, TrainConfig
from octsoup.models import build_model, load_model, save_model

CFG = TrainConfig()
DEV = torch.device("cpu")


@pytest.fixture(autouse=True)
def tiny(monkeypatch):
    monkeypatch.setenv("OCTSOUP_TINY", "1")


def make_fold(n=40, nv=16, seed=0):
    g = np.random.default_rng(seed)
    y = np.arange(n, dtype=np.int64) % 4
    vy = np.arange(nv, dtype=np.int64) % 4
    x = torch.from_numpy(g.integers(0, 256, (n, 224, 224), dtype=np.uint8))
    vx = torch.from_numpy(g.integers(0, 256, (nv, 224, 224), dtype=np.uint8))
    return engine.FoldData(x=x, y=torch.as_tensor(y), y_np=y, vx=vx, vy_np=vy,
                           idx_train=np.arange(n), idx_val=np.arange(nv))


def gen(seed=1):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------- augmentation
def test_augment_shape_range_deterministic():
    x = torch.randint(0, 256, (6, 224, 224), dtype=torch.uint8)
    a = augment.augment_batch(x, CFG, gen(3))
    b = augment.augment_batch(x, CFG, gen(3))
    c = augment.augment_batch(x, CFG, gen(4))
    assert a.shape == (6, 3, 224, 224) and a.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.min() >= (0 - 0.485) / 0.229 - 1e-4 and a.max() <= (1 - 0.406) / 0.224 + 1e-4


def _fixed(**kw):
    import dataclasses
    return dataclasses.replace(CFG, crop_area=(1.0, 1.0), rotate_deg=0.0, brightness=0.0, contrast=0.0,
                               hflip_p=0.0, **kw)


def test_identity_and_flip_exact():
    x = torch.randint(0, 256, (4, 224, 224), dtype=torch.uint8)
    ref = augment.to_input(x.clone())
    ident = augment.augment_batch(x.clone(), _fixed(), gen())
    assert torch.allclose(ident, ref, atol=2e-3)
    import dataclasses
    flip = augment.augment_batch(x.clone(), dataclasses.replace(_fixed(), hflip_p=1.0), gen())
    assert torch.allclose(flip, ref.flip(-1), atol=2e-3)


# ---------------------------------------------------------------- LR schedule / sampler
def test_lr_schedule():
    total, warm, base = 100, 10, 1e-4
    assert engine.lr_at(0, total, warm, base) == pytest.approx(base / 10)
    assert engine.lr_at(warm - 1, total, warm, base) == pytest.approx(base)
    assert engine.lr_at(warm, total, warm, base) == pytest.approx(base)
    assert engine.lr_at(55, total, warm, base) == pytest.approx(base / 2, rel=1e-6)
    assert engine.lr_at(total, total, warm, base) == pytest.approx(0, abs=1e-12)


def test_sampler_balance():
    y = torch.tensor([0] * 900 + [1] * 60 + [2] * 30 + [3] * 10)
    idx = engine.balanced_order(y, 20000, gen(5))
    frac = torch.bincount(y[idx], minlength=4).float() / 20000
    assert torch.allclose(frac, torch.full((4,), 0.25), atol=0.02)


# ---------------------------------------------------------------- soups
def test_average_state_dicts():
    a = {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor(3)}
    b = {"w": torch.tensor([3.0, 6.0]), "n": torch.tensor(9)}
    avg = soup.average_state_dicts([a, b])
    assert torch.equal(avg["w"], torch.tensor([2.0, 4.0])) and avg["w"].dtype == torch.float32
    assert avg["n"].item() == 3 and avg["n"].dtype == a["n"].dtype


def test_greedy_soup_logic():
    f1 = {"a": 0.90, "b": 0.95, "c": 0.80, "d": 0.85}
    scores = {("b",): 0.95, ("b", "a"): 0.96, ("b", "a", "d"): 0.955, ("b", "a", "c"): 0.96}
    chosen, best, log = soup.greedy_soup(f1, lambda ks: scores[tuple(ks)])
    # order b,a,d,c: a accepted, d rejected (decrease), c accepted (equal, not a decrease)
    assert chosen == ["b", "a", "c"] and best == 0.96
    assert [e["accepted"] for e in log] == [True, True, False, True]


def test_update_bn_changes_stats_and_swa_keys(tmp_path):
    fold = make_fold()
    model = build_model("resnet50", False, seed=1)
    before = model.features[1].running_mean.clone()
    import dataclasses
    engine.update_bn(model, fold, dataclasses.replace(CFG, batch_size=8), DEV)
    assert not torch.allclose(model.features[1].running_mean, before)
    assert model.features[1].momentum == 0.1 and not model.training

    cfg = dataclasses.replace(CFG, epochs=1, swa_epochs=2, batch_size=8)
    r = engine.train_model(build_model("resnet50", False, seed=1), fold, cfg, 55, DEV, "t",
                           str(tmp_path / "h.csv"), str(tmp_path / "ck.pt"), swa=True, log=lambda s: None)
    assert list(r["model"].state_dict().keys()) == list(build_model("resnet50", False).state_dict().keys())
    assert len(r["history"]) == 3 and not (tmp_path / "ck.pt").exists()
    assert r["history"][-1]["lr"] == pytest.approx(cfg.swa_lr)
    df = pd.read_csv(tmp_path / "h.csv")
    assert list(df.columns) == ["epoch", "lr", "train_loss", "val_loss", "val_oa", "val_macro_f1", "seconds"]


def test_train_is_deterministic_and_nan_aborts(tmp_path):
    import dataclasses
    fold = make_fold()
    cfg = dataclasses.replace(CFG, epochs=1, batch_size=8)

    def run():
        return engine.train_model(build_model("resnet50", False, seed=2), fold, cfg, 11, DEV, "t",
                                  str(tmp_path / "h.csv"), None, log=lambda s: None)["model"]
    m1, m2 = run(), run()
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
    with pytest.raises(RuntimeError, match="NaN"):
        engine.train_model(build_model("resnet50", False, seed=2), fold, cfg, 11, DEV, "t", str(tmp_path / "h.csv"),
                           None, loss_fn=lambda z, y, r: z.sum() * float("nan"), log=lambda s: None)


# ---------------------------------------------------------------- distillation
def test_kd_loss():
    zs = torch.tensor([[1.0, 0.5, -0.5, 0.0], [0.2, 0.1, 0.3, 2.0]])
    zt = torch.tensor([[2.0, 0.0, -1.0, 0.5], [0.0, 0.0, 0.5, 1.5]])
    y = torch.tensor([0, 3])
    T, alpha = 4.0, 0.3
    ps, pt = F.softmax(zs / T, 1).double(), F.softmax(zt / T, 1).double()
    kl = (pt * (pt.log() - ps.log())).sum(1).mean()
    ce = F.cross_entropy(zs, y).double()
    want = alpha * ce + (1 - alpha) * T * T * kl
    assert distill.kd_loss(zs, y, zt, T, alpha).double().item() == pytest.approx(want.item(), rel=1e-5)
    assert distill.kd_loss(zs, y, zt, T, 1.0).item() == pytest.approx(F.cross_entropy(zs, y).item(), rel=1e-6)


def test_model_roundtrip(tmp_path):
    m = build_model("resnet50", False, seed=3)
    p = str(tmp_path / "ü m.pt")
    save_model(m, p, "resnet50", "M2_s11", 0, "r", "dg")
    m2, payload = load_model(p, DEV)
    assert payload["key"] == "M2_s11" and not m2.training
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    assert not torch.equal(build_model("resnet50", False, seed=3).fc.weight, build_model("resnet50", False, seed=4).fc.weight)


# ---------------------------------------------------------------- end to end
def make_prepared(d):
    rows, per = [], 12
    for blk in range(-1, 6):
        for c in range(4):
            for i in range(per):
                n = len(rows)
                rows.append(dict(idx=n, relpath=f"{CLASSES[c]}/x{n}.jpeg", filename=f"{CLASSES[c]}-{n}-1.jpeg",
                                 cls=CLASSES[c], label=c, patient=str(n), image_no=1, block=blk,
                                 is_val=int(blk >= 0 and i < 3), md5=f"{n:032d}"))
    df = pd.DataFrame(rows)
    g = np.random.default_rng(0)
    x = g.integers(0, 256, (len(df), 224, 224), dtype=np.uint8)
    x += (df["label"].to_numpy()[:, None, None] * 40).astype(np.uint8)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "kermany_u8.npy", x)
    df.to_csv(d / "kermany.csv", index=False)


def test_train_fold_smoke(tmp_path):
    data, out = tmp_path / "dữ liệu mẫu", tmp_path / "kết quả"
    make_prepared(data)
    train_fold.main(["--run-id", "t01", "--block", "0", "--data", str(data), "--out", str(out),
                     "--kd-grid", "--gpus", "", "--smoke", "--no-pretrained"])
    for sub in ("cau-hinh/config.json", "cau-hinh/env.json", "chi-so/val_metrics.csv", "chi-so/barrier.csv",
                "chi-so/soup_greedy.json", "chi-so/kd_grid.csv", "chi-so/timing.json", "bieu-do/history.png",
                "manifest.json"):
        assert (out / sub).is_file(), sub
    for key in MODEL_KEYS:
        z = np.load(out / "du-doan" / f"val_{key}.npz")
        assert set(z.files) == {"idx", "label", "logits"} and z["logits"].dtype == np.float32
        assert (out / "nhat-ky" / f"history_{key}.csv").is_file() == (key not in ("M3a", "M3b"))
    assert len(list((out / "models").glob("t01_khoi1_*_valF1-*.pt"))) == 8
    assert len(list((out / "nhat-ky").glob("*.log"))) == 4
    assert not list((out / "nhat-ky").glob("ckpt_*"))
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [m["key"] for m in man["models"]] == list(MODEL_KEYS)
    for m in man["models"]:
        assert hashlib.sha256((out / m["file"]).read_bytes()).hexdigest() == m["sha256"]
    vm = pd.read_csv(out / "chi-so/val_metrics.csv")
    assert list(vm["key"]) == list(MODEL_KEYS) + ["M2"]
    assert len(pd.read_csv(out / "chi-so/barrier.csv")) == 6
    kd = pd.read_csv(out / "chi-so/kd_grid.csv")
    assert len(kd) == 6 and kd["selected"].sum() == 1
    # only train/val rows were used
    val_idx = np.load(out / "du-doan/val_M4.npz")["idx"]
    df = pd.read_csv(data / "kermany.csv")
    assert set(df.loc[val_idx, "block"]) == {0} and set(df.loc[val_idx, "is_val"]) == {1}


def test_training_is_repeatable_for_a_model_with_dropout(tmp_path):
    """EfficientNet uses dropout, so the global RNG must be fixed by the member seed too."""
    from octsoup.config import TrainConfig
    import dataclasses
    cfg = dataclasses.replace(TrainConfig(), epochs=2, batch_size=8, amp=False)
    x = torch.randint(0, 255, (32, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    y = torch.arange(32) % 4
    data = engine.FoldData(x=x, y=y, y_np=y.numpy(), vx=x[:8], vy_np=y[:8].numpy(),
                           idx_train=np.arange(32), idx_val=np.arange(8))

    def run(i):
        torch.manual_seed(i)                              # different global state before each run
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1),
                                  torch.nn.Flatten(), torch.nn.Dropout(0.5), torch.nn.Linear(4, 4))
        with torch.no_grad():
            for p in net.parameters():
                p.fill_(0.05)
        r = engine.train_model(net, data, cfg, 66, "cpu", "t", str(tmp_path / f"h{i}.csv"), None, log=lambda s: None)
        return torch.cat([p.detach().flatten() for p in r["model"].parameters()])
    assert torch.equal(run(1), run(2))
