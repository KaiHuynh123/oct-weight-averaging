"""Tests for metrics, stats, evaluate and report_tables on synthetic data (no torch)."""
import hashlib
import json
import zlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from octsoup import evaluate, metrics, report_tables, stats
from octsoup.config import CLASSES, MEMBER_KEYS, MODEL_KEYS


# ------------------------------------------------------------------ metrics
def test_metrics_against_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    prob = metrics.softmax(rng.normal(size=(500, 4)) + 2 * np.eye(4)[y])
    m = metrics.classification_metrics(y, prob)
    pred = prob.argmax(1)
    assert m["oa"] == pytest.approx(accuracy_score(y, pred))
    assert m["os"] == pytest.approx(recall_score(y, pred, average="macro"))
    assert m["op"] == pytest.approx(precision_score(y, pred, average="macro"))
    assert m["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert m["auc_macro"] == pytest.approx(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
    assert m["se_DRUSEN"] == pytest.approx(recall_score(y, pred, average=None)[2])
    assert m["confusion"].sum() == 500


def test_metrics_hand_and_undefined_class():
    y = np.array([0, 0, 1, 1])
    prob = np.array([[.9, .1], [.2, .8], [.1, .9], [.3, .7]])
    m = metrics.classification_metrics(y, prob, 2, names=("a", "b"))
    assert (m["se_a"], m["se_b"]) == (0.5, 1.0)
    assert m["pr_a"] == 1.0 and m["pr_b"] == pytest.approx(2 / 3)
    assert m["f1_a"] == pytest.approx(2 / 3) and m["f1_b"] == pytest.approx(0.8)
    # class 1 never present and never predicted: F1 = 0, not an error
    m2 = metrics.classification_metrics(np.array([0, 0]), np.array([[.9, .1], [.8, .2]]), 2, names=("a", "b"))
    assert m2["f1_b"] == 0.0 and np.isnan(m2["auc_macro"])


def test_ece_hand_case_and_nll():
    prob = np.array([[.9, .1], [.9, .1], [.6, .4], [.6, .4]])
    y = np.array([0, 1, 0, 0])
    assert metrics.ece(y, prob) == pytest.approx(0.4)
    assert metrics.nll(y, prob) == pytest.approx(-np.mean(np.log([.9, .1, .6, .6])))


def test_ensemble_and_softmax_safe():
    z = np.array([[1000.0, 0.0, 0.0, 0.0]])
    assert np.isfinite(metrics.softmax(z)).all()
    a, b = np.random.default_rng(1).normal(size=(2, 5, 4))
    e = metrics.ensemble_logits([a, b])
    assert np.allclose(metrics.softmax(e), (metrics.softmax(a) + metrics.softmax(b)) / 2, atol=1e-5)


def test_temperature_recovery():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(20000, 4)) * 1.2
    p = metrics.softmax(z)
    y = np.array([rng.choice(4, p=pi) for pi in p])
    assert metrics.fit_temperature(2.5 * z, y) == pytest.approx(2.5, abs=0.15)


# ------------------------------------------------------------------ stats
def test_mcnemar_hand_value():
    a = np.array([1] * 10 + [0] * 3 + [1] * 20, dtype=bool)
    b = np.array([0] * 10 + [1] * 3 + [1] * 20, dtype=bool)
    r = stats.mcnemar(a, b)
    assert (r["b"], r["c"]) == (10, 3)
    assert r["chi2"] == pytest.approx(36 / 13)
    assert r["p"] == pytest.approx(chi2.sf(36 / 13, 1))
    z = stats.mcnemar(a, a)
    assert z["p"] == 1.0 and z["chi2"] == 0.0


def test_holm_hand_example():
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert stats.holm([0.6, 0.9]).max() <= 1.0


def _synthetic_patients(seed=3, n=600, n_pat=25, runs=2):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, n_pat, n)
    y = rng.integers(0, 4, n)
    preds = {}
    for name, acc in (("a", 0.9), ("b", 0.7)):
        p = np.stack([np.where(rng.random(n) < acc, y, rng.integers(0, 4, n)) for _ in range(runs)])
        preds[name] = p
    return codes, y, preds, n_pat


def test_bootstrap_point_and_replicate_match_direct():
    codes, y, preds, P = _synthetic_patients()
    conf = {k: np.stack([stats.patient_confusions(y, p, codes, P) for p in v])[:, None] for k, v in preds.items()}
    res = stats.bootstrap_diff(conf["a"], conf["b"], "macro_f1", 1000, seed=5)
    direct = [f1_score(y, preds["a"][r], average="macro") - f1_score(y, preds["b"][r], average="macro")
              for r in range(2)]
    assert [r["point"] for r in res["per_run"]] == pytest.approx(direct)
    assert res["pooled"]["point"] == pytest.approx(np.mean(direct))
    # one replicate vs explicit repeated images
    mult = stats.draw_multiplicities(P, 1000, seed=5)[:1]
    got = stats._system_metric(conf["a"], mult, "macro_f1")[0]
    rep = np.repeat(np.arange(len(y)), mult[0][codes].astype(int))
    for r in range(2):
        assert got[r] == pytest.approx(f1_score(y[rep], preds["a"][r][rep], average="macro"))


def test_bootstrap_m1_is_mean_of_members():
    codes, y, preds, P = _synthetic_patients()
    members = np.stack([np.stack([stats.patient_confusions(y, preds["a"][r], codes, P),
                                  stats.patient_confusions(y, preds["b"][r], codes, P)]) for r in range(2)])
    one = np.stack([stats.patient_confusions(y, preds["a"][r], codes, P) for r in range(2)])[:, None]
    res = stats.bootstrap_diff(one, members, "macro_f1", 200, seed=1)
    want = [f1_score(y, preds["a"][r], average="macro")
            - (f1_score(y, preds["a"][r], average="macro") + f1_score(y, preds["b"][r], average="macro")) / 2
            for r in range(2)]
    assert [r["point"] for r in res["per_run"]] == pytest.approx(want)


def test_noninferiority_both_sides():
    codes, y, preds, P = _synthetic_patients()
    conf = {k: np.stack([stats.patient_confusions(y, p, codes, P) for p in v])[:, None] for k, v in preds.items()}
    same = stats.bootstrap_diff(conf["a"], conf["a"], seed=1)
    assert same["noninferior"] and same["pooled"]["lo"] == 0.0
    worse = stats.bootstrap_diff(conf["b"], conf["a"], seed=1)
    assert not worse["noninferior"] and worse["pooled"]["hi"] < 0
    assert stats.NI_DELTA == 0.01


# ------------------------------------------------------------------ evaluate fixtures
def fake_predictor(model_file, jobs):
    rng = np.random.default_rng(zlib.crc32(model_file.name.encode()))
    out = {}
    for ds, (x, idx) in jobs.items():
        lab = np.asarray(x)[idx]
        out[ds] = (3.0 * np.eye(4)[lab] + rng.normal(size=(len(idx), 4)) * 1.5).astype(np.float32)
    return out


def make_prepared(seed=7):
    rng = np.random.default_rng(seed)
    n = 480
    patient = rng.integers(0, 36, n)
    block = np.where(patient < 30, patient % 3, -1)
    swap = rng.random(n) < 0.05                      # a few patients straddle blocks
    block = np.where(swap & (block >= 0), (block + 1) % 3, block)
    label = rng.integers(0, 4, n)
    kdf = pd.DataFrame({"idx": np.arange(n), "label": label, "patient": patient.astype(str), "block": block, "is_val": 0})
    nl = rng.integers(0, 4, 120)
    neh = pd.DataFrame({"idx": np.arange(120), "label": nl, "patient": "x"})
    grp = rng.choice(["AMD", "DME", "NO"], 90)
    octdl = pd.DataFrame({"idx": np.arange(90), "group": grp, "patient": "y"})
    return SimpleNamespace(kermany=kdf, kermany_x=label, neh=neh, neh_x=nl, octdl=octdl,
                           octdl_x=np.array([{"AMD": 0, "DME": 1, "NO": 3}[g] for g in grp]))


def make_run(root, block, prepared, digest="dig", kd_T=2.0, kd_alpha=0.5, name=None):
    d = root / (name or f"khoi{block + 1} thư mục")
    for sub in ("models", "du-doan", "cau-hinh", "chi-so"):
        (d / sub).mkdir(parents=True)
    rng = np.random.default_rng(block + 100)
    models = []
    for key in MODEL_KEYS:
        f = f"r_khoi{block + 1}_{key}.pt"
        (d / "models" / f).write_bytes(f"{key}-{block}".encode())
        models.append({"key": key, "file": f, "arch": "resnet50",
                       "sha256": hashlib.sha256((d / "models" / f).read_bytes()).hexdigest()})
        lab = rng.integers(0, 4, 150)
        z = (3.0 * np.eye(4)[lab] + rng.normal(size=(150, 4)) * 1.5).astype(np.float32)
        np.savez(d / "du-doan" / f"val_{key}.npz", idx=np.arange(150), label=lab, logits=z)
    (d / "manifest.json").write_text(json.dumps({"run_id": "r", "block": block, "config_digest": digest,
                                                 "models": models}), encoding="utf-8")
    (d / "cau-hinh" / "config.json").write_text(json.dumps({"block": block, "config_digest": digest,
                                                            "kd_T": kd_T, "kd_alpha": kd_alpha}), encoding="utf-8")
    (d / "chi-so" / "timing.json").write_text(json.dumps({"total_seconds": 3600, "model_train_seconds": {**{k: 900 for k in MEMBER_KEYS}, "M3a": 0, "M3b": 0, "M4": 1800, "M5": 360}}), encoding="utf-8")
    return d


def args_for(tmp, extra=()):
    return ["--data", str(tmp / "d"), "--runs", str(tmp / "runs"), "--out", str(tmp / "out" / "đầu ra"),
            "--open-test", "--no-cost", *extra]


# ------------------------------------------------------------------ evaluate
def test_refuses_without_open_test(tmp_path):
    with pytest.raises(SystemExit) as e:
        evaluate.main(["--data", "x", "--runs", "y", "--out", "z"])
    assert "--open-test" in str(e.value)


def test_refuses_mixed_config_and_bad_sha_and_duplicates(tmp_path):
    prep = make_prepared()
    runs = tmp_path / "runs"
    make_run(runs, 0, prep)
    make_run(runs, 1, prep, digest="khác")
    with pytest.raises(SystemExit) as e:
        evaluate.main(args_for(tmp_path), predictor=fake_predictor, prepared=prep)
    assert "cấu hình" in str(e.value)

    runs2 = tmp_path / "runs"
    import shutil
    shutil.rmtree(runs2)
    d0 = make_run(runs2, 0, prep)
    make_run(runs2, 1, prep, kd_T=4.0)
    with pytest.raises(SystemExit) as e:
        evaluate.main(args_for(tmp_path), predictor=fake_predictor, prepared=prep)
    assert "kd_T" in str(e.value)

    shutil.rmtree(runs2)
    d0 = make_run(runs2, 0, prep)
    make_run(runs2, 0, prep, name="bản sao")
    with pytest.raises(SystemExit) as e:
        evaluate.main(args_for(tmp_path), predictor=fake_predictor, prepared=prep)
    assert "hai lần" in str(e.value)

    shutil.rmtree(runs2)
    d0 = make_run(runs2, 0, prep)
    (d0 / "models" / f"r_khoi1_{MODEL_KEYS[0]}.pt").write_bytes(b"corrupt")
    with pytest.raises(SystemExit) as e:
        evaluate.main(args_for(tmp_path), predictor=fake_predictor, prepared=prep)
    assert "sha256" in str(e.value)


def test_full_run_with_fake_predictor_and_resume(tmp_path):
    prep = make_prepared()
    runs = tmp_path / "runs" / "kaggle" / "input"
    make_run(runs, 0, prep)
    make_run(runs, 1, prep)
    h = evaluate.main(args_for(tmp_path), predictor=fake_predictor, prepared=prep)
    out = tmp_path / "out" / "đầu ra"
    assert len(list((out / "du-doan").glob("*.npz"))) == 2 * 8 * 3
    for f in ("kermany_per_run.csv", "kermany_summary.csv", "external_per_run.csv", "external_summary.csv",
              "gia-thuyet.json"):
        assert (out / "chi-so" / f).exists(), f
    assert not (out / "chi-so" / "chi-phi.csv").exists()
    per = pd.read_csv(out / "chi-so" / "kermany_per_run.csv")
    assert {"M1", "M2", "M3a", "M3b", "M4", "M5"} <= set(per["system"])
    assert set(per["test"]) == {"clean", "full"}
    full = per[per.test == "full"]
    mem = full[full.system.isin(MEMBER_KEYS) & (full.khoi == 1)]["macro_f1"].mean()
    assert full[(full.system == "M1") & (full.khoi == 1)]["macro_f1"].iloc[0] == pytest.approx(mem)
    clean_n = per[(per.test == "clean") & (per.system == "M2")]["n"].iloc[0]
    full_n = per[(per.test == "full") & (per.system == "M2")]["n"].iloc[0]
    assert 0 < clean_n < full_n
    summ = pd.read_csv(out / "chi-so" / "kermany_summary.csv")
    assert "macro_f1_sd" in summ.columns and (summ["n_runs"] == 2).all()
    ext = pd.read_csv(out / "chi-so" / "external_per_run.csv")
    assert set(ext["dataset"]) == {"neh", "octdl"}
    assert "se_AMD" in ext.columns and "se_CNV" in ext.columns
    j = json.loads((out / "chi-so" / "gia-thuyet.json").read_text(encoding="utf-8"))
    assert j["mot_phan"] is True and set(j["clean"]) == {"GT1", "GT2", "GT3"}
    assert len(j["clean"]["GT1"]["mcnemar"]) == 8
    assert "noninferior" in j["clean"]["GT2"]["M4"]["so_voi_M2"] and j["GT4"]["neh"]
    md = (out / "ket-luan.md").read_text(encoding="utf-8")
    assert "MỘT PHẦN" in md and "GT1" in md and "GT4" in md
    # resume: inference must not be called again
    def boom(*a, **k):
        raise AssertionError("không được suy luận lại")
    evaluate.main(args_for(tmp_path), predictor=boom, prepared=prep)

    rt = tmp_path / "bảng"
    report_tables.main(["--eval", str(out), "--out", str(rt)])
    txt = (rt / "bang-so-sanh.md").read_text(encoding="utf-8")
    assert "90.4 ± 1.2" in txt and "90.1 ± 1.4" in txt and "NEH" in txt and "OCTDL" in txt and "M1" in txt


def test_blocks_filter(tmp_path):
    prep = make_prepared()
    runs = tmp_path / "runs"
    make_run(runs, 0, prep)
    make_run(runs, 1, prep)
    evaluate.main(args_for(tmp_path, ["--blocks", "1"]), predictor=fake_predictor, prepared=prep)
    out = tmp_path / "out" / "đầu ra"
    assert len(list((out / "du-doan").glob("*.npz"))) == 8 * 3


def test_training_hours_count_the_members_behind_each_system(tmp_path):
    (tmp_path / "chi-so").mkdir()
    secs = {**{k: 900 for k in MEMBER_KEYS}, "M3a": 36, "M3b": 0, "M4": 1800, "M5": 360}
    (tmp_path / "chi-so" / "timing.json").write_text(json.dumps({"model_train_seconds": secs}), encoding="utf-8")
    h = evaluate.train_gpu_hours([{"dir": tmp_path}])
    assert h == pytest.approx({"M1": 0.25, "M2": 1.0, "M3a": 1.01, "M3b": 1.0, "M4": 0.5, "M5": 1.1})


def test_worker_without_predictor_uses_torch(monkeypatch):
    """Each GPU worker starts with predictor=None and must fall back to the real one."""
    used = []
    monkeypatch.setattr(evaluate, "infer_task", lambda i, k, prep, out, predictor: used.append((i["block"], k, predictor)))
    infos = [{"block": 0}, {"block": 1}]
    for a in range(2):
        evaluate.run_inference(infos, None, None, None, [], [], worker=(a, 2))
    assert all(p is evaluate.torch_predictor for *_, p in used)
    assert sorted((b, k) for b, k, _ in used) == sorted((b, k) for b in (0, 1) for k in MODEL_KEYS)
