"""Open the test sets once: inference, calibration, metrics, hypotheses, cost.

python -m octsoup.evaluate --data DIR --runs DIR --out DIR --open-test [--gpus 0,1] [--blocks 0,1] [--no-cost]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, LABEL, MEMBER_KEYS, MODEL_KEYS
from .data import run_indices
from .metrics import (classification_metrics, ece, ensemble_logits, fit_temperature, nll, softmax)
from .stats import NI_DELTA, bootstrap_diff, holm, mcnemar, patient_confusions

SYSTEMS = MEMBER_KEYS + ("M2", "M3a", "M3b", "M4", "M5")
MAIN = ("M1", "M2", "M3a", "M3b", "M4", "M5")
TESTS = ("clean", "full")
BOOT_SEED = 2026
N_BOOT = 1000
MAX_DEPTH = 5
NEH_CLASSES = ("CNV", "DRUSEN", "NORMAL")
OCTDL_GROUPS = ("AMD", "DME", "NORMAL")


class EvalError(Exception):
    pass


# ---------------------------------------------------------------- result dirs
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def find_result_dirs(runs, max_depth=MAX_DEPTH) -> list[dict]:
    """Result dirs are the folders holding manifest.json (Kaggle mounts nest them at varying depth)."""
    runs = Path(runs)
    found = []
    for root, dirs, files in os.walk(runs):
        depth = len(Path(root).relative_to(runs).parts)
        if "manifest.json" in files:
            d = Path(root)
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            cfg_path = d / "cau-hinh" / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
            found.append({"dir": d, "block": int(man["block"]), "run_id": man.get("run_id"),
                          "digest": man.get("config_digest", cfg.get("config_digest")),
                          "kd_T": cfg.get("kd_T"), "kd_alpha": cfg.get("kd_alpha"),
                          "models": {m["key"]: m for m in man["models"]}})
            dirs[:] = []
        elif depth >= max_depth:
            dirs[:] = []
    return sorted(found, key=lambda r: r["block"])


def validate(infos: list[dict], check_sha=True) -> None:
    if not infos:
        raise EvalError("Không tìm thấy thư mục kết quả nào (manifest.json).")
    blocks = [i["block"] for i in infos]
    dup = sorted({b for b in blocks if blocks.count(b) > 1})
    if dup:
        raise EvalError(f"Khối {[b + 1 for b in dup]} xuất hiện hai lần trong thư mục kết quả.")
    for field in ("digest", "kd_T", "kd_alpha"):
        vals = {json.dumps(i[field]) for i in infos}
        if len(vals) > 1:
            raise EvalError(f"Các khối không cùng cấu hình: giá trị {field} khác nhau {sorted(vals)}.")
    for i in infos:
        missing = [k for k in MODEL_KEYS if k not in i["models"]]
        if missing:
            raise EvalError(f"Khối {i['block'] + 1} thiếu mô hình {missing}.")
        if not check_sha:
            continue
        for key in MODEL_KEYS:
            m = i["models"][key]
            p = model_path(i, key)
            if not p.exists():
                raise EvalError(f"Không thấy file mô hình {p}.")
            if _sha256(p) != m["sha256"]:
                raise EvalError(f"sha256 không khớp ở khối {i['block'] + 1}, mô hình {key}.")


def model_path(info, key) -> Path:
    f = info["models"][key]["file"]
    p = info["dir"] / "models" / f
    return p if p.exists() else info["dir"] / f


# ---------------------------------------------------------------- data rows
def split_rows(df: pd.DataFrame, k: int):
    """(test_full, test_clean) row indices of Kermany for run k, per the contract."""
    r = run_indices(df, k)
    return r["test_full"], r["test_clean"]


def _labels(series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy().astype(np.int64)
    return series.map(lambda s: LABEL[str(s).upper()]).to_numpy().astype(np.int64)


def npz_path(out: Path, info, key, ds) -> Path:
    return out / "du-doan" / f"khoi{info['block'] + 1}_{key}_{ds}.npz"


def _dataset_jobs(prepared, info):
    full, _ = split_rows(prepared.kermany, info["block"])
    return {"kermany": (prepared.kermany_x, full),
            "neh": (prepared.neh_x, np.arange(len(prepared.neh))),
            "octdl": (prepared.octdl_x, np.arange(len(prepared.octdl)))}


# ---------------------------------------------------------------- inference
def torch_predictor(model_file, jobs, batch_size=256):
    """Default predictor: {ds: (x, indices)} -> {ds: logits}. Torch is imported only here."""
    import torch
    from .engine import predict_logits
    from .models import load_model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(model_file, dev)
    res = {ds: predict_logits(model, x, idx, dev, batch_size, amp=dev.type == "cuda")
           for ds, (x, idx) in jobs.items()}
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def infer_task(info, key, prepared, out, predictor):
    jobs = _dataset_jobs(prepared, info)
    todo = {ds: j for ds, j in jobs.items() if not npz_path(out, info, key, ds).exists()}
    if not todo:
        return
    res = predictor(model_path(info, key), todo)
    for ds, (_, idx) in todo.items():
        p = npz_path(out, info, key, ds)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez(tmp, idx=np.asarray(idx, dtype=np.int64), logits=np.asarray(res[ds], dtype=np.float32))
        os.replace(tmp, p)


def run_inference(infos, prepared, out, predictor, gpus, argv_base, worker=None):
    tasks = [(i, k) for i in infos for k in MODEL_KEYS]
    if worker is not None:
        predictor = predictor or torch_predictor
        a, n = worker
        mine = tasks[a::n]
        for j, (i, k) in enumerate(mine, 1):
            t = time.time()
            infer_task(i, k, prepared, out, predictor)
            print(f"[suy luận GPU {a}: {j}/{len(mine)}] khối {i['block'] + 1} {k} ({time.time() - t:.0f}s)", flush=True)
        return
    if predictor is None and len(gpus) > 1:
        env_pp = str(Path(__file__).resolve().parent.parent)
        procs = []
        for a, g in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g),
                       PYTHONPATH=env_pp + os.pathsep + os.environ.get("PYTHONPATH", ""))
            cmd = [sys.executable, "-m", "octsoup.evaluate", *argv_base, "--worker", f"{a}/{len(gpus)}"]
            procs.append(subprocess.Popen(cmd, env=env))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise EvalError(f"Tiến trình suy luận trên GPU lỗi, mã thoát {codes}.")
        return
    predictor = predictor or torch_predictor
    for n, (i, k) in enumerate(tasks, 1):
        print(f"[suy luận {n}/{len(tasks)}] khối {i['block'] + 1} {k}", flush=True)
        infer_task(i, k, prepared, out, predictor)


# ---------------------------------------------------------------- loading
def _with_ensemble(d: dict) -> dict:
    d = dict(d)
    d["M2"] = ensemble_logits([d[m] for m in MEMBER_KEYS])
    return d


def load_val(info):
    raw, lab = {}, None
    for key in MODEL_KEYS:
        z = np.load(info["dir"] / "du-doan" / f"val_{key}.npz")
        raw[key] = z["logits"].astype(np.float32)
        lab = z["label"].astype(np.int64) if lab is None else lab
    return _with_ensemble(raw), lab


def load_test(out, info, ds):
    raw, idx = {}, None
    for key in MODEL_KEYS:
        z = np.load(npz_path(out, info, key, ds))
        if idx is None:
            idx = z["idx"]
        elif not np.array_equal(idx, z["idx"]):
            raise EvalError(f"Chỉ số ảnh không khớp giữa các mô hình ({ds}, khối {info['block'] + 1}).")
        raw[key] = z["logits"]
    return idx, _with_ensemble(raw)


# ---------------------------------------------------------------- metrics tables
def _flat(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "confusion"}


def _num_cols(df):
    return [c for c in df.columns if c not in ("khoi", "system", "test", "dataset", "n") and
            pd.api.types.is_numeric_dtype(df[c])]


def add_m1(df: pd.DataFrame, group) -> pd.DataFrame:
    """M1 = mean over the four members of every metric (not an ensemble)."""
    mem = df[df["system"].isin(MEMBER_KEYS)]
    m1 = mem.groupby(group, as_index=False)[_num_cols(df) + ["n"]].mean()
    m1["system"] = "M1"
    return pd.concat([df, m1], ignore_index=True)


def summarize(df: pd.DataFrame, group) -> pd.DataFrame:
    cols = _num_cols(df)
    g = df.groupby(group, sort=False)
    mean = g[cols].mean().add_suffix("_mean")
    sd = g[cols].std(ddof=1).add_suffix("_sd")
    n = g.size().rename("n_runs")
    return pd.concat([mean, sd, n], axis=1).reset_index()


def external_rows(ds, logits, T, labels_df):
    """Metrics of one system on NEH (3 classes, DME dropped) or OCTDL (3 groups)."""
    if ds == "neh":
        lab = _labels(labels_df["label"])
        keep = lab != LABEL["DME"]
        y = np.array([{0: 0, 2: 1, 3: 2}[v] for v in lab[keep]], dtype=np.int64)

        def to3(z):
            p = softmax(z[keep])[:, [0, 2, 3]]
            return p / p.sum(axis=1, keepdims=True)
        names, mapped_pred = NEH_CLASSES, None
        prob, prob_cal = to3(logits), to3(logits / T)
    else:
        g = labels_df["group"].astype(str).str.upper().map({"AMD": 0, "DME": 1, "NO": 2, "NORMAL": 2})
        y = g.to_numpy().astype(np.int64)

        def to3(z):
            p = softmax(z)
            return np.stack([p[:, 0] + p[:, 2], p[:, 1], p[:, 3]], axis=1)
        names = OCTDL_GROUPS
        prob, prob_cal = to3(logits), to3(logits / T)
        mapped_pred = np.array([0, 1, 0, 2])[softmax(logits).argmax(axis=1)]
    m = _flat(classification_metrics(y, prob, 3, pred=mapped_pred, names=names))
    m.update(n=int(len(y)), nll=nll(y, prob), ece=ece(y, prob), nll_cal=nll(y, prob_cal),
             ece_cal=ece(y, prob_cal), T=T)
    return m


# ---------------------------------------------------------------- hypotheses
def _ci(c):
    return {"point": c["point"], "lo": c["lo"], "hi": c["hi"]}


def _verdict_diff(p, a, b):
    if p["lo"] > 0:
        return f"{a} cao hơn {b}: khoảng tin cậy 95% nằm hoàn toàn trên 0."
    if p["hi"] < 0:
        return f"{a} thấp hơn {b}: khoảng tin cậy 95% nằm hoàn toàn dưới 0."
    return f"Chưa đủ bằng chứng để phân biệt {a} với {b}: khoảng tin cậy 95% chứa 0."


def _verdict_ni(res, a, b):
    p = res["pooled"]
    if res["noninferior"]:
        return f"{a} không kém hơn {b} trong biên 1 điểm phần trăm (cận dưới {p['lo']:+.4f} > {-NI_DELTA:+.4f})."
    if p["hi"] < -NI_DELTA:
        return f"{a} kém hơn {b} vượt biên 1 điểm phần trăm (cận trên {p['hi']:+.4f} < {-NI_DELTA:+.4f})."
    return f"Chưa chứng minh được {a} không kém hơn {b} (cận dưới {p['lo']:+.4f} ≤ {-NI_DELTA:+.4f})."


def hypotheses(per_run, ext_per_run, st, blocks):
    """st: dict with y, codes, pred[(k, ts)][system], n_patients."""
    P = st["n_patients"]

    def stack(ts, system):
        keys = MEMBER_KEYS if system == "M1" else (system,)
        return np.stack([np.stack([patient_confusions(st["y"][(k, ts)], st["pred"][(k, ts)][key],
                                                       st["codes"][(k, ts)], P) for key in keys])
                         for k in blocks])

    out = {"khoi": [b + 1 for b in blocks], "bien_khong_kem": NI_DELTA, "n_boot": N_BOOT}
    for ts in TESTS:
        conf = {s: stack(ts, s) for s in MAIN}
        rows = []
        for k in blocks:
            y = st["y"][(k, ts)]
            ok2 = st["pred"][(k, ts)]["M2"] == y
            for mem in MEMBER_KEYS:
                r = mcnemar(ok2, st["pred"][(k, ts)][mem] == y)
                rows.append({"khoi": k + 1, "thanh_vien": mem, **r})
        adj = holm([r["p"] for r in rows])
        for r, a in zip(rows, adj):
            r["p_holm"] = float(a)
        better = sum(r["p_holm"] < 0.05 and r["b"] > r["c"] for r in rows)
        worse = sum(r["p_holm"] < 0.05 and r["b"] < r["c"] for r in rows)
        f1 = bootstrap_diff(conf["M2"], conf["M1"], "macro_f1", N_BOOT, BOOT_SEED)
        oa = bootstrap_diff(conf["M2"], conf["M1"], "oa", N_BOOT, BOOT_SEED)
        gt1 = {"mcnemar": rows, "so_sanh": len(rows), "m2_tot_hon_co_y_nghia": int(better),
               "m2_kem_hon_co_y_nghia": int(worse), "macro_f1_m2_tru_m1": f1, "oa_m2_tru_m1": oa,
               "ket_luan": _verdict_diff(f1["pooled"], "M2", "M1")}
        gt2 = {}
        for s in ("M3a", "M3b", "M4", "M5"):
            vs2 = bootstrap_diff(conf[s], conf["M2"], "macro_f1", N_BOOT, BOOT_SEED)
            vs1 = bootstrap_diff(conf[s], conf["M1"], "macro_f1", N_BOOT, BOOT_SEED)
            gt2[s] = {"mo_rong": s == "M5", "so_voi_M2": vs2, "so_voi_M1": vs1,
                      "ket_luan_M2": _verdict_ni(vs2, s, "M2"),
                      "ket_luan_M1": _verdict_diff(vs1["pooled"], s, "M1")}
        cal = per_run[(per_run["test"] == ts)].pivot(index="khoi", columns="system", values="ece_cal")
        gt3 = {}
        for s in ("M3a", "M3b", "M4", "M5"):
            agree = int((cal[s] <= cal["M2"]).sum())
            gt3[s] = {"ece_cal_tb": float(cal[s].mean()), "ece_cal_M2_tb": float(cal["M2"].mean()),
                      "dat": bool(cal[s].mean() <= cal["M2"].mean()),
                      "so_khoi_dong_y": agree, "tong_khoi": int(len(cal))}
        out[ts] = {"GT1": gt1, "GT2": gt2, "GT3": gt3}
    gt4 = {}
    for ds, g in ext_per_run.groupby("dataset"):
        mf = g[g["system"].isin(MAIN)].groupby("system")[["macro_f1", "oa"]].mean()
        mf = mf.sort_values("macro_f1", ascending=False)
        gt4[ds] = [{"he": s, "macro_f1_tb": float(r.macro_f1), "oa_tb": float(r.oa)} for s, r in mf.iterrows()]
    out["GT4"] = gt4
    return out


def render_conclusions(h, partial, n_blocks) -> str:
    L = ["# Kết luận kiểm định giả thuyết", ""]
    if partial:
        L += [f"> **KẾT QUẢ MỘT PHẦN**: chỉ có {n_blocks}/6 khối (khối {h['khoi']}). Chưa dùng được để kết luận cuối.", ""]
    L += [f"Tập chính: test đã bỏ bệnh nhân trùng (clean). Tập đầy đủ (full) là phân tích độ nhạy. "
          f"Bootstrap {h['n_boot']} lần theo bệnh nhân; biên không kém hơn = {h['bien_khong_kem']:.2f} macro-F1.", ""]
    for ts, title in (("clean", "Tập chính (clean)"), ("full", "Phân tích độ nhạy (full)")):
        d = h[ts]
        g1 = d["GT1"]
        f, o = g1["macro_f1_m2_tru_m1"]["pooled"], g1["oa_m2_tru_m1"]["pooled"]
        L += [f"## {title}", "", "### GT1: M2 so với M1",
              f"- McNemar M2 với từng thành viên, hiệu chỉnh Holm trên {g1['so_sanh']} phép so sánh: "
              f"M2 tốt hơn có ý nghĩa {g1['m2_tot_hon_co_y_nghia']}, kém hơn có ý nghĩa {g1['m2_kem_hon_co_y_nghia']}.",
              f"- Hiệu macro-F1 (M2 − M1): {f['point']:+.4f}, KTC 95% [{f['lo']:+.4f}; {f['hi']:+.4f}].",
              f"- Hiệu OA (M2 − M1): {o['point']:+.4f}, KTC 95% [{o['lo']:+.4f}; {o['hi']:+.4f}].",
              f"- {g1['ket_luan']}", "", "### GT2: soup/SWA so với M2"]
        for s, r in d["GT2"].items():
            p2, p1 = r["so_voi_M2"]["pooled"], r["so_voi_M1"]["pooled"]
            tag = " (mở rộng)" if r["mo_rong"] else ""
            L += [f"- {s}{tag}: so với M2 {p2['point']:+.4f} [{p2['lo']:+.4f}; {p2['hi']:+.4f}]. {r['ket_luan_M2']}",
                  f"  so với M1 {p1['point']:+.4f} [{p1['lo']:+.4f}; {p1['hi']:+.4f}]. {r['ket_luan_M1']}"]
        L += ["", "### GT3: ECE sau hiệu chỉnh nhiệt độ (M3/M4 ≤ M2)"]
        for s, r in d["GT3"].items():
            L.append(f"- {s}: {r['ece_cal_tb']:.4f} so với M2 {r['ece_cal_M2_tb']:.4f} "
                     f"({'thỏa' if r['dat'] else 'không thỏa'} theo trung bình); "
                     f"{r['so_khoi_dong_y']}/{r['tong_khoi']} khối có {s} ≤ M2.")
        L.append("")
    L += ["## GT4: xếp hạng trên tập ngoài (macro-F1 trung bình)", ""]
    for ds, rows in h["GT4"].items():
        L.append(f"- {ds}: " + " > ".join(f"{r['he']} ({r['macro_f1_tb']:.4f})" for r in rows))
    L += ["", "Kết quả được báo cáo nguyên trạng, kể cả khi giả thuyết không đạt."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- cost
def count_macs(model, size=224) -> int:
    """MACs of Conv2d and Linear layers for one image, via forward hooks."""
    import torch
    total = [0]

    def conv(m, i, o):
        total[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin(m, i, o):
        total[0] += o.numel() * m.in_features

    hooks = [m.register_forward_hook(conv) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    hooks += [m.register_forward_hook(lin) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, size, size, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    return int(total[0])


def _latency(models, device, reps=30, warmup=5):
    import torch
    x = torch.zeros(1, 3, 224, 224, device=device)
    ts = []
    with torch.no_grad():
        for i in range(warmup + reps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for m in models:
                m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def train_gpu_hours(infos) -> dict:
    """Mean single-GPU training hours per run for each system, from each run's timing.json.

    M3 reuses the four M2 members and M5 needs them as its teacher, so both carry the M2 cost.
    """
    per = []
    for i in infos:
        p = i["dir"] / "chi-so" / "timing.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text(encoding="utf-8")).get("model_train_seconds", {})
        if not set(MEMBER_KEYS) <= set(t):
            continue
        m2 = sum(t[k] for k in MEMBER_KEYS)
        own = {k: float(t.get(k) or 0.0) for k in ("M3a", "M3b", "M4", "M5")}
        per.append({"M1": m2 / 4, "M2": m2, "M3a": m2 + own["M3a"], "M3b": m2 + own["M3b"],
                    "M4": own["M4"], "M5": m2 + own["M5"]})
    return {k: float(np.mean([r[k] for r in per])) / 3600.0 for k in per[0]} if per else {}


def cost_table(infos) -> pd.DataFrame:
    import torch
    from .models import build_model
    cuda = torch.cuda.is_available()
    threads = torch.get_num_threads()
    hours = train_gpu_hours(infos)
    rows, cache = [], {}
    spec = {"M1": ("resnet50", 1), "M2": ("resnet50", 4), "M3a": ("resnet50", 1), "M3b": ("resnet50", 1),
            "M4": ("resnet50", 1), "M5": ("efficientnet_b0", 1)}
    for system, (arch, n) in spec.items():
        if (arch, n) not in cache:
            ms = [build_model(arch, pretrained=False).eval() for _ in range(n)]
            params = sum(p.numel() for m in ms for p in m.parameters())
            macs = sum(count_macs(m) for m in ms)
            cpu = _latency(ms, torch.device("cpu"))
            gpu, mem = float("nan"), float("nan")
            if cuda:
                dev = torch.device("cuda")
                gm = [m.to(dev) for m in ms]
                torch.cuda.reset_peak_memory_stats()
                gpu = _latency(gm, dev)
                mem = torch.cuda.max_memory_allocated() / 2 ** 20
                for m in gm:
                    m.to("cpu")
                torch.cuda.empty_cache()
            cache[(arch, n)] = (params, macs / 1e9, gpu, cpu, mem)
        params, gmacs, gpu, cpu, mem = cache[(arch, n)]
        rows.append({"system": system, "params": params, "gmacs": gmacs, "gpu_latency_ms_b1": gpu,
                     "cpu_latency_ms_b1": cpu, "cpu_threads": threads, "gpu_peak_mem_mib": mem,
                     "train_gpu_hours_per_run": hours.get(system, float("nan"))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main flow
def run(args, predictor=None, prepared=None, worker=None):
    out = Path(args.out)
    infos = find_result_dirs(args.runs)
    validate(infos, check_sha=worker is None)      # the parent already checked the files
    if args.blocks:
        want = {int(b) for b in args.blocks.split(",")}
        infos = [i for i in infos if i["block"] in want]
        if not infos:
            raise EvalError("Không có khối nào khớp --blocks.")
    if prepared is None:
        from .data import find_prepared, load_prepared
        prepared = load_prepared(find_prepared(Path(args.data)))
    gpus = [g for g in (args.gpus or "").split(",") if g != ""]
    argv_base = ["--data", str(args.data), "--runs", str(args.runs), "--out", str(out), "--open-test"]
    if args.blocks:
        argv_base += ["--blocks", args.blocks]
    run_inference(infos, prepared, out, predictor, gpus, argv_base, worker)
    if worker is not None:
        return None

    (out / "chi-so").mkdir(parents=True, exist_ok=True)
    kdf = prepared.kermany
    codes_all = pd.factorize(kdf["patient"].astype(str))[0]
    n_patients = int(codes_all.max()) + 1
    ky = kdf["label"].to_numpy().astype(np.int64)
    rows, ext_rows = [], []
    st = {"y": {}, "codes": {}, "pred": {}, "n_patients": n_patients}
    blocks = [i["block"] for i in infos]
    for info in infos:
        k = info["block"]
        val, vlab = load_val(info)
        T = {s: fit_temperature(val[s], vlab) for s in SYSTEMS}
        idx, logits = load_test(out, info, "kermany")
        _, clean_idx = split_rows(kdf, k)
        masks = {"full": np.ones(len(idx), bool), "clean": np.isin(idx, clean_idx)}
        for ts, mask in masks.items():
            y = ky[idx[mask]]
            st["y"][(k, ts)], st["codes"][(k, ts)] = y, codes_all[idx[mask]]
            st["pred"][(k, ts)] = {}
            for s in SYSTEMS:
                z = logits[s][mask]
                prob, prob_cal = softmax(z), softmax(z / T[s])
                m = _flat(classification_metrics(y, prob))
                m.update(khoi=k + 1, system=s, test=ts, n=int(mask.sum()), nll=nll(y, prob), ece=ece(y, prob),
                         nll_cal=nll(y, prob_cal), ece_cal=ece(y, prob_cal), T=T[s])
                rows.append(m)
                st["pred"][(k, ts)][s] = prob.argmax(axis=1)
        for ds, df in (("neh", prepared.neh), ("octdl", prepared.octdl)):
            _, lg = load_test(out, info, ds)
            for s in SYSTEMS:
                m = external_rows(ds, lg[s], T[s], df)
                m.update(khoi=k + 1, system=s, dataset=ds)
                ext_rows.append(m)

    per_run = add_m1(pd.DataFrame(rows), ["khoi", "test"])
    ext = add_m1(pd.DataFrame(ext_rows), ["khoi", "dataset"])
    for df in (per_run, ext):
        df["system"] = pd.Categorical(df["system"], list(MAIN) + list(MEMBER_KEYS), ordered=True)
    per_run = per_run.sort_values(["test", "system", "khoi"]).reset_index(drop=True)
    ext = ext.sort_values(["dataset", "system", "khoi"]).reset_index(drop=True)
    per_run["system"], ext["system"] = per_run["system"].astype(str), ext["system"].astype(str)
    cs = out / "chi-so"
    per_run.to_csv(cs / "kermany_per_run.csv", index=False, encoding="utf-8")
    summarize(per_run, ["system", "test"]).to_csv(cs / "kermany_summary.csv", index=False, encoding="utf-8")
    ext.to_csv(cs / "external_per_run.csv", index=False, encoding="utf-8")
    summarize(ext, ["system", "dataset"]).to_csv(cs / "external_summary.csv", index=False, encoding="utf-8")

    partial = len(infos) < 6
    h = hypotheses(per_run, ext, st, blocks)
    h["mot_phan"] = partial
    (cs / "gia-thuyet.json").write_text(json.dumps(h, ensure_ascii=False, indent=2, default=float),
                                        encoding="utf-8")
    (out / "ket-luan.md").write_text(render_conclusions(h, partial, len(infos)), encoding="utf-8")
    if not args.no_cost:
        cost_table(infos).to_csv(cs / "chi-phi.csv", index=False, encoding="utf-8")
    print("Đã ghi kết quả vào", out)
    return h


def build_parser():
    ap = argparse.ArgumentParser(description="Đánh giá trên tập test (chỉ mở một lần).")
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--open-test", action="store_true")
    ap.add_argument("--gpus", default="")
    ap.add_argument("--blocks", default="")
    ap.add_argument("--no-cost", action="store_true")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    return ap


def main(argv=None, predictor=None, prepared=None):
    args = build_parser().parse_args(argv)
    if not args.open_test:
        raise SystemExit("Tập test chỉ được mở sau khi cấu hình đã chốt. Thêm --open-test để xác nhận.")
    worker = None
    if args.worker:
        a, n = args.worker.split("/")
        worker = (int(a), int(n))
    try:
        return run(args, predictor=predictor, prepared=prepared, worker=worker)
    except EvalError as e:
        raise SystemExit(f"Lỗi: {e}")


if __name__ == "__main__":
    main()
