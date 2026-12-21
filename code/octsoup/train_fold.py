"""Train one block (stages A, B, C) and write the result dir described in docs/contract.md.

    python -m octsoup.train_fold --run-id lan01 --block 0 --data DIR --out DIR [--kd-grid | --kd-T 4 --kd-alpha 0.5]
Only training and validation images are ever read here (never test_full / test_clean, NEH, OCTDL).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .config import CLASSES, MEMBER_KEYS, MODEL_KEYS
from .engine import evaluate, predict_logits
from .models import download_pretrained, load_model, save_model
from .soup import barrier_table, eval_soup, greedy_soup
from .worker import Dirs, find_model, kd_configs, load_fold, make_cfg, model_file

PKG_PARENT = str(Path(__file__).resolve().parents[1])


# ---------------------------------------------------------------- worker processes
def worker_cmd(a, name, device_flag, jobs):
    cmd = [sys.executable, "-m", "octsoup.worker", "--run-id", a.run_id, "--block", str(a.block),
           "--data", a.data, "--out", a.out, "--jobs", jobs, "--device", device_flag]
    if a.smoke:
        cmd.append("--smoke")
    if a.no_pretrained:
        cmd.append("--no-pretrained")
    if a.kd_grid:
        cmd.append("--kd-grid")
    else:
        cmd += ["--kd-T", str(a.kd_T), "--kd-alpha", str(a.kd_alpha)]
    return cmd


def tail(path, n=30):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def run_stage(a, dirs, label, specs, parallel):
    """specs: [(worker_name, gpu_or_None, jobs)]. Parallel: all at once; otherwise one after another."""
    t0 = time.time()
    batches = [specs] if parallel else [[s] for s in specs]
    for batch in batches:
        procs = []
        for name, gpu, jobs in batch:
            env = dict(os.environ, PYTHONPATH=PKG_PARENT + os.pathsep + os.environ.get("PYTHONPATH", ""),
                       PYTHONIOENCODING="utf-8")
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            logf = open(dirs.logs / f"{name}.log", "w", encoding="utf-8")
            cmd = worker_cmd(a, name, "cpu" if gpu is None else "cuda", jobs)
            procs.append((name, subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env), logf))
            print(f"[{label}] chạy worker {name}: {jobs}", flush=True)
        monitor(dirs, label, procs)
    return time.time() - t0


def monitor(dirs, label, procs):
    last_print = time.time()
    while True:
        alive = False
        for name, p, _ in procs:
            rc = p.poll()
            if rc is None:
                alive = True
            elif rc != 0:
                for _, q, f in procs:
                    if q.poll() is None:
                        q.terminate()
                    f.close()
                print(f"[LỖI] worker {name} thoát với mã {rc}. 30 dòng cuối của log:", flush=True)
                print("\n".join(tail(dirs.logs / f"{name}.log")), flush=True)
                sys.exit(1)
        if not alive:
            for _, _, f in procs:
                f.close()
            return
        if time.time() - last_print >= 60:
            for name, _, _ in procs:
                lines = tail(dirs.logs / f"{name}.log", 1)
                print(f"[{label}] tiến độ {name}: {lines[0] if lines else '(chưa có log)'}", flush=True)
            last_print = time.time()
        time.sleep(2)


# ---------------------------------------------------------------- stage C helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metric_row(key, y, z):
    p = metrics.softmax(z)
    m = metrics.classification_metrics(y, p)
    row = dict(key=key, oa=m["oa"], macro_f1=m["macro_f1"])
    row.update({f"se_{c}": m[f"se_{c}"] for c in CLASSES})
    row.update(nll=metrics.nll(y, p), ece=metrics.ece(y, p))
    return row


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def select_student(a, cfg, dirs):
    """Pick the best distilled student by val macro-F1 (tie: lower val nll), write kd_grid.csv."""
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(dirs.jobs.glob("kd_*.json"))]
    expected = len(kd_configs(cfg, a.kd_grid, a.kd_T, a.kd_alpha))
    if len(recs) != expected:
        raise RuntimeError(f"Thiếu kết quả chưng cất: có {len(recs)}/{expected}")
    best = min(recs, key=lambda r: (-r["val_macro_f1"], r["val_nll"]))
    rows = [dict(T=r["T"], alpha=r["alpha"], val_macro_f1=r["val_macro_f1"], val_nll=r["val_nll"],
                 val_oa=r["val_oa"], train_seconds=r["train_seconds"], selected=int(r is best)) for r in recs]
    write_csv(dirs.metrics / "kd_grid.csv", rows)
    final = model_file(dirs, a.run_id, a.block, "M5", cfg, best["val_macro_f1"])
    shutil.move(best["file"], final)
    shutil.copyfile(dirs.logs / f"history_M5grid_{best['tag']}.csv", dirs.logs / "history_M5.csv")
    shutil.rmtree(dirs.kd_tmp, ignore_errors=True)
    return best, str(final)


def stage_c(a, cfg, dirs, device):
    t0 = time.time()
    fold = load_fold(a.data, a.block, a.smoke, device)
    files, train_sec, member_val, states = {}, {}, {}, {}
    for key in MEMBER_KEYS + ("M4",):
        rec = json.loads((dirs.jobs / f"{key}.json").read_text(encoding="utf-8"))
        files[key], train_sec[key] = rec["file"], rec["train_seconds"]
    best_kd, files["M5"] = select_student(a, cfg, dirs)
    train_sec["M5"] = best_kd["train_seconds"]

    print("[C] đánh giá 4 thành viên và tạo soup...", flush=True)
    for key in MEMBER_KEYS:
        model, payload = load_model(files[key], device)
        states[key] = payload["state_dict"]
        member_val[key] = evaluate(model, fold, cfg, device)
        del model

    t1 = time.time()
    r = eval_soup([states[k] for k in MEMBER_KEYS], "resnet50", fold, cfg, device)
    files["M3a"] = str(model_file(dirs, a.run_id, a.block, "M3a", cfg, r["macro_f1"]))
    save_model(r["model"], files["M3a"], "resnet50", "M3a", a.block, a.run_id, cfg.digest())
    train_sec["M3a"] = time.time() - t1
    del r

    t1 = time.time()
    f1s = {k: member_val[k]["macro_f1"] for k in MEMBER_KEYS}
    chosen, best, decisions = greedy_soup(
        f1s, lambda keys: eval_soup([states[k] for k in keys], "resnet50", fold, cfg, device)["macro_f1"])
    r = eval_soup([states[k] for k in chosen], "resnet50", fold, cfg, device)
    files["M3b"] = str(model_file(dirs, a.run_id, a.block, "M3b", cfg, r["macro_f1"]))
    save_model(r["model"], files["M3b"], "resnet50", "M3b", a.block, a.run_id, cfg.digest())
    train_sec["M3b"] = time.time() - t1
    del r
    (dirs.metrics / "soup_greedy.json").write_text(json.dumps(
        dict(member_val_macro_f1=f1s, chosen=chosen, final_val_macro_f1=best, decisions=decisions),
        indent=1, ensure_ascii=False), encoding="utf-8")

    print("[C] đo rào cản giữa các cặp thành viên...", flush=True)
    write_csv(dirs.metrics / "barrier.csv", barrier_table(states, member_val, "resnet50", fold, cfg, device),
              ["a", "b", "val_loss_a", "val_loss_b", "val_loss_mid", "val_f1_mid"])
    del states

    print("[C] dự đoán trên tập kiểm định cho từng mô hình...", flush=True)
    rows, member_logits, manifest = [], [], []
    for key in MODEL_KEYS:
        model, payload = load_model(files[key], device)
        z = predict_logits(model, fold.vx, np.arange(len(fold.vy_np)), device, cfg.eval_batch_size, cfg.amp)
        np.savez(dirs.preds / f"val_{key}.npz", idx=fold.idx_val, label=fold.vy_np, logits=z)
        row = metric_row(key, fold.vy_np, z)
        rows.append(row)
        if key in MEMBER_KEYS:
            member_logits.append(z)
        manifest.append(dict(key=key, file=os.path.relpath(files[key], dirs.root).replace("\\", "/"),
                             arch=payload["arch"], val_macro_f1=row["macro_f1"],
                             train_seconds=train_sec[key], sha256=sha256_file(files[key])))
        del model
    rows.append(metric_row("M2", fold.vy_np, metrics.ensemble_logits(member_logits)))   # 4-member ensemble
    write_csv(dirs.metrics / "val_metrics.csv", rows,
              ["key", "oa", "macro_f1"] + [f"se_{c}" for c in CLASSES] + ["nll", "ece"])
    (dirs.root / "manifest.json").write_text(json.dumps(
        dict(run_id=a.run_id, block=a.block, config_digest=cfg.digest(), models=manifest),
        indent=1), encoding="utf-8")
    plot_history(dirs)
    return best_kd, rows, train_sec, time.time() - t0


def plot_history(dirs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        print("[C] không có matplotlib, bỏ qua biểu đồ", flush=True)
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key in MEMBER_KEYS + ("M4", "M5"):
        p = dirs.logs / f"history_{key}.csv"
        if p.exists():
            h = pd.read_csv(p)
            axes[0].plot(h["epoch"], h["train_loss"], label=key)
            axes[1].plot(h["epoch"], h["val_macro_f1"], label=key)
    axes[0].set(title="train loss", xlabel="epoch")
    axes[1].set(title="val macro-F1", xlabel="epoch")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(dirs.plots / "history.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kd-grid", action="store_true")
    p.add_argument("--kd-T", type=float, default=4.0)
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--gpus", default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    a = p.parse_args(argv)

    cfg, dirs = make_cfg(a.smoke), Dirs(a.out)
    dirs.make()
    if a.gpus is not None:
        gpus = [int(g) for g in a.gpus.split(",") if g != ""]
    else:
        gpus = list(range(min(2, torch.cuda.device_count())))
    devs = gpus if gpus else [None]
    parallel = len(devs) >= 2

    cfg_json = dict(run_id=a.run_id, block=a.block, config=cfg.to_dict(), config_digest=cfg.digest(),
                    kd_T=None if a.kd_grid else a.kd_T, kd_alpha=None if a.kd_grid else a.kd_alpha, smoke=a.smoke)
    (dirs.cfg / "config.json").write_text(json.dumps(cfg_json, indent=1), encoding="utf-8")
    env = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
               gpus=[torch.cuda.get_device_name(g) for g in gpus] if gpus and torch.cuda.is_available() else [])
    (dirs.cfg / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    print(f"Huấn luyện khối {a.block + 1} (run {a.run_id}), thiết bị: {devs}, smoke={a.smoke}", flush=True)

    if not a.no_pretrained and os.environ.get("OCTSOUP_TINY") != "1":
        print("Tải trọng số ImageNet một lần...", flush=True)
        download_pretrained()

    g0, g1 = devs[0], devs[1] if parallel else devs[0]
    seeds = cfg.seeds
    grid_tail = ",kd" if a.kd_grid else ""
    stage_a = [("gpu0-A", g0, ",".join(f"member:{s}" for s in seeds[0::2])),
               ("gpu1-A", g1, ",".join(f"member:{s}" for s in seeds[1::2]))]
    stage_b = [("gpu0-B", g0, "swa" + grid_tail), ("gpu1-B", g1, "teacher,kd")]
    if not parallel:
        stage_b.reverse()                         # teacher + students first, then SWA
    timing = {}
    timing["stage_A_seconds"] = run_stage(a, dirs, "A", stage_a, parallel)
    timing["stage_B_seconds"] = run_stage(a, dirs, "B", stage_b, parallel)

    device = torch.device(f"cuda:{devs[0]}" if devs[0] is not None and torch.cuda.is_available() else "cpu")
    best_kd, rows, train_sec, c_sec = stage_c(a, cfg, dirs, device)
    timing.update(stage_C_seconds=c_sec, model_train_seconds=train_sec,
                  total_seconds=timing["stage_A_seconds"] + timing["stage_B_seconds"] + c_sec)
    (dirs.metrics / "timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
    cfg_json.update(kd_T=best_kd["T"], kd_alpha=best_kd["alpha"])
    (dirs.cfg / "config.json").write_text(json.dumps(cfg_json, indent=1), encoding="utf-8")
    shutil.rmtree(dirs.claims, ignore_errors=True)

    print("Kết quả trên tập kiểm định:", flush=True)
    for r in rows:
        print(f"  {r['key']:8s} OA={r['oa']:.4f} macro-F1={r['macro_f1']:.4f} NLL={r['nll']:.4f}", flush=True)
    print(f"Xong khối {a.block + 1} sau {timing['total_seconds'] / 60:.1f} phút. Thư mục: {a.out}", flush=True)


if __name__ == "__main__":
    main()
