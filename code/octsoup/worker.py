"""One worker process = one device. Runs a list of jobs: member:SEED, swa, teacher, kd.

    python -m octsoup.worker --run-id R --block 0 --data DIR --out DIR --jobs member:11,member:33
Stdout is the worker log (the parent redirects it to nhat-ky/<name>.log).
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import data as datamod
from . import distill
from .config import MEMBER_KEYS, TrainConfig
from .engine import FoldData, evaluate
from .engine import train_model
from .models import build_model, load_model, save_model

SUBDIRS = dict(cfg="cau-hinh", models="models", preds="du-doan", metrics="chi-so", logs="nhat-ky", plots="bieu-do")


class Dirs:
    """Layout of a result dir (names fixed by the contract)."""

    def __init__(self, root):
        self.root = Path(root)
        for attr, name in SUBDIRS.items():
            setattr(self, attr, self.root / name)
        self.jobs = self.logs / "jobs"
        self.kd_tmp = self.logs / "kd_tmp"
        self.claims = self.logs / "claims"
        self.teacher = self.logs / "teacher_logits_train.npz"

    def make(self):
        for d in (self.cfg, self.models, self.preds, self.metrics, self.logs, self.plots,
                  self.jobs, self.kd_tmp, self.claims):
            d.mkdir(parents=True, exist_ok=True)


def make_cfg(smoke):
    cfg = TrainConfig()
    if smoke:
        cfg = dataclasses.replace(cfg, epochs=1, swa_epochs=1, batch_size=8)
    return cfg


def model_name(key, cfg):
    if key.startswith("M2_s"):
        return f"M2-resnet50_seed{key[4:]}"
    return {"M3a": "M3a-soup-dong-nhat", "M3b": "M3b-soup-tham-lam",
            "M4": f"M4-swa_seed{cfg.swa_seed}", "M5": f"M5-effb0_seed{cfg.kd_seed}"}[key]


def model_file(dirs, run_id, block, key, cfg, f1):
    return dirs.models / f"{run_id}_khoi{block + 1}_{model_name(key, cfg)}_valF1-{f1:.4f}.pt"


def find_model(dirs, run_id, block, key, cfg):
    pat = f"{run_id}_khoi{block + 1}_{model_name(key, cfg)}_valF1-*.pt"
    hits = sorted(glob.glob(str(dirs.models / pat)))
    if not hits:
        raise FileNotFoundError(f"Chưa có mô hình {key} trong {dirs.models}")
    return hits[-1]


def class_cover(labels, idx, n):
    """At most n rows of idx, taking an equal share of every class first (idx sorted)."""
    idx = np.sort(idx)
    if len(idx) <= n:
        return idx
    classes = np.unique(labels[idx])
    take = []
    for c in classes:
        take.extend(idx[labels[idx] == c][: max(1, n // len(classes))])
    rest = np.setdiff1d(idx, take)
    take.extend(rest[: max(0, n - len(take))])
    return np.sort(np.array(take, dtype=np.int64))


def _to_device(x, idx, device, chunk=1024):
    out = torch.empty((len(idx), x.shape[1], x.shape[2]), dtype=torch.uint8, device=device)
    for i in range(0, len(idx), chunk):
        out[i:i + chunk] = torch.from_numpy(np.ascontiguousarray(x[idx[i:i + chunk]])).to(device)
    return out


def load_fold(data_dir, block, smoke, device):
    """Training + validation images of the block on the device. Test rows are never read."""
    prep = datamod.load_prepared(data_dir)
    df = prep.kermany
    labels = df["label"].to_numpy()
    idx = datamod.run_indices(df, block)
    tr, va = np.sort(idx["train"]), np.sort(idx["val"])
    if smoke:
        tr, va = class_cover(labels, tr, 96), class_cover(labels, va, 48)
    return FoldData(x=_to_device(prep.kermany_x, tr, device),
                    y=torch.as_tensor(labels[tr], dtype=torch.long, device=device), y_np=labels[tr],
                    vx=_to_device(prep.kermany_x, va, device), vy_np=labels[va],
                    idx_train=tr, idx_val=va)


def kd_configs(cfg, grid, T, alpha):
    if grid:
        return list(itertools.product(cfg.kd_T_grid, cfg.kd_alpha_grid))
    return [(T, alpha)]


def kd_tag(T, alpha):
    return f"T{T:g}_a{alpha:g}"


class Ctx:
    def __init__(self, a, cfg, dirs, device, fold, log):
        self.a, self.cfg, self.dirs, self.device, self.fold, self.log = a, cfg, dirs, device, fold, log
        self.pretrained = not a.no_pretrained

    def digest(self):
        return self.cfg.digest()

    def finish(self, key, arch, model, seconds, path=None, extra=None):
        """Evaluate the final weights, save the .pt and a small job record for the parent."""
        v = evaluate(model, self.fold, self.cfg, self.device)
        path = path or model_file(self.dirs, self.a.run_id, self.a.block, key, self.cfg, v["macro_f1"])
        save_model(model, str(path), arch, key, self.a.block, self.a.run_id, self.digest())
        rec = dict(key=key, file=str(path), arch=arch, val_macro_f1=v["macro_f1"], val_nll=v["loss"],
                   val_oa=v["oa"], train_seconds=seconds, **(extra or {}))
        return rec


def run_member(ctx, seed):
    key = f"M2_s{seed}"
    d = ctx.dirs
    model = build_model("resnet50", ctx.pretrained, seed=seed)
    r = train_model(model, ctx.fold, ctx.cfg, seed, ctx.device, key, str(d.logs / f"history_{key}.csv"),
                    str(d.logs / f"ckpt_{key}.pt"), log=ctx.log)
    return [ctx.finish(key, "resnet50", r["model"], r["seconds"])]


def run_swa(ctx):
    d, cfg = ctx.dirs, ctx.cfg
    model = build_model("resnet50", ctx.pretrained, seed=cfg.swa_seed)
    r = train_model(model, ctx.fold, cfg, cfg.swa_seed, ctx.device, "M4", str(d.logs / "history_M4.csv"),
                    str(d.logs / "ckpt_M4.pt"), swa=True, log=ctx.log)
    return [ctx.finish("M4", "resnet50", r["model"], r["seconds"])]


def run_teacher(ctx):
    d, cfg = ctx.dirs, ctx.cfg
    members = [load_model(find_model(d, ctx.a.run_id, ctx.a.block, k, cfg), ctx.device)[0] for k in MEMBER_KEYS]
    z = distill.teacher_logits_from_members(members, ctx.fold, cfg, ctx.device)
    tmp = str(d.teacher) + ".tmp.npz"
    np.savez(tmp, idx=ctx.fold.idx_train, logits=z)
    os.replace(tmp, d.teacher)
    ctx.log(f"[teacher] đã lưu logit giáo viên {z.shape}")
    return []


def _claim(path):
    try:
        os.close(os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def run_kd(ctx):
    """Train students from the shared queue of (T, alpha) configs until nobody is left to claim."""
    d, cfg, a = ctx.dirs, ctx.cfg, ctx.a
    t0 = time.time()
    while not d.teacher.exists():
        if time.time() - t0 > 3600:
            raise TimeoutError("Không thấy logit giáo viên")
        time.sleep(3)
    zt = torch.as_tensor(np.load(d.teacher)["logits"], device=ctx.device)
    recs = []
    for T, alpha in kd_configs(cfg, a.kd_grid, a.kd_T, a.kd_alpha):
        tag = kd_tag(T, alpha)
        if not _claim(d.claims / f"{tag}.claim"):
            continue
        key = f"M5grid_{tag}"
        model = build_model("efficientnet_b0", ctx.pretrained, seed=cfg.kd_seed)
        r = train_model(model, ctx.fold, cfg, cfg.kd_seed, ctx.device, key, str(d.logs / f"history_{key}.csv"),
                        str(d.logs / f"ckpt_{key}.pt"), loss_fn=distill.make_kd_loss_fn(zt, T, alpha), log=ctx.log)
        rec = ctx.finish("M5", "efficientnet_b0", r["model"], r["seconds"], path=d.kd_tmp / f"{tag}.pt",
                         extra=dict(T=T, alpha=alpha, tag=tag))
        recs.append(rec)
        (d.jobs / f"kd_{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return recs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--kd-grid", action="store_true")
    p.add_argument("--kd-T", type=float, default=4.0)
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    def log(s):
        print(s, flush=True)

    device = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg, dirs = make_cfg(a.smoke), Dirs(a.out)
    dirs.make()
    log(f"Worker bắt đầu: jobs={a.jobs} thiết bị={device}")
    fold = load_fold(a.data, a.block, a.smoke, device)
    log(f"Đã nạp {len(fold.y_np)} ảnh huấn luyện, {len(fold.vy_np)} ảnh kiểm định")
    ctx = Ctx(a, cfg, dirs, device, fold, log)
    for job in a.jobs.split(","):
        if job.startswith("member:"):
            recs = run_member(ctx, int(job.split(":")[1]))
        elif job == "swa":
            recs = run_swa(ctx)
        elif job == "teacher":
            recs = run_teacher(ctx)
        elif job == "kd":
            recs = run_kd(ctx)
        else:
            raise ValueError(f"Job không hợp lệ: {job}")
        for r in recs:
            if r["key"] != "M5":
                (dirs.jobs / f"{r['key']}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    log("Worker xong.")


if __name__ == "__main__":
    main()
