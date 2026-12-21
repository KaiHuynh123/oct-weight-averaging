"""Đóng gói mô hình triển khai (M3a) vào code/app/mo-hinh/.

Chọn bản M3a có macro-F1 KIỂM ĐỊNH cao nhất trong 6 khối (không dùng tập test),
tính nhiệt độ T và ngưỡng τ trên chính tập kiểm định đó.

    python package_model.py
"""
from __future__ import annotations

import csv
import datetime
import glob
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from octsoup.config import CLASSES, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE  # noqa: E402
from octsoup.metrics import confusion_matrix, fit_temperature, macro_f1_from_conf, softmax  # noqa: E402

MUC_TIEU = 0.98
OUT = Path(__file__).resolve().parent / "mo-hinh"


def choose_tau(prob, y, target=MUC_TIEU):
    """Ngưỡng nhỏ nhất trên xác suất lớn nhất sao cho độ chính xác phần được chấp nhận >= target."""
    conf = prob.max(1)
    ok = (prob.argmax(1) == y)
    for t in np.unique(conf):                       # tăng dần
        acc = ok[conf >= t].mean()
        if acc >= target:
            cov = float((conf >= t).mean())
            return float(t), cov, float(acc)
    raise ValueError("không có ngưỡng nào đạt mục tiêu độ chính xác")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def external_numbers():
    """Số đo chính của M3a (trung bình 6 lần chạy) lấy từ so-sanh/lan01-test, nếu có."""
    d = ROOT / "so-sanh" / "lan01-test"
    out = {}
    try:
        for fn, key in (("kermany_summary.csv", "kermany"), ("external_summary.csv", "ngoai")):
            for r in csv.DictReader(open(d / fn, encoding="utf-8")):
                if r["system"] != "M3a":
                    continue
                if key == "kermany" and r["test"] == "clean":
                    out["kermany"] = dict(oa=float(r["oa_mean"]), macro_f1=float(r["macro_f1_mean"]),
                                          auc=float(r["auc_macro_mean"]))
                if key == "ngoai":
                    out[r["dataset"]] = dict(oa=float(r["oa_mean"]), macro_f1=float(r["macro_f1_mean"]),
                                             auc=float(r["auc_macro_mean"]))
    except OSError:
        pass
    return out


def main():
    best = None
    for k in range(1, 7):
        run = ROOT / "runs" / f"2026-12-20_lan01_khoi{k}"
        z = np.load(run / "du-doan" / "val_M3a.npz")
        pred = z["logits"].argmax(1)
        f1 = float(macro_f1_from_conf(confusion_matrix(z["label"], pred)))
        print(f"khối {k}: macro-F1 kiểm định = {f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, k, run, z)
    f1, k, run, z = best
    logits, y = z["logits"].astype(np.float64), z["label"].astype(np.int64)
    T = fit_temperature(logits, y)
    prob = softmax(logits / T)
    tau, cov, acc = choose_tau(prob, y)
    src = glob.glob(str(run / "models" / "*M3a*.pt"))
    assert len(src) == 1, src
    OUT.mkdir(exist_ok=True)
    dst = OUT / f"M3a_khoi{k}.pt"
    shutil.copyfile(src[0], dst)
    cfg = dict(ten="M3a", phien_ban="1.0", khoi=k, run_id="lan01", lop=list(CLASSES), T=T, tau=tau,
               muc_tieu_do_chinh_xac=MUC_TIEU, do_phu_kiem_dinh=cov, do_chinh_xac_kiem_dinh=acc,
               macro_f1_kiem_dinh=f1, tep_mo_hinh=dst.name, sha256=sha256(dst), kich_thuoc_anh=IMG_SIZE,
               mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD), so_do_chinh=external_numbers(),
               ngay_dong_goi=datetime.date.today().isoformat())
    with open(OUT / "cau-hinh.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(json.dumps({a: b for a, b in cfg.items() if a != "so_do_chinh"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
