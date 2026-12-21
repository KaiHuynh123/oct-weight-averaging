"""Build the prepared data directory: 224x224 uint8 arrays + CSV metadata + split summary.

    python -m octsoup.prepare --input /kaggle/input --out /kaggle/working/data [--workers 4] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, IMG_SIZE, LABEL, TrainConfig
from .data import (assign_blocks, assign_val, neh_label, parse_kermany_name, split_summary)

EXPECTED = {"CNV": 37205, "DME": 11348, "DRUSEN": 8616, "NORMAL": 26315}
EXPECTED_TOTAL = 83484
EXPECTED_NEH = 16803
EXPECTED_OCTDL = 1710  # AMD 1231 + DME 147 + NO 332
OCTDL_GROUPS = ("AMD", "DME", "NO")
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")  # 13,243 of the 16,803 NEH-UT images are .tif
MAX_DEPTH = 8  # Kaggle mount points have changed depth over time


# ---------------------------------------------------------------- finding folders
def _subdirs(d):
    try:
        return sorted((e.name, e.path) for e in os.scandir(d) if e.is_dir())
    except OSError:
        return []


def find_dirs(root, accept, max_depth=MAX_DEPTH):
    """Breadth-first search for folders where accept(name, child_names) is true.

    Does not descend into matches or into __MACOSX; returns (depth, path) sorted.
    """
    found, queue = [], [(str(root), 0)]
    while queue:
        d, depth = queue.pop(0)
        subs = _subdirs(d)
        names = [n for n, _ in subs]
        if depth > 0 and accept(os.path.basename(d), names):
            found.append((depth, d))
            continue
        if depth >= max_depth:
            continue
        queue.extend((p, depth + 1) for n, p in subs if n.upper() != "__MACOSX")
    return sorted(found)


def _find_kermany(root):
    acc = lambda name, kids: name.strip().lower() == "oct2017" and "train" in [k.lower() for k in kids]
    hits = find_dirs(root, acc)
    if not hits:
        return None
    train = [p for n, p in _subdirs(hits[0][1]) if n.lower() == "train"][0]
    return Path(train)


def _find_neh(root):
    acc = lambda name, kids: name.lower().startswith("neh_ut") and {"CNV", "DRUSEN", "NORMAL"} <= {k.upper() for k in kids}
    hits = find_dirs(root, acc)
    return Path(hits[0][1]) if hits else None


def _find_octdl(root):
    acc = lambda name, kids: name.upper() == "OCTDL" and "AMD" in [k.upper() for k in kids]
    hits = find_dirs(root, acc)
    return Path(hits[0][1]) if hits else None


# ---------------------------------------------------------------- listing files
def _is_image(name):
    return name.lower().endswith(IMG_EXT) and not name.startswith("._")


def list_kermany(train_dir, limit=None):
    rows = []
    for c in CLASSES:
        sub = [p for n, p in _subdirs(train_dir) if n.upper() == c]
        if not sub:
            continue
        names = sorted(e.name for e in os.scandir(sub[0]) if e.is_file() and _is_image(e.name))
        if limit:
            names = names[:limit]
        for n in names:
            cls, patient, no = parse_kermany_name(n)
            rows.append(dict(relpath=f"{c}/{n}", filename=n, cls=c, label=LABEL[c],
                             patient=patient, image_no=no))
    return pd.DataFrame(rows)


def list_neh(neh_dir, limit=None):
    rows, skipped = [], []
    for fc in ("CNV", "DRUSEN", "NORMAL"):
        cdir = [p for n, p in _subdirs(neh_dir) if n.upper() == fc][0]
        files = []
        for dp, dn, fn in os.walk(cdir):
            dn.sort()
            for f in sorted(fn):
                if _is_image(f):
                    files.append(os.path.join(dp, f))
        files.sort()
        if limit:
            files = files[:limit]
        for p in files:
            rel = os.path.relpath(p, cdir)
            parts = rel.replace("\\", "/").split("/")
            lab = neh_label(parts[-1])
            if lab is None:
                skipped.append(p)
                continue
            pat = parts[0] if len(parts) > 1 else "sin-benh-nhan"
            rows.append(dict(relpath=f"{fc}/{rel}".replace("\\", "/"), label=LABEL[lab], folder_cls=fc,
                             patient=f"{fc}_{pat}"))
    return pd.DataFrame(rows), skipped


def list_octdl(octdl_dir, limit=None):
    rows = []
    for n, p in _subdirs(octdl_dir):
        if n.upper() not in OCTDL_GROUPS:
            continue
        names = sorted(e.name for e in os.scandir(p) if e.is_file() and _is_image(e.name))
        if limit:
            names = names[:limit]
        for f in names:
            parts = os.path.splitext(f)[0].split("_")
            pat = parts[1] if len(parts) >= 3 else parts[0]
            rows.append(dict(relpath=f"{n}/{f}", group=n.upper(), patient=pat))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- image processing
def preprocess(img):
    """PIL image -> (224,224) uint8 grayscale with antialiased bilinear resize."""
    from PIL import Image
    if img.format == "JPEG":
        try:
            img.draft("L", (2 * IMG_SIZE, 2 * IMG_SIZE))  # never goes below 2*IMG_SIZE per side
        except Exception:
            pass
    if img.mode.startswith(("I", "F")):
        raise ValueError(f"ảnh không phải 8 bit (mode {img.mode})")  # convert("L") would clip silently
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _load_one(args):
    """Worker: (i, path, want_md5) -> (i, array or None, md5 or None, error or None)."""
    from PIL import Image
    i, path, want_md5 = args
    try:
        with open(path, "rb") as f:
            data = f.read()
        md5 = hashlib.md5(data).hexdigest() if want_md5 else None
        with Image.open(io.BytesIO(data)) as img:
            return i, preprocess(img), md5, None
    except Exception as e:  # unreadable image: caller fills zeros
        return i, None, None, repr(e)


def build_array(paths, out_npy, workers, want_md5, label):
    """Write all images to a memmap; returns (md5 list, unreadable list)."""
    arr = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.uint8,
                                    shape=(len(paths), IMG_SIZE, IMG_SIZE))
    md5s, bad = [None] * len(paths), []
    jobs = ((i, p, want_md5) for i, p in enumerate(paths))
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        it = pool.imap_unordered(_load_one, jobs, chunksize=64) if pool else map(_load_one, jobs)
        for n, (i, a, md5, err) in enumerate(it, 1):
            if a is None:
                bad.append(dict(path=str(paths[i]), error=err))
            else:
                arr[i] = a
            md5s[i] = md5
            if n % 5000 == 0:
                print(f"  {label}: {n}/{len(paths)}", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    arr.flush()
    del arr
    return md5s, bad


# ---------------------------------------------------------------- figure
def save_example_figure(rows, arr_path, out_png):
    """One image per class, original vs preprocessed. rows: list of (class, src_path, array_row)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    arr = np.load(arr_path, mmap_mode="r")
    fig, axes = plt.subplots(2, len(rows), figsize=(2.4 * len(rows), 5.2), squeeze=False)
    for j, (c, src, i) in enumerate(rows):
        with Image.open(src) as im:
            axes[0, j].imshow(im.convert("L"), cmap="gray")
        axes[0, j].set_title(f"{c} - gốc")
        axes[1, j].imshow(arr[i], cmap="gray", vmin=0, vmax=255)
        axes[1, j].set_title(f"{c} - 224x224")
        for a in axes[:, j]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def _class_counts(df, col):
    return {str(k): int(v) for k, v in df[col].value_counts().sort_index().items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="Chỉ lấy N ảnh đầu mỗi lớp (để thử)")
    ap.add_argument("--allow-count-mismatch", action="store_true", help="Chỉ cảnh báo khi số ảnh khác dự kiến")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig()
    meta = dict(limit=a.limit, warnings=[], timings={}, unreadable=[])
    t_all = time.time()

    # ---- Kermany
    t0 = time.time()
    kdir = _find_kermany(a.input)
    if kdir is None:
        msg = "CẢNH BÁO: không tìm thấy thư mục Kermany (OCT2017 /train)."
        print(msg)
        meta["warnings"].append(msg)
    else:
        print(f"Kermany: {kdir}")
        df = list_kermany(kdir, a.limit)
        counts = _class_counts(df, "cls")
        meta["kermany_counts"] = counts
        if not a.limit and (counts != EXPECTED or len(df) != EXPECTED_TOTAL):
            msg = (f"CẢNH BÁO: số ảnh Kermany {counts} (tổng {len(df)}) khác dự kiến "
                   f"{EXPECTED} (tổng {EXPECTED_TOTAL}).")
            print(msg)
            meta["warnings"].append(msg)
        paths = [str(kdir / r.replace("/", os.sep)) for r in df["relpath"]]
        md5s, bad = build_array(paths, out / "kermany_u8.npy", a.workers, True, "Kermany")
        meta["unreadable"] += [dict(b, dataset="kermany") for b in bad]
        df["md5"] = md5s
        df["block"] = assign_blocks(df)
        df["is_val"] = assign_val(df, cfg)
        df.insert(0, "idx", np.arange(len(df)))
        df = df[["idx", "relpath", "filename", "cls", "label", "patient", "image_no",
                 "block", "is_val", "md5"]]
        df.to_csv(out / "kermany.csv", index=False, encoding="utf-8")
        summ = split_summary(df)
        summ.to_csv(out / "split_summary.csv", index=False, encoding="utf-8")
        pats = df.groupby("patient")["cls"].nunique()
        dup = int(len(df) - df["md5"].nunique())
        meta["kermany_unique_patients"] = int(len(pats))
        meta["kermany_patients_in_2plus_classes"] = int((pats >= 2).sum())
        meta["kermany_exact_duplicate_images_md5"] = dup
        meta["blocks"] = df["block"].value_counts().sort_index().astype(int).to_dict()
        meta["blocks"] = {str(k): v for k, v in meta["blocks"].items()}
        overlap = []
        from .data import run_indices
        for k in range(6):
            idx = run_indices(df, k)
            train_md5 = set(df.loc[df["block"] == k, "md5"].dropna())
            tc = df.iloc[idx["test_clean"]]["md5"]
            overlap.append(int(tc.isin(train_md5).sum()))
        meta["test_clean_md5_in_train_block_per_run"] = overlap
        meta["split_summary"] = summ.to_dict(orient="records")
        fig_rows = []
        for c in CLASSES:
            hit = df.index[df["cls"] == c]
            if len(hit):
                fig_rows.append((c, paths[hit[0]], int(hit[0])))
        try:
            save_example_figure(fig_rows, out / "kermany_u8.npy", out / "vi-du-tien-xu-ly.png")
        except Exception as e:
            meta["warnings"].append(f"Không vẽ được hình ví dụ: {e!r}")
    meta["timings"]["kermany_s"] = round(time.time() - t0, 1)

    # ---- NEH-UT
    t0 = time.time()
    ndir = _find_neh(a.input)
    if ndir is None:
        msg = "CẢNH BÁO: không tìm thấy NEH-UT."
        print(msg)
        meta["warnings"].append(msg)
    else:
        print(f"NEH-UT: {ndir}")
        nd, skipped = list_neh(ndir, a.limit)
        if skipped:
            meta["warnings"].append(f"NEH: {len(skipped)} ảnh không đọc được nhãn từ tên file, bị bỏ.")
        if not a.limit and len(nd) != EXPECTED_NEH:
            msg = f"CẢNH BÁO: số ảnh NEH-UT là {len(nd)}, dự kiến {EXPECTED_NEH}."
            print(msg)
            meta["warnings"].append(msg)
        paths = [str(ndir / r.replace("/", os.sep)) for r in nd["relpath"]]
        _, bad = build_array(paths, out / "neh_u8.npy", a.workers, False, "NEH-UT")
        meta["unreadable"] += [dict(b, dataset="neh") for b in bad]
        nd.insert(0, "idx", np.arange(len(nd)))
        nd.to_csv(out / "neh.csv", index=False, encoding="utf-8")
        meta["neh_counts"] = {CLASSES[int(k)]: v for k, v in _class_counts(nd, "label").items()}
        meta["neh_unique_patients"] = int(nd["patient"].nunique())
    meta["timings"]["neh_s"] = round(time.time() - t0, 1)

    # ---- OCTDL
    t0 = time.time()
    odir = _find_octdl(a.input)
    if odir is None:
        msg = "CẢNH BÁO: không tìm thấy OCTDL."
        print(msg)
        meta["warnings"].append(msg)
    else:
        print(f"OCTDL: {odir}")
        od = list_octdl(odir, a.limit)
        if not a.limit and len(od) != EXPECTED_OCTDL:
            msg = f"CẢNH BÁO: số ảnh OCTDL là {len(od)}, dự kiến {EXPECTED_OCTDL}."
            print(msg)
            meta["warnings"].append(msg)
        paths = [str(odir / r.replace("/", os.sep)) for r in od["relpath"]]
        _, bad = build_array(paths, out / "octdl_u8.npy", a.workers, False, "OCTDL")
        meta["unreadable"] += [dict(b, dataset="octdl") for b in bad]
        od.insert(0, "idx", np.arange(len(od)))
        od.to_csv(out / "octdl.csv", index=False, encoding="utf-8")
        meta["octdl_counts"] = _class_counts(od, "group")
        meta["octdl_unique_patients"] = int(od["patient"].nunique())
    meta["timings"]["octdl_s"] = round(time.time() - t0, 1)

    meta["timings"]["total_s"] = round(time.time() - t_all, 1)
    with open(out / "prepare_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Xong. Đã ghi vào {out} ({meta['timings']['total_s']} giây, "
          f"{len(meta['unreadable'])} ảnh lỗi).")
    missing = [n for n, d in (("Kermany", kdir), ("NEH-UT", ndir), ("OCTDL", odir)) if d is None]
    if missing:
        raise SystemExit(f"LỖI: thiếu bộ dữ liệu {', '.join(missing)}, dừng để không train trên dữ liệu thiếu.")
    wrong = [w for w in meta["warnings"] if "dự kiến" in w]
    if wrong and not a.allow_count_mismatch:
        raise SystemExit("LỖI: số ảnh không đúng dự kiến, dừng để không dùng dữ liệu sai.\n" + "\n".join(wrong))


if __name__ == "__main__":
    main()
