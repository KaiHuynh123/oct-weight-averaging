"""Vẽ hai hình Grad-CAM cho báo cáo vào code/app/anh-chup/ (gradcam-dung.png, gradcam-sai.png).

Lấy các ảnh đầu tiên của từng nhóm theo thứ tự trong CSV, không chọn tay.
    D:\\venvs\\oct-app\\Scripts\\python code\\app\\make_gradcam_figure.py
"""
import csv
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402
from octsoup.config import CLASSES  # noqa: E402
from octsoup.prepare import preprocess  # noqa: E402

KT = HERE / "anh-kiem-tra"
OUT = HERE / "anh-chup"
FONT = Path("C:/Windows/Fonts/segoeui.ttf")
if FONT.is_file():
    for f in ("segoeui.ttf", "segoeuib.ttf"):
        if (FONT.parent / f).is_file():
            font_manager.fontManager.addfont(str(FONT.parent / f))
    plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "figure.dpi": 220, "savefig.dpi": 220})
DISP = 384


def fmt(p):
    return f"{p * 100:.1f}".replace(".", ",") + "%"


def first_rows(csv_name, prefix, per_group=2):
    groups = OrderedDict()
    for r in csv.DictReader(open(KT / f"{csv_name}.csv", encoding="utf-8")):
        if r["nhom"].startswith(prefix):
            groups.setdefault(r["nhom"], [])
            if len(groups[r["nhom"]]) < per_group:
                groups[r["nhom"]].append(r)
    return groups


def run(bundle, folder, row):
    p = KT / folder / row["relpath"].replace("/", "__")
    with Image.open(p) as im:                         # TIFF của NEH-UT: gọi tiền xử lý trực tiếp
        u8 = preprocess(im)
        g = im.convert("L")
    s = DISP / max(g.size)
    g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BILINEAR)
    res = core.analyse(bundle, core.Prepared(u8=u8, display=np.asarray(g, dtype=np.uint8)))
    return res, core.overlay(res.display, res.cam(res.pred), 0.5)


def true_label(row):
    if "lop_dung" in row:
        return row["lop_dung"]
    if "label" in row:
        return CLASSES[int(row["label"])]
    return {"AMD": "CNV", "NO": "NORMAL"}.get(row.get("group"), row.get("group"))


def draw(items, ncols, path, captions, group_titles, cell_w=0.8):
    """items: list of (original, overlay, caption). Mỗi ô: ảnh gốc, ảnh Grad-CAM, chú thích."""
    nblocks = -(-len(items) // ncols)
    fig = plt.figure(figsize=(6.5, 0.4 + nblocks * (2 * cell_w * 0.78 + 0.62)))
    outer = fig.add_gridspec(nblocks, 1, hspace=0.12, left=0.01, right=0.99, top=0.94, bottom=0.01)
    for b in range(nblocks):
        sub = outer[b].subgridspec(3, ncols, height_ratios=[1, 1, 0.62], hspace=0.04, wspace=0.05)
        for j in range(ncols):
            k = b * ncols + j
            for i in range(3):
                ax = fig.add_subplot(sub[i, j])
                ax.axis("off")
                if k >= len(items):
                    continue
                if i == 0:
                    ax.imshow(items[k][0], cmap="gray", vmin=0, vmax=255, aspect="auto")
                    if b == 0 or True:
                        ax.set_title(group_titles[k], fontsize=8, pad=2, fontweight="bold")
                elif i == 1:
                    ax.imshow(items[k][1], aspect="auto")
                else:
                    ax.text(0.5, 0.95, items[k][2], ha="center", va="top", fontsize=8, linespacing=1.15,
                            transform=ax.transAxes)
    fig.savefig(path)
    plt.close(fig)


def main():
    bundle = core.load_bundle()
    OUT.mkdir(exist_ok=True)
    # ---- đúng
    items, titles = [], []
    for g, rows in first_rows("kermany", "dung-").items():
        for r in rows:
            res, ov = run(bundle, "kermany", r)
            items.append((res.display, ov, f"{res.label}\n{fmt(res.conf)}"))
            titles.append(true_label(r))
    draw(items, 8, OUT / "gradcam-dung.png", None, titles)
    # ---- sai
    items, titles = [], []
    for csv_name, prefix in (("kermany", "sai-"), ("neh", "neh-sai-")):
        for g, rows in first_rows(csv_name, prefix).items():
            for r in rows:
                res, ov = run(bundle, csv_name, r)
                t = true_label(r)
                items.append((res.display, ov, f"đúng: {t}\n→ đoán: {res.label}\n({fmt(res.conf)})"))
                titles.append("Kermany" if csv_name == "kermany" else "NEH-UT")
    draw(items, 6, OUT / "gradcam-sai.png", None, titles)
    print("đã vẽ", len(items), "ảnh sai")


if __name__ == "__main__":
    main()
