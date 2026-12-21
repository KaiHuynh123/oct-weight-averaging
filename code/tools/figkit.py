"""Ngữ cảnh vẽ: dữ liệu đã nạp, hàm gộp theo mô hình, hàm vẽ dùng chung, lưu hình + CSV + mục lục."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
from matplotlib.colors import LinearSegmentedColormap               # noqa: E402

import figlib as F                                                  # noqa: E402
from figlib import (ACCENT, CLASSES, GRAY, INK, INK2, KEYS_OF, LBL, MODELS, OUT, fnum)  # noqa: E402

BLUE = LinearSegmentedColormap.from_list("xanh", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("phankỳ", ["#dc3c3d", "#efefef", "#257de0"])
W = 6.5                                       # bề rộng chữ của báo cáo (inch)


class Ctx:
    def __init__(self, tables, blocks):
        self.t, self.B = tables, blocks
        self.kr, self.er, self.cost, self.hyp = tables["kr"], tables["er"], tables["cost"], tables["hyp"]
        self.catalog, self.models = {}, MODELS
        cat = OUT / "so-lieu" / "_danh-muc.json"
        if cat.exists():
            self.catalog = json.loads(cat.read_text(encoding="utf-8"))

    # ---- số liệu từ CSV (đơn vị: phần trăm với tỉ lệ, giữ nguyên với số khác)
    def v(self, model, col, test="clean", scale=100.0):
        return F.vals(self.kr, model, col, test=test) * scale

    def ms(self, model, col, test="clean", scale=100.0):
        return F.mean_sd(self.v(model, col, test, scale))

    def ve(self, model, col, ds, scale=100.0):
        return F.vals(self.er, model, col, dataset=ds) * scale

    # ---- gộp theo mô hình (M1 = trung bình 4 thành viên)
    def mean_cm(self, m):
        norm, cnt = [], []
        for b in self.B:
            for key in KEYS_OF[m]:
                cm = b["cm"][key].astype(float)
                norm.append(cm / cm.sum(1, keepdims=True))
                cnt.append(cm)
        return np.mean(norm, 0), np.mean(cnt, 0)

    def mean_ext_cm(self, m, ds):
        norm, cnt = [], []
        for b in self.B:
            for key in KEYS_OF[m]:
                cm = b["ext_cm"][ds][key].astype(float)
                norm.append(cm / cm.sum(1, keepdims=True))
                cnt.append(cm)
        return np.mean(norm, 0), np.mean(cnt, 0)

    def curves(self, m, kind):
        """kind: 'roc' | 'pr' -> (mean (4,G), sd (4,G)) qua 6 lần chạy; M1: trung bình đường cong 4 thành viên."""
        per = [np.mean([b[kind][k] for k in KEYS_OF[m]], axis=0) for b in self.B]
        a = np.stack(per)
        return a.mean(0), a.std(0, ddof=1)

    def reliability(self, m, cal):
        """Trung bình qua lần chạy của (độ tự tin, độ chính xác, số ảnh) theo 15 khoảng."""
        key = "rel_cal" if cal else "rel"
        conf, acc, cnt = [], [], []
        for b in self.B:
            r = sum(b[key][k] for k in KEYS_OF[m])            # (3, 15) gộp các thành viên
            n = r[0]
            with np.errstate(invalid="ignore", divide="ignore"):
                conf.append(np.where(n > 0, r[1] / n, np.nan))
                acc.append(np.where(n > 0, r[2] / n, np.nan))
            cnt.append(n / len(KEYS_OF[m]))
        return np.nanmean(conf, 0), np.nanmean(acc, 0), np.mean(cnt, 0)

    # ---- lưu hình
    def save(self, fig, rel, says, source, data=None, group="so-sanh"):
        path = OUT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        w_in = fig.get_size_inches()[0]
        plt.close(fig)
        csv = ""
        if data is not None:
            csv = rel.replace("/", "_").replace(".png", ".csv")
            d = OUT / "so-lieu"
            d.mkdir(parents=True, exist_ok=True)
            data.to_csv(d / csv, index=False, encoding="utf-8-sig")
        self.catalog[rel] = {"nhom": group, "noi_dung": says, "nguon": source, "csv": csv, "rong_inch": round(w_in, 2)}
        d = OUT / "so-lieu"
        d.mkdir(parents=True, exist_ok=True)
        (d / "_danh-muc.json").write_text(json.dumps(self.catalog, ensure_ascii=False, indent=1), encoding="utf-8")
        print("  đã vẽ", rel, flush=True)


# ------------------------------------------------------------------ hàm vẽ dùng chung
def grid(ax, axis="y"):
    ax.grid(axis=axis, color=F.GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def ptitle(ax, text, pad=4):
    ax.set_title(text, loc="left", fontsize=8.5, fontweight="semibold", color=INK, pad=pad)


def pct_axis(ax, which="y", d=None, n=5):
    """Định dạng số trên trục với dấu phẩy; d=None: tự chọn số chữ số thập phân theo bước chia (không làm tròn sai)."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    axis = ax.yaxis if which == "y" else ax.xaxis
    if d is not None:
        axis.set_major_formatter(F.tick_fmt(d))
        return

    axis.set_major_locator(MaxNLocator(n, steps=[1, 2, 5, 10]))

    def f(v, _):
        t = np.asarray(axis.get_majorticklocs(), dtype=float)
        step = float(np.min(np.diff(t))) if len(t) > 1 else 1.0
        dd = 0
        while dd < 4 and abs(step * 10 ** dd - round(step * 10 ** dd)) > 1e-6:
            dd += 1
        return fnum(v, dd)
    axis.set_major_formatter(FuncFormatter(f))


def heat(ax, M, xt, yt, cmap=BLUE, vmin=0.0, vmax=100.0, fmt=lambda x: fnum(x, 1), fs=8.5, sub=None,
         sub_fs=8, thresh=0.55, bold_diag=False, label_x=True, label_y=True):
    """Bản đồ nhiệt có chữ trong ô; chữ trắng khi nền đậm. sub: ma trận chuỗi in dòng nhỏ bên dưới."""
    M = np.asarray(M, dtype=float)
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(xt)))
    ax.set_yticks(range(len(yt)))
    ax.set_xticklabels(xt if label_x else [], fontsize=8)
    ax.set_yticklabels(yt if label_y else [], fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(xt), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(yt), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                continue
            t = (M[i, j] - vmin) / (vmax - vmin) if vmax > vmin else 0
            if cmap is DIV:
                dark = abs(t - 0.5) * 2 > 0.8
            else:
                dark = t > thresh
            col = "white" if dark else INK
            w = "semibold" if (bold_diag and i == j) else "normal"
            if sub is None:
                ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=fs, color=col, fontweight=w)
            else:
                ax.text(j, i - 0.13, fmt(M[i, j]), ha="center", va="center", fontsize=fs, color=col, fontweight="semibold")
                ax.text(j, i + 0.22, sub[i][j], ha="center", va="center", fontsize=sub_fs, color=col)


def colorbar(fig, ax, cmap, vmin, vmax, label, ticks=None, d=0, pad=0.02, shrink=0.9, orientation="vertical"):
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, pad=pad, shrink=shrink, fraction=0.05, aspect=22, orientation=orientation)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=8)
    if ticks is not None:
        cb.set_ticks(ticks)
    cb.ax.yaxis.set_major_formatter(F.tick_fmt(d))
    cb.set_label(label, fontsize=8, color=INK2)
    return cb


def ref_line(ax, value, label=None, axis="y", va="bottom", ha="right", color=INK2, fs=8, pad=0.0):
    """Đường tham chiếu: nét đứt, màu chữ phụ, kèm tên và số."""
    if axis == "y":
        ax.axhline(value, color=color, lw=1.0, ls=(0, (6, 4)), zorder=1)
        if label:
            x = 1.0 if ha == "right" else 0.0
            ax.text(x, value, label, transform=ax.get_yaxis_transform(), ha=ha, va=va, fontsize=fs, color=color)
    else:
        ax.axvline(value, color=color, lw=1.0, ls=(0, (6, 4)), zorder=1)
        if label:
            ax.text(value, 1.0, label, transform=ax.get_xaxis_transform(), ha=ha, va="bottom", fontsize=fs, color=color)


def strip(ax, x, ys, color, size=26, jitter=0.07, mean=True, mean_w=0.32, zorder=3, marker="o", edge="white"):
    """6 chấm (6 khối) quanh vị trí x, kèm gạch trung bình."""
    ys = np.asarray(ys, dtype=float)
    xs = x + (np.arange(len(ys)) - (len(ys) - 1) / 2) * jitter
    ax.scatter(xs, ys, s=size, color=color, edgecolor=edge, linewidth=0.8, zorder=zorder, marker=marker)
    if mean:
        ax.hlines(ys.mean(), x - mean_w, x + mean_w, color=INK, lw=1.6, zorder=zorder + 1)


def spread_labels(ys, min_gap):
    """Rải nhãn theo trục y để không chồng nhau, giữ thứ tự."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    pos = out[order].copy()
    for i in range(1, len(pos)):
        if pos[i] - pos[i - 1] < min_gap:
            pos[i] = pos[i - 1] + min_gap
    shift = (pos - out[order]).mean()
    pos -= shift
    out[order] = pos
    return out


def new_fig(w=W, h=3.2, **kw):
    return plt.subplots(figsize=(w, h), **kw)


def class_legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], color=F.CLASS_COLOR[c], ls=F.CLASS_LS[c], lw=1.8, marker=F.CLASS_MARK[c],
                   markersize=4, markevery=(0.5, 1.0) if False else None, label=c) for c in CLASSES]
