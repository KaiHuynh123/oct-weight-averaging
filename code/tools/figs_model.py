"""Hình theo từng mô hình (M1..M5): 10 hình mỗi mô hình."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

import figlib as F
from figkit import (ACCENT, BLUE, CLASSES, GRAY, INK, INK2, LBL, W, colorbar, fnum, grid, heat, new_fig, pct_axis,
                    ptitle, ref_line, strip)

NOTE = {"M1": "M1 là trung bình số đo của 4 thành viên ResNet50 (không phải tổ hợp)."}
SRC = "Logit lưu trong runs/*/du-doan và runs/*_danh-gia/du-doan, tập kiểm tra sạch, 6 lần chạy"
HIST_KEYS = {"M1": F.MEMBER_KEYS, "M2": F.MEMBER_KEYS}


def _p(m, n, name):
    return f"theo-mo-hinh/{m}/{n:02d}-{name}.png"


def _n_images(cx, m):
    return int(np.mean([b["cm"][F.KEYS_OF[m][0]].sum() for b in cx.B]))


# ------------------------------------------------------------------ 02 ma trận nhầm lẫn
def fig_cm(cx, m):
    norm, cnt = cx.mean_cm(m)
    fig, ax = plt.subplots(figsize=(4.9, 4.3))
    sub = [[f"{fnum(c, 0)} ảnh" for c in row] for row in cnt]
    heat(ax, norm * 100, CLASSES, CLASSES, BLUE, 0, 100, fmt=lambda x: fnum(x, 1) + "%", fs=10, sub=sub, bold_diag=True)
    ax.set_xlabel("Lớp dự đoán")
    ax.set_ylabel("Lớp thật")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    colorbar(fig, ax, BLUE, 0, 100, "Tỉ lệ theo hàng (%)", ticks=[0, 25, 50, 75, 100])
    rows = [{"lop_that": CLASSES[i], "lop_du_doan": CLASSES[j], "ti_le_pct": norm[i, j] * 100,
             "so_anh_tb_moi_lan": cnt[i, j]} for i in range(4) for j in range(4)]
    cx.save(fig, _p(m, 2, "ma-tran-nham-lan"),
            "Ma trận nhầm lẫn chuẩn hóa theo hàng (đường chéo = độ nhạy), kèm số ảnh trung bình mỗi lần chạy.",
            SRC, pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 03 chỉ số theo lớp
def fig_class(cx, m):
    metrics = [("se", "Độ nhạy (%)", (60, 104)), ("pr", "Độ chuẩn xác (%)", (60, 104)),
               ("f1", "F1 (%)", (60, 104)), ("auc", "AUC (%)", (90, 100.9))]
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.1), sharey=True)
    rows = []
    for ax, (key, name, lim) in zip(axs, metrics):
        for i, c in enumerate(CLASSES):
            mu, sd = cx.ms(m, f"{key}_{c}")
            ax.errorbar(mu, i, xerr=sd, fmt=F.CLASS_MARK[c], color=F.CLASS_COLOR[c], ms=5.5, mec="white", mew=0.8,
                        elinewidth=1.2, capsize=2.5, zorder=3)
            rng = lim[1] - lim[0]
            ax.text(min(mu + sd, lim[1] - 0.02 * rng) + 0.03 * rng, i - 0.02, fnum(mu, 1), va="center", fontsize=8, color=INK)
            rows.append({"chi_so": key, "lop": c, "tb_pct": mu, "sd_pct": sd})
        ax.set_xlim(*lim)
        ax.set_ylim(3.6, -0.6)
        ptitle(ax, name)
        grid(ax, "x")
        pct_axis(ax, "x", 0)
        ax.set_xticks([60, 70, 80, 90, 100] if key != "auc" else [90, 95, 100])
    axs[0].set_yticks(range(4))
    axs[0].set_yticklabels(CLASSES)
    for ax in axs[1:]:
        ax.tick_params(left=False)
    fig.subplots_adjust(wspace=0.12)
    cx.save(fig, _p(m, 3, "chi-so-theo-lop"),
            "Độ nhạy, độ chuẩn xác, F1 và AUC của từng lớp (trung bình ± SD qua 6 lần chạy; trục không từ 0).",
            SRC + "; số lấy từ kermany_per_run.csv", pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 04 ROC
def fig_roc(cx, m):
    mu, sd = cx.curves(m, "roc")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.28})
    rows = []
    for ax, (xl, yl) in ((a1, ((0, 1), (0, 1.0))), (a2, ((0, 0.2), (0.6, 1.0)))):
        for i, c in enumerate(CLASSES):
            col, ls = F.CLASS_COLOR[c], F.CLASS_LS[c]
            ax.fill_between(F.FPR_GRID, np.clip(mu[i] - sd[i], 0, 1), np.clip(mu[i] + sd[i], 0, 1), color=col, alpha=0.12, lw=0)
            ax.plot(F.FPR_GRID, mu[i], color=col, ls=ls, lw=1.7)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        grid(ax, "both")
    a1.plot([0, 1], [0, 1], color=INK2, lw=0.9, ls=(0, (6, 4)))
    a1.text(0.62, 0.50, "ngẫu nhiên", fontsize=8, color=INK2, rotation=0, ha="left", va="top")
    for ax in (a1, a2):
        ax.set_xlabel("Tỉ lệ dương giả (1 − độ đặc hiệu)")
        pct_axis(ax, "x", 2 if ax is a2 else 1)
        pct_axis(ax, "y", 2 if ax is a2 else 1)
    a1.set_ylabel("Độ nhạy (tỉ lệ dương thật)")
    ptitle(a1, "Toàn cảnh")
    ptitle(a2, "Phóng to: dương giả 0–0,2")
    a2.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    a2.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    h = [Line2D([0], [0], color=F.CLASS_COLOR[c], ls=F.CLASS_LS[c], lw=1.8,
                label=f"{c} · AUC {fnum(cx.ms(m, f'auc_{c}')[0], 1)}") for c in CLASSES]
    a1.legend(handles=h, loc="lower right", fontsize=8, handlelength=2.6, labelspacing=0.3, borderaxespad=0.4)
    for i, c in enumerate(CLASSES):
        rows += [{"lop": c, "fpr": float(f), "tpr_tb": float(a), "tpr_sd": float(s)} for f, a, s in
                 zip(F.FPR_GRID[::4], mu[i][::4], sd[i][::4])]
    cx.save(fig, _p(m, 4, "roc"),
            "Đường ROC một-so-với-còn-lại cho 4 lớp (trung bình qua 6 lần chạy, dải ±SD); AUC ghi trong chú giải.",
            SRC + "; AUC từ kermany_per_run.csv; xác suất sau hiệu chuẩn nhiệt độ", pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 05 precision-recall
def fig_pr(cx, m):
    mu, sd = cx.curves(m, "pr")
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    rows = []
    for i, c in enumerate(CLASSES):
        col, ls = F.CLASS_COLOR[c], F.CLASS_LS[c]
        ax.fill_between(F.REC_GRID, np.clip(mu[i] - sd[i], 0, 1), np.clip(mu[i] + sd[i], 0, 1), color=col, alpha=0.12, lw=0)
        ax.plot(F.REC_GRID, mu[i], color=col, ls=ls, lw=1.7, label=c)
        rows += [{"lop": c, "recall": float(r), "precision_tb": float(a), "precision_sd": float(s)}
                 for r, a, s in zip(F.REC_GRID[::5], mu[i][::5], sd[i][::5])]
    ax.set_xlim(0, 1)
    ax.set_ylim(0.4, 1.01)
    grid(ax, "both")
    ax.set_xlabel("Độ nhạy (recall)")
    ax.set_ylabel("Độ chuẩn xác (precision)")
    pct_axis(ax, "x", 1)
    pct_axis(ax, "y", 1)
    ax.legend(loc="lower left", handlelength=2.6, labelspacing=0.3)
    cx.save(fig, _p(m, 5, "precision-recall"),
            "Đường precision–recall của 4 lớp (trung bình qua 6 lần chạy, dải ±SD); lớp DRUSEN là lớp khó nhất.",
            SRC + "; xác suất sau hiệu chuẩn", pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 06 độ tin cậy
def fig_rel(cx, m, return_axes=False):
    fig = plt.figure(figsize=(W, 3.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.05], hspace=0.12, wspace=0.22)
    rows = []
    for j, cal in enumerate((False, True)):
        conf, acc, cnt = cx.reliability(m, cal)
        a = fig.add_subplot(gs[0, j])
        b = fig.add_subplot(gs[1, j], sharex=a)
        centers = (np.arange(F.N_BINS) + 0.5) / F.N_BINS
        ok = cnt >= 0.5
        a.bar(centers[ok], acc[ok], width=1 / F.N_BINS * 0.86, color=ACCENT if cal else GRAY, zorder=2)
        a.plot([0, 1], [0, 1], color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=3)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1.0)
        grid(a, "y")
        a.tick_params(labelbottom=False)
        e = cx.ms(m, "ece_cal" if cal else "ece")[0]
        t = cx.ms(m, "T", scale=1.0)[0]
        ptitle(a, "Sau hiệu chuẩn nhiệt độ" if cal else "Trước hiệu chuẩn")
        a.text(0.03, 0.96, f"ECE = {fnum(e, 1)}%" + (f"  ·  T = {fnum(t, 2)}" if cal else ""), transform=a.transAxes,
               va="top", fontsize=8.5, color=INK, fontweight="semibold")
        pct_axis(a, "y", 1)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        a.yaxis.set_major_formatter(F.tick_fmt(2))
        if j == 0:
            a.set_ylabel("Độ chính xác trong khoảng")
        b.bar(centers, np.maximum(cnt, 0.3), width=1 / F.N_BINS * 0.86, color=ACCENT if cal else GRAY, zorder=2)
        b.set_yscale("log")
        b.set_ylim(0.8, 3e5)
        b.set_yticks([1, 100, 10000])
        b.yaxis.set_major_formatter(F.tick_fmt(0))
        grid(b, "y")
        b.set_xlabel("Độ tự tin dự đoán (xác suất lớp lớn nhất)")
        b.xaxis.set_major_formatter(F.tick_fmt(1))
        b.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        b.xaxis.set_major_formatter(F.tick_fmt(2))
        if j == 0:
            b.set_ylabel("Số ảnh\n(thang log)")
        for i in range(F.N_BINS):
            rows.append({"hieu_chuan": "sau" if cal else "truoc", "khoang": i + 1, "do_tu_tin_tb": conf[i],
                         "do_chinh_xac_tb": acc[i], "so_anh_tb_moi_lan": cnt[i]})
    cx.save(fig, _p(m, 6, "do-tin-cay"),
            "Biểu đồ độ tin cậy (15 khoảng) trước/sau hiệu chuẩn nhiệt độ và số ảnh theo độ tự tin; cột sát đường chéo = hiệu chuẩn tốt.",
            SRC + "; ECE, T từ kermany_per_run.csv", pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 07 theo khối
def fig_block(cx, m):
    panels = [("macro_f1", "Macro-F1 (%)", 100), ("oa", "Độ chính xác tổng (OA, %)", 100),
              ("se_DRUSEN", "Độ nhạy DRUSEN (%)", 100), ("ece_cal", "ECE sau hiệu chuẩn (%)", 100)]
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.3))
    rows = []
    for ax, (col, name, sc) in zip(axs.ravel(), panels):
        y = cx.v(m, col, scale=sc)
        mu, sd = F.mean_sd(y)
        ax.axhline(mu, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
        ax.scatter(range(1, 7), y, s=44, color=ACCENT, edgecolor="white", linewidth=0.9, zorder=3)
        pad = max((y.max() - y.min()) * 0.5, 0.25)
        ax.set_ylim(y.min() - pad, y.max() + pad)
        ax.set_xlim(0.4, 6.6)
        ax.set_xticks(range(1, 7))
        grid(ax, "y")
        pct_axis(ax, "y")
        ptitle(ax, f"{name} · TB {fnum(mu, 1)} ± {fnum(sd, 1)}")
        for k, v in enumerate(y):
            rows.append({"chi_so": col, "khoi": k + 1, "gia_tri_pct": v})
    for ax in axs[1]:
        ax.set_xlabel("Khối (lần chạy)")
    fig.text(0.5, -0.01, "Mỗi chấm là một lần chạy; đường nét đứt là trung bình 6 lần chạy; trục y không bắt đầu từ 0.",
             ha="center", fontsize=8, color=INK2)
    fig.subplots_adjust(hspace=0.45, wspace=0.28)
    cx.save(fig, _p(m, 7, "theo-khoi"),
            "Macro-F1, OA, độ nhạy DRUSEN và ECE sau hiệu chuẩn ở từng khối 1–6, kèm đường trung bình.",
            "kermany_per_run.csv (tập sạch)", pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 08 dữ liệu ngoài
def fig_ext(cx, m):
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw={"wspace": 0.38})
    rows = []
    spec = [("neh", "NEH-UT (3 lớp)", ("CNV", "DRUSEN", "NORMAL")), ("octdl", "OCTDL (3 nhóm)", ("AMD", "DME", "NORMAL"))]
    for ax, (ds, title, names) in zip(axs, spec):
        norm, cnt = cx.mean_ext_cm(m, ds)
        sub = [[fnum(c, 0) for c in row] for row in cnt]
        heat(ax, norm * 100, names, names, BLUE, 0, 100, fmt=lambda x: fnum(x, 1) + "%", fs=9, sub=sub, bold_diag=True)
        ax.set_xlabel("Lớp dự đoán")
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        ax.set_ylabel("Lớp thật")
        ax.xaxis.labelpad = 5
        mf = cx.ve(m, "macro_f1", ds)
        ax.text(0.5, -0.07, f"macro-F1 {fnum(mf.mean(), 1)} ± {fnum(mf.std(ddof=1), 1)} %", transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5, color=INK, fontweight="semibold")
        ptitle(ax, title, pad=22)
        for i in range(3):
            for j in range(3):
                rows.append({"tap": ds, "lop_that": names[i], "lop_du_doan": names[j], "ti_le_pct": norm[i, j] * 100,
                             "so_anh_tb": cnt[i, j]})
    colorbar(fig, axs, BLUE, 0, 100, "Tỉ lệ theo hàng (%)", ticks=[0, 50, 100], pad=0.03, shrink=0.8)
    cx.save(fig, _p(m, 8, "du-lieu-ngoai"),
            "Ma trận nhầm lẫn (theo hàng, kèm số ảnh) trên hai tập ngoài: NEH-UT cùng hãng máy và OCTDL khác hãng máy.",
            "Logit trong runs/*_danh-gia/du-doan (neh, octdl), không huấn luyện lại; quy ước nhóm theo evaluate.external_rows",
            pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 09 huấn luyện
def _history(k, key):
    p = F.RUNS / f"2026-12-20_lan01_khoi{k + 1}" / "nhat-ky" / f"history_{key}.csv"
    return pd.read_csv(p)


def _hist_loss_panel(ax, ep, TR, VA, gap_epoch=15, train_pos=None):
    """Mất mát huấn luyện và kiểm định trên cùng trục: đường trung bình + dải min–max; mũi tên chênh ở gap_epoch."""
    ax.fill_between(ep, TR.min(0), TR.max(0), color=INK, alpha=0.10, lw=0)
    ax.fill_between(ep, VA.min(0), VA.max(0), color=ACCENT, alpha=0.14, lw=0)
    ax.plot(ep, TR.mean(0), color=INK, lw=1.8)
    ax.plot(ep, VA.mean(0), color=ACCENT, lw=1.8)
    ax.set_ylim(0, 1.0)
    i7, i65 = list(ep).index(8), list(ep).index(5)
    x, y, ha = train_pos or (5.2, TR.mean(0)[i65] + 0.09, "center")
    ax.text(x, y, "huấn luyện", ha=ha, va="bottom", fontsize=8, color=INK)
    ax.text(8, VA.mean(0)[i7] + 0.07, "kiểm định", ha="center", va="bottom", fontsize=8, color=INK)
    gap = None
    if gap_epoch is not None:
        j = list(ep).index(gap_epoch)
        t, v = TR.mean(0)[j], VA.mean(0)[j]
        gap = v - t
        ax.annotate("", xy=(gap_epoch, v), xytext=(gap_epoch, t),
                    arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9, shrinkA=0, shrinkB=0))
        ax.text(gap_epoch - 0.5, (t + v) / 2 + 0.05, "chênh " + fnum(gap, 2), ha="right", va="center", fontsize=7.5, color=INK2)
    return gap


def _hist_metric_panel(ax, ep, OA, F1, ybottom):
    ax.fill_between(ep, F1.min(0), F1.max(0), color=ACCENT, alpha=0.14, lw=0)
    ax.plot(ep, F1.mean(0), color=ACCENT, lw=1.8)
    ax.plot(ep, OA.mean(0), color=ACCENT, lw=1.6, ls=(0, (5, 2)))
    ax.set_ylim(ybottom, 100)
    ax.text(ep.max() - 0.3, OA.mean(0)[list(ep).index(15)] + 1.2, "độ chính xác (OA)", ha="right", va="bottom", fontsize=8, color=INK)
    ax.text(ep.max() - 0.3, F1.mean(0)[list(ep).index(15)] - 1.2, "macro-F1", ha="right", va="top", fontsize=8, color=INK)


def fig_train(cx, m):
    if m in ("M3a", "M3b"):
        return _fig_train_soup(cx, m)
    members = m in ("M1", "M2")
    keys = F.MEMBER_KEYS if members else (m,)
    H = {key: [_history(k, key) for k in range(6)] for key in keys}
    runs = [h for key in keys for h in H[key]]
    ep = runs[0]["epoch"].to_numpy()
    arr = {c: np.stack([h[c].to_numpy(float) for h in runs]) for c in ("train_loss", "val_loss", "val_oa", "val_macro_f1")}
    arr["val_oa"] *= 100
    arr["val_macro_f1"] *= 100
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.8), gridspec_kw={"wspace": 0.28})
    gap = _hist_loss_panel(axs[0], ep, arr["train_loss"], arr["val_loss"], 15 if m != "M5" else None,
                           (3.3, 0.6, "left") if m == "M5" else None)
    if m == "M5":
        axs[0].text(0.97, 0.97, "Gồm thành phần chưng cất;\nepoch 1 ≈ " + fnum(arr["train_loss"][:, 0].mean(), 1) + " (ngoài khung)",
                    transform=axs[0].transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    low = min(arr["val_macro_f1"].min(), arr["val_oa"].mean(0).min())
    _hist_metric_panel(axs[1], ep, arr["val_oa"], arr["val_macro_f1"], np.floor(low / 5) * 5)
    for ax, name in zip(axs, ("Mất mát", "Chỉ số kiểm định (%)")):
        if m == "M4":
            ax.axvspan(15.5, ep.max() + 0.5, color=GRAY, alpha=0.18, lw=0)
            ax.text(17.5, 0.97, "SWA", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                    color=INK, fontweight="semibold")
        ax.set_xlim(ep.min() - 0.5, ep.max() + 0.5)
        ax.set_xticks([1, 5, 10, 15, 19] if m == "M4" else [1, 5, 10, 15])
        ax.set_xlabel("Epoch")
        ptitle(ax, name)
        grid(ax, "y")
        pct_axis(ax, "y")
    note = "Đường: trung bình " + ("24 lượt (4 thành viên × 6 khối)" if members else "6 lần chạy") + "; dải: min–max. Nhật ký không ghi độ chính xác trên tập huấn luyện."
    if m == "M4":
        note += "\nEpoch 16–19 là số đo của mô hình đang huấn luyện, chưa lấy trung bình trọng số SWA."
    if m == "M5":
        note += "\nMất mát huấn luyện của M5 gồm thành phần chưng cất nên không so trực tiếp với mất mát kiểm định."
    fig.text(0.5, -0.04, note, ha="center", va="top", fontsize=7.5, color=INK2)
    rows = []
    for c in ("train_loss", "val_loss", "val_oa", "val_macro_f1"):
        for i, e in enumerate(ep):
            rows.append({"chi_so": c, "epoch": int(e), "tb": float(arr[c][:, i].mean()), "min": float(arr[c][:, i].min()),
                         "max": float(arr[c][:, i].max())})
    cx.save(fig, _p(m, 9, "huan-luyen"),
            "Mất mát huấn luyện và kiểm định trên cùng trục; độ chính xác và macro-F1 kiểm định theo epoch (trung bình 6 khối, dải min–max). Nhật ký không ghi độ chính xác trên tập huấn luyện."
            + (" 4 epoch cuối của M4 là các epoch SWA." if m == "M4" else "")
            + (" M5: mất mát huấn luyện gồm cả thành phần chưng cất nên lớn hơn." if m == "M5" else ""),
            "runs/*/nhat-ky/history_*.csv", pd.DataFrame(rows), group=m)


def _fig_train_soup(cx, m):
    """M3a/M3b không huấn luyện: macro-F1 kiểm định của 4 thành viên và của soup ở từng khối."""
    fig, ax = plt.subplots(figsize=(W, 3.0))
    rows = []
    for k in range(6):
        vm = pd.read_csv(F.RUNS / f"2026-12-20_lan01_khoi{k + 1}" / "chi-so" / "val_metrics.csv").set_index("key")
        chosen = json.loads((F.RUNS / f"2026-12-20_lan01_khoi{k + 1}" / "chi-so" / "soup_greedy.json").read_text(encoding="utf-8"))["chosen"]
        xs = k + 1 + (np.arange(4) - 1.5) * 0.09
        for x, key in zip(xs, F.MEMBER_KEYS):
            v = vm.loc[key, "macro_f1"] * 100
            used = m == "M3b" and key in chosen
            ax.scatter(x, v, s=30, marker="o", facecolor=INK2 if used else "white", edgecolor=INK2, linewidth=1.0, zorder=3)
            rows.append({"khoi": k + 1, "mo_hinh": key, "val_macro_f1_pct": v, "duoc_giu": used})
        v = vm.loc[m, "macro_f1"] * 100
        ax.scatter(k + 1 + 0.32, v, s=70, marker="D", color=ACCENT, edgecolor="white", linewidth=0.9, zorder=4)
        rows.append({"khoi": k + 1, "mo_hinh": m, "val_macro_f1_pct": v, "duoc_giu": ""})
    ax.set_xticks(range(1, 7))
    ax.set_xlim(0.45, 6.75)
    ax.set_xlabel("Khối (lần chạy)")
    ax.set_ylabel("Macro-F1 trên tập kiểm định (%)")
    pct_axis(ax, "y")
    grid(ax, "y")
    h = [Line2D([0], [0], marker="o", ls="", mfc="white", mec=INK2, mew=1.0, label="Thành viên ResNet50 (seed 11/22/33/44)"),
         Line2D([0], [0], marker="D", ls="", color=ACCENT, ms=6.5, label=LBL[m])]
    if m == "M3b":
        h.insert(1, Line2D([0], [0], marker="o", ls="", mfc=INK2, mec=INK2, label="Thành viên được M3b giữ lại"))
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(h), fontsize=8, columnspacing=1.2,
              handletextpad=0.3)
    cx.save(fig, _p(m, 9, "huan-luyen"),
            f"{m} không huấn luyện thêm: macro-F1 kiểm định của 4 thành viên và của {m} ở từng khối (so với thành viên tốt nhất).",
            "runs/*/chi-so/val_metrics.csv, soup_greedy.json", pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 10 độ tự tin đúng/sai
def fig_conf(cx, m):
    edges = np.linspace(0.25, 1.0, 21)
    centers = (edges[:-1] + edges[1:]) / 2
    H = np.mean([sum(b["hist"][k] for k in F.KEYS_OF[m]) / len(F.KEYS_OF[m]) for b in cx.B], axis=0)   # (2, 20)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True, gridspec_kw={"wspace": 0.1})
    rows = []
    for ax, (g, name, col) in zip(axs, ((0, "Ảnh dự đoán đúng", ACCENT), (1, "Ảnh dự đoán sai", F.RED))):
        share = H[g] / H[g].sum() * 100
        ax.bar(centers, share, width=0.0375, color=col, zorder=2)
        grid(ax, "y")
        ax.set_xlim(0.25, 1.0)
        ax.set_xticks([0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(F.tick_fmt(2))
        ax.set_xlabel("Xác suất lớp lớn nhất (sau hiệu chuẩn)")
        pct_axis(ax, "y", 0)
        mean_conf = float((share * centers).sum() / share.sum())
        ptitle(ax, f"{name} · ≈ {fnum(H[g].sum(), 0)} ảnh/lần")
        ax.text(0.03, 0.93, f"độ tự tin TB ≈ {fnum(mean_conf * 100, 0)}%", transform=ax.transAxes,
                ha="left", va="top", fontsize=8, color=INK)
        for c_, s_, n_ in zip(centers, share, H[g]):
            rows.append({"nhom": name, "do_tu_tin": c_, "ti_le_trong_nhom_pct": s_, "so_anh_tb_moi_lan": n_})
    axs[0].set_ylabel("Tỉ lệ ảnh trong nhóm (%)")
    cx.save(fig, _p(m, 10, "do-tu-tin"),
            "Phân bố độ tự tin (xác suất lớn nhất sau hiệu chuẩn) của ảnh đúng và ảnh sai; ảnh sai nên tập trung ở độ tự tin thấp.",
            SRC, pd.DataFrame(rows), group=m)


# ------------------------------------------------------------------ 01 tổng hợp
def fig_summary(cx, m):
    fig = plt.figure(figsize=(10.0, 7.0))
    gt = fig.add_gridspec(1, 6, wspace=0.08, left=0.01, right=0.995, top=0.995, bottom=0.905)
    gs = fig.add_gridspec(2, 12, height_ratios=[1.18, 1.0], hspace=0.62, wspace=2.6,
                          left=0.05, right=0.995, top=0.80, bottom=0.115)
    cost = cx.cost
    tiles = [("Macro-F1", fnum(cx.ms(m, "macro_f1")[0], 1) + "%", fnum(cx.ms(m, "macro_f1")[1], 1)),
             ("Độ chính xác tổng (OA)", fnum(cx.ms(m, "oa")[0], 1) + "%", fnum(cx.ms(m, "oa")[1], 1)),
             ("AUC trung bình 4 lớp", fnum(cx.ms(m, "auc_macro")[0], 1) + "%", fnum(cx.ms(m, "auc_macro")[1], 1)),
             ("ECE sau hiệu chuẩn", fnum(cx.ms(m, "ece_cal")[0], 1) + "%", fnum(cx.ms(m, "ece_cal")[1], 1)),
             ("Chi phí tính toán", fnum(cost.loc[m, "gmacs"], 2) + " GMACs", None),
             ("Thời gian trên CPU (1 ảnh)", fnum(cost.loc[m, "cpu_latency_ms_b1"], 0) + " ms", None)]
    for i, (lab, val, sd) in enumerate(tiles):
        ax = fig.add_subplot(gt[0, i])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92, boxstyle="round,pad=0,rounding_size=0.06",
                                    transform=ax.transAxes, fc="#f4f6f8", ec="none"))
        ax.text(0.08, 0.78, lab, transform=ax.transAxes, fontsize=8, color=INK2, va="center")
        ax.text(0.08, 0.36, val, transform=ax.transAxes, fontsize=14, color=ACCENT, va="center", fontweight="semibold")
        if sd is not None:
            ax.text(0.96, 0.36, "± " + sd, transform=ax.transAxes, fontsize=8, color=INK2, va="center", ha="right")
    # ma trận nhầm lẫn
    ax = fig.add_subplot(gs[0, 0:4])
    norm, cnt = cx.mean_cm(m)
    heat(ax, norm * 100, CLASSES, CLASSES, BLUE, 0, 100, fmt=lambda x: fnum(x, 1), fs=9, bold_diag=True)
    ax.set_xlabel("Lớp dự đoán")
    ax.set_ylabel("Lớp thật")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.xaxis.labelpad = 4
    ptitle(ax, "Ma trận nhầm lẫn (% theo hàng)", pad=34)
    # chỉ số theo lớp
    ax = fig.add_subplot(gs[0, 4:8])
    for i, c in enumerate(CLASSES):
        for off, key, mk, col in ((-0.2, "se", "o", ACCENT), (0.0, "pr", "s", INK2), (0.2, "f1", "D", INK)):
            mu, sd = cx.ms(m, f"{key}_{c}")
            ax.errorbar(mu, i + off, xerr=sd, fmt=mk, color=col, ms=4.5, elinewidth=0.9, capsize=1.5, mec="white", mew=0.6)
    ax.set_yticks(range(4))
    ax.set_yticklabels(CLASSES)
    ax.set_ylim(3.6, -0.6)
    ax.set_xlim(60, 100)
    grid(ax, "x")
    pct_axis(ax, "x", 0)
    ptitle(ax, "Độ nhạy, độ chuẩn xác, F1 theo lớp (%)", pad=34)
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=ACCENT, ms=4.5, label="Độ nhạy"),
                       Line2D([0], [0], marker="s", ls="", color=INK2, ms=4.5, label="Độ chuẩn xác"),
                       Line2D([0], [0], marker="D", ls="", color=INK, ms=4.5, label="F1")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, handletextpad=0.1, columnspacing=0.8)
    # ROC
    ax = fig.add_subplot(gs[0, 8:12])
    mu, sd = cx.curves(m, "roc")
    for i, c in enumerate(CLASSES):
        ax.plot(F.FPR_GRID, mu[i], color=F.CLASS_COLOR[c], ls=F.CLASS_LS[c], lw=1.6,
                label=f"{c} · {fnum(cx.ms(m, f'auc_{c}')[0], 1)}")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (6, 4)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    grid(ax, "both")
    ax.set_xlabel("Dương giả")
    ax.set_ylabel("Độ nhạy")
    pct_axis(ax, "x", 1)
    pct_axis(ax, "y", 1)
    ax.legend(loc="lower right", fontsize=8, handlelength=2.4, labelspacing=0.25, title="Lớp · AUC (%)", title_fontsize=8)
    ptitle(ax, "Đường ROC theo lớp", pad=34)
    # độ tin cậy sau hiệu chuẩn
    ax = fig.add_subplot(gs[1, 0:4])
    conf, acc, cnt_ = cx.reliability(m, True)
    centers = (np.arange(F.N_BINS) + 0.5) / F.N_BINS
    ok = cnt_ >= 0.5
    ax.bar(centers[ok], acc[ok], width=0.057, color=ACCENT, zorder=2)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1.0, ls=(0, (6, 4)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    grid(ax, "y")
    ax.set_xlabel("Độ tự tin dự đoán")
    ax.set_ylabel("Độ chính xác")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(F.tick_fmt(1))
    ax.yaxis.set_major_formatter(F.tick_fmt(1))
    ptitle(ax, f"Độ tin cậy sau hiệu chuẩn · ECE {fnum(cx.ms(m, 'ece_cal')[0], 1)}%")
    # theo khối
    ax = fig.add_subplot(gs[1, 4:8])
    y = cx.v(m, "macro_f1")
    ax.axhline(y.mean(), color=INK2, lw=1.0, ls=(0, (6, 4)))
    ax.scatter(range(1, 7), y, s=36, color=ACCENT, edgecolor="white", linewidth=0.8, zorder=3)
    pad = max((y.max() - y.min()) * 0.6, 0.3)
    ax.set_ylim(y.min() - pad, y.max() + pad)
    ax.set_xlim(0.4, 6.6)
    ax.set_xticks(range(1, 7))
    ax.set_xlabel("Khối (lần chạy)")
    ax.set_ylabel("Macro-F1 (%)")
    grid(ax, "y")
    pct_axis(ax, "y")
    ptitle(ax, f"Macro-F1 theo 6 khối · SD {fnum(y.std(ddof=1), 1)}")
    # dữ liệu ngoài
    ax = fig.add_subplot(gs[1, 8:12])
    for i, (name, ds) in enumerate((("Nội bộ\n(4 lớp)", None), ("OCTDL\n(3 nhóm)", "octdl"), ("NEH-UT\n(3 lớp)", "neh"))):
        yy = cx.v(m, "macro_f1") if ds is None else cx.ve(m, "macro_f1", ds)
        strip(ax, i, yy, ACCENT, size=26, jitter=0.08, mean_w=0.3)
        ax.text(i, yy.max() + 3, fnum(yy.mean(), 1), ha="center", fontsize=8, color=INK, fontweight="semibold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Nội bộ\n(4 lớp)", "OCTDL\n(3 nhóm)", "NEH-UT\n(3 lớp)"])
    ax.set_xlim(-0.6, 2.6)
    lo = min(cx.ve(m, "macro_f1", "neh").min(), cx.ve(m, "macro_f1", "octdl").min())
    ax.set_ylim(max(lo - 6, 0), 100)
    ax.set_ylabel("Macro-F1 (%)")
    grid(ax, "y")
    pct_axis(ax, "y", 0)
    ptitle(ax, "Macro-F1 trên dữ liệu ngoài")
    fig.text(0.05, -0.012, f"{LBL[m]} · trung bình ± SD qua 6 lần chạy, tập kiểm tra sạch (đã bỏ bệnh nhân trùng)"
             + (" · " + NOTE[m] if m in NOTE else "") + "\nMỗi chấm = một lần chạy; gạch đen = trung bình.",
             fontsize=8, color=INK2)
    cx.save(fig, _p(m, 1, "tong-hop"),
            "Trang tổng hợp một mô hình: thẻ số, ma trận nhầm lẫn, chỉ số theo lớp, ROC, độ tin cậy, macro-F1 theo khối, dữ liệu ngoài. "
            "Trong báo cáo, hình được xoay 90° trên trang dọc ở Phụ lục.",
            "kermany_per_run.csv, external_per_run.csv, chi-phi.csv và logit lưu", None, group=m)


PER_MODEL = [("tonghop", 1, fig_summary), ("nhamlan", 2, fig_cm), ("lop", 3, fig_class), ("roc", 4, fig_roc),
             ("pr", 5, fig_pr), ("tincay", 6, fig_rel), ("khoi", 7, fig_block), ("ngoai", 8, fig_ext),
             ("huanluyen", 9, fig_train), ("dotutin", 10, fig_conf)]
