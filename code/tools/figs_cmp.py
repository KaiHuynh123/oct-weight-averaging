"""Hình so sánh giữa các mô hình (so-sanh/01..24)."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figlib as F
from figkit import (ACCENT, BLUE, CLASSES, DIV, GRAY, INK, INK2, LBL, MODELS, W, colorbar, fnum, grid, heat, new_fig,
                    pct_axis, ptitle, spread_labels, strip)
from octsoup.report_tables import PUBLISHED
from octsoup.stats import mcnemar as mcnemar_test

LI, LACNN = PUBLISHED["4×ResNet50 (Li và cs.)"], PUBLISHED["LACNN (Fang và cs.)"]
SRC_CSV = "kermany_per_run.csv"
SRC = "Logit lưu trong runs/*/du-doan và runs/*_danh-gia/du-doan"


def _p(n, name):
    return f"so-sanh/{n:02d}-{name}.png"


def mc(m):
    return F.model_color(m)


# ------------------------------------------------------------------ 01
def c_macro(cx):
    fig, ax = new_fig(W, 3.1)
    rows = []
    allv = np.concatenate([cx.v(m, "macro_f1") for m in MODELS])
    for i, m in enumerate(MODELS):
        y = cx.v(m, "macro_f1")
        strip(ax, i, y, mc(m), size=30, jitter=0.07)
        ax.text(i, y.max() + 0.35, fnum(y.mean(), 1), ha="center", fontsize=8.5, color=INK, fontweight="semibold")
        rows += [{"mo_hinh": m, "khoi": k + 1, "macro_f1_pct": v} for k, v in enumerate(y)]
    ax.set_xticks(range(6))
    ax.set_xticklabels([F.LBL2[m] for m in MODELS])
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylim(allv.min() - 0.6, allv.max() + 1.2)
    ax.set_ylabel("Macro-F1 (%), tập sạch")
    grid(ax, "y")
    pct_axis(ax, "y")
    fig.text(0.5, -0.04, "Mỗi chấm là một lần chạy (6 khối); gạch đen là trung bình, số trên đầu là trung bình; trục y không bắt đầu từ 0.",
             ha="center", fontsize=8, color=INK2)
    cx.save(fig, _p(1, "macro-f1"), "Macro-F1 của 6 hệ trên tập kiểm tra sạch: 6 chấm (6 khối) và trung bình.", SRC_CSV, pd.DataFrame(rows))


# ------------------------------------------------------------------ 02
def c_oa_li(cx):
    fig, ax = new_fig(W, 3.1)
    rows = []
    items = [("LACNN (Fang và cs.)", LACNN["oa"], None), ("4×ResNet50 (Li và cs.)", LI["oa"], None)]
    items += [(LBL[m], None, m) for m in MODELS]
    n = len(items)
    ypos = [r + (0.6 if r >= 2 else 0) for r in range(n)]
    for yy, (name, pub, m) in zip(ypos, items):
        if pub:
            mu, sd = pub
            ax.errorbar(mu, yy, xerr=sd, fmt="o", mfc="white", mec=INK2, color=INK2, ms=6, mew=1.2, elinewidth=1.2, capsize=3, zorder=3)
        else:
            y = cx.v(m, "oa", "full")
            mu, sd = F.mean_sd(y)
            ax.scatter(y, [yy] * 6, s=14, color=mc(m), alpha=0.35, zorder=2, linewidths=0)
            ax.errorbar(mu, yy, xerr=sd, fmt="o", color=mc(m), ms=6.5, mec="white", mew=0.9, elinewidth=1.4, capsize=3, zorder=3)
        ax.text(1.005, yy, f"{fnum(mu, 1)} ± {fnum(sd, 1)}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                color=INK, fontweight="semibold" if m == "M3a" else "normal")
        rows.append({"he": name, "oa_tb_pct": mu, "oa_sd_pct": sd, "nguon": "đã công bố" if pub else "thực nghiệm này (6 lần chạy)"})
    ax.axvline(LI["oa"][0], color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
    ax.text(LI["oa"][0], 1.0, "Li và cs. 90,4", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_yticks(ypos)
    ax.set_yticklabels([i[0] for i in items])
    ax.set_ylim(n + 0.2, -0.7)
    ax.set_xlabel("Độ chính xác tổng (OA, %) trên tập kiểm tra đầy đủ")
    grid(ax, "x")
    pct_axis(ax, "x")
    fig.text(0.5, -0.05, "Chấm = trung bình, thanh = ± SD qua các lần chạy; chấm mờ là từng lần chạy. Chấm rỗng là số đã công bố.",
             ha="center", fontsize=8, color=INK2)
    cx.save(fig, _p(2, "oa-voi-li"), "OA trên tập kiểm tra đầy đủ của 6 hệ so với Li và cs. (90,4 ± 1,2) và LACNN (90,1 ± 1,4).",
            SRC_CSV + " (test=full); Li, LACNN: octsoup/report_tables.py", pd.DataFrame(rows))


# ------------------------------------------------------------------ 03
def c_ni(cx):
    gt = cx.hyp["clean"]["GT2"]
    delta = cx.hyp["bien_khong_kem"] * 100
    fig, ax = new_fig(W, 6.2)
    y = 0
    rows, yt, yl = [], [], []
    for g in ["M3a", "M3b", "M4", "M5"]:
        res = gt[g]["so_voi_M2"]
        gc = ACCENT if g == "M3a" else GRAY
        ax.text(-0.215, y, f"{g} − M2", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5, fontweight="semibold",
                color=INK)
        y += 1
        p = res["pooled"]
        pv, lo, hi = p["point"] * 100, p["lo"] * 100, p["hi"] * 100
        ax.hlines(y, lo, hi, color=INK, lw=2.0, zorder=3)
        ax.scatter(pv, y, marker="D", s=46, color=INK, zorder=4, edgecolor="white", linewidth=0.8)
        verdict = "đạt" if res["noninferior"] else "không đạt"
        ax.text(1.005, y, f"{fnum(pv, 2, True)} [{fnum(lo, 2, True)}; {fnum(hi, 2, True)}] · {verdict}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=INK)
        yt.append(y)
        yl.append("Gộp 6 khối")
        rows.append({"so_sanh": f"{g} − M2", "khoi": "gộp", "hieu_pp": pv, "ktc_thap": lo, "ktc_cao": hi})
        y += 1
        for k, r in enumerate(res["per_run"]):
            pv, lo, hi = r["point"] * 100, r["lo"] * 100, r["hi"] * 100
            ax.hlines(y, lo, hi, color=gc, lw=1.3, zorder=2)
            ax.scatter(pv, y, s=22, color=gc, zorder=3, edgecolor="white", linewidth=0.7)
            yt.append(y)
            yl.append(f"Khối {k + 1}")
            rows.append({"so_sanh": f"{g} − M2", "khoi": k + 1, "hieu_pp": pv, "ktc_thap": lo, "ktc_cao": hi})
            y += 1
        y += 0.9
    ax.axvline(0, color=INK2, lw=1.0, zorder=1)
    ax.axvline(-delta, color=F.RED, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.text(-delta, 1.0, f"biên không thua kém\n−{fnum(delta, 0)} điểm %", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8,
            color=INK2)
    ax.text(0, 1.0, "bằng M2", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=8)
    ax.set_ylim(y - 0.5, -1.0)
    ax.set_xlabel("Hiệu macro-F1 so với M2 (điểm %); khoảng = KTC 95% bootstrap")
    grid(ax, "x")
    pct_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    fig.subplots_adjust(left=0.2, right=0.66, top=0.93)
    cx.save(fig, _p(3, "khong-thua-kem"),
            "Biểu đồ khoảng: hiệu macro-F1 của M3a, M3b, M4, M5 so với M2 (gộp 6 khối và từng khối), KTC 95%, biên không thua kém −1 điểm %.",
            "gia-thuyet.json (clean, GT2.so_voi_M2)", pd.DataFrame(rows))


# ------------------------------------------------------------------ 04
def c_cm(cx):
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.9), gridspec_kw={"wspace": 0.12, "hspace": 0.42})
    rows = []
    for ax, m in zip(axs.ravel(), MODELS):
        norm, _ = cx.mean_cm(m)
        heat(ax, norm * 100, CLASSES, CLASSES, BLUE, 0, 100, fmt=lambda x: fnum(x, 1), fs=8, bold_diag=True, label_y=(ax in axs[:, 0]))
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        ptitle(ax, LBL[m].split(" · ")[0] + " · " + LBL[m].split(" · ")[1], pad=3)
        for i in range(4):
            for j in range(4):
                rows.append({"mo_hinh": m, "lop_that": CLASSES[i], "lop_du_doan": CLASSES[j], "ti_le_pct": norm[i, j] * 100})
    for ax in axs[1]:
        ax.set_xlabel("Lớp dự đoán")
    for ax in axs[:, 0]:
        ax.set_ylabel("Lớp thật")
    cx.save(fig, _p(4, "ma-tran-nham-lan"), "Ma trận nhầm lẫn (% theo hàng) của 6 hệ trên cùng thang màu.", SRC + "; tập sạch", pd.DataFrame(rows))


# ------------------------------------------------------------------ 05
def c_cmdiff(cx):
    base, _ = cx.mean_cm("M3a")
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.5), gridspec_kw={"wspace": 0.12})
    rows = []
    D = {m: (base - cx.mean_cm(m)[0]) * 100 for m in ("M1", "M2")}
    sign = np.where(np.eye(4, dtype=bool), 1.0, -1.0)
    lim = float(np.ceil(max(np.abs(D[m] * sign).max() for m in D) * 2) / 2)
    for ax, m in zip(axs, ("M1", "M2")):
        d = D[m]
        heat(ax, d * sign, CLASSES, CLASSES, DIV, -lim, lim, fmt=lambda x: "", fs=8, label_y=(m == "M1"))
        for i in range(4):
            for j in range(4):
                v = d[i, j]
                dark = abs(v * sign[i, j]) / lim > 0.8
                ax.text(j, i, fnum(v, 1, True), ha="center", va="center", fontsize=8.5, color="white" if dark else INK,
                        fontweight="semibold" if i == j else "normal")
                rows.append({"so_sanh": f"M3a − {m}", "lop_that": CLASSES[i], "lop_du_doan": CLASSES[j], "chenh_lech_pp": v})
        ax.set_xlabel("Lớp dự đoán")
        ptitle(ax, f"M3a − {m}")
    axs[0].set_ylabel("Lớp thật")
    colorbar(fig, axs, DIV, -lim, lim, "← M3a kém hơn · M3a tốt hơn →", ticks=[-lim, 0, lim], d=1, pad=0.03, shrink=0.8)
    fig.text(0.5, -0.07, "Số trong ô = chênh lệch tỉ lệ (điểm %). Xanh: M3a tốt hơn (đường chéo tăng hoặc ô nhầm lẫn giảm); đỏ: kém hơn.",
             ha="center", fontsize=8, color=INK2)
    cx.save(fig, _p(5, "chenh-lech-nham-lan"), "Chênh lệch ma trận nhầm lẫn chuẩn hóa theo hàng: M3a trừ M1 và M3a trừ M2 (điểm %).",
            SRC + "; tập sạch", pd.DataFrame(rows))


# ------------------------------------------------------------------ 06
def c_sens(cx):
    models = ("M1", "M2", "M3a")
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.7), sharey=True, gridspec_kw={"wspace": 0.14})
    rows = []
    ys = {"M1": 0, "M2": 1, "M3a": 2, "Li": 3.8, "LACNN": 4.8}
    for ax, c in zip(axs, CLASSES):
        allx = []
        for m in models:
            mu, sd = cx.ms(m, f"se_{c}", "full")
            ax.errorbar(mu, ys[m], xerr=sd, fmt="o", color=mc(m), ms=5.5, mec="white", mew=0.8, elinewidth=1.2, capsize=2.5, zorder=3)
            ax.text(mu, ys[m] - 0.38, fnum(mu, 1), ha="center", fontsize=8, color=INK)
            allx += [mu - sd, mu + sd]
            rows.append({"he": m, "lop": c, "do_nhay_tb_pct": mu, "sd_pct": sd})
        if c == "DRUSEN":
            for name, pub in (("Li", LI), ("LACNN", LACNN)):
                mu, sd = pub["se_DRUSEN"]
                ax.errorbar(mu, ys[name], xerr=sd, fmt="o", mfc="white", mec=INK2, color=INK2, ms=5.5, mew=1.1, elinewidth=1.1, capsize=2.5, zorder=3)
                ax.text(mu, ys[name] - 0.38, fnum(mu, 1), ha="center", fontsize=8, color=INK)
                allx += [mu - sd, mu + sd]
                rows.append({"he": name, "lop": c, "do_nhay_tb_pct": mu, "sd_pct": sd})
        else:
            ax.text(0.5, 0.2, "Li, LACNN:\nkhông công bố\ntheo lớp", transform=ax.transAxes, ha="center", va="center", fontsize=8, color=INK2)
        lo, hi = min(allx), max(allx)
        pad = (hi - lo) * 0.18 + 0.3
        ax.set_xlim(lo - pad, hi + pad)
        pct_axis(ax, "x", n=4)
        ptitle(ax, f"Độ nhạy {c} (%)")
        grid(ax, "x")
    axs[0].set_yticks([0, 1, 2, 3.8, 4.8])
    axs[0].set_yticklabels(["M1", "M2", "M3a", "Li và cs.", "LACNN"])
    axs[0].set_ylim(5.5, -0.8)
    fig.text(0.5, -0.06, "Tập kiểm tra đầy đủ. Chấm rỗng = số đã công bố (chỉ có cho DRUSEN). Thanh = ± SD.", ha="center", fontsize=8, color=INK2)
    cx.save(fig, _p(6, "do-nhay-theo-lop"),
            "Độ nhạy 4 lớp trên tập full của M1, M2, M3a; lớp DRUSEN có thêm số của Li và cs. (73,1 ± 6,5) và LACNN (72,5 ± 7,9).",
            SRC_CSV + " (full); Li, LACNN: octsoup/report_tables.py (chỉ có độ nhạy DRUSEN)", pd.DataFrame(rows))


# ------------------------------------------------------------------ 07
def c_heat(cx):
    cols = [("oa", "OA"), ("os", "OS"), ("op", "OP"), ("macro_f1", "Macro-F1"), ("auc_macro", "AUC"),
            ("f1_CNV", "F1\nCNV"), ("f1_DME", "F1\nDME"), ("f1_DRUSEN", "F1\nDRUSEN"), ("f1_NORMAL", "F1\nNORMAL")]
    Mx = np.array([[cx.ms(m, c)[0] for c, _ in cols] for m in MODELS])
    fig, axs = plt.subplots(2, 1, figsize=(W, 5.4), gridspec_kw={"hspace": 0.38, "height_ratios": [6, 5]})
    heat(axs[0], Mx, [c[1] for c in cols], [LBL[m] for m in MODELS], BLUE, 75, 100, fmt=lambda x: fnum(x, 1), fs=8.5)
    axs[0].xaxis.tick_top()
    ptitle(axs[0], "Giá trị (%), thang màu 75–100", pad=24)
    rest = [m for m in MODELS if m != "M2"]
    i2 = MODELS.index("M2")
    Dm = np.array([[Mx[MODELS.index(m), j] - Mx[i2, j] for j in range(len(cols))] for m in rest])
    lim = float(np.ceil(np.abs(Dm).max() * 2) / 2)
    heat(axs[1], Dm, [c[1] for c in cols], [LBL[m] for m in rest], DIV, -lim, lim, fmt=lambda x: fnum(x, 1, True), fs=8.5)
    axs[1].xaxis.tick_top()
    ptitle(axs[1], "Chênh lệch so với M2 (điểm %); xanh = cao hơn M2, đỏ = thấp hơn", pad=24)
    rows = [{"mo_hinh": m, **{c: Mx[i, j] for j, (c, _) in enumerate(cols)}} for i, m in enumerate(MODELS)]
    cx.save(fig, _p(7, "heatmap-chi-so"), "Bảng nhiệt các chỉ số (OA, OS, OP, macro-F1, AUC, F1 từng lớp) của 6 hệ và chênh lệch so với M2.",
            SRC_CSV + " (clean)", pd.DataFrame(rows))


# ------------------------------------------------------------------ 08
ROC_STYLE = {"M3a": dict(color=ACCENT, lw=2.2, ls="-", zorder=5), "M2": dict(color=INK, lw=1.5, ls="-", zorder=4),
             "M1": dict(color=GRAY, lw=1.1, ls=(0, (1, 1.3)), zorder=2), "M3b": dict(color=GRAY, lw=1.1, ls=(0, (5, 2)), zorder=2),
             "M4": dict(color=GRAY, lw=1.1, ls=(0, (5, 1.5, 1, 1.5)), zorder=2), "M5": dict(color=GRAY, lw=1.1, ls=(0, (8, 3)), zorder=2)}


def c_roc(cx):
    cur = {m: cx.curves(m, "roc")[0] for m in MODELS}
    fig, axs = plt.subplots(2, 2, figsize=(W, 5.3), gridspec_kw={"wspace": 0.3, "hspace": 0.38})
    rows = []
    for ax, (i, c) in zip(axs.ravel(), enumerate(CLASSES)):
        for m in ("M1", "M3b", "M4", "M5", "M2", "M3a"):
            ax.plot(F.FPR_GRID, cur[m][i], **ROC_STYLE[m])
        sel = F.FPR_GRID >= 0.01
        lo = np.floor(min(cur[m][i][sel].min() for m in MODELS) * 20) / 20
        ax.set_xlim(0, 0.2)
        ax.set_ylim(max(lo - 0.02, 0), 1.0)
        ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
        pct_axis(ax, "x", 2)
        pct_axis(ax, "y")
        grid(ax, "both")
        ptitle(ax, f"{c} · AUC M3a {fnum(cx.ms('M3a', f'auc_{c}')[0], 1)} · M2 {fnum(cx.ms('M2', f'auc_{c}')[0], 1)}")
        for m in MODELS:
            rows += [{"lop": c, "mo_hinh": m, "fpr": float(f), "tpr_tb": float(t)} for f, t in zip(F.FPR_GRID[:401:8], cur[m][i][:401:8])]
    for ax in axs[1]:
        ax.set_xlabel("Dương giả (1 − độ đặc hiệu)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Độ nhạy")
    h = [Line2D([0], [0], label=LBL[m], **{k: v for k, v in ROC_STYLE[m].items() if k != "zorder"}) for m in MODELS]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.03), ncol=3, fontsize=8, handlelength=2.6, columnspacing=1.2)
    cx.save(fig, _p(8, "roc"), "Đường ROC theo từng lớp (phóng góc dương giả 0–0,2): M3a xanh, M2 đen, các hệ khác xám mảnh.",
            SRC + "; xác suất sau hiệu chuẩn; trung bình 6 lần chạy", pd.DataFrame(rows))


# ------------------------------------------------------------------ 09
def c_rel(cx):
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.9), gridspec_kw={"wspace": 0.28, "hspace": 0.42})
    rows = []
    for ax, m in zip(axs.ravel(), MODELS):
        for cal, col, mk, ls in ((False, INK2, "s", (0, (4, 2))), (True, ACCENT, "o", "-")):
            conf, acc, cnt = cx.reliability(m, cal)
            ok = cnt >= 5
            ax.plot(conf[ok], acc[ok], color=col, marker=mk, ms=3.6, lw=1.3, ls=ls, mec="white", mew=0.5, zorder=3 if cal else 2)
            rows += [{"mo_hinh": m, "hieu_chuan": "sau" if cal else "truoc", "do_tu_tin": c_, "do_chinh_xac": a_} for c_, a_ in zip(conf[ok], acc[ok])]
        ax.plot([0, 1], [0, 1], color=GRAY, lw=0.9)
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.2, 1.0)
        ax.set_aspect("equal")
        grid(ax, "both")
        ptitle(ax, m + f" · ECE {fnum(cx.ms(m, 'ece')[0], 1)} → {fnum(cx.ms(m, 'ece_cal')[0], 1)}%", pad=3)
        ax.set_xticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        pct_axis(ax, "x", 2)
        pct_axis(ax, "y", 2)
    for ax in axs[1]:
        ax.set_xlabel("Độ tự tin dự đoán")
    for ax in axs[:, 0]:
        ax.set_ylabel("Độ chính xác")
    h = [Line2D([0], [0], color=INK2, marker="s", ms=4, ls=(0, (4, 2)), label="Trước hiệu chuẩn"),
         Line2D([0], [0], color=ACCENT, marker="o", ms=4, label="Sau hiệu chuẩn nhiệt độ"),
         Line2D([0], [0], color=GRAY, lw=0.9, label="Hiệu chuẩn hoàn hảo")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.04), ncol=3, fontsize=8)
    cx.save(fig, _p(9, "do-tin-cay"), "Biểu đồ độ tin cậy trước/sau hiệu chuẩn của 6 hệ; tiêu đề ghi ECE trước → sau.",
            SRC + "; chỉ vẽ khoảng có ≥ 5 ảnh mỗi lần chạy", pd.DataFrame(rows))


# ------------------------------------------------------------------ 10
def c_ece(cx):
    fig, ax = new_fig(W, 2.9)
    rows = []
    for r, m in enumerate(MODELS):
        b, a = cx.ms(m, "ece")[0], cx.ms(m, "ece_cal")[0]
        ax.hlines(r, min(a, b), max(a, b), color=F.AXIS, lw=2.0, zorder=1)
        ax.scatter(b, r, s=52, facecolor="white", edgecolor=INK2, linewidth=1.5, zorder=3)
        ax.scatter(a, r, s=52, color=ACCENT if m == "M3a" else INK, edgecolor="white", linewidth=0.8, zorder=4)
        lo, hi = (a, b) if a < b else (b, a)
        ax.text(lo - 0.25, r, fnum(lo, 1), ha="right", va="center", fontsize=8.5, color=INK)
        ax.text(hi + 0.25, r, fnum(hi, 1), ha="left", va="center", fontsize=8.5, color=INK)
        rows.append({"mo_hinh": m, "ece_truoc_pct": b, "ece_sau_pct": a})
    ax.set_yticks(range(6))
    ax.set_yticklabels([LBL[m] for m in MODELS])
    ax.set_ylim(5.6, -0.6)
    ax.set_xlim(-1.2, max(r_["ece_truoc_pct"] for r_ in rows) + 1.6)
    ax.set_xlabel("ECE (%), 15 khoảng, tập sạch")
    grid(ax, "x")
    pct_axis(ax, "x")
    h = [Line2D([0], [0], marker="o", ls="", mfc="white", mec=INK2, mew=1.4, ms=6.5, label="Trước hiệu chuẩn"),
         Line2D([0], [0], marker="o", ls="", color=INK, ms=6.5, label="Sau hiệu chuẩn nhiệt độ")]
    ax.legend(handles=h, loc="lower right", fontsize=8)
    cx.save(fig, _p(10, "ece"), "Sai số hiệu chuẩn ECE trước và sau hiệu chuẩn nhiệt độ cho 6 hệ (càng thấp càng tốt).", SRC_CSV + " (clean)", pd.DataFrame(rows))


# ------------------------------------------------------------------ 11
def c_infer(cx):
    c = cx.cost
    panels = [("params", "Số tham số (triệu)", 1e-6, 1), ("gmacs", "GMACs mỗi ảnh", 1.0, 2),
              ("cpu_latency_ms_b1", "Thời gian CPU (ms/ảnh)", 1.0, 0), ("gpu_latency_ms_b1", "Thời gian GPU (ms/ảnh)", 1.0, 1),
              ("gpu_peak_mem_mib", "Bộ nhớ GPU đỉnh (MiB)", 1.0, 0)]
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.6), gridspec_kw={"wspace": 0.55, "hspace": 0.5})
    rows = []
    for ax, (col, name, sc, d) in zip(axs.ravel(), panels):
        vals = np.array([c.loc[m, col] * sc for m in MODELS])
        base = c.loc["M2", col] * sc
        ax.barh(range(6), vals, height=0.62, color=[mc(m) for m in MODELS], zorder=2)
        for i, (m, v) in enumerate(zip(MODELS, vals)):
            ratio = base / v
            tag = "" if m == "M2" else (f"  ÷{fnum(ratio, 1)}" if ratio >= 1 else f"  ×{fnum(1 / ratio, 1)}")
            ax.text(v, i, " " + fnum(v, d) + tag, va="center", fontsize=8, color=INK)
            rows.append({"mo_hinh": m, "chi_so": col, "gia_tri": v, "ti_le_so_voi_M2": v / base})
        ax.set_xlim(0, vals.max() * 1.7)
        ax.set_yticks(range(6))
        ax.set_yticklabels(MODELS)
        ax.set_ylim(5.6, -0.6)
        grid(ax, "x")
        pct_axis(ax, "x", n=3)
        ptitle(ax, name)
    ax = axs.ravel()[5]
    ax.axis("off")
    ax.text(0, 0.95, "Cách đọc", fontsize=8.5, fontweight="semibold", va="top")
    ax.text(0, 0.82, "Cột bắt đầu từ 0.\n“÷4,0” = nhỏ hơn M2 4 lần;\n“×1,3” = lớn hơn M2 1,3 lần.\nM1, M3a, M3b, M4 cùng kiến trúc\nResNet50 nên chi phí suy luận\nbằng nhau.",
            fontsize=8, va="top", color=INK2)
    cx.save(fig, _p(11, "chi-phi-suy-luan"), "Chi phí suy luận: tham số, GMACs, thời gian CPU/GPU (1 ảnh) và bộ nhớ GPU; ghi tỉ lệ so với M2.",
            "chi-phi.csv (CPU 2 luồng, đo bằng octsoup.evaluate.cost_table)", pd.DataFrame(rows))


# ------------------------------------------------------------------ 12
def _timing():
    out = []
    for k in range(6):
        d = F.RUNS / f"2026-12-20_lan01_khoi{k + 1}" / "chi-so"
        t = json.loads((d / "timing.json").read_text(encoding="utf-8"))["model_train_seconds"]
        g = pd.read_csv(d / "kd_grid.csv")
        out.append({"members": sum(t[k_] for k_ in F.MEMBER_KEYS), **{m: t[m] for m in ("M3a", "M3b", "M4", "M5")},
                    "grid_extra": float(g.loc[g["selected"] == 0, "train_seconds"].sum())})
    return pd.DataFrame(out)


def c_train(cx):
    t = _timing().mean() / 3600
    seg = {"M1": (t.members / 4, 0, 0), "M2": (t.members, 0, 0), "M3a": (t.members, t.M3a, 0), "M3b": (t.members, t.M3b, 0),
           "M4": (0, t.M4, 0), "M5": (t.members, t.M5, t.grid_extra)}
    for m in MODELS:
        tot = seg[m][0] + seg[m][1]
        assert abs(tot - cx.cost.loc[m, "train_gpu_hours_per_run"]) < 1e-6, (m, tot)
    fig, ax = new_fig(W, 3.4)
    rows = []
    for r, m in enumerate(MODELS):
        a, b, g = seg[m]
        ax.barh(r, a, height=0.55, color=GRAY, zorder=2)
        ax.barh(r, b, left=a, height=0.55, color=ACCENT, zorder=2)
        if g:
            ax.barh(r, g, left=a + b, height=0.55, color="#cce3fd", hatch="////", edgecolor=ACCENT, linewidth=0, zorder=2)
        lab = f"{fnum(a + b, 2)} giờ" + (f"  (+{fnum(g, 2)} dò lưới)" if g else "")
        ax.text(a + b + g + 0.02, r, lab, va="center", fontsize=8.5, color=INK)
        rows.append({"mo_hinh": m, "gio_thanh_vien_dung_chung": a, "gio_rieng": b, "gio_do_luoi_chung_cat": g})
    ax.set_yticks(range(6))
    ax.set_yticklabels([LBL[m] for m in MODELS])
    ax.set_ylim(5.6, -0.6)
    ax.set_xlim(0, 1.9)
    ax.set_xlabel("Giờ GPU huấn luyện cho một lần chạy (trung bình 6 lần, 1 GPU T4)")
    grid(ax, "x")
    pct_axis(ax, "x")
    h = [Rectangle((0, 0), 1, 1, color=GRAY, label="Huấn luyện các thành viên ResNet50 (dùng chung)"),
         Rectangle((0, 0), 1, 1, color=ACCENT, label="Phần riêng của hệ"),
         Rectangle((0, 0), 1, 1, fc="#cce3fd", ec=ACCENT, hatch="////", lw=0, label="Dò lưới chưng cất: 5 cấu hình bị loại, chạy 1 lần ở khối 1, chia đều 6 lần (ngoài bảng chi phí)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.4, -0.2), fontsize=8, ncol=1, handlelength=1.4)
    cx.save(fig, _p(12, "chi-phi-huan-luyen"),
            "Giờ GPU huấn luyện mỗi lần chạy, tách phần dùng chung (4 thành viên) và phần riêng; M5 có thêm chi phí dò lưới chưng cất (chỉ khối 1 dò đủ 6 cấu hình, 5 khối còn lại dùng lại T = 4, α = 0,5; chi phí chia đều 6 lần).",
            "runs/*/chi-so/timing.json, kd_grid.csv; khớp train_gpu_hours của octsoup.evaluate", pd.DataFrame(rows))


# ------------------------------------------------------------------ 13
def c_tradeoff(cx):
    fig, ax = new_fig(W, 3.7)
    xs = {m: cx.cost.loc[m, "cpu_latency_ms_b1"] for m in MODELS}
    mus = {m: cx.ms(m, "macro_f1") for m in MODELS}
    for m in MODELS:
        ax.errorbar(xs[m], mus[m][0], yerr=mus[m][1], fmt="o", color=mc(m), ms=7, mec="white", mew=1, elinewidth=1.2, capsize=3, zorder=3)
    order = sorted(MODELS, key=lambda m: mus[m][0])
    ylab = spread_labels([mus[m][0] for m in order], 0.42)
    for m, yl in zip(order, ylab):
        right = m != "M2"
        ax.annotate(f"{LBL[m]} · {fnum(mus[m][0], 1)}%", xy=(xs[m], mus[m][0]), xytext=(xs[m] + (14 if right else -14), yl),
                    ha="left" if right else "right", va="center", fontsize=8.5, color=INK, fontweight="semibold" if m == "M3a" else "normal",
                    arrowprops=dict(arrowstyle="-", color=F.AXIS, lw=0.8, shrinkA=0, shrinkB=4, relpos=(0 if right else 1, 0.5)))
    ax.set_xlim(0, 340)
    ax.set_ylim(min(v[0] - v[1] for v in mus.values()) - 1.0, max(v[0] + v[1] for v in mus.values()) + 1.0)
    ax.set_xlabel("Thời gian suy luận trên CPU (ms/ảnh, 2 luồng), càng nhỏ càng tốt")
    ax.set_ylabel("Macro-F1 trên tập sạch (%), càng cao càng tốt")
    grid(ax, "both")
    pct_axis(ax, "x", 0)
    pct_axis(ax, "y")
    ax.annotate("Tốt hơn", xy=(0.02, 0.98), xytext=(0.16, 0.86), xycoords="axes fraction", textcoords="axes fraction", fontsize=8.5,
                color=INK2, va="top", arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0))
    fig.text(0.5, -0.03, "Chấm = trung bình, thanh = ± SD qua 6 lần chạy. M1, M3a, M3b, M4 cùng thời gian vì cùng kiến trúc ResNet50.", ha="center",
             fontsize=8, color=INK2)
    cx.save(fig, _p(13, "danh-doi"), "Đánh đổi chất lượng–chi phí: macro-F1 theo thời gian CPU; góc trên trái là tốt nhất.", SRC_CSV + ", chi-phi.csv",
            pd.DataFrame([{"mo_hinh": m, "cpu_ms": xs[m], "macro_f1_tb": mus[m][0], "sd": mus[m][1]} for m in MODELS]))


# ------------------------------------------------------------------ 14
def c_cum(cx):
    n = np.linspace(0, 100000, 101)
    c = cx.cost
    lines = [("1 ResNet50\n(M1, M3a, M3b, M4)", c.loc["M1", "cpu_latency_ms_b1"], ACCENT, "-"),
             ("Tổ hợp 4\nResNet50 (M2)", c.loc["M2", "cpu_latency_ms_b1"], INK, "-"),
             ("EfficientNet-B0 (M5)", c.loc["M5", "cpu_latency_ms_b1"], GRAY, (0, (5, 2)))]
    fig, ax = new_fig(W, 3.1)
    rows = []
    for name, ms_, col, ls in lines:
        h = n * ms_ / 3.6e6
        ax.plot(n, h, color=col, lw=2.0, ls=ls)
        ax.text(n[-1] + 1500, h[-1], f"{fnum(h[-1], 1)} giờ · {name}", va="center", fontsize=8.5, color=INK, linespacing=1.15)
        rows += [{"he": name.replace("\n", " "), "so_anh": float(a), "gio_cpu": float(b)} for a, b in zip(n[::10], h[::10])]
    ax.set_xlim(0, 145000)
    ax.set_xticks([0, 25000, 50000, 75000, 100000])
    ax.xaxis.set_major_formatter(F.tick_fmt(0))
    ax.set_ylim(0, 9)
    grid(ax, "y")
    pct_axis(ax, "y", 0)
    ax.set_xlabel("Số ảnh cần đọc")
    ax.set_ylabel("Giờ CPU tích lũy (2 luồng)")
    cx.save(fig, _p(14, "chi-phi-tich-luy"), "Giờ CPU để đọc 0–100.000 ảnh: tổ hợp 4 mô hình tốn gấp 4 lần một ResNet50 (M3a).",
            "chi-phi.csv: ms CPU đo được × số ảnh (suy luận tuần tự từng ảnh)", pd.DataFrame(rows))


# ------------------------------------------------------------------ 15
def c_ext(cx):
    fig, axs = plt.subplots(1, 3, figsize=(W, 3.6), sharey=True, gridspec_kw={"wspace": 0.12})
    rows = []
    for ax, (ds, name) in zip(axs, [(None, "Nội bộ (Kermany, 4 lớp)"), ("octdl", "OCTDL (3 nhóm)"), ("neh", "NEH-UT (3 lớp)")]):
        allv = []
        for r, m in enumerate(MODELS):
            y = cx.v(m, "macro_f1") if ds is None else cx.ve(m, "macro_f1", ds)
            allv += list(y)
            ax.scatter(y, np.full(6, r) + (np.arange(6) - 2.5) * 0.045, s=16, color=mc(m), alpha=0.9, zorder=3, linewidths=0)
            ax.vlines(y.mean(), r - 0.3, r + 0.3, color=INK, lw=1.8, zorder=4)
            ax.text(y.mean(), r - 0.4, fnum(y.mean(), 1), ha="center", va="bottom", fontsize=8, color=INK, fontweight="semibold" if m == "M3a" else "normal")
            rows += [{"tap": name, "mo_hinh": m, "khoi": k + 1, "macro_f1_pct": v} for k, v in enumerate(y)]
        pad = (max(allv) - min(allv)) * 0.12 + 0.3
        ax.set_xlim(min(allv) - pad, max(allv) + pad)
        pct_axis(ax, "x", n=4)
        ptitle(ax, name)
        grid(ax, "x")
    axs[0].set_yticks(range(6))
    axs[0].set_yticklabels([LBL[m] for m in MODELS])
    axs[0].set_ylim(5.7, -0.8)
    axs[1].set_xlabel("Macro-F1 (%)")
    fig.text(0.5, -0.08, "Mỗi chấm một lần chạy; gạch đen = trung bình. Thang trục x khác nhau giữa 3 ô; macro-F1 ngoài tính trên 3 lớp/nhóm.",
             ha="center", fontsize=8, color=INK2)
    cx.save(fig, _p(15, "du-lieu-ngoai"), "Macro-F1 nội bộ (clean) và trên hai tập ngoài OCTDL, NEH-UT của 6 hệ (6 chấm + trung bình).",
            "kermany_per_run.csv, external_per_run.csv", pd.DataFrame(rows))


# ------------------------------------------------------------------ 16
def c_extcm(cx):
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.9), gridspec_kw={"wspace": 0.15, "hspace": 0.55})
    rows = []
    names = {"neh": ("CNV", "DRUSEN", "NORMAL"), "octdl": ("AMD", "DME", "NORMAL")}
    for r, ds in enumerate(("neh", "octdl")):
        for j, m in enumerate(("M1", "M2", "M3a")):
            ax = axs[r, j]
            norm, _ = cx.mean_ext_cm(m, ds)
            heat(ax, norm * 100, names[ds], names[ds], BLUE, 0, 100, fmt=lambda x: fnum(x, 1), fs=8.5, bold_diag=True, label_y=(j == 0))
            ptitle(ax, f"{m} · " + ("NEH-UT" if ds == "neh" else "OCTDL"), pad=3)
            ax.set_xlabel("Lớp dự đoán")
            if j == 0:
                ax.set_ylabel("Lớp thật")
            for a in range(3):
                for b in range(3):
                    rows.append({"tap": ds, "mo_hinh": m, "lop_that": names[ds][a], "lop_du_doan": names[ds][b], "ti_le_pct": norm[a, b] * 100})
    colorbar(fig, axs, BLUE, 0, 100, "Tỉ lệ theo hàng (%)", ticks=[0, 50, 100], pad=0.02, shrink=0.7)
    cx.save(fig, _p(16, "nham-lan-ngoai"), "Ma trận nhầm lẫn của M1, M2, M3a trên NEH-UT (hàng trên) và OCTDL (hàng dưới), % theo hàng.",
            "logit trong runs/*_danh-gia/du-doan", pd.DataFrame(rows))


# ------------------------------------------------------------------ 17
def c_block(cx):
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"wspace": 0.45})
    rows = []
    for ax, (col, name) in zip(axs, (("macro_f1", "Macro-F1 (%)"), ("se_DRUSEN", "Độ nhạy DRUSEN (%)"))):
        M = np.array([cx.v(m, col) for m in MODELS])
        lo, hi = np.floor(M.min() / 2) * 2, np.ceil(M.max() / 2) * 2
        heat(ax, M, [str(k) for k in range(1, 7)], MODELS, BLUE, lo, hi, fmt=lambda x: fnum(x, 1), fs=8, thresh=0.6)
        ax.set_xlabel("Khối (lần chạy)")
        for i, m in enumerate(MODELS):
            ax.text(6.0, i, "±" + fnum(M[i].std(ddof=1), 1), va="center", fontsize=8, color=INK2)
            rows += [{"chi_so": col, "mo_hinh": m, "khoi": k + 1, "gia_tri_pct": M[i, k]} for k in range(6)]
        ax.text(6.0, -0.85, "SD", fontsize=8, color=INK2, va="center")
        ptitle(ax, name + f" · thang màu {fnum(lo, 0)}–{fnum(hi, 0)}", pad=8)
    cx.save(fig, _p(17, "bien-dong-khoi"), "Bảng nhiệt hệ × khối của macro-F1 và độ nhạy DRUSEN; cột phải là SD qua 6 khối.", SRC_CSV + " (clean)", pd.DataFrame(rows))


# ------------------------------------------------------------------ 18
def c_soup(cx):
    mem = np.zeros((6, 4))
    chosen = np.zeros((6, 4), bool)
    m3a, m3b = np.zeros(6), np.zeros(6)
    for k in range(6):
        d = F.RUNS / f"2026-12-20_lan01_khoi{k + 1}" / "chi-so"
        vm = pd.read_csv(d / "val_metrics.csv").set_index("key")
        sg = json.loads((d / "soup_greedy.json").read_text(encoding="utf-8"))
        for j, key in enumerate(F.MEMBER_KEYS):
            mem[k, j] = vm.loc[key, "macro_f1"] * 100
            chosen[k, j] = key in sg["chosen"]
        m3a[k], m3b[k] = vm.loc["M3a", "macro_f1"] * 100, vm.loc["M3b", "macro_f1"] * 100
    fig, ax = plt.subplots(figsize=(W, 3.3))
    full = np.column_stack([mem, m3a, m3b])
    heat(ax, full, ["seed 11", "seed 22", "seed 33", "seed 44", "M3a\n(gộp cả 4)", "M3b\n(tham lam)"], [f"Khối {k + 1}" for k in range(6)],
         BLUE, np.floor(full.min() - 0.5), 100.0, fmt=lambda x: fnum(x, 1), fs=8.5, thresh=0.62)
    rows = []
    for k in range(6):
        for j in range(4):
            if chosen[k, j]:
                ax.add_patch(Rectangle((j - 0.5, k - 0.5), 1, 1, fill=False, ec=INK, lw=2.4, zorder=5))
            rows.append({"khoi": k + 1, "thanh_vien": F.MEMBER_KEYS[j], "val_macro_f1_pct": mem[k, j], "m3b_giu_lai": bool(chosen[k, j])})
        ax.text(5.6, k, f"M3b giữ {int(chosen[k].sum())}/4", va="center", fontsize=8, color=INK2)
    ax.xaxis.tick_top()
    ptitle(ax, "Macro-F1 trên tập kiểm định (%) · khung đen = trọng số M3b giữ lại", pad=26)
    cx.save(fig, _p(18, "thanh-vien-soup"),
            "Thành viên mà M3b (soup tham lam) giữ lại ở 6 khối, kèm macro-F1 kiểm định của thành viên, M3a và M3b.",
            "runs/*/chi-so/soup_greedy.json, val_metrics.csv", pd.DataFrame(rows))


# ------------------------------------------------------------------ 19
def c_barrier(cx):
    b = pd.read_csv(F.RUNS / "2026-12-20_lan01_khoi1" / "chi-so" / "barrier.csv")
    short = lambda s: s.replace("M2_s", "seed ")
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.2), sharey=True, gridspec_kw={"wspace": 0.12, "hspace": 0.55})
    for ax, (_, r) in zip(axs.ravel(), b.iterrows()):
        ys = [r.val_loss_a, r.val_loss_mid, r.val_loss_b]
        ax.plot([0, 1, 2], ys, color=F.AXIS, lw=1.5, zorder=1)
        ax.scatter([0, 2], [ys[0], ys[2]], s=44, color=GRAY, edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter([1], [ys[1]], s=60, color=ACCENT, marker="D", edgecolor="white", linewidth=0.8, zorder=4)
        for x, v in zip((0, 1, 2), ys):
            end = x != 1
            ax.text(x, v + (0.009 if end else -0.012), fnum(v, 3), ha="center", va="bottom" if end else "top", fontsize=8, color=INK)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([short(r.a), "điểm giữa", short(r.b)], fontsize=8)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(0.06, 0.21)
        grid(ax, "y")
        pct_axis(ax, "y", 2)
    for ax in axs[:, 0]:
        ax.set_ylabel("Mất mát kiểm định")
    cx.save(fig, _p(19, "rao-can-mat-mat"),
            "Khối 1: mất mát kiểm định của hai thành viên và của trọng số trung bình hai đầu (điểm giữa) cho 6 cặp; điểm giữa thấp hơn hai đầu = không có rào cản.",
            "runs/2026-12-20_lan01_khoi1/chi-so/barrier.csv", b)


# ------------------------------------------------------------------ 20
def c_kd(cx):
    g = pd.read_csv(F.RUNS / "2026-12-20_lan01_khoi1" / "chi-so" / "kd_grid.csv")
    Ts, As = sorted(g["T"].unique()), sorted(g["alpha"].unique())
    M = np.array([[g[(g["T"] == t) & (g["alpha"] == a)]["val_macro_f1"].iloc[0] * 100 for a in As] for t in Ts])
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    heat(ax, M, [fnum(a, 1) for a in As], [f"T = {fnum(t, 0)}" for t in Ts], BLUE, M.min() - 0.3, M.max() + 0.3, fmt=lambda x: fnum(x, 2), fs=9, thresh=0.6)
    for i, t in enumerate(Ts):
        for j, a in enumerate(As):
            if g[(g["T"] == t) & (g["alpha"] == a)]["selected"].iloc[0] == 1:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=2.4, zorder=5))
    ax.set_xlabel("Trọng số α của mất mát chưng cất")
    ptitle(ax, "Macro-F1 kiểm định (%) · khung đen = cấu hình M5 dùng", pad=6)
    cx.save(fig, _p(20, "luoi-chung-cat"), "Khối 1: macro-F1 kiểm định của 6 cấu hình chưng cất (T × α); khung đen là cấu hình M5 dùng.",
            "runs/2026-12-20_lan01_khoi1/chi-so/kd_grid.csv", g)


# ------------------------------------------------------------------ 21
def c_mcnemar(cx):
    fig, ax = new_fig(W, 3.0)
    rows = []
    for k, b in enumerate(cx.B):
        o3, o2 = b["mcnemar"]["only_M3a"], b["mcnemar"]["only_M2"]
        t = mcnemar_test(np.array([True] * o3 + [False] * o2), np.array([False] * o3 + [True] * o2))
        ax.barh(k, o3, height=0.55, color=ACCENT, zorder=2)
        ax.barh(k, -o2, height=0.55, color=GRAY, zorder=2)
        ax.text(o3 + 8, k, fnum(o3, 0), va="center", fontsize=8.5, color=INK)
        ax.text(-o2 - 8, k, fnum(o2, 0), va="center", ha="right", fontsize=8.5, color=INK)
        p = t["p"]
        ptxt = "p < 0,001" if p < 0.001 else f"p = {fnum(p, 3)}"
        ax.text(1.01, k, f"{fnum(o3 - o2, 0, True)} ảnh · {ptxt}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK)
        rows.append({"khoi": k + 1, "chi_M3a_dung": o3, "chi_M2_dung": o2, "hieu": o3 - o2, "p_mcnemar": p})
    ax.axvline(0, color=INK2, lw=1.0)
    lim = max(max(r_["chi_M3a_dung"], r_["chi_M2_dung"]) for r_ in rows) * 1.2
    ax.set_xlim(-lim, lim)
    ax.set_yticks(range(6))
    ax.set_yticklabels([f"Khối {k + 1}" for k in range(6)])
    ax.set_ylim(5.6, -0.8)
    ax.set_xlabel("Số ảnh của tập sạch mà chỉ một mô hình đoán đúng")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fnum(abs(v), 0)))
    grid(ax, "x")
    ax.text(0.01, 1.02, "← chỉ M2 đúng", transform=ax.transAxes, fontsize=8.5, color=INK2, ha="left")
    ax.text(0.99, 1.02, "chỉ M3a đúng →", transform=ax.transAxes, fontsize=8.5, color=ACCENT, ha="right", fontweight="semibold")
    fig.subplots_adjust(right=0.7)
    cx.save(fig, _p(21, "mcnemar"), "Cặp ảnh bất đồng giữa M3a và M2 ở từng khối (McNemar): số ảnh chỉ M3a đúng và chỉ M2 đúng.",
            SRC + "; p từ octsoup.stats.mcnemar, chưa hiệu chỉnh đa so sánh", pd.DataFrame(rows))


# ------------------------------------------------------------------ 22
def c_risk(cx):
    b = cx.B[0]
    ts = b.get("tau_stats")
    fig, ax = new_fig(W, 3.2)
    rows = []
    for key, lbl, col, ls in (("cov_test", "Kiểm tra, tập sạch (khối 1)", ACCENT, "-"), ("cov_val", "Kiểm định (khối 1)", GRAY, (0, (5, 2)))):
        acc = b[key]["M3a"][0] * 100
        ax.plot(F.COV_GRID * 100, acc, color=col, lw=2.0, ls=ls, label=lbl)
        ax.scatter([100], [acc[-1]], s=30, color=col, zorder=4)
        rows += [{"tap": lbl, "do_phu_pct": c_ * 100, "do_chinh_xac_pct": a_} for c_, a_ in zip(F.COV_GRID[::5], acc[::5])]
    sub = "Ngưỡng τ chưa có."
    if ts:
        for nm, col, dy in (("val", GRAY, (92, 100.9)), ("test", ACCENT, (90.5, 95.0))):
            cv, ac = ts[nm]["cov"] * 100, ts[nm]["acc"] * 100
            ax.scatter([cv], [ac], s=55, marker="D", color=col, edgecolor=INK, linewidth=1.0, zorder=6)
            sep = ": " if nm == "val" else "\n"
            ax.annotate(f"τ = {fnum(ts['tau'], 3)}{sep}độ phủ {fnum(cv, 1)}%, chính xác {fnum(ac, 1)}%", xy=(cv, ac), xytext=dy,
                        fontsize=8, color=INK, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=F.AXIS, lw=0.8))
            rows.append({"tap": nm, "tau": ts["tau"], "do_phu_pct": cv, "do_chinh_xac_pct": ac})
        sub = f"Hình thoi = điểm vận hành của ứng dụng (τ = {fnum(ts['tau'], 3)}, T = {fnum(ts['T'], 3)}); chấm tròn = nhận 100% ảnh (kiểm tra {fnum(b['cov_test']['M3a'][0][-1] * 100, 1)}%, kiểm định {fnum(b['cov_val']['M3a'][0][-1] * 100, 1)}%)."
    ax.set_xlim(30, 101.5)
    ax.set_ylim(top=101.5)
    ax.set_xlabel("Độ phủ: tỉ lệ ảnh được hệ nhận (xếp theo độ tự tin giảm dần, %)")
    ax.set_ylabel("Độ chính xác trên ảnh được nhận (%)")
    grid(ax, "both")
    pct_axis(ax, "x", 0)
    pct_axis(ax, "y")
    ax.legend(loc="lower left", fontsize=8)
    fig.text(0.5, -0.04, sub, ha="center", fontsize=8, color=INK2)
    cx.save(fig, _p(22, "rui-ro-do-phu"),
            "M3a khối 1 (mô hình triển khai): độ chính xác trên phần ảnh được nhận theo độ phủ, kèm điểm vận hành τ của ứng dụng.",
            "logit M3a khối 1, T và τ đọc từ code/app/mo-hinh/cau-hinh.json", pd.DataFrame(rows))


# ------------------------------------------------------------------ 23
def c_lr(cx):
    h1 = pd.read_csv(F.RUNS / "2026-12-20_lan01_khoi1" / "nhat-ky" / "history_M2_s11.csv")
    h4 = pd.read_csv(F.RUNS / "2026-12-20_lan01_khoi1" / "nhat-ky" / "history_M4.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True, gridspec_kw={"wspace": 0.1, "width_ratios": [15, 19]})
    for ax, h, title in ((axs[0], h1, "Lịch thường (M2, M5): 15 epoch"), (axs[1], h4, "Lịch SWA (M4): 15 + 4 epoch")):
        ax.plot(h["epoch"], h["lr"] * 1e5, color=ACCENT, lw=2.0, marker="o", ms=3.5, mec="white", mew=0.5)
        ax.set_xlabel("Epoch")
        grid(ax, "y")
        ptitle(ax, title)
        ax.set_xticks([1, 5, 10, 15] if ax is axs[0] else [1, 5, 10, 15, 19])
        ax.set_ylim(0, 11.5)
    swa = h4[h4["epoch"] > 15]
    axs[1].axvspan(15.5, 19.5, color=GRAY, alpha=0.2, lw=0)
    axs[1].text(17.5, 10.8, "SWA\nlr = " + fnum(swa["lr"].iloc[0] * 1e5, 1) + "×10⁻⁵", ha="center", va="top", fontsize=8, color=INK)
    axs[0].set_ylabel("Tốc độ học (×10⁻⁵)")
    axs[0].yaxis.set_major_formatter(F.tick_fmt(0))
    rows = pd.concat([h1.assign(lich="thuong")[["lich", "epoch", "lr"]], h4.assign(lich="swa")[["lich", "epoch", "lr"]]])
    cx.save(fig, _p(23, "lich-hoc"), "Tốc độ học theo epoch của lịch thường (khởi động rồi giảm dần) và lịch SWA (4 epoch cuối giữ lr thấp cố định).",
            "runs/2026-12-20_lan01_khoi1/nhat-ky/history_M2_s11.csv, history_M4.csv", rows)


# ------------------------------------------------------------------ 24 diễn biến huấn luyện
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


def c_hist(cx):
    def hist(key):
        return [pd.read_csv(F.RUNS / f"2026-12-20_lan01_khoi{k + 1}" / "nhat-ky" / f"history_{key}.csv") for k in range(6)]
    mem = [h for key in F.MEMBER_KEYS for h in hist(key)]
    m4, m5 = hist("M4"), hist("M5")

    def stack(runs, col, sc=1):
        return np.stack([h[col].to_numpy(float) for h in runs]) * sc
    ep = mem[0]["epoch"].to_numpy()
    fig, axs = plt.subplots(1, 3, figsize=(W, 3.0), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1, 1.7]})
    TR, VA, OA, F1 = stack(mem, "train_loss"), stack(mem, "val_loss"), stack(mem, "val_oa", 100), stack(mem, "val_macro_f1", 100)
    gap = _hist_loss_panel(axs[0], ep, TR, VA, 15, (9, 0.07, "center"))
    _hist_metric_panel(axs[1], ep, OA, F1, 70)
    for ax in axs[:2]:
        ax.set_xlim(0.5, 15.5)
        ax.set_xticks([1, 5, 10, 15])
    ptitle(axs[0], "(a) Mất mát –\nthành viên M2")
    ptitle(axs[1], "(b) Chỉ số kiểm định –\nthành viên M2 (%)")
    ax = axs[2]
    B4, B5 = stack(m4, "val_macro_f1", 100), stack(m5, "val_macro_f1", 100)
    ax.plot(ep, F1.mean(0), color=ACCENT, lw=1.8)
    ax.plot(m4[0]["epoch"], B4.mean(0), color=INK2, lw=1.6, ls=(0, (5, 2)))
    ax.plot(m5[0]["epoch"], B5.mean(0), color=GRAY, lw=1.8, ls=(0, (1, 1.2)))
    ax.axvspan(15.5, 19.5, color=GRAY, alpha=0.18, lw=0)
    ax.text(17.5, 0.97, "SWA", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=INK, fontweight="semibold")
    ax.set_xlim(0.5, 19.5)
    ax.set_xticks([1, 5, 10, 15, 19])
    ax.set_ylim(84, 94)
    ptitle(ax, "(c) Macro-F1 kiểm định\ntheo mô hình (%)")
    h = [Line2D([0], [0], color=ACCENT, lw=1.8, label="Thành viên M2 (TB 24 lượt)"),
         Line2D([0], [0], color=INK2, lw=1.6, ls=(0, (5, 2)), label="M4 (SWA từ epoch 16)"),
         Line2D([0], [0], color=GRAY, lw=1.8, ls=(0, (1, 1.2)), label="M5 (chưng cất)")]
    ax.legend(handles=h, loc="lower right", fontsize=7.5, frameon=False, handlelength=1.5, handletextpad=0.5, borderaxespad=0.3)
    for ax in axs:
        ax.set_xlabel("Epoch")
        grid(ax, "y")
        pct_axis(ax, "y")
    fig.text(0.5, -0.04, "Đường: trung bình 6 khối; dải: min–max của 24 lượt huấn luyện thành viên M2. Nhật ký không ghi độ chính xác trên tập huấn luyện.\n"
             "Epoch 16–19 của M4 là số đo của mô hình đang huấn luyện, chưa lấy trung bình trọng số SWA.",
             ha="center", va="top", fontsize=7.5, color=INK2)
    rows = []
    for c, A in (("train_loss", TR), ("val_loss", VA), ("val_oa", OA), ("val_macro_f1", F1)):
        rows += [{"chi_so": c, "he": "Thành viên M2", "epoch": int(e), "tb": float(A[:, i].mean()), "min": float(A[:, i].min()),
                  "max": float(A[:, i].max())} for i, e in enumerate(ep)]
    for nm, runs, A in (("M4", m4, B4), ("M5", m5, B5)):
        rows += [{"chi_so": "val_macro_f1", "he": nm, "epoch": int(e), "tb": float(A[:, i].mean()), "min": float(A[:, i].min()),
                  "max": float(A[:, i].max())} for i, e in enumerate(runs[0]["epoch"])]
    print("GAP15", gap)
    cx.save(fig, _p(24, "dien-bien-huan-luyen"),
            "Diễn biến huấn luyện theo epoch (trung bình 6 khối): (a) mất mát huấn luyện và kiểm định của thành viên M2 trên cùng trục, (b) độ chính xác và macro-F1 kiểm định của thành viên M2, (c) macro-F1 kiểm định của M2, M4, M5; epoch SWA 16–19 tô xám. Nhật ký không ghi độ chính xác trên tập huấn luyện.",
            "runs/*/nhat-ky/history_*.csv", pd.DataFrame(rows))


COMPARE = [("macrof1", 1, c_macro), ("oa", 2, c_oa_li), ("ni", 3, c_ni), ("cm", 4, c_cm), ("cmdiff", 5, c_cmdiff),
           ("sens", 6, c_sens), ("heat", 7, c_heat), ("roc", 8, c_roc), ("calib", 9, c_rel), ("ece", 10, c_ece),
           ("cost", 11, c_infer), ("traincost", 12, c_train), ("tradeoff", 13, c_tradeoff), ("cumcost", 14, c_cum),
           ("ext", 15, c_ext), ("extcm", 16, c_extcm), ("block", 17, c_block), ("soup", 18, c_soup),
           ("barrier", 19, c_barrier), ("kd", 20, c_kd), ("mcnemar", 21, c_mcnemar), ("risk", 22, c_risk), ("lr", 23, c_lr),
           ("hist", 24, c_hist)]
