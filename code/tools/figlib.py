"""Kiểu vẽ, định dạng số tiếng Việt và nạp/tính dữ liệu cho bộ biểu đồ lần 01.

Không dùng torch. Chỉ đọc `runs/` và `so-sanh/lan01-test/`. Xem docs/bieu-do-spec.md.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from octsoup.config import CLASSES, MEMBER_KEYS                                   # noqa: E402
from octsoup.evaluate import (MAIN, SYSTEMS, _labels, _with_ensemble, add_m1,     # noqa: E402
                              external_rows, load_test, load_val, split_rows)
from octsoup.metrics import (classification_metrics, ece, fit_temperature, nll,   # noqa: E402
                             softmax)

RUNS = ROOT / "runs"
EVAL = RUNS / "2026-12-20_lan01_danh-gia"
PREP = RUNS / "2026-12-20_lan01_tien-xu-ly_thu2"
CMP = ROOT / "so-sanh" / "lan01-test"
OUT = CMP / "bieu-do"
CACHE = Path("C:/Users/Asus TUF F15/AppData/Local/Temp/claude/s/028081396429/scratchpad/figcache")
CACHE_VERSION = 4
N_BLOCKS = 6

# ------------------------------------------------------------------ nhãn, màu
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ACCENT, GRAY = "#257de0", "#a3a9b0"
RED = "#dc3c3d"
CLASS_COLOR = {"CNV": "#257de0", "DME": "#f47230", "DRUSEN": "#00b894", "NORMAL": "#6a4ce2"}
# Bộ 4 màu lớp không qua kiểm tra mọi cặp (xanh dương ↔ tím ΔE 12,4) -> luôn kèm kiểu nét, ký hiệu, nhãn trực tiếp.
CLASS_LS = {"CNV": "-", "DME": (0, (5, 2)), "DRUSEN": (0, (1, 1.2)), "NORMAL": (0, (6, 2, 1.5, 2))}
CLASS_MARK = {"CNV": "o", "DME": "s", "DRUSEN": "^", "NORMAL": "D"}

MODELS = ("M1", "M2", "M3a", "M3b", "M4", "M5")
LBL = {"M1": "M1 · ResNet50 đơn", "M2": "M2 · Tổ hợp 4 mô hình", "M3a": "M3a · Gộp đều 4 trọng số",
       "M3b": "M3b · Gộp tham lam", "M4": "M4 · SWA", "M5": "M5 · EfficientNet-B0"}
LBL2 = {"M1": "M1\nResNet50 đơn", "M2": "M2\nTổ hợp 4", "M3a": "M3a\nGộp đều 4", "M3b": "M3b\nGộp tham lam",
        "M4": "M4\nSWA", "M5": "M5\nEffNet-B0"}
KEYS_OF = {"M1": MEMBER_KEYS, "M2": ("M2",), "M3a": ("M3a",), "M3b": ("M3b",), "M4": ("M4",), "M5": ("M5",)}
ALL9 = MEMBER_KEYS + ("M2", "M3a", "M3b", "M4", "M5")
FPR_GRID = np.unique(np.concatenate([np.linspace(0, 0.2, 401), np.linspace(0.2, 1, 161)]))
REC_GRID = np.linspace(0, 1, 501)
COV_GRID = np.linspace(0.30, 1.0, 141)
N_BINS = 15


def model_color(m, focus="M3a"):
    return ACCENT if m == focus else GRAY


# ------------------------------------------------------------------ định dạng số
def fnum(x, d=1, sign=False) -> str:
    """92.0 -> '92,0'; −1.5 -> '−1,5'; 66958 -> '66.958' (dấu phẩy thập phân, dấu chấm hàng nghìn)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    x = float(x)
    r = round(abs(x), d)
    s = f"{r:,.{d}f}".replace(",", "\0").replace(".", ",").replace("\0", ".")
    if x < 0 and r != 0:
        return "−" + s
    if sign and r != 0:
        return "+" + s
    return s


def fpm(m, s, d=1) -> str:
    return f"{fnum(m, d)} ± {fnum(s, d)}"


def tick_fmt(d=1):
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: fnum(v, d))


# ------------------------------------------------------------------ kiểu matplotlib
def setup_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "Segoe UI", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "figure.dpi": 100,
        "savefig.dpi": 220, "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.solid_capstyle": "round",
        "legend.frameon": False, "axes.unicode_minus": True, "figure.constrained_layout.use": False,
        "pdf.fonttype": 42,
    })


# ------------------------------------------------------------------ bảng CSV
def read_tables() -> dict:
    t = {"kr": pd.read_csv(CMP / "kermany_per_run.csv"), "er": pd.read_csv(CMP / "external_per_run.csv"),
         "cost": pd.read_csv(CMP / "chi-phi.csv").set_index("system"),
         "hyp": json.loads((CMP / "gia-thuyet.json").read_text(encoding="utf-8"))}
    return t


def vals(df, system, col, **where) -> np.ndarray:
    """Giá trị theo khối 1..6 (sắp theo khối) của một hệ."""
    d = df[df["system"] == system]
    for k, v in where.items():
        d = d[d[k] == v]
    return d.sort_values("khoi")[col].to_numpy(dtype=float)


def mean_sd(arr):
    arr = np.asarray(arr, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


# ------------------------------------------------------------------ tính từ logit
def _kermany_df() -> pd.DataFrame:
    return pd.read_csv(PREP / "kermany.csv", dtype={"patient": str})


def _roc_pr(y, p):
    """ROC (tpr trên lưới FPR) và PR (precision trên lưới recall) từng lớp; p: (n, 4)."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    tpr = np.zeros((4, len(FPR_GRID)))
    prec = np.zeros((4, len(REC_GRID)))
    for c in range(4):
        pos = y == c
        fpr, tp, _ = roc_curve(pos, p[:, c])
        tpr[c] = np.interp(FPR_GRID, fpr, tp)
        pr, rc, _ = precision_recall_curve(pos, p[:, c])
        o = np.argsort(rc, kind="stable")
        prec[c] = np.interp(REC_GRID, rc[o], pr[o])
    return tpr, prec


def _rel(y, prob):
    """15 khoảng: (số ảnh, tổng độ tự tin, tổng đúng)."""
    conf = prob.max(axis=1)
    ok = (prob.argmax(axis=1) == y).astype(np.float64)
    b = np.clip(np.ceil(conf * N_BINS).astype(np.int64) - 1, 0, N_BINS - 1)
    return np.stack([np.bincount(b, minlength=N_BINS).astype(float),
                     np.bincount(b, weights=conf, minlength=N_BINS),
                     np.bincount(b, weights=ok, minlength=N_BINS)])


def _conf_hist(y, prob, bins=20):
    conf = prob.max(axis=1)
    ok = prob.argmax(axis=1) == y
    edges = np.linspace(0.25, 1.0, bins + 1)
    c = np.clip(conf, 0.25, 1.0 - 1e-12)
    return np.stack([np.histogram(c[ok], edges)[0], np.histogram(c[~ok], edges)[0]]).astype(float)


def _coverage(y, prob):
    """Độ chính xác trên phần ảnh được nhận khi nhận top cov ảnh tự tin nhất; kèm ngưỡng tương ứng."""
    conf = prob.max(axis=1)
    ok = (prob.argmax(axis=1) == y).astype(np.float64)
    o = np.argsort(-conf, kind="stable")
    cs = np.cumsum(ok[o])
    n = len(y)
    kk = np.clip(np.ceil(COV_GRID * n).astype(int), 1, n)
    return np.stack([cs[kk - 1] / kk, conf[o][kk - 1]])


def _ext_confusion(ds, lg, labels_df):
    """Ma trận nhầm lẫn 3x3 trên NEH/OCTDL (cùng cách lập nhãn như external_rows)."""
    from octsoup.config import LABEL
    from octsoup.metrics import confusion_matrix
    if ds == "neh":
        lab = _labels(labels_df["label"])
        keep = lab != LABEL["DME"]
        y = np.array([{0: 0, 2: 1, 3: 2}[v] for v in lab[keep]], dtype=np.int64)
        p = softmax(lg[keep])[:, [0, 2, 3]]
        p = p / p.sum(axis=1, keepdims=True)
        return confusion_matrix(y, p.argmax(axis=1), 3)
    g = labels_df["group"].astype(str).str.upper().map({"AMD": 0, "DME": 1, "NO": 2, "NORMAL": 2})
    y = g.to_numpy().astype(np.int64)
    pred = np.array([0, 1, 0, 2])[softmax(lg).argmax(axis=1)]
    return confusion_matrix(y, pred, 3)


def compute_block(k: int, kdf, neh, octdl, fresh=False) -> dict:
    """Tính mọi thứ cần vẽ cho một khối (k: 0..5) từ logit đã lưu. Có cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    pk = CACHE / f"khoi{k + 1}_v{CACHE_VERSION}.pkl"
    if pk.exists() and not fresh:
        return pickle.loads(pk.read_bytes())
    info = {"dir": RUNS / f"2026-12-20_lan01_khoi{k + 1}", "block": k}
    val, vlab = load_val(info)
    T = {s: fit_temperature(val[s], vlab) for s in SYSTEMS}
    idx, lg = load_test(EVAL, info, "kermany")
    clean_idx = split_rows(kdf, k)[1]
    ky = kdf["label"].to_numpy().astype(np.int64)
    masks = {"full": np.ones(len(idx), bool), "clean": np.isin(idx, clean_idx)}
    res = {"k": k, "T": T, "rows": [], "ext_rows": [], "cm": {}, "roc": {}, "pr": {}, "rel": {}, "rel_cal": {},
           "hist": {}, "cov_val": {}, "cov_test": {}, "ext_cm": {"neh": {}, "octdl": {}}}
    for ts, mask in masks.items():
        y = ky[idx[mask]]
        for s in SYSTEMS:
            z = lg[s][mask]
            prob, prob_cal = softmax(z), softmax(z / T[s])
            m = {a: b for a, b in classification_metrics(y, prob).items() if a != "confusion"}
            m.update(khoi=k + 1, system=s, test=ts, n=int(mask.sum()), nll=nll(y, prob), ece=ece(y, prob),
                     nll_cal=nll(y, prob_cal), ece_cal=ece(y, prob_cal), T=T[s])
            res["rows"].append(m)
            if ts == "clean":
                from octsoup.metrics import confusion_matrix
                res["cm"][s] = confusion_matrix(y, prob.argmax(axis=1))
                res["roc"][s], res["pr"][s] = _roc_pr(y, prob_cal)
                res["rel"][s], res["rel_cal"][s] = _rel(y, prob), _rel(y, prob_cal)
                res["hist"][s] = _conf_hist(y, prob_cal)
                if s in ("M2", "M3a", "M3b"):
                    res["cov_test"][s] = _coverage(y, prob_cal)
                    res["cov_val"][s] = _coverage(vlab, softmax(val[s] / T[s]))
                if s in ("M2", "M3a"):
                    res.setdefault("correct", {})[s] = prob.argmax(axis=1) == y
    if k == 0:
        cfg = ROOT / "code" / "app" / "mo-hinh" / "cau-hinh.json"
        if cfg.exists():
            c = json.loads(cfg.read_text(encoding="utf-8"))
            tau, Tm = float(c["tau"]), float(c["T"])
            out = {"tau": tau, "T": Tm}
            for nm, z, yy in (("val", val["M3a"], vlab), ("test", lg["M3a"][masks["clean"]], ky[idx[masks["clean"]]])):
                pr = softmax(z / Tm)
                acc_ = pr.argmax(1) == yy
                kept = pr.max(1) >= tau - 1e-6
                out[nm] = {"cov": float(kept.mean()), "acc": float(acc_[kept].mean())}
            res["tau_stats"] = out
    cs, ca = res["correct"]["M3a"], res["correct"]["M2"]
    res["mcnemar"] = {"only_M3a": int((cs & ~ca).sum()), "only_M2": int((~cs & ca).sum()), "n": int(len(cs))}
    del res["correct"]
    for ds, df in (("neh", neh), ("octdl", octdl)):
        _, lgx = load_test(EVAL, info, ds)
        for s in SYSTEMS:
            m = external_rows(ds, lgx[s], T[s], df)
            m.update(khoi=k + 1, system=s, dataset=ds)
            res["ext_rows"].append(m)
            res["ext_cm"][ds][s] = _ext_confusion(ds, lgx[s], df)
        del lgx
    del lg, val
    pk.write_bytes(pickle.dumps(res))
    return res


def load_blocks(fresh=False, log=None) -> list:
    kdf = _kermany_df()
    neh = pd.read_csv(PREP / "neh.csv")
    octdl = pd.read_csv(PREP / "octdl.csv")
    out = []
    for k in range(N_BLOCKS):
        out.append(compute_block(k, kdf, neh, octdl, fresh))
        if log:
            log(f"  khối {k + 1} xong")
    return out


# ------------------------------------------------------------------ đối chiếu CSV
def computed_tables(blocks):
    per = add_m1(pd.DataFrame([r for b in blocks for r in b["rows"]]), ["khoi", "test"])
    ext = add_m1(pd.DataFrame([r for b in blocks for r in b["ext_rows"]]), ["khoi", "dataset"])
    return per, ext


def check_tables(per, ext, tol=1e-6, tables=None) -> list:
    """So số tính từ logit với kermany_per_run.csv / external_per_run.csv. Trả về danh sách lệch (rỗng = đạt)."""
    t = tables or read_tables()
    bad, count = [], 0
    for name, mine, ref, keys in (("kermany", per, t["kr"], ["khoi", "system", "test"]),
                                  ("external", ext, t["er"], ["khoi", "system", "dataset"])):
        a = mine.set_index(keys).sort_index()
        b = ref.set_index(keys).sort_index()
        a, b = a[a.index.isin(b.index)], b[b.index.isin(a.index)]
        if len(a) != len(b):
            bad.append(f"{name}: số dòng khác nhau ({len(a)} so với {len(b)})")
        cols = [c for c in b.columns if c in a.columns and pd.api.types.is_numeric_dtype(b[c])]
        for c in cols:
            d = (a[c].astype(float) - b[c].astype(float)).abs()
            both_nan = a[c].isna() & b[c].isna()
            d = d.where(~both_nan, 0.0)
            count += int(d.notna().sum())
            if (d > tol).any() or d.isna().any():
                w = d.idxmax() if not d.isna().any() else d[d.isna()].index[0]
                bad.append(f"{name}.{c}: lệch lớn nhất {d.max():.3g} tại {w}")
    return bad, count


def assert_check(blocks, tables=None):
    per, ext = computed_tables(blocks)
    bad, count = check_tables(per, ext, tables=tables)
    if bad:
        raise SystemExit("ĐỐI CHIẾU CSV KHÔNG ĐẠT:\n  " + "\n  ".join(bad))
    return count
