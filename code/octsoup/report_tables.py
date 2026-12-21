"""Markdown comparison tables from the evaluation output (no torch, no charts).

python -m octsoup.report_tables --eval DIR --out DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

MAIN = ("M1", "M2", "M3a", "M3b", "M4", "M5")
# Published UCSD (Kermany) numbers on the full test set, percent: (mean, sd)
PUBLISHED = {
    "LACNN (Fang và cs.)": {"oa": (90.1, 1.4), "os": (86.8, 1.3), "op": (86.2, 2.3), "se_DRUSEN": (72.5, 7.9)},
    "4×ResNet50 (Li và cs.)": {"oa": (90.4, 1.2), "os": (87.2, 1.4), "op": (86.7, 1.8), "se_DRUSEN": (73.1, 6.5)},
}


def pm(row, col, scale=100.0, d=1) -> str:
    m, s = row.get(f"{col}_mean"), row.get(f"{col}_sd")
    if m is None or pd.isna(m):
        return "—"
    if s is None or pd.isna(s):
        return f"{m * scale:.{d}f}"
    return f"{m * scale:.{d}f} ± {s * scale:.{d}f}"


def md_table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _rows_of(df, **where):
    for k, v in where.items():
        df = df[df[k] == v]
    return {r["system"]: r for r in df.to_dict("records")}


def main_table(summary, cost, test) -> str:
    rows_by = _rows_of(summary, test=test)
    gm = {} if cost is None else dict(zip(cost["system"], cost["gmacs"]))
    rows = []
    for s in MAIN:
        r = rows_by.get(s)
        if r is None:
            continue
        g = gm.get(s)
        rows.append([s, pm(r, "oa"), pm(r, "os"), pm(r, "op"), pm(r, "macro_f1"), pm(r, "se_DRUSEN"),
                     pm(r, "ece_cal"), "—" if g is None or pd.isna(g) else f"{g:.2f}"])
    head = ["Hệ", "OA (%)", "OS (%)", "OP (%)", "Macro-F1 (%)", "SE DRUSEN (%)", "ECE sau hiệu chỉnh (%)", "GMACs"]
    return md_table(head, rows)


def published_table(summary) -> str:
    rows = []
    for name, v in PUBLISHED.items():
        rows.append([name] + [f"{v[c][0]:.1f} ± {v[c][1]:.1f}" for c in ("oa", "os", "op", "se_DRUSEN")])
    rows_by = _rows_of(summary, test="full")
    for s in MAIN:
        r = rows_by.get(s)
        if r is not None:
            rows.append([f"{s} (thực nghiệm này)"] + [pm(r, c) for c in ("oa", "os", "op", "se_DRUSEN")])
    return md_table(["Hệ", "OA (%)", "OS (%)", "OP (%)", "SE DRUSEN (%)"], rows)


def external_table(ext, dataset) -> str:
    rows_by = _rows_of(ext, dataset=dataset)
    rows = [[s, pm(r, "oa"), pm(r, "os"), pm(r, "op"), pm(r, "macro_f1"), pm(r, "auc_macro", d=2)]
            for s in MAIN if (r := rows_by.get(s)) is not None]
    return md_table(["Hệ", "OA (%)", "OS (%)", "OP (%)", "Macro-F1 (%)", "AUC macro (×100)"], rows)


def build(eval_dir: Path) -> str:
    cs = Path(eval_dir) / "chi-so"
    summary = pd.read_csv(cs / "kermany_summary.csv")
    ext = pd.read_csv(cs / "external_summary.csv")
    cost = pd.read_csv(cs / "chi-phi.csv") if (cs / "chi-phi.csv").exists() else None
    n_runs = int(summary["n_runs"].max())
    parts = ["# Bảng so sánh", "",
             f"Trung bình ± độ lệch chuẩn mẫu qua {n_runs} lần chạy" + ("" if n_runs >= 6 else " (KẾT QUẢ MỘT PHẦN)") + ".",
             "M1 là trung bình số đo của 4 thành viên (không phải tổ hợp).", "",
             "## Bảng chính, tập test đã bỏ bệnh nhân trùng (clean)", "", main_table(summary, cost, "clean"), "",
             "## Bảng chính, tập test đầy đủ (full)", "", main_table(summary, cost, "full"), "",
             "## So với số liệu đã công bố trên tập UCSD đầy đủ", "", published_table(summary), "",
             "## Tập ngoài: NEH (3 lớp CNV/DRUSEN/NORMAL)", "", external_table(ext, "neh"), "",
             "## Tập ngoài: OCTDL (3 nhóm AMD/DME/NORMAL)", "", external_table(ext, "octdl"), ""]
    return "\n".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bang-so-sanh.md").write_text(build(Path(a.eval)), encoding="utf-8")
    print("Đã ghi", out / "bang-so-sanh.md")


if __name__ == "__main__":
    main()
