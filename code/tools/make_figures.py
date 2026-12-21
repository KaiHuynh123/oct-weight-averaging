"""Vẽ bộ biểu đồ kết quả lần 01 (xem docs/bieu-do-spec.md).

    python code/tools/make_figures.py                       # vẽ tất cả
    python code/tools/make_figures.py --only roc,cost       # vẽ một phần (theo nhãn hoặc số hình)
    python code/tools/make_figures.py --models M1,M3a       # chỉ vài mô hình cho nhóm hình theo mô hình
    python code/tools/make_figures.py --check               # chỉ đối chiếu số liệu với CSV
    python code/tools/make_figures.py --fresh               # bỏ cache, tính lại từ logit
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import warnings         # noqa: E402
warnings.filterwarnings("ignore", message="Mean of empty slice")
import figlib as F          # noqa: E402


def write_index(cx):
    rows = ["# Mục lục biểu đồ lần 01", "",
            "Mọi hình: nền trắng, chữ Segoe UI, số thập phân dùng dấu phẩy. Số vẽ nằm trong `so-lieu/` (CSV UTF-8 BOM).",
            "Trung bình ± SD (ddof=1) qua 6 lần chạy; M1 = trung bình số đo của 4 thành viên.", ""]
    for grp in ["so-sanh"] + list(F.MODELS):
        items = sorted((k, v) for k, v in cx.catalog.items() if v["nhom"] == grp)
        if not items:
            continue
        rows += [f"## {'Hình so sánh' if grp == 'so-sanh' else 'Mô hình ' + F.LBL[grp]}", "",
                 "| Hình | Cho biết | Nguồn | Số liệu |", "|---|---|---|---|"]
        for rel, v in items:
            rows.append(f"| `{rel}` | {v['noi_dung']} | {v['nguon']} | {('`so-lieu/' + v['csv'] + '`') if v['csv'] else '—'} |")
        rows.append("")
    (F.OUT / "MUC-LUC.md").write_text("\n".join(rows), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--use-cache", action="store_true", help="dùng cache logit đã tính (mặc định: tính lại, ~15 giây)")
    ap.add_argument("--no-check", action="store_true", help="bỏ qua đối chiếu (chỉ dùng khi vẽ lại nhanh)")
    a = ap.parse_args(argv)
    F.setup_style()
    print("Nạp/tính từ logit ...", flush=True)
    blocks = F.load_blocks(fresh=not a.use_cache, log=print)
    if not a.no_check:
        n = F.assert_check(blocks)
        print(f"Đối chiếu CSV đạt: {n} số so sánh, lệch lớn nhất ≤ 1e-6.")
    if a.check:
        return 0
    from figkit import Ctx
    import figs_cmp
    import figs_model
    cx = Ctx(F.read_tables(), blocks)
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    models = [m.strip() for m in a.models.split(",") if m.strip()] or list(F.MODELS)
    for tag, num, fn in figs_model.PER_MODEL:
        if only and tag not in only and f"m{num:02d}" not in only:
            continue
        for m in models:
            fn(cx, m)
    for tag, num, fn in figs_cmp.COMPARE:
        if only and tag not in only and f"c{num:02d}" not in only:
            continue
        fn(cx)
    write_index(cx)
    print("Xong. Mục lục:", F.OUT / "MUC-LUC.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
