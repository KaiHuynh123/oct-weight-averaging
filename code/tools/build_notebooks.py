"""Build Kaggle notebooks (prepare / train / evaluate) with their kernel-metadata.json.

Usage:
  python code/tools/build_notebooks.py --run-id r1 --user <kaggle-user> prepare khoi1 khoi2 evaluate
Output: build/<slug>/{notebook.ipynb, kernel-metadata.json, job-info.json}
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import nbformat
from nbformat import v4

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from octsoup.config import N_BLOCKS, TrainConfig  # noqa: E402

PREPARE_DATASETS = [
    "paultimothymooney/kermany2018",
    "orvile/neh-ut-oct-dataset",
    "orvile/octdl-optical-coherence-tomography-dataset",
]
ENTRY_MODULE = {"prepare": "prepare", "train": "train_fold", "evaluate": "evaluate"}
RUN_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


# ---------------------------------------------------------------- names
def slugify(title: str) -> str:
    """Same rule as Kaggle: lowercase, runs of non-alphanumerics become one dash."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def check_run_id(run_id: str) -> str:
    if not RUN_ID_RE.match(run_id):
        raise ValueError(f"run_id '{run_id}' không hợp lệ: chỉ dùng chữ thường, số và dấu gạch ngang (ví dụ r1).")
    return run_id


def slug_for(kind: str, run_id: str, block: int | None = None, smoke: bool = False) -> str:
    """Kernel slug; smoke runs get their own kernel so they never mix with real results."""
    check_run_id(run_id)
    if kind == "prepare":
        return f"oct-{run_id}-tien-xu-ly"
    if kind == "train":
        if block is None or not 0 <= block < N_BLOCKS:
            raise ValueError(f"block phải trong 0..{N_BLOCKS - 1}")
        return f"oct-{run_id}-khoi{block + 1}" + ("-chay-thu" if smoke else "")
    if kind == "evaluate":
        return f"oct-{run_id}-danh-gia"
    raise ValueError(f"loại job không biết: {kind}")


def resolve_user(cli_user: str | None = None) -> str:
    """Kaggle username from --user or code/tools/settings.json (never hard-coded)."""
    if cli_user:
        return cli_user
    settings = Path(__file__).resolve().parent / "settings.json"
    if settings.is_file():
        user = json.loads(settings.read_text(encoding="utf-8")).get("user")
        if user:
            return user
    raise SystemExit("Thiếu tên tài khoản Kaggle: dùng --user hoặc tạo code/tools/settings.json {\"user\": \"...\"}.")


def parse_job(spec: str) -> tuple[str, int | None]:
    """'prepare' | 'khoi3' | 'evaluate' -> (kind, block)."""
    s = spec.strip().lower()
    if s in ("prepare", "tien-xu-ly"):
        return "prepare", None
    if s in ("evaluate", "danh-gia"):
        return "evaluate", None
    m = re.fullmatch(r"(?:khoi|train:?)(\d+)", s)
    if m and 1 <= int(m.group(1)) <= N_BLOCKS:
        return "train", int(m.group(1)) - 1
    raise ValueError(f"job '{spec}' không hợp lệ (dùng prepare, khoi1..khoi{N_BLOCKS}, evaluate).")


# ---------------------------------------------------------------- source modules
def _imports_of(path: Path, available: set[str]) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[0] == "octsoup" and len(parts) > 1:
                    found.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".") if mod else []
            if node.level > 0 or (parts and parts[0] == "octsoup"):
                if node.level == 0:
                    parts = parts[1:]
                if parts:
                    found.add(parts[0])
                else:  # from . import a, b  /  from octsoup import a, b
                    found.update(a.name for a in node.names if a.name in available)
    return found & available


def module_closure(entry: str, src_dir: Path, extra: tuple = ()) -> list[str]:
    """Module names needed by `entry` (always with config), found by reading imports."""
    available = {p.stem for p in src_dir.glob("*.py")}
    for name in (entry,) + tuple(extra):
        if name not in available:
            raise FileNotFoundError(f"Chưa có module {src_dir / (name + '.py')}")
    todo, seen = [entry, "config", *extra], set()
    while todo:
        name = todo.pop()
        if name in seen or name == "__init__":
            continue
        seen.add(name)
        todo.extend(_imports_of(src_dir / f"{name}.py", available) - seen)
    return ["__init__"] + sorted(seen) if "__init__" in available else sorted(seen)


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


# ---------------------------------------------------------------- cells
SETUP_CELL = '''import os, sys, shutil, glob, subprocess

SRC = "/kaggle/working/src"
os.makedirs(SRC + "/octsoup", exist_ok=True)
sys.path.insert(0, SRC)


def don_dep():
    """Xóa mã nguồn tạm và bộ nhớ đệm để thư mục kết quả chỉ còn kết quả thật."""
    shutil.rmtree(SRC, ignore_errors=True)
    for mau in ("**/__pycache__", "**/.ipynb_checkpoints", ".cache"):
        for p in glob.glob("/kaggle/working/" + mau, recursive=True):
            shutil.rmtree(p, ignore_errors=True)
'''

ENV_GPU_CELL = '''try:
    import torch
    n_gpu = torch.cuda.device_count()
    print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
except ImportError:
    n_gpu = 0
try:
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("Không tìm thấy nvidia-smi")
print("Số GPU thấy được:", n_gpu)
if n_gpu != 2:
    don_dep()
    raise RuntimeError(
        f"Cần đúng 2 GPU (T4 x2) nhưng chỉ thấy {n_gpu}. "
        "Vào Settings > Accelerator của notebook, chọn 'GPU T4 x2' rồi chạy lại.")
'''

ENV_CPU_CELL = '''import platform
print("Python:", platform.python_version())
print("Số CPU:", os.cpu_count())
'''

RUN_HELPER = '''def chay(lenh):
    """Chạy lệnh, in từng dòng ngay khi có; thoát khác 0 thì báo lỗi để Kaggle đánh dấu thất bại."""
    print("$", " ".join(lenh), flush=True)
    env = dict(os.environ, PYTHONPATH=SRC, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen(lenh, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1, env=env)
    for dong in p.stdout:
        print(dong, end="", flush=True)
    ma = p.wait()
    if ma != 0:
        raise RuntimeError(f"Lệnh thất bại (mã thoát {ma}). Xem nhật ký phía trên.")
'''

TABLE_HELPER = '''import csv


def in_bang(duong_dan, toi_da=40):
    """In một file csv thành bảng chữ cho dễ đọc."""
    with open(duong_dan, encoding="utf-8", newline="") as f:
        hang = list(csv.reader(f))
    if not hang:
        print("(rỗng)", duong_dan)
        return
    rong = [max(len(h[i]) if i < len(h) else 0 for h in hang[:toi_da]) for i in range(len(hang[0]))]
    for h in hang[:toi_da]:
        print("  ".join(c.ljust(w) for c, w in zip(h, rong)))
'''

MD_PREPARE = [
    ("# Tiền xử lý dữ liệu OCT (CPU, không cần GPU)\n\n"
     "Notebook này đọc ba bộ dữ liệu gốc (Kermany 2018, NEH-UT, OCTDL), đưa mọi ảnh về "
     "**ảnh xám 8 bit, 224 × 224** (có khử răng cưa khi thu nhỏ), gộp thành mảng `.npy`, "
     "chia ảnh thành 6 khối theo bệnh nhân và ghi file csv mô tả. Các khối train sau đó dùng lại kết quả này."),
    "## 1. Chép mã nguồn\nMỗi ô `%%writefile` dưới đây ghi đúng một module của gói `octsoup` để người đọc xem được mã đã chạy.",
]
MD_ENV_CPU = "## 2. Kiểm tra môi trường\nChỉ cần CPU; ô này in phiên bản Python và số CPU."
MD_RUN_PREPARE = ("## 3. Chạy tiền xử lý\nGọi `octsoup.prepare` đọc `/kaggle/input` và ghi vào `/kaggle/working/data`. "
                  "Nếu lệnh thoát khác 0 thì ô này báo lỗi và Kaggle đánh dấu lần chạy thất bại.")
MD_RESULT_PREPARE = "## 4. Kết quả\nBảng tóm tắt cách chia khối (số ảnh, bệnh nhân mỗi khối). Mã nguồn tạm được xóa ở cuối."

MD_TRAIN_TITLE = ("# Huấn luyện khối {k} (run `{run_id}`) — GPU T4 x2\n\n"
                  "Notebook này huấn luyện toàn bộ M2, M4, M5 rồi tạo M3 cho **khối {k}**, "
                  "chỉ báo số liệu trên tập kiểm định (chưa mở tập test). Mỗi bước dưới đây có giải thích ngắn.")
MD_SMOKE = ("# ⚠️ CHẠY THỬ: KHÔNG PHẢI KẾT QUẢ\n\nLần này chỉ dùng 96 ảnh huấn luyện, 48 ảnh kiểm định và 1 epoch để dò lỗi. "
            "Điểm số gần như đoán mò và không được dùng để so sánh.\n\n")
MD_TRAIN_ENV = "## 2. Kiểm tra môi trường\nPhải thấy đúng 2 GPU T4; nếu không, dừng ngay để khỏi tốn giờ chạy."
MD_TRAIN_DATA = ("## 3. Nạp dữ liệu\nTìm thư mục dữ liệu đã tiền xử lý (từ notebook tiền xử lý) bằng "
                 "`octsoup.data.find_prepared`. Ảnh được đọc bằng `mmap` để tiết kiệm RAM; khối {k} dùng các dòng có "
                 "`block == {b}`, trong đó `is_val == 1` là tập kiểm định.")
MD_TRAIN_AUG = ("## 4. Tăng cường dữ liệu\nẢnh xám nhân 3 kênh, chuẩn hóa theo ImageNet. Khi huấn luyện: lật ngang, "
                "cắt ngẫu nhiên 85–100% diện tích, xoay ±10°, đổi sáng/tương phản ±10%; lấy mẫu cân bằng giữa 4 lớp "
                "CNV, DME, DRUSEN, NORMAL. Tập kiểm định không tăng cường.")
MD_TRAIN_LOOP = ("## 5. Vòng lặp huấn luyện\nMỗi bước (một lô 64 ảnh) gồm:\n\n"
                 "1. **Lan truyền xuôi**: đưa lô ảnh qua mạng để có logits.\n"
                 "2. **Mất mát (loss)**: entropy chéo giữa logits và nhãn thật.\n"
                 "3. **Lan truyền ngược**: `loss.backward()` tính gradient của loss theo từng trọng số.\n"
                 "4. **AdamW**: cập nhật trọng số theo hướng giảm loss, kèm suy giảm trọng số 1e-4.\n"
                 "5. **Lịch tốc độ học**: khởi động 1 epoch rồi giảm theo cosin từ 1e-4; dùng AMP (độ chính xác hỗn hợp).")
MD_TRAIN_MODELS = ("## 6. Các mô hình trong một khối\n"
                   "- **M2**: ResNet50 với 4 hạt giống 11, 22, 33, 44 (2 hạt trên mỗi GPU); trung bình 4 thành viên là M1.\n"
                   "- **M4**: SWA — thêm 4 epoch ở tốc độ học 5e-5 rồi lấy trung bình trọng số.\n"
                   "- **M5**: EfficientNet-B0 học bằng chưng cất tri thức {kd}.\n"
                   "- **M3a/M3b**: \"soup\" — gộp trọng số của 4 thành viên M2 (đồng nhất và tham lam) thành một mô hình.\n\n"
                   "Mọi việc trên do một lệnh `octsoup.train_fold` làm; ô tiếp theo chạy lệnh đó và in nhật ký ngay khi có.")
MD_TRAIN_RESULT = ("## 7. Kết quả (chỉ tập kiểm định)\nBảng macro-F1, độ chính xác, độ nhạy từng lớp, NLL, ECE. "
                   "File mô hình, dự đoán, biểu đồ nằm trong `ket-qua/` và sẽ được tải về tự động.")

MD_TRAIN_CURVES = ("## 8. Đường cong huấn luyện\nBên trái: loss huấn luyện giảm dần qua các epoch, tức là trọng số "
                   "đang được cập nhật đúng hướng. Bên phải: macro-F1 trên tập kiểm định. **F1** của một lớp là trung bình "
                   "điều hòa của độ chuẩn xác và độ nhạy, $F_1 = 2PR/(P+R)$; **macro-F1** là trung bình F1 của 4 lớp nên lớp "
                   "ít ảnh (DRUSEN, DME) có trọng lượng ngang lớp nhiều ảnh.")

MD_EVAL_TITLE = ("# Đánh giá cuối cùng (run `{run_id}`) — GPU T4 x2\n\n"
                 "Notebook này **mở tập test một lần** cho cả 6 khối: gộp kết quả 6 notebook train và notebook tiền xử lý, "
                 "tính chỉ số trên test sạch (đã bỏ bệnh nhân trùng) và test đầy đủ (để so với 90,4% của Li và cs.), "
                 "rồi làm kiểm định thống kê.")
MD_EVAL_RUN = ("## 3. Chạy đánh giá\nGọi `octsoup.evaluate --open-test`. Kết quả ghi vào `/kaggle/working/danh-gia`.")
MD_EVAL_RESULT = "## 4. Kết quả\nCác bảng csv chính của lần đánh giá."


def _md(text: str):
    return v4.new_markdown_cell(text)


def _code(text: str):
    return v4.new_code_cell(text)


def _writefile_cells(entry: str, src_dir: Path, extra: tuple = ()) -> list:
    cells = []
    for name in module_closure(entry, src_dir, extra):
        source = read_source(src_dir / f"{name}.py")
        if not source.strip():
            source = "# (trống)\n"      # %%writefile refuses an empty body
        cells.append(_code(f"%%writefile /kaggle/working/src/octsoup/{name}.py\n" + source))
    return cells


def _data_cell() -> str:
    return ('from octsoup.data import find_prepared\n'
            'DATA = str(find_prepared("/kaggle/input"))\n'
            'print("Thư mục dữ liệu đã tiền xử lý:", DATA)\n')


def _kd_text(kd: dict | None) -> str:
    if kd and not kd.get("grid"):
        return f"(T = {kd['T']}, alpha = {kd['alpha']}, cố định)"
    return "(dò lưới T, alpha ở khối này)"


def build_notebook(kind: str, run_id: str, block: int | None, src_dir: Path,
                   kd: dict | None = None, smoke: bool = False):
    cells = []
    k = (block or 0) + 1
    if kind == "prepare":
        cells += [_md(MD_PREPARE[0]), _md(MD_PREPARE[1]), _code(SETUP_CELL)]
        cells += _writefile_cells(ENTRY_MODULE[kind], src_dir)
        cells += [_md(MD_ENV_CPU), _code(ENV_CPU_CELL), _md(MD_RUN_PREPARE),
                  _code(RUN_HELPER + '\ntry:\n    chay([sys.executable, "-m", "octsoup.prepare", "--input", "/kaggle/input", '
                        '"--out", "/kaggle/working/data"])\nfinally:\n    don_dep()\n'),
                  _md(MD_RESULT_PREPARE),
                  _code(TABLE_HELPER + '\nin_bang("/kaggle/working/data/split_summary.csv")\ndon_dep()\n')]
    elif kind == "train":
        args = ('"--run-id", RUN_ID, "--block", str(BLOCK), "--data", DATA, "--out", "/kaggle/working/ket-qua"')
        if kd and not kd.get("grid"):
            args += f', "--kd-T", "{kd["T"]}", "--kd-alpha", "{kd["alpha"]}"'
        else:
            args += ', "--kd-grid"'
        if smoke:
            args += ', "--smoke"'
        cells += [_md((MD_SMOKE if smoke else "") + MD_TRAIN_TITLE.format(k=k, run_id=run_id)),
                  _md("## 1. Chép mã nguồn\nMỗi ô `%%writefile` ghi đúng một module của gói `octsoup`."),
                  _code(SETUP_CELL)]
        cells += _writefile_cells(ENTRY_MODULE[kind], src_dir, ("data",))  # data: find_prepared
        cells += [_md(MD_TRAIN_ENV), _code(ENV_GPU_CELL),
                  _md(MD_TRAIN_DATA.format(k=k, b=block)), _code(_data_cell() + f'RUN_ID = "{run_id}"\nBLOCK = {block}\n'),
                  _md(MD_TRAIN_AUG), _md(MD_TRAIN_LOOP), _md(MD_TRAIN_MODELS.format(kd=_kd_text(kd))),
                  _code(RUN_HELPER + f'\ntry:\n    chay([sys.executable, "-m", "octsoup.train_fold", {args}])\n'
                        'finally:\n    don_dep()\n'),
                  _md(MD_TRAIN_RESULT),
                  _code(TABLE_HELPER + ('\nprint("CHẠY THỬ: KHÔNG PHẢI KẾT QUẢ")' if smoke else "") +
                        '\nin_bang("/kaggle/working/ket-qua/chi-so/val_metrics.csv")\ndon_dep()\n'),
                  _md(MD_TRAIN_CURVES),
                  _code('from IPython.display import Image, display\n'
                        'for f in sorted(glob.glob("/kaggle/working/ket-qua/**/*.png", recursive=True)):\n'
                        '    display(Image(f))\n')]
    elif kind == "evaluate":
        cells += [_md(MD_EVAL_TITLE.format(run_id=run_id)),
                  _md("## 1. Chép mã nguồn\nMỗi ô `%%writefile` ghi đúng một module của gói `octsoup`."),
                  _code(SETUP_CELL)]
        cells += _writefile_cells(ENTRY_MODULE[kind], src_dir, ("data",))
        cells += [_md("## 2. Kiểm tra môi trường\nPhải thấy đúng 2 GPU T4."), _code(ENV_GPU_CELL),
                  _md(MD_EVAL_RUN),
                  _code(_data_cell() + "\n" + RUN_HELPER +
                        '\ntry:\n    chay([sys.executable, "-m", "octsoup.evaluate", "--data", DATA, "--runs", "/kaggle/input", '
                        '"--out", "/kaggle/working/danh-gia", "--gpus", "0,1", "--open-test"])\nfinally:\n    don_dep()\n'),
                  _md(MD_EVAL_RESULT),
                  _code(TABLE_HELPER + '\nfor f in sorted(glob.glob("/kaggle/working/danh-gia/chi-so/*.csv")):\n'
                        '    print("\\n==", os.path.basename(f))\n    in_bang(f)\n'
                        'print(open("/kaggle/working/danh-gia/ket-luan.md", encoding="utf-8").read())\ndon_dep()\n')]
    else:
        raise ValueError(kind)
    nb = v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nbformat.validate(nb)
    return nb


def build_metadata(kind: str, run_id: str, block: int | None, user: str, smoke: bool = False) -> dict:
    slug = slug_for(kind, run_id, block, smoke)
    gpu = kind != "prepare"
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_tpu": False,
        "enable_internet": kind == "train",
        "dataset_sources": PREPARE_DATASETS if kind == "prepare" else [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    prep = f"{user}/{slug_for('prepare', run_id)}"
    if kind == "train":
        meta["kernel_sources"] = [prep]
    elif kind == "evaluate":
        meta["kernel_sources"] = [prep] + [f"{user}/{slug_for('train', run_id, b)}" for b in range(N_BLOCKS)]
    return meta


def build_job(kind: str, run_id: str, block: int | None = None, *, user: str, src_dir: Path = CODE_DIR / "octsoup",
              out_root: Path = ROOT / "build", kd: dict | None = None, smoke: bool = False) -> Path:
    """Write build/<slug>/ and return it."""
    slug = slug_for(kind, run_id, block, smoke)
    nb = build_notebook(kind, run_id, block, Path(src_dir), kd, smoke)
    folder = Path(out_root) / slug
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(folder / "notebook.ipynb"))
    meta = build_metadata(kind, run_id, block, user, smoke)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    info = {"kind": kind, "run_id": run_id, "block": block, "slug": slug, "user": user,
            "config_digest": TrainConfig().digest(), "kd": kd, "smoke": smoke}
    (folder / "job-info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tạo notebook Kaggle cho các job.")
    ap.add_argument("jobs", nargs="+", help="prepare, khoi1..khoi6, evaluate, hoặc all")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--user")
    ap.add_argument("--src", default=str(CODE_DIR / "octsoup"))
    ap.add_argument("--out", default=str(ROOT / "build"))
    ap.add_argument("--kd-T", type=float)
    ap.add_argument("--kd-alpha", type=float)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    user = resolve_user(a.user)
    jobs = ["prepare"] + [f"khoi{i}" for i in range(1, N_BLOCKS + 1)] + ["evaluate"] if a.jobs == ["all"] else a.jobs
    for spec in jobs:
        kind, block = parse_job(spec)
        kd = {"T": a.kd_T, "alpha": a.kd_alpha} if a.kd_T is not None and a.kd_alpha is not None else {"grid": True}
        folder = build_job(kind, a.run_id, block, user=user, src_dir=Path(a.src), out_root=Path(a.out),
                           kd=kd if kind == "train" else None, smoke=a.smoke)
        print(f"Đã tạo {folder}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
