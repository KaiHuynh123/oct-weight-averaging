"""Phiếu kết quả PDF (một trang A4) và CSV; quản lý tệp tạm theo phiên. Không phụ thuộc gradio."""
from __future__ import annotations

import csv
import datetime
import io
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from PIL import Image

from core import CANH_BAO_THAP, KHUYEN_CAO, TEN_LOP, Result, fmt_pct, overlay
from octsoup.config import CLASSES

FONT_DIRS = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]


def _find_fonts():
    for reg, bold in (("arial.ttf", "arialbd.ttf"), ("segoeui.ttf", "segoeuib.ttf"), ("tahoma.ttf", "tahomabd.ttf")):
        for d in FONT_DIRS:
            if (d / reg).is_file() and (d / bold).is_file():
                return d / reg, d / bold
    import matplotlib
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return d / "DejaVuSans.ttf", d / "DejaVuSans-Bold.ttf"


def vn(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def clean_case_id(s) -> str:
    s = re.sub(r"[\x00-\x1f\x7f]", " ", str(s or "")).strip()
    return s[:40]


def _jpeg(arr, q=88):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "JPEG", quality=q)
    return b.getvalue()


def make_csv(res: Result, cfg: dict, case_id: str, path, when=None) -> str:
    when = when or datetime.datetime.now()
    cols = ["thoi_gian", "ma_ca", "du_doan", "xac_suat_cao_nhat"] + [f"xac_suat_{c}" for c in CLASSES] + \
           ["dat_nguong_tin_cay", "goi_y_uu_tien", "mo_hinh", "phien_ban", "T", "tau", "thoi_gian_xu_ly_ms"]
    row = [when.strftime("%Y-%m-%d %H:%M:%S"), clean_case_id(case_id), res.label, f"{res.conf:.4f}"] + \
          [f"{p:.4f}" for p in res.probs] + \
          ["co" if res.confident else "khong", res.priority, cfg["ten"], cfg["phien_ban"],
           f"{res.T:.3f}", f"{res.tau:.3f}", f"{res.time_ms:.0f}"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerow(row)
    return str(path)


def make_pdf(res: Result, cfg: dict, case_id: str, cls_idx: int, alpha: float, path, when=None) -> str:
    when = when or datetime.datetime.now()
    reg, bold = _find_fonts()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font("vi", fontfile=str(reg))
    page.insert_font("vib", fontfile=str(bold))
    ink, grey, blue = (0.1, 0.1, 0.12), (0.4, 0.4, 0.45), (0.145, 0.49, 0.878)
    L, R = 40, 555

    def text(x, y, s, size=10, font="vi", color=ink):
        page.insert_text((x, y), s, fontname=font, fontsize=size, color=color)

    def box(rect, s, size=10, font="vi", color=ink):
        left = page.insert_textbox(fitz.Rect(*rect), s, fontname=font, fontsize=size, color=color)
        assert left >= 0, f"chữ tràn khung: {s[:30]}"

    text(L, 56, "Phiếu kết quả hỗ trợ chẩn đoán OCT", 18, "vib")
    text(L, 76, "Hệ thống hỗ trợ chẩn đoán bệnh võng mạc từ ảnh OCT", 10, color=grey)
    page.draw_line((L, 86), (R, 86), color=blue, width=1.5)
    text(L, 106, f"Thời gian: {when.strftime('%d/%m/%Y %H:%M')}", 10)
    cid = clean_case_id(case_id)
    text(300, 106, f"Mã ca: {cid if cid else '(không nhập)'}", 10)

    # hai ảnh cạnh nhau
    cam = res.cam(cls_idx)
    ov = overlay(res.display, cam, alpha)
    h, w = res.display.shape
    iw = 250
    ih = min(iw * h / w, 260)
    x2 = R - iw
    for x, arr, cap in ((L, np.repeat(res.display[:, :, None], 3, 2), "Ảnh OCT"),
                        (x2, ov, f"Vùng ảnh hưởng (Grad-CAM, lớp {CLASSES[cls_idx]})")):
        text(x, 128, cap, 10, "vib")
        page.insert_image(fitz.Rect(x, 136, x + iw, 136 + ih), stream=_jpeg(arr), keep_proportion=True)
    y = 136 + ih + 26

    # kết luận
    color = (0.1, 0.5, 0.2) if res.confident else (0.8, 0.38, 0.0)
    text(L, y, "Kết quả dự đoán", 12, "vib")
    y += 24
    text(L, y, TEN_LOP[res.label], 16, "vib", color=ink)
    text(L, y + 18, f"Xác suất sau hiệu chuẩn: {fmt_pct(res.conf)}", 10, color=grey)
    y += 40

    # thanh xác suất
    text(L, y, "Xác suất bốn lớp (đã hiệu chuẩn)", 10, "vib")
    y += 8
    for i, c in enumerate(CLASSES):
        yy = y + 20 * (i + 1)
        text(L, yy, c, 10, "vib" if i == res.pred else "vi")
        bx0, bx1 = L + 80, L + 80 + 300
        page.draw_rect(fitz.Rect(bx0, yy - 9, bx1, yy + 1), color=None, fill=(0.92, 0.92, 0.9))
        page.draw_rect(fitz.Rect(bx0, yy - 9, bx0 + 300 * float(res.probs[i]), yy + 1), color=None,
                       fill=blue if i == res.pred else (0.62, 0.7, 0.82))
        text(bx1 + 10, yy, fmt_pct(float(res.probs[i])), 10)
    y += 20 * 4 + 28

    # hộp tin cậy + gợi ý
    rect = fitz.Rect(L, y, R, y + 62 + 14 * len(res.warnings))
    page.draw_rect(rect, color=color, fill=(0.9, 0.97, 0.91) if res.confident else (1.0, 0.93, 0.85), width=1)
    text(L + 10, y + 18, ("CẢNH BÁO: " if not res.confident else "") + res.verdict, 11, "vib", color=color)
    text(L + 10, y + 36, f"Gợi ý theo lớp: {res.priority}.", 10)
    text(L + 10, y + 52, f"Ngưỡng τ = {vn(res.tau)}; xác suất cao nhất = {vn(res.conf)}.", 9, color=grey)
    for j, wmsg in enumerate(res.warnings):
        text(L + 10, y + 68 + 14 * j, "Lưu ý: " + wmsg, 9, color=(0.7, 0.3, 0))
    y = rect.y1 + 20

    text(L, y, "Thông tin mô hình", 10, "vib")
    info = (f"{cfg['ten']} (gộp đều 4 trọng số ResNet50), phiên bản {cfg['phien_ban']}, khối {cfg['khoi']}; "
            f"T = {vn(res.T)}; τ = {vn(res.tau)}; thời gian xử lý {res.time_ms:.0f} ms trên CPU.")
    box((L, y + 4, R, y + 44), info, 9, color=grey)

    page.draw_line((L, 790), (R, 790), color=(0.8, 0.8, 0.8), width=0.8)
    box((L, 796, R, 826), KHUYEN_CAO, 10, "vib", color=(0.5, 0.15, 0.1))
    doc.save(str(path), deflate=True)
    doc.close()
    return str(path)


class SessionFiles:
    """Mỗi phiên một thư mục tạm; xóa khi hết phiên."""

    def __init__(self, base=None):
        self.base = base
        self.dirs = {}
        self.lock = threading.Lock()

    def dir_for(self, session) -> Path:
        with self.lock:
            d = self.dirs.get(session)
            if d is None or not Path(d).is_dir():
                d = tempfile.mkdtemp(prefix="oct-app-", dir=self.base)
                self.dirs[session] = d
            return Path(d)

    def cleanup(self, session):
        with self.lock:
            d = self.dirs.pop(session, None)
        if d:
            shutil.rmtree(d, ignore_errors=True)

    def cleanup_all(self):
        for s in list(self.dirs):
            self.cleanup(s)
