"""Lõi ứng dụng: nạp mô hình, kiểm tra ảnh, tiền xử lý, suy luận, hiệu chuẩn, cảnh báo, Grad-CAM.

Không phụ thuộc gradio. Tiền xử lý và chuẩn hóa dùng lại đúng hàm của octsoup (lúc huấn luyện/đánh giá).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from octsoup.augment import to_input          # noqa: E402  (chuẩn hóa ImageNet, 3 kênh, như lúc đánh giá)
from octsoup.config import CLASSES            # noqa: E402
from octsoup.models import load_model         # noqa: E402
from octsoup.prepare import preprocess        # noqa: E402

MODEL_DIR = Path(__file__).resolve().parent / "mo-hinh"
MAX_BYTES = 20 * 1024 * 1024
MIN_SIDE, MAX_SIDE = 100, 8000
DISPLAY_MAX = 1024
COLOR_WARN = 12.0       # độ lệch kênh trung bình (0-255) trên ảnh thu nhỏ: trên mức này coi là ảnh màu
FLAT_STD = 3.0          # độ lệch chuẩn mức xám dưới mức này coi là gần như một màu

TEN_LOP = {"CNV": "Tân mạch hắc mạc (CNV)", "DME": "Phù hoàng điểm (DME)",
           "DRUSEN": "Drusen", "NORMAL": "Bình thường"}
UU_TIEN = {"CNV": "Ưu tiên chuyển tuyến sớm", "DME": "Ưu tiên chuyển tuyến sớm",
           "DRUSEN": "Theo dõi định kỳ", "NORMAL": "Chưa thấy dấu hiệu của ba nhóm bệnh"}
CANH_BAO_THAP = "Mô hình không chắc chắn, cần bác sĩ xem lại"
DAT_NGUONG = "Đạt ngưỡng tin cậy"
KHUYEN_CAO = "Kết quả chỉ mang tính hỗ trợ, không thay thế chẩn đoán của bác sĩ."


class ImageError(Exception):
    """Lỗi ảnh đầu vào; str(e) là câu tiếng Việt hiển thị cho người dùng."""


class ModelError(Exception):
    pass


@dataclass
class Bundle:
    model: torch.nn.Module
    cfg: dict

    @property
    def T(self):
        return float(self.cfg["T"])

    @property
    def tau(self):
        return float(self.cfg["tau"])


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_bundle(model_dir=None, threads=None) -> Bundle:
    d = Path(model_dir) if model_dir else MODEL_DIR
    try:
        with open(d / "cau-hinh.json", encoding="utf-8") as f:
            cfg = json.load(f)
    except OSError:
        raise ModelError(f"Không tìm thấy gói mô hình ở {d}. Hãy chạy package_model.py trước.")
    pt = d / cfg["tep_mo_hinh"]
    if not pt.is_file():
        raise ModelError(f"Thiếu tệp mô hình {pt.name}.")
    if sha256_file(pt) != cfg["sha256"]:
        raise ModelError("Tệp mô hình không khớp mã kiểm tra sha256 (có thể bị hỏng hoặc bị thay). Không nạp.")
    torch.set_num_threads(threads or default_threads())
    model, payload = load_model(pt, "cpu")
    if payload.get("arch") != "resnet50":
        raise ModelError("Grad-CAM của ứng dụng chỉ hỗ trợ ResNet50.")
    for p in model.parameters():
        p.requires_grad_(False)
    return Bundle(model, cfg)


def default_threads() -> int:
    return max(1, min(4, (os.cpu_count() or 4) // 2))   # đo trên i7-12700H: 4 luồng nhanh nhất


# --------------------------------------------------------------------------- kiểm tra ảnh
@dataclass
class Prepared:
    u8: np.ndarray                 # (224,224) uint8, đúng như lúc huấn luyện
    display: np.ndarray            # (H,W) uint8 xám, cạnh dài <= 1024
    warnings: list = field(default_factory=list)
    width: int = 0
    height: int = 0
    fmt: str = ""


def prepare_image(data: bytes) -> Prepared:
    """Kiểm tra theo NỘI DUNG tệp rồi tiền xử lý. Ném ImageError nếu không dùng được."""
    if not data:
        raise ImageError("Tệp rỗng.")
    if len(data) > MAX_BYTES:
        raise ImageError("Tệp lớn hơn 20 MB. Hãy chọn ảnh nhỏ hơn.")
    if not (data.startswith(b"\xff\xd8\xff") or data.startswith(b"\x89PNG\r\n\x1a\n")):
        raise ImageError("Tệp không phải ảnh JPEG hoặc PNG (đã kiểm tra theo nội dung tệp, không theo đuôi tệp).")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h), mode = im.format, im.size, im.mode
            if min(w, h) < MIN_SIDE:
                raise ImageError(f"Ảnh quá nhỏ ({w}×{h}). Mỗi chiều cần ít nhất {MIN_SIDE} điểm ảnh.")
            if max(w, h) > MAX_SIDE:
                raise ImageError(f"Ảnh quá lớn ({w}×{h}). Mỗi chiều tối đa {MAX_SIDE} điểm ảnh.")
            if mode.startswith(("I", "F")):
                raise ImageError("Ảnh không phải ảnh 8 bit (ví dụ ảnh 16 bit). Hãy xuất lại ảnh 8 bit.")
            im.load()
            rgb = im.convert("RGB")
    except ImageError:
        raise
    except Exception:
        raise ImageError("Không đọc được ảnh, tệp có thể bị hỏng. Hãy thử xuất lại ảnh từ máy OCT.")
    small = np.asarray(rgb.resize((128, 128), Image.BILINEAR), dtype=np.float32)
    gray_small = small.mean(axis=2)
    if gray_small.std() < FLAT_STD:
        raise ImageError("Ảnh gần như chỉ có một màu, không phải ảnh OCT.")
    warnings = []
    if (small.max(axis=2) - small.min(axis=2)).mean() > COLOR_WARN:
        warnings.append("Ảnh có màu, có thể không phải ảnh OCT (ảnh OCT thường là ảnh xám).")
    # tiền xử lý GIỐNG HỆT huấn luyện; mở lại để giữ nhánh JPEG draft
    try:
        with Image.open(io.BytesIO(data)) as im2:
            u8 = preprocess(im2)
    except Exception:
        raise ImageError("Không xử lý được ảnh này.")
    disp = rgb.convert("L")
    s = DISPLAY_MAX / max(w, h)
    if s < 1:
        disp = disp.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return Prepared(u8=u8, display=np.asarray(disp, dtype=np.uint8), warnings=warnings,
                    width=w, height=h, fmt=fmt)


# --------------------------------------------------------------------------- suy luận
def softmax_np(z, T=1.0):
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def forward_gradcam(model, x):
    """Một lượt xuôi (không gradient) tới layer4, rồi lượt ngược chỉ qua phần đầu ra.

    Trả về (logits (4,), cams (4,h,w) đã ReLU và chuẩn hóa 0-1, theo công thức (2.8)).
    Gradient lấy trên logit chưa hiệu chuẩn của từng lớp.
    """
    m = model
    with torch.no_grad():
        h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        h = m.layer4(m.layer3(m.layer2(m.layer1(h))))
    a = h.detach().requires_grad_(True)
    with torch.enable_grad():
        logits = m.fc(torch.flatten(m.avgpool(a), 1))
        cams = []
        for c in range(logits.shape[1]):
            g, = torch.autograd.grad(logits[0, c], a, retain_graph=c < logits.shape[1] - 1)
            w = g.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * a.detach()).sum(1))[0]
            mx = cam.max()
            cams.append((cam / mx) if mx > 0 else torch.zeros_like(cam))
    return logits.detach()[0].numpy().astype(np.float64), torch.stack(cams).numpy()


@dataclass
class Result:
    logits: np.ndarray
    probs: np.ndarray            # đã hiệu chuẩn, tổng 1
    pred: int
    conf: float
    confident: bool
    tau: float
    T: float
    cams_small: np.ndarray       # (4,7,7)
    display: np.ndarray
    time_ms: float
    warnings: list

    @property
    def label(self):
        return CLASSES[self.pred]

    @property
    def priority(self):
        return UU_TIEN[self.label]

    @property
    def verdict(self):
        return DAT_NGUONG if self.confident else CANH_BAO_THAP

    def cam(self, c: int) -> np.ndarray:
        """Bản đồ Grad-CAM lớp c, phóng về kích thước ảnh hiển thị, trong [0,1]."""
        h, w = self.display.shape
        up = cv2.resize(self.cams_small[c].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(up, 0.0, 1.0)


def analyse(bundle: Bundle, data: bytes | Prepared) -> Result:
    t0 = time.perf_counter()
    prep = data if isinstance(data, Prepared) else prepare_image(data)
    x = to_input(torch.from_numpy(np.array(prep.u8))[None])
    logits, cams = forward_gradcam(bundle.model, x)
    probs = softmax_np(logits, bundle.T)
    pred = int(np.argmax(logits))
    conf = float(probs[pred])
    ms = (time.perf_counter() - t0) * 1000
    return Result(logits=logits, probs=probs, pred=pred, conf=conf, confident=conf >= bundle.tau,
                  tau=bundle.tau, T=bundle.T, cams_small=cams, display=prep.display, time_ms=ms,
                  warnings=list(prep.warnings))


def overlay(display: np.ndarray, cam: np.ndarray, alpha: float) -> np.ndarray:
    """Chồng bản đồ nhiệt (jet) lên ảnh xám; alpha 0 = ảnh gốc, 1 = chỉ bản đồ nhiệt. Trả về RGB uint8."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    base = np.repeat(display[:, :, None], 3, axis=2).astype(np.float32)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1].astype(np.float32)
    return np.clip((1 - alpha) * base + alpha * heat, 0, 255).astype(np.uint8)


def fmt_pct(p: float, digits: int = 1) -> str:
    return f"{p * 100:.{digits}f}".replace(".", ",") + "%"
