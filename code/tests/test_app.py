"""Kiểm thử ứng dụng chẩn đoán (code/app). Chạy bằng Python của venv: D:\\venvs\\oct-app\\Scripts\\python -m pytest code/tests/test_app.py"""
import csv
import io
import socket
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import core  # noqa: E402
import report  # noqa: E402
from octsoup.config import CLASSES  # noqa: E402
from octsoup.models import build_model  # noqa: E402

CFG = dict(ten="M3a", phien_ban="1.0", khoi=1, T=0.55, tau=0.74)


@pytest.fixture(scope="module")
def bundle():
    torch.manual_seed(0)
    return core.Bundle(build_model("resnet50", pretrained=False, seed=1).eval(), dict(CFG))


def oct_like(size=(400, 300), seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(40, 25, (size[1], size[0])).clip(0, 255)
    a[size[1] // 2 - 20: size[1] // 2 + 20] += 120
    return np.clip(a, 0, 255).astype(np.uint8)


def enc(arr, fmt="JPEG", mode=None):
    im = Image.fromarray(arr)
    if mode:
        im = im.convert(mode)
    b = io.BytesIO()
    im.save(b, fmt)
    return b.getvalue()


# ---- kiểm tra ảnh
def test_valid_jpeg_and_png():
    for fmt in ("JPEG", "PNG"):
        p = core.prepare_image(enc(oct_like(), fmt))
        assert p.u8.shape == (224, 224) and p.u8.dtype == np.uint8
        assert p.warnings == []


def test_wrong_extension_is_ignored_and_non_image_rejected():
    # nội dung PNG hợp lệ vẫn dùng được dù tên tệp là .txt (hàm chỉ nhận byte)
    assert core.prepare_image(enc(oct_like(), "PNG")).u8.shape == (224, 224)
    for bad in (b"%PDF-1.4 ...", b"hello world", b"II*\x00" + b"0" * 100, enc(oct_like(), "BMP")):
        with pytest.raises(core.ImageError) as e:
            core.prepare_image(bad)
        assert "JPEG hoặc PNG" in str(e.value)


def test_corrupt_file():
    data = enc(oct_like(), "JPEG")
    with pytest.raises(core.ImageError) as e:
        core.prepare_image(data[: len(data) // 3])
    assert "hỏng" in str(e.value)
    with pytest.raises(core.ImageError):
        core.prepare_image(b"")


def test_too_small_and_too_big():
    with pytest.raises(core.ImageError) as e:
        core.prepare_image(enc(oct_like((80, 300)), "PNG"))
    assert "quá nhỏ" in str(e.value)
    with pytest.raises(core.ImageError) as e:
        core.prepare_image(enc(np.zeros((10, 8001), np.uint8) + 100, "PNG"))
    assert "nhỏ" in str(e.value) or "lớn" in str(e.value)
    with pytest.raises(core.ImageError) as e:
        core.prepare_image(enc(oct_like((8100, 120)), "PNG"))
    assert "quá lớn" in str(e.value)
    with pytest.raises(core.ImageError) as e:
        core.prepare_image(b"\xff\xd8\xff" + b"0" * (21 * 1024 * 1024))
    assert "20 MB" in str(e.value)


def test_flat_image_rejected_and_color_warned():
    with pytest.raises(core.ImageError) as e:
        core.prepare_image(enc(np.full((300, 300), 90, np.uint8), "PNG"))
    assert "một màu" in str(e.value)
    rgb = np.stack([oct_like((300, 300), 1), oct_like((300, 300), 2) // 3, np.zeros((300, 300), np.uint8)], 2)
    p = core.prepare_image(enc(rgb, "PNG"))
    assert any("không phải ảnh OCT" in w for w in p.warnings)


# ---- suy luận
def test_probabilities_sum_to_one_and_label_unchanged_by_calibration(bundle):
    r = core.analyse(bundle, enc(oct_like(), "JPEG"))
    assert abs(r.probs.sum() - 1) < 1e-9 and len(r.probs) == 4
    assert r.pred == int(np.argmax(core.softmax_np(r.logits, 1.0))) == int(np.argmax(r.probs))
    for T in (0.3, 0.55, 1, 3):
        assert np.argmax(core.softmax_np(r.logits, T)) == r.pred


def test_forward_matches_plain_model(bundle):
    p = core.prepare_image(enc(oct_like(), "PNG"))
    x = core.to_input(torch.from_numpy(np.array(p.u8))[None])
    with torch.no_grad():
        ref = bundle.model(x)[0].numpy()
    r = core.analyse(bundle, p)
    assert np.allclose(r.logits, ref, atol=1e-4)


def test_warning_below_tau(bundle):
    data = enc(oct_like(), "PNG")
    hi = core.Bundle(bundle.model, dict(CFG, tau=1.01))     # không bao giờ đạt
    lo = core.Bundle(bundle.model, dict(CFG, tau=0.0))
    r1, r2 = core.analyse(hi, data), core.analyse(lo, data)
    assert not r1.confident and r1.verdict == "Mô hình không chắc chắn, cần bác sĩ xem lại"
    assert r2.confident and r2.verdict == "Đạt ngưỡng tin cậy"


def test_priority_text():
    assert core.UU_TIEN["CNV"] == core.UU_TIEN["DME"] == "Ưu tiên chuyển tuyến sớm"
    assert core.UU_TIEN["DRUSEN"] == "Theo dõi định kỳ"
    assert core.UU_TIEN["NORMAL"].startswith("Chưa thấy dấu hiệu")


def test_gradcam_shape_and_range(bundle):
    r = core.analyse(bundle, enc(oct_like((640, 480)), "JPEG"))
    for c in range(4):
        cam = r.cam(c)
        assert cam.shape == r.display.shape == (480, 640)
        assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
    ov = core.overlay(r.display, r.cam(0), 0.5)
    assert ov.shape == (480, 640, 3) and ov.dtype == np.uint8
    assert np.array_equal(core.overlay(r.display, r.cam(0), 0.0)[:, :, 0], r.display)


def test_display_capped():
    p = core.prepare_image(enc(oct_like((2000, 1000)), "PNG"))
    assert max(p.display.shape) == 1024


# ---- phiếu kết quả
def test_pdf_and_csv(bundle, tmp_path):
    r = core.analyse(bundle, enc(oct_like(), "JPEG"))
    pdf = report.make_pdf(r, CFG, "Ca 001", r.pred, 0.45, tmp_path / "a.pdf")
    import fitz
    d = fitz.open(pdf)
    assert d.page_count == 1
    t = d[0].get_text().replace("\xa0", " ")
    for s in ("Phiếu kết quả hỗ trợ chẩn đoán OCT", "Hệ thống hỗ trợ chẩn đoán bệnh võng mạc", "Mã ca: Ca 001",
              "Xác suất bốn lớp", "Kết quả chỉ mang tính hỗ trợ, không thay thế chẩn đoán của bác sĩ."):
        assert s in t, s
    assert r.verdict in t and "Ngưỡng τ" in t
    csvp = report.make_csv(r, CFG, "Ca 001", tmp_path / "a.csv")
    raw = open(csvp, "rb").read()
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
    assert len(rows) == 2 and rows[1][1] == "Ca 001" and rows[1][2] == r.label


def test_case_id_cleaned():
    assert report.clean_case_id("a\nb\x00c" + "x" * 100) == "a b c" + "x" * 35


def test_session_files_removed():
    s = report.SessionFiles()
    d = s.dir_for("s1")
    (d / "x.pdf").write_bytes(b"1")
    assert (d / "x.pdf").exists()
    s.cleanup("s1")
    assert not d.exists()


# ---- gói mô hình thật
REAL = (APP / "mo-hinh" / "cau-hinh.json").is_file()


@pytest.mark.skipif(not REAL, reason="chưa đóng gói mô hình")
@pytest.mark.skipif(sys.platform != "win32", reason="khóa tệp kiểu Windows")
def test_leftover_temp_folders_are_removed(tmp_path):
    import app
    old, lock_old = app.tao_thu_muc_tam(tmp_path)
    (old / "bo-dem" / "anh.png").write_bytes(b"x")
    lock_old.close()                                   # giống ứng dụng đã bị tắt đột ngột
    live, lock_live = app.tao_thu_muc_tam(tmp_path)
    assert app.don_thu_muc_cu(tmp_path) == [old.name]
    assert not old.exists() and (live / "phieu").is_dir()
    lock_live.close()


@pytest.mark.skipif(not REAL, reason="chưa đóng gói mô hình")
def test_sha256_checked(tmp_path):
    import json
    import shutil
    shutil.copy(APP / "mo-hinh" / "cau-hinh.json", tmp_path / "cau-hinh.json")
    cfg = json.load(open(tmp_path / "cau-hinh.json", encoding="utf-8"))
    (tmp_path / cfg["tep_mo_hinh"]).write_bytes(b"khong phai mo hinh")
    with pytest.raises(core.ModelError) as e:
        core.load_bundle(tmp_path)
    assert "sha256" in str(e.value)


def _check_csv(name, loader):
    f = APP / "anh-kiem-tra" / f"{name}.csv"
    if not REAL or not f.is_file():
        pytest.skip("thiếu gói mô hình hoặc ảnh kiểm tra")
    b = core.load_bundle()
    n = 0
    for row in csv.DictReader(open(f, encoding="utf-8")):
        p = APP / "anh-kiem-tra" / name / row["relpath"].replace("/", "__")
        if not p.is_file():
            continue
        from octsoup.prepare import preprocess
        with Image.open(p) as im:
            u8 = preprocess(im)
        prep = core.Prepared(u8=u8, display=u8)
        r = core.analyse(b, prep)
        exp = np.array([float(row[f"logit_{c}"]) for c in CLASSES])
        assert np.abs(r.logits - exp).max() < 0.05, (row["relpath"], r.logits, exp)
        assert CLASSES[int(np.argmax(exp))] == r.label
        n += 1
    assert n > 0


def test_real_logits_kermany():
    _check_csv("kermany", None)


def test_real_logits_neh():
    _check_csv("neh", None)


def test_real_logits_octdl():
    _check_csv("octdl", None)


@pytest.mark.skipif(not REAL, reason="chưa đóng gói mô hình")
def test_real_sample_images():
    b = core.load_bundle()
    for f in sorted((APP / "anh-mau").glob("*.jp*g")):
        r = core.analyse(b, f.read_bytes())
        assert abs(r.probs.sum() - 1) < 1e-9
    r = core.analyse(b, (APP / "anh-mau" / "5-Ca-kho.jpeg").read_bytes())
    assert not r.confident


# ---- quyền riêng tư
def test_server_binds_localhost_only():
    src = (APP / "app.py").read_text(encoding="utf-8")
    assert 'host="127.0.0.1"' in src and "0.0.0.0" not in src and "share=True" not in src
    assert "analytics_enabled=False" in src and "GRADIO_ANALYTICS_ENABLED" in src
    assert "allow_flagging" not in src or '"never"' in src


def test_live_server_listens_only_on_loopback():
    """Nếu ứng dụng đang chạy ở cổng 7860: phải nghe 127.0.0.1 chứ không phải 0.0.0.0."""
    import psutil
    ours = [c for c in psutil.net_connections("tcp") if c.status == "LISTEN" and c.laddr.port == 7860]
    for c in ours:
        assert c.laddr.ip == "127.0.0.1", c.laddr
