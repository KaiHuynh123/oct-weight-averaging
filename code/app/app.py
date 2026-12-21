"""Giao diện Gradio: Hệ thống hỗ trợ chẩn đoán bệnh võng mạc từ ảnh OCT (Hình 3.5 của báo cáo).

Chỉ chạy trên máy này (127.0.0.1). Không lưu ảnh, không gửi dữ liệu ra ngoài.
"""
import argparse
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

# --- riêng tư: đặt trước khi import gradio
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def don_thu_muc_cu(base=None):
    """Xóa thư mục tạm của các lần chạy bị tắt đột ngột. Thư mục đang dùng có tệp .khoa đang mở nên Windows không cho xóa."""
    xoa = []
    for d in Path(base or tempfile.gettempdir()).glob("oct-app-phien-*"):
        try:
            (d / ".khoa").unlink(missing_ok=True)
        except OSError:
            continue          # một ứng dụng khác đang chạy
        shutil.rmtree(d, ignore_errors=True)
        xoa.append(d.name)
    return xoa


def tao_thu_muc_tam(base=None):
    root = Path(tempfile.mkdtemp(prefix="oct-app-phien-", dir=base))
    lock = open(root / ".khoa", "w")  # giữ mở trong suốt thời gian chạy
    for sub in ("bo-dem", "phieu"):
        (root / sub).mkdir()
    return root, lock


don_thu_muc_cu()
_ROOT, _LOCK = tao_thu_muc_tam()
_CACHE = str(_ROOT / "bo-dem")
os.environ["GRADIO_TEMP_DIR"] = _CACHE
atexit.register(shutil.rmtree, _ROOT, ignore_errors=True)
atexit.register(_LOCK.close)          # atexit chạy ngược thứ tự: đóng khóa rồi mới xóa

import gradio as gr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import report  # noqa: E402
from octsoup.config import CLASSES  # noqa: E402

HERE = Path(__file__).resolve().parent
SAMPLES = sorted(p for p in (HERE / "anh-mau").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) \
    if (HERE / "anh-mau").is_dir() else []
FILES = report.SessionFiles(base=_ROOT / "phieu")
atexit.register(FILES.cleanup_all)

CSS = """
:root, .gradio-container { color-scheme: light; }
.gradio-container { max-width: 1280px !important; margin: 0 auto; padding-bottom: 72px !important; background:#fff; }
#titlebar { background:#efeeea; border:1px solid #d8d6cf; border-radius:14px; padding:14px 20px;
  text-align:center; font-size:22px; font-weight:700; color:#1c1c1e; margin-bottom:10px; }
.colh { font-size:19px; font-weight:700; color:#1c1c1e; margin:6px 0 4px; }
#btn-analyse { background:#257de0 !important; color:#fff !important; font-weight:700; border:none; }
#btn-analyse:hover { background:#1c69c2 !important; }
.btn-grey { background:#efeeea !important; color:#1c1c1e !important; border:none !important; }
.pred { padding:6px 0 10px; }
.pred .name { font-size:40px; font-weight:800; line-height:1.1; color:#1c1c1e; }
.pred .vi { font-size:16px; color:#55555c; }
.pred.empty .name { color:#b5b5ba; font-size:28px; }
#img-in, #img-cam { border:2px solid #d3d1c8 !important; border-radius:12px !important; background:#f6f6f2 !important; }
#img-in img, #img-cam img { object-fit:contain; }
.bars { display:grid; grid-template-columns: 84px 1fr 62px; gap:8px 10px; align-items:center; font-size:16px; color:#1c1c1e; }
.bars .track { height:16px; background:#ecebe6; border-radius:8px; overflow:hidden; }
.bars .fill { height:100%; background:#9db4d6; border-radius:8px; }
.bars .fill.top { background:#257de0; }
.bars .pct { text-align:right; color:#44444a; font-variant-numeric: tabular-nums; }
.bars .top-l { font-weight:700; }
.conf { border-radius:12px; padding:12px 14px; margin-top:10px; font-size:15px; line-height:1.45; }
.conf .t { font-size:17px; font-weight:700; }
.conf.neutral { background:#fbe3d6; color:#5b4a42; text-align:center; padding:18px 14px; }
.conf.warn { background:#ffe9d2; color:#8a4300; border:2px solid #f0a050; }
.conf.ok { background:#e3f5e7; color:#14602a; border:2px solid #6cbf80; }
.conf .small { font-size:13px; opacity:.85; margin-top:4px; }
.conf .prio { margin-top:6px; font-weight:600; }
.msg-err { background:#fde6e6; color:#8b1a1a; border:1px solid #e9a3a3; border-radius:10px; padding:10px 12px; font-size:15px; }
.msg-warn { background:#fff3dc; color:#7a4b00; border:1px solid #efcb85; border-radius:10px; padding:10px 12px; font-size:15px; }
.legend { display:flex; align-items:center; gap:8px; font-size:13px; color:#55555c; margin-top:4px; }
.legend .grad { flex:1; height:10px; border-radius:5px;
  background:linear-gradient(90deg,#00007f,#0000ff,#00ffff,#ffff00,#ff0000,#7f0000); }
#disclaimer { position:fixed; left:0; right:0; bottom:0; z-index:50; background:#fff; border-top:1px solid #ddd;
  text-align:center; padding:10px 12px; font-style:italic; color:#444; font-size:15px; }
footer { display:none !important; }
"""

HEAD = """<script>
(function(){
  function light(){ document.documentElement.classList.remove('dark'); if(document.body) document.body.classList.remove('dark'); }
  light();
  document.addEventListener('DOMContentLoaded', function(){
    light();
    new MutationObserver(light).observe(document.body, {attributes:true, attributeFilter:['class']});
  });
})();
</script>"""

MSG_NONE = ""


def pct(p):
    return core.fmt_pct(float(p))


def pred_html(res=None):
    if res is None:
        return '<div class="pred empty"><div class="name">Chưa có kết quả</div><div class="vi">Chọn ảnh rồi bấm “Phân tích”</div></div>'
    return (f'<div class="pred"><div class="name">{res.label}</div>'
            f'<div class="vi">{core.TEN_LOP[res.label]}</div></div>')


def bars_html(res=None):
    rows = []
    for i, c in enumerate(CLASSES):
        p = None if res is None else float(res.probs[i])
        top = res is not None and i == res.pred
        w = 0 if p is None else max(p * 100, 0.6)
        rows.append(f'<div class="{"top-l" if top else ""}">{c}</div>'
                    f'<div class="track"><div class="fill {"top" if top else ""}" style="width:{w:.1f}%"></div></div>'
                    f'<div class="pct">{"…%" if p is None else pct(p)}</div>')
    return '<div class="bars">' + "".join(rows) + "</div>"


def conf_html(res=None):
    if res is None:
        return ('<div class="conf neutral">Mức tin cậy và cảnh báo<br>khi xác suất dưới ngưỡng τ</div>')
    cls, icon = ("ok", "✔") if res.confident else ("warn", "⚠")
    return (f'<div class="conf {cls}"><div class="t">{icon} {res.verdict}</div>'
            f'<div class="prio">Gợi ý: {res.priority}</div>'
            f'<div class="small">Xác suất cao nhất {pct(res.conf)}; ngưỡng τ = {pct(res.tau)}. '
            f'Gợi ý theo lớp dự đoán, không phải chỉ định. Xử lý {res.time_ms:.0f} ms.</div></div>')


def err_html(msg):
    return f'<div class="msg-err">⛔ {msg}</div>'


def warn_html(msgs):
    return "".join(f'<div class="msg-warn">⚠ {m}</div>' for m in msgs)


def _read(path):
    if path is None:
        return None
    if os.path.getsize(path) > core.MAX_BYTES + 1:
        return b"\x00" * (core.MAX_BYTES + 1)     # sẽ bị từ chối ngay, khỏi đọc hết tệp lớn
    with open(path, "rb") as f:
        return f.read()


def _remove(path):
    try:
        if path and Path(path).resolve().is_relative_to(Path(_CACHE).resolve()):
            os.remove(path)
    except OSError:
        pass


def build_demo(bundle):
    cfg = bundle.cfg
    nums = cfg.get("so_do_chinh", {})

    def load_file(path, delete):
        """Đọc ảnh vào bộ nhớ, kiểm tra; trả về (ảnh xem trước, bytes, kết quả cũ, thông báo, các ô kết quả...)."""
        reset = (None, pred_html(), bars_html(), conf_html(), gr.update(value=None, visible=False))
        try:
            data = _read(path)
            if data is None:
                return (None, None, None, MSG_NONE) + reset
            prep = core.prepare_image(data)
        except core.ImageError as e:
            if delete:
                _remove(path)
            return (None, None, None, err_html(str(e))) + reset
        except Exception:
            if delete:
                _remove(path)
            return (None, None, None, err_html("Không đọc được tệp này.")) + reset
        if delete:
            _remove(path)
        return (prep.display, data, None, warn_html(prep.warnings)) + reset

    def on_upload(path):
        return load_file(path, True)

    def on_example(path):
        return load_file(path, False)

    def on_analyse(data, case):
        if not data:
            return (None, None, MSG_NONE.join([err_html("Hãy chọn một ảnh OCT trước khi bấm “Phân tích”.")]),
                    pred_html(), bars_html(), conf_html(), gr.update())
        try:
            res = core.analyse(bundle, data)
        except core.ImageError as e:
            return None, None, err_html(str(e)), pred_html(), bars_html(), conf_html(), gr.update()
        ov = core.overlay(res.display, res.cam(res.pred), 0.45)
        return (ov, res, warn_html(res.warnings), pred_html(res), bars_html(res), conf_html(res),
                gr.update(value=res.label))

    def on_cam(res, cls, alpha):
        if res is None:
            return None
        return core.overlay(res.display, res.cam(CLASSES.index(cls)), alpha)

    def on_pdf(res, case, cls, alpha, request: gr.Request):
        if res is None:
            return gr.update(value=None, visible=False), err_html("Chưa có kết quả để xuất. Hãy bấm “Phân tích” trước.")
        d = FILES.dir_for(request.session_hash)
        p = report.make_pdf(res, cfg, case, CLASSES.index(cls), alpha, d / "phieu-ket-qua.pdf")
        return gr.update(value=p, visible=True), MSG_NONE

    def on_csv(res, case, request: gr.Request):
        if res is None:
            return gr.update(value=None, visible=False), err_html("Chưa có kết quả để xuất. Hãy bấm “Phân tích” trước.")
        d = FILES.dir_for(request.session_hash)
        p = report.make_csv(res, cfg, case, d / "ket-qua.csv")
        return gr.update(value=p, visible=True), MSG_NONE

    def on_unload(request: gr.Request):
        FILES.cleanup(request.session_hash)

    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="stone",
                           font=["Segoe UI", "Arial", "sans-serif"], font_mono=["Consolas", "monospace"])
    with gr.Blocks(title="Hỗ trợ chẩn đoán bệnh võng mạc từ ảnh OCT", theme=theme, css=CSS, head=HEAD,
                   analytics_enabled=False, delete_cache=(60, 300)) as demo:
        st_data = gr.State(None)
        st_res = gr.State(None)
        gr.HTML('<div id="titlebar">Hệ thống hỗ trợ chẩn đoán bệnh võng mạc từ ảnh OCT</div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300) as col1:
                gr.HTML('<div class="colh">1. Ảnh OCT</div>')
                img = gr.Image(elem_id="img-in", type="filepath", sources=["upload"], show_label=False, interactive=True, height=330,
                               show_download_button=False, show_fullscreen_button=False, show_share_button=False,
                               placeholder="Kéo ảnh JPEG/PNG vào đây", format="png")
                with gr.Row():
                    pick = gr.UploadButton("Chọn ảnh", file_count="single", elem_classes="btn-grey", min_width=100)
                    go = gr.Button("Phân tích", variant="primary", elem_id="btn-analyse", min_width=100)
                msg = gr.HTML(MSG_NONE)
            with gr.Column(scale=1, min_width=300):
                gr.HTML('<div class="colh">2. Vùng ảnh hưởng</div>')
                cam_img = gr.Image(elem_id="img-cam", show_label=False, interactive=False, height=330, show_download_button=False,
                                   show_fullscreen_button=False, show_share_button=False, type="numpy",
                                   placeholder="Bản đồ nhiệt Grad-CAM chồng lên ảnh gốc")
                cls = gr.Radio(list(CLASSES), value="CNV", label="Xem vùng ảnh hưởng của lớp")
                alpha = gr.Slider(0.0, 1.0, value=0.45, step=0.05, label="Độ đậm của lớp phủ")
                gr.HTML('<div class="legend"><span>ít ảnh hưởng</span><div class="grad"></div><span>nhiều</span></div>'
                        '<div class="legend">Xanh = ít ảnh hưởng, đỏ = nhiều ảnh hưởng đến kết quả</div>')
            with gr.Column(scale=1, min_width=300):
                gr.HTML('<div class="colh">3. Kết quả</div>')
                pred = gr.HTML(pred_html())
                bars = gr.HTML(bars_html())
                conf = gr.HTML(conf_html())
                case = gr.Textbox(label="Mã ca (tùy chọn, in lên phiếu)", max_length=40, lines=1)
                b_pdf = gr.Button("Xuất phiếu kết quả (PDF)", elem_classes="btn-grey")
                b_csv = gr.Button("Xuất CSV", elem_classes="btn-grey")
                files = gr.File(label="Tệp đã xuất (bấm để tải)", visible=False, interactive=False)
        if SAMPLES:
          with col1:
            gr.Examples(examples=[[str(p)] for p in SAMPLES], inputs=[img], label="Ảnh mẫu (bấm để nạp)", fn=on_example,
                        outputs=[img, st_data, st_res, msg, cam_img, pred, bars, conf, files],
                        run_on_click=True, cache_examples=False, examples_per_page=5)
        with gr.Accordion("Về mô hình", open=False):
            k, e, o = nums.get("kermany", {}), nums.get("neh", {}), nums.get("octdl", {})
            f = lambda d, key: core.fmt_pct(d[key]) if d else "—"  # noqa: E731
            gr.Markdown(f"""
**{cfg['ten']}** là một mạng ResNet50 duy nhất, có trọng số bằng trung bình cộng của 4 mạng cùng huấn luyện từ một điểm xuất phát.
Nhờ vậy chi phí suy luận chỉ bằng một mạng, nhẹ hơn tổ hợp 4 mạng 4 lần. Bản đang dùng: phiên bản {cfg['phien_ban']}, khối {cfg['khoi']}.
Nhiệt độ hiệu chuẩn T = {cfg['T']:.3f}; ngưỡng tin cậy τ = {cfg['tau']:.3f} (chọn trên tập kiểm định để độ chính xác phần được chấp nhận ≥ {cfg['muc_tieu_do_chinh_xac']*100:.0f}%).

| Bộ ảnh kiểm tra (trung bình 6 lần chạy) | Độ chính xác | Macro-F1 |
|---|---|---|
| Kermany (cùng nguồn huấn luyện, bốn lớp) | {f(k,'oa')} | {f(k,'macro_f1')} |
| NEH-UT (cùng hãng máy, nơi khác) | {f(e,'oa')} | {f(e,'macro_f1')} |
| OCTDL (hãng máy khác) | {f(o,'oa')} | {f(o,'macro_f1')} |

**Giới hạn:** chỉ nhận ảnh B-scan vùng hoàng điểm; chỉ phân biệt 4 lớp (CNV, DME, DRUSEN, bình thường), không nhận biết bệnh khác;
yếu hơn với DRUSEN và với ảnh từ nguồn khác máy huấn luyện (xem bảng); ảnh chất lượng kém cho kết quả kém tin cậy.
Bản đồ Grad-CAM cho thấy vùng ảnh hưởng đến quyết định của mô hình, không phải ranh giới tổn thương.
""")
        gr.HTML('<div id="disclaimer">' + core.KHUYEN_CAO + '</div>')

        load_out = [img, st_data, st_res, msg, cam_img, pred, bars, conf, files]
        img.upload(on_upload, img, load_out, show_progress="hidden")
        pick.upload(on_upload, pick, load_out, show_progress="hidden")
        img.clear(lambda: (None, None, MSG_NONE, None, pred_html(), bars_html(), conf_html(),
                           gr.update(value=None, visible=False)),
                  None, [st_data, st_res, msg, cam_img, pred, bars, conf, files], show_progress="hidden")
        go.click(on_analyse, [st_data, case], [cam_img, st_res, msg, pred, bars, conf, cls],
                 concurrency_limit=1, api_name="phan_tich")
        cls.input(on_cam, [st_res, cls, alpha], cam_img, show_progress="hidden")
        alpha.release(on_cam, [st_res, cls, alpha], cam_img, show_progress="hidden")
        b_pdf.click(on_pdf, [st_res, case, cls, alpha], [files, msg], api_name="xuat_pdf")
        b_csv.click(on_csv, [st_res, case], [files, msg], api_name="xuat_csv")
        demo.unload(on_unload)
    return demo


class _Csp:
    """Chặn trình duyệt tải bất cứ thứ gì từ ngoài máy (gradio mặc định nạp một tệp js từ cdnjs)."""

    HEADER = (b"content-security-policy",
              b"default-src 'self' data: blob:; script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; "
              b"style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'self'")

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def _send(msg):
            if msg["type"] == "http.response.start":
                msg["headers"] = [h for h in msg.get("headers", []) if h[0].lower() != self.HEADER[0]] + [self.HEADER]
            await send(msg)
        return await self.app(scope, receive, _send)


def main(argv=None):
    import uvicorn
    from fastapi import FastAPI
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("OCT_APP_PORT", 7860)))
    ap.add_argument("--mo-trinh-duyet", action="store_true", help="tự mở trình duyệt")
    a = ap.parse_args(argv)
    try:
        bundle = core.load_bundle()
    except core.ModelError as e:
        sys.exit(f"LỖI: {e}")
    demo = build_demo(bundle)
    demo.queue(default_concurrency_limit=1, max_size=8)
    app = gr.mount_gradio_app(FastAPI(), demo, path="/", max_file_size="25mb")   # không dùng share, không flagging
    app.add_middleware(_Csp)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Ứng dụng đang chạy tại {url} (chỉ truy cập được từ máy này). Nhấn Ctrl+C để tắt.", flush=True)
    if a.mo_trinh_duyet:
        import threading
        import webbrowser
        threading.Timer(2.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
