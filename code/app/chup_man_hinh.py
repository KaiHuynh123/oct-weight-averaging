"""Chụp giao diện cho báo cáo: khổ 1080 px, mật độ điểm ảnh gấp đôi, cắt sát nội dung.

Chạy: D:\\venvs\\oct-app\\Scripts\\python code/app/chup_man_hinh.py   (cần Microsoft Edge)
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE / "anh-chup"
PORT = 7871
MAU = {"2-ket-qua-tin-cay.png": 0, "3-canh-bao-khong-chac-chan.png": 4}


def main():
    env = dict(os.environ, GRADIO_ANALYTICS_ENABLED="False", PYTHONUTF8="1")
    srv = subprocess.Popen([sys.executable, str(HERE / "app.py"), "--port", str(PORT)], env=env)
    try:
        for _ in range(90):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=2)
                break
            except OSError:
                time.sleep(1)
        with sync_playwright() as p:
            br = p.chromium.launch(channel="msedge", headless=True)
            for name, idx in MAU.items():
                pg = br.new_page(viewport={"width": 1080, "height": 1000}, device_scale_factor=2, color_scheme="light")
                pg.goto(f"http://127.0.0.1:{PORT}/")
                pg.wait_for_selector("#btn-analyse")
                pg.locator(".gallery-item, .gallery button").nth(idx).click()
                pg.wait_for_selector("#img-in img")
                pg.wait_for_timeout(800)
                for _ in range(2):  # lần đầu nạp mô hình, lần hai cho thời gian xử lý thường gặp
                    pg.click("#btn-analyse")
                    pg.wait_for_selector("#img-cam img")
                    pg.wait_for_timeout(1500)
                h = pg.evaluate("Math.max(...[...document.querySelectorAll('button')].filter(b=>b.innerText.includes('Về mô hình'))"
                                ".map(b=>b.getBoundingClientRect().bottom))")
                pg.set_viewport_size({"width": 1080, "height": int(h) + 60})
                pg.wait_for_timeout(500)
                pg.mouse.move(5, 5)
                pg.screenshot(path=str(OUT / name))
                print(name, int(h) + 60)
                pg.close()
            br.close()
    finally:
        srv.terminate()
        srv.wait(20)


if __name__ == "__main__":
    main()
