"""Mở giao diện kèm trang "Thử viết review" trên máy này. Dừng bằng Ctrl+C.

    python scripts/run_demo.py                # http://127.0.0.1:8000
    python scripts/run_demo.py --port 8010 --no-browser

Lần đầu cần chạy `python scripts/make_demo.py`. Không cần mạng, máy khác không truy cập được.
"""
import argparse
import webbrowser

import _bootstrap  # noqa: F401

from src.demo.live import DEMO, LiveScorer
from src.demo.server import make_server

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--no-browser", action="store_true")
    a = a.parse_args()
    if not (DEMO / "meta.json").exists():
        raise SystemExit("Chưa có outputs/demo/. Chạy trước: python scripts/make_demo.py")
    print("Đang nạp mô hình...", flush=True)
    scorer = LiveScorer()
    try:
        server = make_server(scorer, a.port)
    except OSError:
        raise SystemExit(f"Cổng {a.port} đang bận. Thử: python scripts/run_demo.py --port {a.port + 1}")
    url = f"http://127.0.0.1:{a.port}/frontend/web/index.html#thu-review"
    print(f"Mở {url}\nDừng: Ctrl+C", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
