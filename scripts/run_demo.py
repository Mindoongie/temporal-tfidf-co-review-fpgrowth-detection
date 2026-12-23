"""Mở giao diện kèm trang "Thử viết review" trên máy này. Dừng bằng Ctrl+C.

    python scripts/run_demo.py                # http://127.0.0.1:8000
    python scripts/run_demo.py --port 8010 --no-browser
    python scripts/run_demo.py --public       # để mở link công khai bằng Cloudflare Tunnel, không kèm nguyên văn review

Lần đầu cần chạy `python scripts/make_demo.py`. Không cần mạng. Máy khác chỉ vào được khi chạy thêm cloudflared (docs/ui.md, mục 4.6).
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
    a.add_argument("--public", action="store_true")
    a = a.parse_args()
    if not all((DEMO / f).exists() for f in ("meta.json", "graph.json")):
        raise SystemExit("Chưa có outputs/demo/, hoặc gói đã cũ. Chạy trước: python scripts/make_demo.py")
    print("Đang nạp mô hình...", flush=True)
    scorer = LiveScorer()
    try:
        server = make_server(scorer, a.port, public=a.public)
    except OSError:
        raise SystemExit(f"Cổng {a.port} đang bận. Thử: python scripts/run_demo.py --port {a.port + 1}")
    url = f"http://127.0.0.1:{a.port}/frontend/web/index.html#thu-review"
    print(f"Mở {url}\nDừng: Ctrl+C", flush=True)
    if a.public:
        print(f"Chế độ công khai: đã chặn gói tra cứu. Mở link ở cửa sổ lệnh khác:\n  cloudflared tunnel --url http://127.0.0.1:{a.port}", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
