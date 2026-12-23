"""Server cho trang "Thử viết review". Chỉ nghe trên máy này, chỉ đưa ra file giao diện và gói tra cứu, không ghi lại review nào.

`public=True` dùng khi mở link qua Cloudflare Tunnel: không đưa ra gói tra cứu, vì gói có nguyên văn review.
"""
from __future__ import annotations

import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from src.data.config import PROJECT_ROOT

from .live import InputError

HOME = "/frontend/web/index.html"
PUBLIC = ("frontend/web", "outputs/ui")             # `data/` và phần còn lại của repo không bao giờ được đưa ra
MAX_BODY = 64_000
TUNNEL = ".trycloudflare.com"
BUSY = 4                                            # số lượt chấm cùng lúc tối đa, để máy không quá tải


def make_server(scorer, port: int = 8000, root: Path = PROJECT_ROOT, public: bool = False) -> ThreadingHTTPServer:
    root = Path(root).resolve()
    folders = [root / p for p in (PUBLIC[:1] if public else PUBLIC)]
    slots = threading.BoundedSemaphore(BUSY)

    class Handler(SimpleHTTPRequestHandler):
        timeout = 30                                # kết nối treo thì bỏ, không giữ luồng mãi
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2"}

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def log_message(self, *args):
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def _local(self) -> bool:
            """Chặn trang web khác trỏ tên miền của họ về máy này để đọc dữ liệu."""
            name = self.headers.get("Host", "").rsplit(":", 1)[0]
            if name in ("127.0.0.1", "localhost") or public and name.endswith(TUNNEL):
                return True
            self.send_error(403)
            return False

        def _json(self, value, status: int = 200) -> None:
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._local():
                return
            path = unquote(urlsplit(self.path).path)
            if path == "/":
                self.send_response(302)
                self.send_header("Location", HOME)
                self.end_headers()
            elif path == "/api/options":
                self._json({**scorer.options(), "public": public})
            else:
                target = Path(self.translate_path(self.path)).resolve()
                if target.is_file() and any(target.is_relative_to(p) for p in folders):
                    super().do_GET()
                else:
                    self.send_error(404)

        def do_HEAD(self):
            self.send_error(405)

        def do_POST(self):
            if not self._local():
                return
            if self.path != "/api/score":
                return self.send_error(404)
            # Bắt buộc JSON: trang khác muốn gửi kiểu này phải xin phép trước, và server không cho
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self.send_error(411)
            if not 0 <= size <= MAX_BODY:
                self.close_connection = True
                return self._json({"error": "Review quá dài."}, 413)
            try:
                q = json.loads(self.rfile.read(size))
                if not isinstance(q, dict):
                    raise InputError("Dữ liệu gửi lên không hợp lệ.")
                if not slots.acquire(timeout=10):
                    return self._json({"error": "Đang có nhiều người thử cùng lúc, bạn chờ vài giây rồi bấm lại."}, 503)
                try:
                    answer = scorer.score(q.get("text"), q.get("stars"), q.get("place"), q.get("profile"))
                finally:
                    slots.release()
            except InputError as err:
                return self._json({"error": str(err)}, 400)
            except ValueError:
                return self._json({"error": "Dữ liệu gửi lên không hợp lệ."}, 400)
            self._json(answer)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
