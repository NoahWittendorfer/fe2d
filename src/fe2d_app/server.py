"""Local web server for the window. It listens on this computer only (127.0.0.1)."""
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .engine import Busy, Engine
from .shapes import SHAPES

STATIC = Path(__file__).parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".svg": "image/svg+xml", ".ico": "image/x-icon"}
GRACE = 8.0                                                         # s between closing the window and the end


def catalogue():
    return {key: dict(name=s.name, edges=s.edges,
                      parameters=[dict(key=k, label=label, value=value) for k, label, value in s.parameters])
            for key, s in SHAPES.items()}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False                                     # on Windows two programs could share the port otherwise

    def __init__(self, port=0, stay=False):
        super().__init__(("127.0.0.1", port), Handler)
        self.engine, self.stay, self.closing = Engine(), stay, None
        self.hosts = {f"{name}:{self.server_port}" for name in ("127.0.0.1", "localhost")}

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}/"

    def watch(self):
        """End the program some seconds after the window was closed (a reload comes back in time)"""
        while True:
            time.sleep(0.5)
            if self.closing and time.monotonic() > self.closing:
                self.shutdown()
                return

    def run(self):
        if not self.stay:
            threading.Thread(target=self.watch, daemon=True).start()
        try:
            self.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.engine.close()
            self.server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, content, kind="application/json", status=200, name=None):
        if not isinstance(content, bytes):
            content = json.dumps(content, allow_nan=False, default=float).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'")
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(content)

    def _allowed(self):
        """Only the own window may talk to the server, no other web page open in the browser"""
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") in self.server.hosts
                and (origin is None or urlsplit(origin).netloc in self.server.hosts))

    def do_GET(self):
        if not self._allowed():
            return self._send({"error": "forbidden"}, status=403)
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        engine = self.server.engine
        self.server.closing = None
        try:
            if url.path == "/api/catalogue":
                return self._send(catalogue())
            if url.path == "/api/status":
                return self._send(engine.status(int(query.get("from", 0)), query.get("mesh") != "0"))
            if url.path in ("/api/frame", "/api/vtu"):
                job, i = engine.job, int(query["i"])
                if job is None or str(job["id"]) != query["job"] or not 0 <= i < len(job["frames"]):
                    return self._send({"error": "This result is no longer available."}, status=404)
                if url.path == "/api/frame":
                    return self._send(job["values"][i], "application/octet-stream")
                return self._send(vtu(job, i), "application/xml", name=f"fe2d_step_{i}.vtu")
        except (KeyError, ValueError):
            return self._send({"error": "bad request"}, status=400)
        file = STATIC / (url.path.lstrip("/") or "index.html")
        if file.parent != STATIC or file.suffix not in TYPES or not file.is_file():
            return self._send({"error": "not found"}, status=404)
        self._send(file.read_bytes(), TYPES[file.suffix])

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(length, 1_000_000))
        if not self._allowed():
            return self._send({"error": "forbidden"}, status=403)
        engine = self.server.engine
        if self.path == "/api/bye":                                 # the window was closed or reloaded
            self.server.closing = time.monotonic() + GRACE
            return self._send({})
        self.server.closing = None
        try:
            if self.path == "/api/mesh":
                return self._send(engine.mesh(json.loads(body)))
            if self.path == "/api/solve":
                return self._send({"id": engine.solve(json.loads(body))})
            if self.path == "/api/cancel":
                engine.cancel()
                return self._send({})
        except Busy:
            return self._send({"error": "A calculation is running."}, status=409)
        except ValueError as error:
            return self._send({"error": str(error)}, status=400)
        self._send({"error": "not found"}, status=404)


def vtu(job, i):
    """Load step i as a ParaView file"""
    from fe2d.io import write_vtu

    from .model import rebuild
    mesh, fields = rebuild(job["mesh"]), job["fields"]
    values = np.frombuffer(job["values"][i], np.float32).reshape(len(fields), -1).astype(float)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "step.vtu"
        write_vtu(path, mesh, np.stack([values[0], values[1]], axis=1).ravel(),
                  point_data={name: v for name, v in zip(fields[2:], values[2:])})
        return path.read_bytes()
