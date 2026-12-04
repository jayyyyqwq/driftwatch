"""HTTP surface: POST /observe, GET /metrics, /status, /healthz. Standard library only."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from driftwatch.exposition import render
from driftwatch.monitor import Monitor

MAX_BODY = 1 << 20  # 1 MiB
MAX_ROWS = 10_000


def make_server(monitor: Monitor, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # keep stdout quiet
            return

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: object) -> None:
            self._send(code, json.dumps(payload).encode())

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._json(200, {"ok": True})
            elif self.path == "/metrics":
                text = render(monitor, monitor.evaluate())
                self._send(200, text.encode(), "text/plain; version=0.0.4; charset=utf-8")
            elif self.path == "/status":
                reports = monitor.evaluate()
                self._json(
                    200, {"rows": monitor.rows_seen, "features": [r.__dict__ for r in reports]}
                )
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/observe":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                self._json(413 if length > MAX_BODY else 400, {"error": "bad or oversized body"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
            except json.JSONDecodeError:
                self._json(400, {"error": "body is not JSON"})
                return
            rows = (
                payload.get("rows") if isinstance(payload, dict) and "rows" in payload else payload
            )
            if isinstance(rows, dict):
                rows = [rows]
            if not isinstance(rows, list) or len(rows) > MAX_ROWS:
                self._json(
                    400, {"error": f"send an object, a list or {{rows: [...]}}; max {MAX_ROWS}"}
                )
                return
            accepted = sum(
                monitor.observe(r) if isinstance(r, dict) else monitor.reject() for r in rows
            )
            self._json(200, {"accepted": accepted, "rejected": len(rows) - accepted})

    return ThreadingHTTPServer((host, port), Handler)
