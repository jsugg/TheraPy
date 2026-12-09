# tests/scripts/push_probe_server.py
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

EVENTS: list[dict[str, Any]] = []
_MAX_BODY_BYTES = 64 * 1024
_SOCKET_TIMEOUT_SECONDS = 2.0


class H(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > _MAX_BODY_BYTES:
            self.send_error(413)
            return
        try:
            raw = self.rfile.read(length)
        except TimeoutError:
            self.send_error(408)
            return
        if len(raw) != length:
            self.send_error(400)
            return
        body = json.loads(raw or b"{}")
        if not isinstance(body, dict):
            self.send_error(400)
            return
        EVENTS.append({**body, "received_at": time.time()})
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        for k, v in [
            ("Allow-Origin", "*"),
            ("Allow-Headers", "*"),
            ("Allow-Methods", "POST"),
        ]:
            self.send_header(f"Access-Control-{k}", v)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass


class ProbeHTTPServer(HTTPServer):
    """HTTP server with bounded client reads and observable worker shutdown."""

    serve_thread: threading.Thread

    def get_request(self) -> tuple[socket.socket, tuple[str, int]]:
        """Apply a read bound before a handler can consume a request body."""
        connection, address = super().get_request()
        connection.settimeout(_SOCKET_TIMEOUT_SECONDS)
        return connection, address

    def close(self, *, timeout: float) -> None:
        """Stop serving without letting fixture cleanup outlive its budget."""
        shutdown = threading.Thread(target=self.shutdown, daemon=True)
        shutdown.start()
        shutdown.join(timeout)
        if shutdown.is_alive():
            raise TimeoutError("push probe shutdown exceeded its cleanup deadline")
        self.server_close()
        self.serve_thread.join(timeout)
        if self.serve_thread.is_alive():
            raise TimeoutError("push probe worker did not stop before cleanup deadline")


def serve(port: int = 9099) -> tuple[ProbeHTTPServer, list[dict[str, Any]]]:
    """Start a bounded loopback receipt server."""
    srv = ProbeHTTPServer(("0.0.0.0", port), H)
    srv.serve_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv.serve_thread.start()
    return srv, EVENTS
