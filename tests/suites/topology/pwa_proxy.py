"""Fixed-upstream HTTP bridge for the isolated real-browser topology lane.

The browser needs the application shell and its same-origin signaling routes,
but it must not gain an IP route to the server-side peer. This proxy accepts
ordinary HTTP methods only, rejects tunnelling, and always forwards to one
configured application host. It therefore carries application HTTP without
becoming a general bridge between the two internal Docker networks.
"""

from __future__ import annotations

import argparse
import http.client
from collections.abc import Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar, cast

MAX_BODY_BYTES = 2 * 1024 * 1024
HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
ALLOWED_METHODS = frozenset(
    {"DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"}
)


class FixedUpstreamProxy(BaseHTTPRequestHandler):
    """Forward bounded HTTP requests to one application and nowhere else."""

    protocol_version = "HTTP/1.1"
    upstream_host: ClassVar[str]
    upstream_port: ClassVar[int]
    upstream_timeout: ClassVar[float]

    def do_CONNECT(self) -> None:
        """Refuse tunnels so the bridge cannot carry arbitrary network traffic."""
        self.send_error(405, "HTTP tunnelling is unavailable")

    def do_DELETE(self) -> None:
        """Forward a same-origin DELETE request."""
        self._forward()

    def do_GET(self) -> None:
        """Forward a same-origin GET request or answer the local health probe."""
        if self.path == "/__proxy_health":
            self._health()
            return
        self._forward()

    def do_HEAD(self) -> None:
        """Forward a same-origin HEAD request."""
        self._forward()

    def do_OPTIONS(self) -> None:
        """Forward a same-origin OPTIONS request."""
        self._forward()

    def do_PATCH(self) -> None:
        """Forward a same-origin PATCH request."""
        self._forward()

    def do_POST(self) -> None:
        """Forward a same-origin POST request."""
        self._forward()

    def do_PUT(self) -> None:
        """Forward a same-origin PUT request."""
        self._forward()

    def log_message(self, format: str, *args: object) -> None:
        """Keep the lane output focused on test evidence."""
        del format, args

    def _health(self) -> None:
        body = b"ok\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _forward(self) -> None:
        if self.command not in ALLOWED_METHODS:
            self.send_error(405, "HTTP method is unavailable")
            return
        if not self.path.startswith("/") or self.path.startswith("//"):
            self.send_error(400, "request target must be an origin path")
            return
        try:
            body = self._read_body()
        except ValueError as exc:
            self.send_error(413, str(exc))
            return

        headers = {
            name: value
            for name, value in self.headers.items()
            if name.lower() not in HOP_BY_HOP_HEADERS
            and name.lower() not in {"content-length", "host"}
        }
        headers["Host"] = f"{self.upstream_host}:{self.upstream_port}"
        headers["X-Forwarded-Host"] = self.headers.get("Host", "turn-edge")
        headers["X-Forwarded-Proto"] = "http"
        if body:
            headers["Content-Length"] = str(len(body))

        connection = http.client.HTTPConnection(
            self.upstream_host,
            self.upstream_port,
            timeout=self.upstream_timeout,
        )
        try:
            connection.request(self.command, self.path, body=body, headers=headers)
            response = connection.getresponse()
            response_body = response.read()
            self.send_response(response.status, response.reason)
            self._write_headers(response.getheaders(), len(response_body))
            if self.command != "HEAD":
                self.wfile.write(response_body)
        except (OSError, TimeoutError, http.client.HTTPException):
            self.send_error(502, "application HTTP endpoint is unavailable")
        finally:
            connection.close()

    def _read_body(self) -> bytes:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return b""
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("request body length is invalid") from exc
        if not 0 <= length <= MAX_BODY_BYTES:
            raise ValueError(f"request body exceeds {MAX_BODY_BYTES} bytes")
        return self.rfile.read(length)

    def _write_headers(
        self,
        headers: Iterable[tuple[str, str]],
        body_length: int,
    ) -> None:
        for name, value in headers:
            if name.lower() in HOP_BY_HOP_HEADERS or name.lower() == "content-length":
                continue
            self.send_header(name, value)
        self.send_header("Content-Length", str(body_length))
        self.end_headers()


def _parse_args() -> argparse.Namespace:
    """Parse the one fixed upstream and bounded listener controls."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=8080)
    parser.add_argument("--upstream-host", required=True)
    parser.add_argument("--upstream-port", type=int, default=8000)
    parser.add_argument("--upstream-timeout", type=float, default=15.0)
    args = parser.parse_args()
    for name in ("listen_port", "upstream_port"):
        value = cast(int, getattr(args, name))
        if not 1 <= value <= 65_535:
            parser.error(f"--{name.replace('_', '-')} must be between 1 and 65535")
    if not 1.0 <= cast(float, args.upstream_timeout) <= 60.0:
        parser.error("--upstream-timeout must be between 1 and 60 seconds")
    return args


def main() -> int:
    """Serve the fixed application endpoint until the container stops."""
    args = _parse_args()
    FixedUpstreamProxy.upstream_host = cast(str, args.upstream_host)
    FixedUpstreamProxy.upstream_port = cast(int, args.upstream_port)
    FixedUpstreamProxy.upstream_timeout = cast(float, args.upstream_timeout)
    server = ThreadingHTTPServer(
        (cast(str, args.listen_host), cast(int, args.listen_port)),
        FixedUpstreamProxy,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
