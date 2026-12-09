from __future__ import annotations

import ast
import json
import threading
from collections.abc import Generator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tests.fixtures import emulator


class _HealthHandler(BaseHTTPRequestHandler):
    payload = b""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(self.payload)

    def log_message(self, format: str, *args: object) -> None:
        del format, args


@pytest.fixture
def health_server() -> Generator[str, None, None]:
    server = HTTPServer(("127.0.0.1", 0), _HealthHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_emulator_default_port_avoids_grafana_and_matches_boot_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("E2E_APP_PORT", raising=False)
    assert emulator.app_port() == "8000"
    script = Path(emulator.SCRIPT).read_text(encoding="utf-8")
    assert 'APP_PORT="${E2E_APP_PORT:-8000}"' in script


def test_emulator_app_port_honors_supported_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("E2E_APP_PORT", "8120")

    assert emulator.app_port() == "8120"


def test_android_page_checks_the_same_server_used_by_the_t2_test() -> None:
    source = Path(emulator.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    android_page = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "android_page"
    )
    parameters = {argument.arg for argument in android_page.args.args}
    calls = [
        node
        for node in ast.walk(android_page)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "assert_therapy_health"
    ]

    assert "real_voice_server" in parameters
    assert len(calls) == 1
    assert isinstance(calls[0].args[0], ast.Name)
    assert calls[0].args[0].id == "real_voice_server"


def test_emulator_health_accepts_therapy_signature(health_server: str) -> None:
    _HealthHandler.payload = json.dumps({"status": "ok", "version": "1.2.3"}).encode()

    emulator.assert_therapy_health(health_server)


def test_emulator_health_rejects_a_non_therapy_service(health_server: str) -> None:
    _HealthHandler.payload = b"<html>Grafana</html>"

    with pytest.raises(RuntimeError, match="not a TheraPy health response"):
        emulator.assert_therapy_health(health_server)
