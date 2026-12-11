"""A real Chromium and Firefox handshake reaches /api/voice/stream from a second host name.

The app is published twice: on its public URL behind Caddy, and on the tailnet name
behind Tailscale Serve, both over HTTPS. A page on the tailnet name opens the socket with
an Origin that is not THERAPY_PUBLIC_URL. Here the server itself speaks TLS on localhost. That browser must be admitted, and a page on another site
must not. What each browser actually sends is recorded, since hand-set headers cannot
show whether it sends Sec-Fetch-Site on a WebSocket handshake.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import sync_playwright

from tests.utils.accounts_mode import accounts_required
from tests.utils.voice_stream_client import serve
from therapy.accounts import middleware
from therapy.accounts.catalog import catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.server import app as app_module

OPEN_SOCKET = """
async (url) => await new Promise((resolve) => {
  const ws = new WebSocket(url);
  ws.onopen = () => ws.send(JSON.stringify({type: "hello", version: 1, capabilities: ["voice_stream_v2"]}));
  ws.onmessage = (event) => { resolve(JSON.parse(event.data).type); ws.close(); };
  ws.onclose = (event) => resolve("closed:" + event.code);
})
"""


@pytest.fixture
def owner_server(data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[int, str, list[dict[str, str]]]]:
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "https://therapy.example")
    seen: list[dict[str, str]] = []
    real = middleware.admit_websocket

    async def recording(scope: dict[str, object]) -> tuple[object, str | None]:
        signed_in, refusal = await real(scope)
        headers = {k.decode(): v.decode() for k, v in cast(list[tuple[bytes, bytes]], scope["headers"])}
        seen.append(
            {
                "origin": headers.get("origin", ""),
                "host": headers.get("host", ""),
                "sec-fetch-site": headers.get("sec-fetch-site", ""),
                "cookie": "yes" if SESSION_COOKIE in headers.get("cookie", "") else "no",
                "refusal": refusal or "",
            }
        )
        return signed_in, refusal

    monkeypatch.setattr(middleware, "admit_websocket", recording)
    with accounts_required(monkeypatch):
        catalog = catalog_for(data_dir)
        invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
        owner = catalog.sign_in_with_provider("https://issuer.test", "owner", None, invitation=invite)
        token = catalog.issue_session(owner, method="test")
        cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost",
             "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
            check=True, capture_output=True,
        )
        with serve(app_module.app, certfile=str(cert), keyfile=str(key)) as server:
            port = int(server.url.split(":")[2].split("/")[0])
            yield port, token, seen


@pytest.mark.parametrize("engine", ["chromium", "firefox"])
def test_a_page_on_the_tailnet_name_is_admitted_and_another_site_is_not(
    engine: str, owner_server: tuple[int, str, list[dict[str, str]]]
) -> None:
    port, token, seen = owner_server
    with sync_playwright() as playwright:
        browser = getattr(playwright, engine).launch()
        try:
            page = browser.new_context(ignore_https_errors=True).new_page()
            page.goto(f"https://localhost:{port}/health")
            page.evaluate(f"document.cookie = '{SESSION_COOKIE}={token}; Secure; Path=/; SameSite=Lax'")
            own = page.evaluate(OPEN_SOCKET, f"wss://localhost:{port}/api/voice/stream")
            page.goto(f"https://127.0.0.1:{port}/health")
            foreign = page.evaluate(OPEN_SOCKET, f"wss://localhost:{port}/api/voice/stream")
        finally:
            browser.close()
    print(engine, json.dumps(seen))
    assert seen[0]["cookie"] == "yes", seen
    assert own == "hello", seen
    assert seen[0]["refusal"] == ""
    assert foreign.startswith("closed:"), seen
    assert seen[1]["refusal"] != "", seen
