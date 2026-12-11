"""Which WebSocket handshake Origins reach the sign-in check at all.

`cross_site` means the Origin was refused before the cookie was read; `signed_out` means
it was accepted and only the missing cookie stopped the handshake.
"""

from __future__ import annotations

import asyncio

import pytest

from therapy.accounts.middleware import admit_websocket


def _scope(origin: str | None, host: str, scheme: str = "ws", site: str | None = None) -> dict[str, object]:
    headers = [(b"host", host.encode())]
    if origin is not None:
        headers.append((b"origin", origin.encode()))
    if site is not None:
        headers.append((b"sec-fetch-site", site.encode()))
    return {"type": "websocket", "scheme": scheme, "path": "/api/voice/stream", "headers": headers}


@pytest.fixture(autouse=True)
def required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "https://therapy.example")


@pytest.mark.parametrize(
    ("origin", "host", "site", "refusal"),
    [
        ("https://therapy.example", "127.0.0.1:8000", None, "signed_out"),
        ("https://netcup.tailnet.ts.net:8001", "netcup.tailnet.ts.net:8001", None, "signed_out"),
        ("http://netcup.tailnet.ts.net:8001", "netcup.tailnet.ts.net:8001", None, "cross_site"),
        ("https://netcup.tailnet.ts.net:8001", "netcup.tailnet.ts.net:8001", "cross-site", "cross_site"),
        ("https://evil.example", "netcup.tailnet.ts.net:8001", None, "cross_site"),
        ("null", "", None, "cross_site"),
        ("https://", "", None, "cross_site"),
        ("null", "netcup.tailnet.ts.net:8001", None, "cross_site"),
    ],
)
def test_handshake_origins(origin: str, host: str, site: str | None, refusal: str) -> None:
    _, reason = asyncio.run(admit_websocket(_scope(origin, host, site=site)))
    assert reason == refusal
