"""Every response the app sends carries the browser hardening headers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, cast

import pytest


class _Response(Protocol):
    status_code: int
    headers: Mapping[str, str]
    text: str


class _Client(Protocol):
    def get(self, url: str) -> _Response: ...
    def post(
        self,
        url: str,
        *,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> _Response: ...

_EXPECTED = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "content-security-policy": "frame-ancestors 'none'",
    "referrer-policy": "same-origin",
    "permissions-policy": "microphone=(self), camera=(), geolocation=()",
}


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/index.html",
        "/app.js",
        "/ui/reconnect.js",
        "/sw.js",
        "/manifest.webmanifest",
        "/styles.css",
        "/api/sessions",
        "/api/ice-config",
        "/no-such-file",
    ],
)
def test_each_response_carries_the_hardening_headers(
    client: _Client, path: str
) -> None:
    response = client.get(path)

    assert {name: response.headers.get(name) for name in _EXPECTED} == _EXPECTED


def test_a_refused_request_carries_them_too(client: _Client) -> None:
    from therapy.server.app import MAX_API_BODY_BYTES

    response = client.post(
        "/api/turn",
        content=b"x" * (MAX_API_BODY_BYTES + 1),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 413
    assert {name: response.headers.get(name) for name in _EXPECTED} == _EXPECTED


def test_a_header_set_by_a_route_is_not_overwritten(client: _Client) -> None:
    from fastapi import Response

    from therapy.server import app as app_mod

    def probe() -> Response:
        return Response(headers={"Referrer-Policy": "no-referrer"})

    app_mod.app.add_api_route("/__probe_own_header", probe)
    routes = app_mod.app.router.routes
    routes.insert(0, routes.pop())
    try:
        response = client.get("/__probe_own_header")
    finally:
        routes.pop(0)

    assert response.headers["referrer-policy"] == "no-referrer"


def test_an_unhandled_500_carries_the_hardening_headers(client: _Client) -> None:
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod

    def probe() -> None:
        raise RuntimeError("synthetic failure")

    app_mod.app.add_api_route("/__probe_raise", probe)
    routes = app_mod.app.router.routes
    routes.insert(0, routes.pop())
    try:
        errors = cast(
            "_Client", TestClient(app_mod.app, raise_server_exceptions=False)
        )
        response = errors.get("/__probe_raise")
    finally:
        routes.pop(0)

    assert response.status_code == 500
    assert response.text == "Internal Server Error"
    assert {name: response.headers.get(name) for name in _EXPECTED} == _EXPECTED
