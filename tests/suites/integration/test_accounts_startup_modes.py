"""Accounts are decided when the process starts: off is the app as it was before accounts.

Each mode runs in its own process, so the app is built from scratch the way the
server builds it, not reconfigured after import.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

pytestmark = pytest.mark.integration

_PROBE = """
import json, sys
from fastapi.testclient import TestClient
from therapy.server import app as app_mod

schema = app_mod.app.openapi()
with TestClient(app_mod.app) as client:
    page = client.get("/").text
    answers = {
        f"{method} {path}": client.request(method, path, json={}).status_code
        for method, path in (
            ("GET", "/api/auth/me"),
            ("POST", "/api/auth/unlock/pin"),
            ("POST", "/api/auth/lock"),
            ("DELETE", "/api/auth/accounts/x"),
            ("DELETE", "/api/auth/account"),
            ("GET", "/api/auth/invitations"),
        )
    }
    files = {
        path: [client.request(method, path).status_code for method in ("GET", "HEAD")]
        for path in (
            "/signin.html", "/ui/signin.js", "/ui/account-gate.js", "/ui/owner-accounts.js"
        )
    }
index = schema["paths"]["/"]["get"]
print(json.dumps({
    "auth_paths": sorted(p for p in schema["paths"] if p.startswith("/api/auth")),
    "tags": sorted({t for ops in schema["paths"].values() for op in ops.values() for t in op.get("tags", [])}),
    "index": {k: index[k] for k in sorted(index) if k != "operationId"},
    "gate": "/ui/account-gate.js" in page,
    "answers": answers,
    "files": files,
}))
"""


def _start(mode: str | None, data_dir: Path) -> dict[str, object]:
    env = {k: v for k, v in os.environ.items() if k != "THERAPY_AUTH"}
    if mode is not None:
        env["THERAPY_AUTH"] = mode
    env["THERAPY_DATA_DIR"] = str(data_dir)
    done = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("mode", [None, "legacy"])
def test_off_at_start_the_app_has_no_account_route_and_the_old_page(
    tmp_path: Path, mode: str | None
) -> None:
    started = _start(mode, tmp_path)

    assert started["auth_paths"] == []
    assert "accounts" not in cast_list(started["tags"])
    assert started["index"] == {
        "summary": "Index",
        "responses": {
            "200": {
                "description": "Successful Response",
                "content": {"application/json": {"schema": {}}},
            }
        },
    }
    assert started["gate"] is False
    # The static fallback answers as it did before accounts: 404 to GET, 405 otherwise.
    assert started["answers"] == {
        "GET /api/auth/me": 404,
        "POST /api/auth/unlock/pin": 405,
        "POST /api/auth/lock": 405,
        "DELETE /api/auth/accounts/x": 405,
        "DELETE /api/auth/account": 405,
        "GET /api/auth/invitations": 404,
    }
    # The sign-in page and the gate are files the base never had.
    assert started["files"] == {
        "/signin.html": [404, 404],
        "/ui/signin.js": [404, 404],
        "/ui/account-gate.js": [404, 404],
        "/ui/owner-accounts.js": [404, 404],
    }
    assert not (tmp_path / "accounts").exists()


def test_required_at_start_the_app_has_the_account_routes_and_the_gate(
    tmp_path: Path,
) -> None:
    started = _start("required", tmp_path)

    paths = cast_list(started["auth_paths"])
    assert "/api/auth/me" in paths
    assert "/api/auth/unlock/pin" in paths
    assert "/api/auth/accounts/{account_id}" in paths
    assert "/api/auth/account" in paths
    assert started["gate"] is True
    answers = started["answers"]
    assert isinstance(answers, dict)
    assert answers["GET /api/auth/me"] == 401
    assert answers["DELETE /api/auth/account"] == 401
    assert answers["POST /api/auth/unlock/pin"] == 401
    assert started["files"] == {
        "/signin.html": [200, 200],
        "/ui/signin.js": [200, 200],
        "/ui/account-gate.js": [200, 200],
        "/ui/owner-accounts.js": [200, 200],
    }


def cast_list(value: object) -> list[str]:
    assert isinstance(value, list)
    return [str(item) for item in cast("list[object]", value)]
