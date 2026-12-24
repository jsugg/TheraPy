import re
from pathlib import Path
from shutil import copytree
from typing import cast

import pytest
from fastapi.testclient import TestClient

from tests.utils.type_contracts import HttpTestClient
from therapy.accounts.catalog import catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.server import app as app_mod


@pytest.mark.parametrize("auth", ["legacy", "signed-out", "locked"])
def test_version_is_public_and_uncacheable(
    auth: str, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_AUTH", "legacy" if auth == "legacy" else "required")
    with TestClient(app_mod.app, base_url="https://testserver") as test_client:
        browser = cast(HttpTestClient, test_client)
        if auth == "locked":
            catalog = catalog_for(data_dir)
            invite, _ = catalog.create_invitation(ttl_seconds=3600)
            account = catalog.sign_in_with_provider(
                "https://issuer.example", "member", None, invitation=invite
            )
            token = catalog.issue_session(account, method="test")
            signed_in = catalog.resolve_session(token)
            assert signed_in is not None
            catalog.set_pin(signed_in.session_id, "2468")
            catalog.lock(signed_in.session_id)
            browser.headers["cookie"] = f"{SESSION_COOKIE}={token}"
            assert browser.get("/api/sessions").status_code == 423
        elif auth == "signed-out":
            assert browser.get("/api/sessions").status_code == 401
        response = browser.get("/api/version")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        version = browser.get("/sw.js").headers["X-Therapy-Shell-Manifest"]
        assert re.fullmatch(r"[a-f0-9]{64}", version)
        assert response.json() == {"shell": f"therapy-shell-{version}"}


def test_version_is_pinned_until_the_next_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    static = tmp_path / "static"
    copytree(app_mod.STATIC_DIR, static)
    monkeypatch.setattr(app_mod, "STATIC_DIR", static)
    with TestClient(app_mod.app, base_url="https://testserver") as test_client:
        browser = cast(HttpTestClient, test_client)
        previous = browser.get("/api/version").json()
        sw = static / "sw.js"
        sw.write_text(sw.read_text() + "\n// updated deployment\n")
        assert browser.get("/api/version").json() == previous
    next_static = tmp_path / "next-static"
    copytree(static, next_static)
    monkeypatch.setattr(app_mod, "STATIC_DIR", next_static)
    with TestClient(app_mod.app, base_url="https://testserver") as test_client:
        browser = cast(HttpTestClient, test_client)
        assert browser.get("/api/version").json() != previous
        previous_digest = previous["shell"].removeprefix("therapy-shell-")
        archived = browser.get(f"/_shell/{previous_digest}/ui/app-update.js")
        assert archived.status_code == 200
        assert archived.headers["X-Therapy-Shell-Manifest"] == previous_digest


def test_update_helper_is_served_while_account_gate_follows_auth_mode(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_mod, "_account_files_served", False)
    assert client.get("/ui/app-update.js").status_code == 200
    assert client.get("/ui/account-gate.js").status_code == 404
    monkeypatch.setattr(app_mod, "_account_files_served", True)
    assert client.get("/ui/app-update.js").status_code == 200
    assert client.get("/ui/account-gate.js").status_code == 200


def test_a_release_the_server_dropped_gets_the_current_file(client: HttpTestClient) -> None:
    """An installed app older than the kept releases asks for its own files. "Not found" left it unstyled.

    The current file, labelled current, makes its worker use the copy it holds.
    """
    current = client.get("/sw.js").headers["X-Therapy-Shell-Manifest"]
    dropped = "0" * 64
    for path in ("/styles.css", "/ui/tokens.css", "/app.js", "/avatars/luna/portrait-sm.webp"):
        answer = client.get(f"/_shell/{dropped}{path}")
        assert answer.status_code == 200, path
        assert answer.headers["X-Therapy-Shell-Manifest"] == current
        assert answer.content == client.get(path).content
    assert client.get(f"/_shell/{dropped}/no-such-file.js").status_code == 404
