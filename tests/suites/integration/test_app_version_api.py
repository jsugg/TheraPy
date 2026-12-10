import re
from pathlib import Path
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
    version = re.search(
        r'^const CACHE = "([^"]+)";$',
        (app_mod.STATIC_DIR / "sw.js").read_text(encoding="utf-8"),
        re.M,
    )
    assert version is not None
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
        assert response.json() == {"shell": version[1]}


def test_version_reads_the_deployed_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_mod, "STATIC_DIR", tmp_path)
    (tmp_path / "sw.js").write_text('const CACHE = "therapy-shell-v100";\n')
    with TestClient(app_mod.app, base_url="https://testserver") as test_client:
        browser = cast(HttpTestClient, test_client)
        assert browser.get("/api/version").json() == {"shell": "therapy-shell-v100"}


def test_update_helper_is_served_while_account_gate_follows_auth_mode(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_mod, "_account_files_served", False)
    assert client.get("/ui/app-update.js").status_code == 200
    assert client.get("/ui/account-gate.js").status_code == 404
    monkeypatch.setattr(app_mod, "_account_files_served", True)
    assert client.get("/ui/app-update.js").status_code == 200
    assert client.get("/ui/account-gate.js").status_code == 200
