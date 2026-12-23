"""Signing in with Google, against an in-process provider: no real Google call.

A person reaches TheraPy only through an invitation the owner created; once
their Google identity is known it signs them in again without one. Every
check the relying party owes the provider's answer (state bound to the
browser, PKCE, nonce, audience, issuer, signature, expiry) is exercised.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from tests.utils.accounts_mode import accounts_required
from tests.utils.fake_oidc import FakeIdentityProvider
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts import oidc
from therapy.accounts.catalog import Catalog, catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.accounts.routes import router as accounts_router
from therapy.accounts.unlock import PasswordHash
from therapy.memory import MemoryStore
from therapy.server import app as app_mod

pytestmark = pytest.mark.integration


@pytest.fixture
def provider(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> Iterator[FakeIdentityProvider]:
    fake = FakeIdentityProvider()
    secret = data_dir.parent / f"{data_dir.name}-google-secret"
    secret.write_text(f"{fake.client_secret}\n")
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "https://testserver")
    monkeypatch.setenv("THERAPY_GOOGLE_ISSUER", fake.issuer)
    monkeypatch.setenv("THERAPY_GOOGLE_CLIENT_ID", fake.client_id)
    monkeypatch.setenv("THERAPY_GOOGLE_CLIENT_SECRET_FILE", str(secret))
    monkeypatch.setattr(oidc, "transport", fake.transport)
    with accounts_required(monkeypatch):
        yield fake
    secret.unlink()


@pytest.fixture
def catalog(data_dir: Path) -> Catalog:
    return catalog_for(data_dir)


def _browser() -> httpx.Client:
    return cast(
        httpx.Client,
        TestClient(app_mod.app, base_url="https://testserver", follow_redirects=False),
    )


def _sign_in(
    browser: httpx.Client,
    provider: FakeIdentityProvider,
    *,
    subject: str,
    invite: str | None = None,
    return_to: str | None = None,
    callback_browser: httpx.Client | None = None,
    email: str | None = None,
    email_verified: bool = True,
) -> httpx.Response:
    params = {
        key: value
        for key, value in (("invite", invite), ("return_to", return_to))
        if value is not None
    }
    started = browser.post("/api/auth/google/start", data=params)
    assert started.status_code == 302, started.text
    back = provider.authorize(
        started.headers["location"],
        subject=subject,
        email=email or f"{subject}@x.test",
        email_verified=email_verified,
    )
    return (callback_browser or browser).get(back)


def _fragment(response: httpx.Response) -> dict[str, str]:
    location = urlsplit(response.headers["location"])
    return {key: values[0] for key, values in parse_qs(location.fragment).items()}


def test_an_invited_person_signs_in_to_a_new_empty_account(
    data_dir: Path, provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    MemoryStore(data_dir).create_session()
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()

    landed = _sign_in(browser, provider, subject="friend", invite=invite)

    assert landed.status_code == 302, landed.text
    assert landed.headers["location"] == "/"
    [cookie] = [
        value
        for value in landed.headers.get_list("set-cookie")
        if value.startswith(f"{SESSION_COOKIE}=")
    ]
    for attribute in ("Secure", "HttpOnly", "SameSite=lax", "Path=/"):
        assert attribute.lower() in cookie.lower(), cookie
    me = browser.get("/api/auth/me").json()
    assert me["signed_in"] is True
    assert me["owner"] is False
    assert browser.get("/api/sessions").json()["sessions"] == []
    assert catalog.inspect_invitation(invite) == "used"


def test_the_owner_invitation_signs_the_owner_in_to_his_existing_data(
    data_dir: Path, provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    session = MemoryStore(data_dir).create_session()
    invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    browser = _browser()

    _sign_in(browser, provider, subject="owner", invite=invite)

    assert browser.get("/api/auth/me").json()["owner"] is True
    [listed] = browser.get("/api/sessions").json()["sessions"]
    assert listed["id"] == session


def test_a_known_identity_signs_in_again_without_an_invitation(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    first = _browser()
    _sign_in(first, provider, subject="friend", invite=invite)
    account = first.get("/api/auth/me").json()["account_id"]
    second = _browser()

    landed = _sign_in(second, provider, subject="friend")

    assert landed.headers["location"] == "/"
    assert second.get("/api/auth/me").json()["account_id"] == account


def test_an_uninvited_identity_is_turned_away(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    browser = _browser()

    landed = _sign_in(browser, provider, subject="stranger")

    assert _fragment(landed) == {"error": "not_invited"}
    assert (
        "set-cookie" not in landed.headers
        or SESSION_COOKIE not in landed.headers["set-cookie"]
    )
    assert browser.get("/api/auth/me").status_code == 401


def _password_member(catalog: Catalog, email: str = "alice@example.com") -> str:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    return catalog.register_with_password(
        email, PasswordHash(b"salt", b"digest", 2, 1, 1), invitation=invite
    )


def _google_methods(catalog: Catalog) -> list[tuple[str, str]]:
    with closing(sqlite3.connect(catalog.path)) as connection:
        return connection.execute(
            "SELECT account_id, provider_subject FROM sign_in_methods"
        ).fetchall()


@pytest.mark.parametrize("google_email", ["alice@example.com", "Alice@Example.com"])
def test_google_with_a_password_members_verified_email_opens_their_account(
    provider: FakeIdentityProvider, catalog: Catalog, google_email: str
) -> None:
    account = _password_member(catalog)
    root = catalog.account_root(account)
    assert root is not None
    session = MemoryStore(root).create_session()
    browser = _browser()

    landed = _sign_in(browser, provider, subject="g-alice", email=google_email)

    assert landed.status_code == 302, landed.text
    assert landed.headers["location"] == "/"
    assert browser.get("/api/auth/me").json()["account_id"] == account
    [listed] = browser.get("/api/sessions").json()["sessions"]
    assert listed["id"] == session
    assert _google_methods(catalog) == [(account, "g-alice")]


def test_google_with_an_unverified_email_never_opens_a_password_account(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    _password_member(catalog)
    browser = _browser()

    landed = _sign_in(
        browser,
        provider,
        subject="g-alice",
        email="alice@example.com",
        email_verified=False,
    )

    assert _fragment(landed) == {"error": "not_invited"}
    assert browser.get("/api/auth/me").status_code == 401
    assert _google_methods(catalog) == []


@pytest.mark.parametrize("switch_off", ["disable_account", "suspend_account"])
def test_google_never_opens_a_switched_off_password_account(
    provider: FakeIdentityProvider, catalog: Catalog, switch_off: str
) -> None:
    account = _password_member(catalog)
    getattr(catalog, switch_off)(account)
    browser = _browser()

    landed = _sign_in(browser, provider, subject="g-alice", email="alice@example.com")

    assert _fragment(landed) == {"error": "account_disabled"}
    assert browser.get("/api/auth/me").status_code == 401
    assert _google_methods(catalog) == []


def test_a_verified_email_nobody_registered_is_still_turned_away(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    _password_member(catalog)

    landed = _sign_in(_browser(), provider, subject="g-bob", email="bob@example.com")

    assert _fragment(landed) == {"error": "not_invited"}
    assert _google_methods(catalog) == []


def test_a_revoked_invitation_is_turned_away(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    invite, invitation = catalog.create_invitation(ttl_seconds=3600)
    catalog.revoke_invitation(invitation.id)

    landed = _sign_in(_browser(), provider, subject="friend", invite=invite)

    assert _fragment(landed) == {"error": "invitation_revoked"}


def test_an_expired_invitation_is_turned_away(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=0)

    landed = _sign_in(_browser(), provider, subject="friend", invite=invite)

    assert _fragment(landed) == {"error": "invitation_expired"}


def test_a_callback_in_another_browser_is_refused(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)

    landed = _sign_in(
        _browser(),
        provider,
        subject="friend",
        invite=invite,
        callback_browser=_browser(),
    )

    assert _fragment(landed) == {"error": "expired"}
    assert catalog.inspect_invitation(invite) == "pending"


def test_a_callback_cannot_be_replayed(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()
    started = browser.post("/api/auth/google/start", data={"invite": invite})
    back = provider.authorize(started.headers["location"], subject="friend")
    assert browser.get(back).headers["location"] == "/"

    replayed = browser.get(back)

    assert _fragment(replayed) == {"error": "expired"}


@pytest.mark.parametrize(
    "misbehaviour",
    [
        {"audience": "someone-else"},
        {"issuer_claim": "https://evil.test"},
        {"nonce_claim": "another-nonce"},
        {"lifetime_seconds": -120},
        {"sign_with_foreign_key": True},
    ],
)
def test_an_untrustworthy_id_token_signs_nobody_in(
    provider: FakeIdentityProvider, catalog: Catalog, misbehaviour: dict[str, object]
) -> None:
    for name, value in misbehaviour.items():
        setattr(provider, name, value)
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()

    landed = _sign_in(browser, provider, subject="friend", invite=invite)

    assert _fragment(landed) == {"error": "sign_in_failed", "invite": invite}
    assert catalog.inspect_invitation(invite) == "pending"
    assert browser.get("/api/auth/me").status_code == 401


def test_sign_in_returns_only_to_a_page_of_this_site(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    for target, expected in (
        ("/#history", "/#history"),
        ("https://evil.test/", "/"),
        ("//evil.test", "/"),
    ):
        invite, _ = catalog.create_invitation(ttl_seconds=3600)
        landed = _sign_in(
            _browser(),
            provider,
            subject=f"friend-{expected}{target}",
            invite=invite,
            return_to=target,
        )
        assert landed.headers["location"] == expected, target


def test_signing_out_ends_the_session(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()
    _sign_in(browser, provider, subject="friend", invite=invite)
    token = browser.cookies.get(SESSION_COOKIE)
    assert token is not None

    assert browser.post("/api/auth/sign-out").status_code == 200

    stale = _browser()
    stale.cookies.set(SESSION_COOKIE, token)
    assert stale.get("/api/sessions").status_code == 401


def test_signing_in_replaces_the_browsers_earlier_session(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()
    _sign_in(browser, provider, subject="friend", invite=invite)
    earlier = browser.cookies.get(SESSION_COOKIE)
    assert earlier is not None

    _sign_in(browser, provider, subject="friend")

    assert browser.cookies.get(SESSION_COOKIE) != earlier
    assert catalog.resolve_session(earlier) is None
    assert browser.get("/api/auth/me").json()["signed_in"] is True


def test_the_owner_creates_lists_and_revokes_invitations(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    owner_invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    owner = _browser()
    _sign_in(owner, provider, subject="owner", invite=owner_invite)

    created = owner.post("/api/auth/invitations", json={"days": 3})

    assert created.status_code == 200, created.text
    body = created.json()
    prefix = "https://testserver/signin.html#invite="
    assert body["url"].startswith(prefix)
    token = body["url"].removeprefix(prefix)
    inspected = _browser().post("/api/auth/invitations/inspect", json={"token": token})
    assert inspected.json() == {"state": "pending"}
    listed = owner.get("/api/auth/invitations").json()["invitations"]
    assert {row["id"]: row["state"] for row in listed}[body["id"]] == "pending"

    assert owner.delete(f"/api/auth/invitations/{body['id']}").status_code == 200

    assert catalog.inspect_invitation(token) == "revoked"
    assert owner.delete(f"/api/auth/invitations/{body['id']}").status_code == 404


def test_the_owner_switches_a_member_off_everywhere_at_once(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    owner_invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    owner = _browser()
    _sign_in(owner, provider, subject="owner", invite=owner_invite)
    member_invite, _ = catalog.create_invitation(ttl_seconds=3600)
    phone, laptop = _browser(), _browser()
    _sign_in(phone, provider, subject="friend", invite=member_invite)
    _sign_in(laptop, provider, subject="friend")
    [member] = [
        row
        for row in owner.get("/api/auth/accounts").json()["accounts"]
        if not row["owner"]
    ]
    assert member["disabled"] is False
    assert member["emails"] == ["friend@x.test"]

    disabled = owner.post(f"/api/auth/accounts/{member['id']}/disable")

    assert disabled.status_code == 200, disabled.text
    assert phone.get("/api/sessions").status_code == 401
    assert laptop.get("/api/sessions").status_code == 401
    again = _sign_in(_browser(), provider, subject="friend")
    assert _fragment(again) == {"error": "account_disabled"}
    assert owner.get("/api/sessions").status_code == 200
    [owner_row] = [
        row
        for row in owner.get("/api/auth/accounts").json()["accounts"]
        if row["owner"]
    ]
    refused = owner.post(f"/api/auth/accounts/{owner_row['id']}/disable")
    assert refused.status_code == 409
    assert owner.post("/api/auth/accounts/acct_unknown/disable").status_code == 404


def test_the_owner_switches_a_disabled_member_back_on(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    owner_invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    owner = _browser()
    _sign_in(owner, provider, subject="owner", invite=owner_invite)
    member_invite, _ = catalog.create_invitation(ttl_seconds=3600)
    _sign_in(_browser(), provider, subject="friend", invite=member_invite)
    [member] = [
        row
        for row in owner.get("/api/auth/accounts").json()["accounts"]
        if not row["owner"]
    ]
    assert owner.post(f"/api/auth/accounts/{member['id']}/disable").status_code == 200

    enabled = owner.post(f"/api/auth/accounts/{member['id']}/enable")

    assert enabled.status_code == 200, enabled.text
    assert enabled.json() == {"enabled": member["id"]}
    [listed] = [
        row
        for row in owner.get("/api/auth/accounts").json()["accounts"]
        if row["id"] == member["id"]
    ]
    assert listed["disabled"] is False
    phone = _browser()
    _sign_in(phone, provider, subject="friend")
    assert phone.get("/api/sessions").status_code == 200
    assert owner.post("/api/auth/accounts/acct_unknown/enable").status_code == 404
    assert catalog.suspend_account(member["id"])
    pending = owner.post(f"/api/auth/accounts/{member['id']}/enable")
    assert pending.status_code == 409
    assert pending.json() == {"detail": "erase_pending"}


def test_an_invitation_never_travels_in_a_url(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)

    started = _browser().get("/api/auth/google/start", params={"invite": token})

    assert started.status_code in {401, 405}
    assert catalog.inspect_invitation(token) == "pending"


@pytest.mark.parametrize("mode", [None, "legacy"])
def test_without_required_auth_no_account_route_exists(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str | None,
) -> None:
    """As before accounts: every /api/auth path falls to the static files."""
    if mode is None:
        monkeypatch.delenv("THERAPY_AUTH", raising=False)
    else:
        monkeypatch.setenv("THERAPY_AUTH", mode)
    browser = _browser()
    routes = [
        (method, route.path.replace("{invitation_id}", "x"))
        for route in accounts_router.routes
        if isinstance(route, APIRoute)
        for method in route.methods or ()
    ]
    assert len(routes) >= 7

    answers = {
        (method, path): browser.request(
            method, path, json={"token": "t"}, params={"invite": "t"}
        ).status_code
        for method, path in routes
    }

    assert answers == {
        (method, path): 404 if method in {"GET", "HEAD"} else 405
        for method, path in routes
    }
    assert not (data_dir / "accounts").exists()


def test_a_sign_in_cancelled_at_google_brings_the_invitation_back(
    provider: FakeIdentityProvider, catalog: Catalog
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()
    started = browser.post("/api/auth/google/start", data={"invite": invite})
    state = parse_qs(urlsplit(started.headers["location"]).query)["state"][0]

    landed = browser.get("/api/auth/google/callback", params={"error": "access_denied", "state": state})

    assert _fragment(landed) == {"error": "cancelled", "invite": invite}
    assert catalog.inspect_invitation(invite) == "pending"


def test_google_that_cannot_be_used_brings_the_invitation_back(
    provider: FakeIdentityProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_GOOGLE_CLIENT_ID")
    hostile = "tok&error=expired\r\nSet-Cookie: a=b"

    started = _browser().post("/api/auth/google/start", data={"invite": hostile})

    assert _fragment(started) == {"error": "not_configured", "invite": hostile}
    assert "a=b" not in started.headers.get("set-cookie", "")


def test_sign_in_without_a_configured_provider_says_so(
    provider: FakeIdentityProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_GOOGLE_CLIENT_ID")

    started = _browser().post("/api/auth/google/start")

    assert started.status_code == 302
    assert _fragment(started) == {"error": "not_configured"}
