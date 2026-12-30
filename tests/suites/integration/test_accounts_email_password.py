"""Registering and signing in with an email address and a password.

The same admission rules as Google: only an invitation (or the owner's claim
link) creates an account, and it is used up by the account it creates. A
password never reveals which addresses are registered: a wrong password, an
unknown address and a switched-off account get the same answer.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.utils.accounts_mode import accounts_required
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts import attempts, routes
from therapy.accounts.catalog import Catalog, EmailTaken, catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.accounts.unlock import PasswordHash, hash_password
from therapy.memory import MemoryStore
from therapy.server import app as app_mod

pytestmark = pytest.mark.integration

PASSWORD = "correct horse battery"
INVALID = {"detail": "invalid_credentials"}


@pytest.fixture
def catalog(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Catalog]:
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "https://testserver")
    attempts.reset()
    with accounts_required(monkeypatch):
        yield catalog_for(data_dir)
    attempts.reset()


def _browser() -> httpx.Client:
    return cast(
        httpx.Client,
        TestClient(app_mod.app, base_url="https://testserver", follow_redirects=False),
    )


def _register(
    browser: httpx.Client,
    email: str,
    password: str = PASSWORD,
    token: str | None = None,
    **headers: str,
) -> httpx.Response:
    body: dict[str, str] = {"email": email, "password": password}
    if token is not None:
        body["token"] = token
    return browser.post("/api/auth/register", json=body, headers=headers)


def _sign_in(
    browser: httpx.Client, email: str, password: str = PASSWORD, **headers: str
) -> httpx.Response:
    return browser.post(
        "/api/auth/sign-in",
        json={"email": email, "password": password},
        headers=headers,
    )


def _session_cookie(response: httpx.Response) -> str:
    [cookie] = [
        value
        for value in response.headers.get_list("set-cookie")
        if value.startswith(f"{SESSION_COOKIE}=")
    ]
    return cookie


def _no_session_cookie(response: httpx.Response) -> bool:
    return not any(
        value.startswith(f"{SESSION_COOKIE}=")
        for value in response.headers.get_list("set-cookie")
    )


def test_the_owner_claims_his_data_then_signs_in_again_by_password(
    data_dir: Path, catalog: Catalog
) -> None:
    session = MemoryStore(data_dir).create_session()
    claim, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    browser = _browser()

    registered = _register(browser, "  Owner@Example.TEST ", token=claim)

    assert registered.status_code == 200, registered.text
    assert registered.json() == {"ok": True, "redirect": "/"}
    cookie = _session_cookie(registered)
    for attribute in ("Secure", "HttpOnly", "SameSite=lax", "Path=/"):
        assert attribute.lower() in cookie.lower(), cookie
    assert PASSWORD not in registered.text
    assert catalog.inspect_invitation(claim) == "used"
    assert browser.post("/api/auth/sign-out").status_code == 200
    assert browser.get("/api/auth/me").status_code == 401

    again = _browser()
    landed = _sign_in(again, "OWNER@example.test")

    assert landed.status_code == 200, landed.text
    assert landed.json() == {"ok": True, "redirect": "/"}
    _session_cookie(landed)
    me = again.get("/api/auth/me").json()
    assert me["owner"] is True
    assert me["recently_unlocked"] is True
    [listed] = again.get("/api/sessions").json()["sessions"]
    assert listed["id"] == session
    [account] = catalog.accounts()
    assert account.emails == ("owner@example.test",)


def test_an_invited_person_gets_an_account_and_data_of_their_own(
    data_dir: Path, catalog: Catalog
) -> None:
    MemoryStore(data_dir).create_session()
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()

    registered = _register(browser, "friend@example.test", token=invite)

    assert registered.status_code == 200, registered.text
    me = browser.get("/api/auth/me").json()
    assert me["owner"] is False
    assert browser.get("/api/sessions").json()["sessions"] == []
    root = catalog.account_root(me["account_id"])
    assert root is not None
    assert root.is_dir()
    assert catalog.inspect_invitation(invite) == "used"

    reused = _register(_browser(), "other@example.test", token=invite)

    assert reused.status_code == 403
    assert reused.json() == {"detail": "invitation_used"}
    assert _no_session_cookie(reused)
    assert len(catalog.accounts()) == 1


@pytest.mark.parametrize(
    ("token", "detail"),
    [(None, "not_invited"), ("not-a-real-token", "invitation_unknown")],
)
def test_nobody_registers_without_an_invitation(
    catalog: Catalog, token: str | None, detail: str
) -> None:
    browser = _browser()

    refused = _register(browser, "stranger@example.test", token=token)

    assert refused.status_code == 403
    assert refused.json() == {"detail": detail}
    assert _no_session_cookie(refused)
    assert catalog.accounts() == []
    assert _sign_in(browser, "stranger@example.test").status_code == 401


def test_expired_and_revoked_invitations_create_nothing(catalog: Catalog) -> None:
    expired, _ = catalog.create_invitation(ttl_seconds=0)
    revoked, invitation = catalog.create_invitation(ttl_seconds=3600)
    catalog.revoke_invitation(invitation.id)

    assert _register(_browser(), "a@example.test", token=expired).json() == {
        "detail": "invitation_expired"
    }
    assert _register(_browser(), "b@example.test", token=revoked).json() == {
        "detail": "invitation_revoked"
    }
    assert catalog.accounts() == []


def test_an_address_with_a_password_cannot_be_registered_again(
    catalog: Catalog,
) -> None:
    first, _ = catalog.create_invitation(ttl_seconds=3600)
    _register(_browser(), "friend@example.test", token=first)
    second, _ = catalog.create_invitation(ttl_seconds=3600)

    taken = _register(
        _browser(), "FRIEND@example.test", "a different password", token=second
    )

    assert taken.status_code == 409
    assert taken.json() == {"detail": "email_unavailable"}
    assert _no_session_cookie(taken)
    assert catalog.inspect_invitation(second) == "pending"
    assert len(catalog.accounts()) == 1
    assert _sign_in(_browser(), "friend@example.test").status_code == 200
    assert (
        _sign_in(_browser(), "friend@example.test", "a different password").status_code
        == 401
    )


def test_an_address_known_from_google_cannot_be_registered_with_a_password(
    catalog: Catalog,
) -> None:
    first, _ = catalog.create_invitation(ttl_seconds=3600)
    google = catalog.sign_in_with_provider(
        "https://accounts.google.com", "sub-1", "Friend@Example.test", invitation=first
    )
    second, _ = catalog.create_invitation(ttl_seconds=3600)

    taken = _register(_browser(), "friend@example.test", token=second)

    assert taken.status_code == 409
    assert taken.json() == {"detail": "email_unavailable"}
    assert catalog.inspect_invitation(second) == "pending"
    assert [account.id for account in catalog.accounts()] == [google]
    assert _sign_in(_browser(), "friend@example.test").status_code == 401
    assert (
        catalog.sign_in_with_provider(
            "https://accounts.google.com", "sub-1", None, invitation=None
        )
        == google
    )


def test_every_failed_sign_in_gets_the_same_answer(catalog: Catalog) -> None:
    owner, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    _register(_browser(), "owner@example.test", token=owner)
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    member = _browser()
    _register(member, "friend@example.test", token=invite)
    member_id = member.get("/api/auth/me").json()["account_id"]
    catalog.disable_account(member_id)

    answers = [
        _sign_in(_browser(), "owner@example.test", "wrong password!!"),
        _sign_in(_browser(), "nobody@example.test"),
        _sign_in(_browser(), "friend@example.test"),
    ]

    for answer in answers:
        assert answer.status_code == 401, answer.text
        assert answer.json() == INVALID
        assert _no_session_cookie(answer)


def test_repeated_failures_for_one_address_wait(catalog: Catalog) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    _register(_browser(), "friend@example.test", token=invite)

    for _ in range(attempts.EMAIL_FAILURES):
        assert (
            _sign_in(_browser(), "friend@example.test", "wrong password!!").status_code
            == 401
        )
    blocked = _sign_in(_browser(), "Friend@example.test")

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == "too_many_attempts"
    assert int(blocked.headers["retry-after"]) > 0
    assert _no_session_cookie(blocked)


def test_repeated_failures_from_one_client_wait(catalog: Catalog) -> None:
    for number in range(attempts.CLIENT_FAILURES):
        assert _sign_in(_browser(), f"guess{number}@example.test").status_code == 401

    blocked = _sign_in(_browser(), "someone-else@example.test")

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == "too_many_attempts"


def test_a_successful_sign_in_clears_the_addresss_failures(catalog: Catalog) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    _register(_browser(), "friend@example.test", token=invite)

    for _ in range(attempts.EMAIL_FAILURES - 1):
        _sign_in(_browser(), "friend@example.test", "wrong password!!")
    assert _sign_in(_browser(), "friend@example.test").status_code == 200
    for _ in range(attempts.EMAIL_FAILURES - 1):
        _sign_in(_browser(), "friend@example.test", "wrong password!!")

    assert _sign_in(_browser(), "friend@example.test").status_code == 200


@pytest.mark.parametrize(
    ("password", "detail"),
    [("x" * 7, "password_too_short"), ("x" * 129, "password_too_long")],
)
def test_a_password_outside_its_bounds_is_refused(
    catalog: Catalog, password: str, detail: str
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)

    registered = _register(_browser(), "friend@example.test", password, token=invite)
    signed_in = _sign_in(_browser(), "friend@example.test", password)

    assert registered.status_code == 400
    assert registered.json() == {"detail": detail}
    assert signed_in.status_code == 400
    assert signed_in.json() == {"detail": detail}
    assert catalog.inspect_invitation(invite) == "pending"


def test_the_shortest_password_is_accepted(catalog: Catalog) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    shortest = "é" * 8

    assert (
        _register(_browser(), "short@example.test", shortest, token=invite).status_code
        == 200
    )
    assert _sign_in(_browser(), "short@example.test", shortest).status_code == 200


def test_the_longest_password_is_accepted(catalog: Catalog) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    longest = "é" * 128

    assert (
        _register(_browser(), "a@example.test", longest, token=invite).status_code
        == 200
    )
    assert _sign_in(_browser(), "a@example.test", longest).status_code == 200


@pytest.mark.parametrize(
    "email",
    [
        "",
        "no-at-sign",
        "a@b",
        "two@@example.test",
        "sp ace@example.test",
        f"{'a' * 250}@x.io",
    ],
)
def test_a_malformed_address_is_refused(catalog: Catalog, email: str) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)

    refused = _register(_browser(), email, token=invite)

    assert refused.status_code == 400
    assert refused.json() == {"detail": "invalid_email"}
    assert catalog.inspect_invitation(invite) == "pending"


@pytest.mark.parametrize("path", ["/api/auth/register", "/api/auth/sign-in"])
@pytest.mark.parametrize(
    "headers",
    [
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Origin": "https://evil.test"},
    ],
)
def test_a_post_from_another_site_is_refused(
    catalog: Catalog, path: str, headers: dict[str, str]
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)

    refused = _browser().post(
        path,
        json={"email": "friend@example.test", "password": PASSWORD, "token": invite},
        headers=headers,
    )

    assert refused.status_code == 403
    assert refused.json() == {"detail": "cross_site"}
    assert catalog.inspect_invitation(invite) == "pending"


def test_registering_replaces_the_browsers_earlier_session(catalog: Catalog) -> None:
    first, _ = catalog.create_invitation(ttl_seconds=3600)
    second, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()
    _register(browser, "first@example.test", token=first)
    earlier = browser.cookies[SESSION_COOKIE]

    _register(browser, "second@example.test", token=second)

    assert catalog.resolve_session(earlier) is None


def test_a_removed_account_frees_its_address(catalog: Catalog) -> None:
    first, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()
    _register(browser, "friend@example.test", token=first)
    catalog.forget_account(browser.get("/api/auth/me").json()["account_id"])
    second, _ = catalog.create_invitation(ttl_seconds=3600)

    assert _sign_in(_browser(), "friend@example.test").status_code == 401
    assert _register(_browser(), "friend@example.test", token=second).status_code == 200


def test_unknown_fields_are_refused(catalog: Catalog) -> None:
    refused = _browser().post(
        "/api/auth/sign-in",
        json={"email": "a@example.test", "password": PASSWORD, "owner": True},
    )

    assert refused.status_code == 422
    assert PASSWORD not in refused.text


def _burst(
    count: int, emails: Callable[[int], str], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[httpx.Response], int]:
    """``count`` simultaneous sign-ins; also the most scrypts that ran at once."""
    real = routes.password_matches
    guard = threading.Lock()
    running = [0, 0]

    def slow(password: str, stored: PasswordHash | None) -> bool:
        with guard:
            running[0] += 1
            running[1] = max(running[1], running[0])
        try:
            time.sleep(0.4)
            return real(password, stored)
        finally:
            with guard:
                running[0] -= 1

    monkeypatch.setattr(routes, "password_matches", slow)
    start = threading.Barrier(count)
    answers: list[httpx.Response | None] = [None] * count

    def one(number: int) -> None:
        browser = _browser()
        start.wait()
        answers[number] = _sign_in(browser, emails(number), "wrong password!!")

    threads = [threading.Thread(target=one, args=(n,)) for n in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert all(answer is not None for answer in answers)
    return [answer for answer in answers if answer is not None], running[1]


def test_a_burst_for_one_address_cannot_pass_its_limit(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers, _ = _burst(12, lambda _: "friend@example.test", monkeypatch)

    statuses = sorted(answer.status_code for answer in answers)
    assert statuses.count(401) <= attempts.EMAIL_FAILURES, statuses
    assert set(statuses) <= {401, 429, 503}, statuses
    for answer in answers:
        if answer.status_code in (429, 503):
            assert int(answer.headers["retry-after"]) > 0
            assert _no_session_cookie(answer)


def test_a_burst_runs_only_a_few_password_hashes_at_once(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers, most = _burst(10, lambda n: f"guess{n}@example.test", monkeypatch)

    statuses = sorted(answer.status_code for answer in answers)
    assert most <= routes.MAX_HASHING, (most, statuses)
    assert statuses.count(503) >= 10 - routes.MAX_HASHING, statuses
    for answer in answers:
        if answer.status_code == 503:
            assert answer.json() == {"detail": "busy"}
            assert int(answer.headers["retry-after"]) > 0


def test_a_flood_of_new_addresses_keeps_a_locked_address_locked(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(attempts, "_MAX_KEYS", 8)
    for _ in range(attempts.EMAIL_FAILURES):
        attempts.failed("email:friend@example.test", "client:a")

    for number in range(20):
        attempts.failed(f"email:flood{number}@example.test", f"client:b{number}")

    assert attempts.retry_after("email:friend@example.test") is not None
    blocked = _sign_in(_browser(), "friend@example.test")
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0


def test_a_flood_of_new_addresses_keeps_a_locked_client_locked(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(attempts, "_MAX_KEYS", 8)
    for number in range(attempts.CLIENT_FAILURES):
        attempts.failed(f"email:guess{number}@example.test", "client:testclient")

    for number in range(20):
        attempts.failed(f"email:flood{number}@example.test")

    assert attempts.retry_after("client:testclient") is not None


def test_when_every_kept_key_is_locked_a_new_one_waits(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(attempts, "_MAX_KEYS", 3)
    for number in range(3):
        for _ in range(attempts.EMAIL_FAILURES):
            attempts.failed(f"email:locked{number}@example.test")

    blocked = _sign_in(_browser(), "newcomer@example.test")

    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0
    for number in range(3):
        assert attempts.retry_after(f"email:locked{number}@example.test") is not None


@pytest.mark.parametrize("mode", ["", "legacy"])
@pytest.mark.parametrize("path", ["/api/auth/register", "/api/auth/sign-in"])
def test_with_accounts_switched_off_the_password_routes_answer_not_found(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch, path: str, mode: str
) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    monkeypatch.setenv("THERAPY_AUTH", mode)

    response = _browser().post(
        path, json={"email": "a@example.test", "password": PASSWORD, "token": invite}
    )

    assert response.status_code == 404
    assert _no_session_cookie(response)
    assert catalog.inspect_invitation(invite) == "pending"


def test_the_catalog_matches_addresses_whatever_their_case(catalog: Catalog) -> None:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)

    account_id = catalog.register_with_password(
        "  Mixed@Example.TEST ", hash_password(PASSWORD), invitation=invite
    )

    for spelling in ("mixed@example.test", " MIXED@example.Test"):
        found = catalog.password_account(spelling)
        assert found is not None, spelling
        assert found.account_id == account_id
    [account] = catalog.accounts()
    assert account.emails == ("mixed@example.test",)
    second, _ = catalog.create_invitation(ttl_seconds=3600)
    with pytest.raises(EmailTaken):
        catalog.register_with_password(
            "MIXED@EXAMPLE.TEST", hash_password(PASSWORD), invitation=second
        )
