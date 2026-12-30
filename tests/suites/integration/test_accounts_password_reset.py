"""Resetting a forgotten password through a single-use link sent by email.

Asking for a link never reveals whether an address has an account: every
well-formed request gets the same answer, and only an active account with a
password gets an email. The link carries its token in the URL fragment, works
once, for 30 minutes, and using it ends every sign-in the account had.
"""

from __future__ import annotations

import logging
import re
import smtplib
import sqlite3
import time
from collections.abc import Iterator
from email.message import EmailMessage
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.utils.accounts_mode import accounts_required
from therapy.accounts import attempts, mail, routes
from therapy.accounts.catalog import PASSWORD_RESET_SECONDS, Catalog, catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.server import app as app_mod

pytestmark = pytest.mark.integration

PASSWORD = "correct horse battery"
NEW_PASSWORD = "a brand new passphrase"
APP_PASSWORD = "abcd efgh ijkl mnop"
LINK = re.compile(r"https://testserver/signin\.html#reset=([A-Za-z0-9_-]{20,})")
PATHS = (
    "/api/auth/password-reset/request",
    "/api/auth/password-reset/inspect",
    "/api/auth/password-reset/confirm",
)


@pytest.fixture
def outbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[EmailMessage]:
    secret = tmp_path / "smtp-password"
    secret.write_text(f"{APP_PASSWORD}\n", encoding="utf-8")
    secret.chmod(0o600)
    monkeypatch.setenv("THERAPY_SMTP_USER", "sender@example.test")
    monkeypatch.setenv("THERAPY_SMTP_PASSWORD_FILE", str(secret))
    monkeypatch.delenv("THERAPY_SMTP_FROM", raising=False)
    monkeypatch.delenv("THERAPY_SMTP_HOST", raising=False)
    monkeypatch.delenv("THERAPY_SMTP_PORT", raising=False)
    sent: list[EmailMessage] = []

    def deliver(settings: mail.SmtpSettings, message: EmailMessage) -> None:
        sent.append(message)

    monkeypatch.setattr(mail, "deliver", deliver)
    return sent


@pytest.fixture
def catalog(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    outbox: list[EmailMessage],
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


def _register(catalog: Catalog, email: str = "friend@example.test") -> httpx.Client:
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    browser = _browser()
    registered = browser.post(
        "/api/auth/register",
        json={"email": email, "password": PASSWORD, "token": invite},
    )
    assert registered.status_code == 200, registered.text
    return browser


def _sign_in(email: str, password: str) -> httpx.Response:
    return _browser().post(
        "/api/auth/sign-in", json={"email": email, "password": password}
    )


def _request(
    email: str, browser: httpx.Client | None = None, **extra: str
) -> httpx.Response:
    return (browser or _browser()).post(
        "/api/auth/password-reset/request", json={"email": email, **extra}
    )


def _inspect(token: str) -> httpx.Response:
    return _browser().post("/api/auth/password-reset/inspect", json={"token": token})


def _confirm(
    token: str, password: str = NEW_PASSWORD, browser: httpx.Client | None = None
) -> httpx.Response:
    return (browser or _browser()).post(
        "/api/auth/password-reset/confirm", json={"token": token, "password": password}
    )


def _token(message: EmailMessage) -> str:
    body = message.get_content()
    match = LINK.search(body)
    assert match is not None, body
    return match.group(1)


def _has_session_cookie(response: httpx.Response) -> bool:
    return any(
        value.startswith(f"{SESSION_COOKIE}=")
        for value in response.headers.get_list("set-cookie")
    )


def test_a_forgotten_password_is_replaced_through_the_emailed_link(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    earlier = _register(catalog)
    assert earlier.get("/api/auth/me").status_code == 200

    asked = _request("  Friend@Example.TEST ")

    assert asked.status_code == 200, asked.text
    assert asked.json() == {"ok": True}
    assert asked.headers["cache-control"] == "no-store"
    [message] = outbox
    assert message["To"] == "friend@example.test"
    assert message["From"] == "sender@example.test"
    token = _token(message)
    assert token not in str(message["Subject"])
    assert "30 minutes" in message.get_content()
    assert _inspect(token).json() == {"state": "valid"}

    browser = _browser()
    confirmed = _confirm(token, browser=browser)

    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json() == {"ok": True, "redirect": "/"}
    assert _has_session_cookie(confirmed)
    assert NEW_PASSWORD not in confirmed.text
    assert browser.get("/api/auth/me").status_code == 200
    assert earlier.get("/api/auth/me").status_code == 401
    assert _sign_in("friend@example.test", PASSWORD).status_code == 401
    assert _sign_in("friend@example.test", NEW_PASSWORD).status_code == 200
    assert _inspect(token).json() == {"state": "used"}


def test_the_link_works_only_once(catalog: Catalog, outbox: list[EmailMessage]) -> None:
    _register(catalog)
    _request("friend@example.test")
    token = _token(outbox[0])
    assert _confirm(token).status_code == 200

    again = _confirm(token, "yet another passphrase")

    assert again.status_code == 400
    assert again.json() == {"detail": "reset_used"}
    assert not _has_session_cookie(again)
    assert _sign_in("friend@example.test", NEW_PASSWORD).status_code == 200
    assert _sign_in("friend@example.test", "yet another passphrase").status_code == 401


def test_the_link_expires_after_thirty_minutes(
    catalog: Catalog, outbox: list[EmailMessage], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert PASSWORD_RESET_SECONDS == 30 * 60
    _register(catalog)
    issued = time.time()
    _request("friend@example.test")
    token = _token(outbox[0])
    monkeypatch.setattr(catalog, "_now", lambda: issued + PASSWORD_RESET_SECONDS + 1)

    assert _inspect(token).json() == {"state": "expired"}
    late = _confirm(token)

    assert late.status_code == 400
    assert late.json() == {"detail": "reset_expired"}
    assert _sign_in("friend@example.test", PASSWORD).status_code == 200


def test_a_newer_link_replaces_the_one_before(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    _register(catalog)
    _request("friend@example.test")
    _request("friend@example.test")
    first, second = (_token(message) for message in outbox)
    assert first != second

    assert _inspect(first).json() == {"state": "expired"}
    assert _confirm(first).json() == {"detail": "reset_expired"}
    assert _inspect(second).json() == {"state": "valid"}
    assert _confirm(second).status_code == 200


def test_tokens_are_stored_only_as_digests(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    _register(catalog)
    _request("friend@example.test")
    token = _token(outbox[0])

    with sqlite3.connect(catalog.path) as connection:
        rows = connection.execute("SELECT * FROM password_resets").fetchall()

    assert len(rows) == 1
    assert token not in repr(rows)


@pytest.mark.parametrize("who", ["unknown", "google", "disabled"])
def test_asking_never_reveals_which_addresses_have_a_password(
    catalog: Catalog, outbox: list[EmailMessage], who: str
) -> None:
    if who == "google":
        invite, _ = catalog.create_invitation(ttl_seconds=3600)
        catalog.sign_in_with_provider(
            "https://accounts.google.com",
            "sub-1",
            "friend@example.test",
            invitation=invite,
        )
    elif who == "disabled":
        member = _register(catalog)
        catalog.disable_account(member.get("/api/auth/me").json()["account_id"])
    _register(catalog, "someone@example.test")
    known = _request("someone@example.test")
    outbox.clear()

    answer = _request("friend@example.test")

    assert answer.status_code == known.status_code == 200
    assert answer.json() == known.json() == {"ok": True}
    assert outbox == []
    with sqlite3.connect(catalog.path) as connection:
        (count,) = connection.execute("SELECT count(*) FROM password_resets").fetchone()
    assert count == 1


def test_a_failed_send_still_answers_the_same_and_logs_no_secret(
    catalog: Catalog,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _register(catalog)
    tokens: list[str] = []

    def broken(settings: mail.SmtpSettings, message: EmailMessage) -> None:
        tokens.append(_token(message))
        raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

    monkeypatch.setattr(mail, "deliver", broken)

    with caplog.at_level(logging.DEBUG):
        answer = _request("friend@example.test")

    assert answer.status_code == 200
    assert answer.json() == {"ok": True}
    [token] = tokens
    logged = caplog.text
    assert "SMTPAuthenticationError" in logged
    for secret in (token, APP_PASSWORD, "friend@example.test"):
        assert secret not in logged


def test_a_malformed_address_is_refused(catalog: Catalog) -> None:
    for email in ("", "no-at-sign", "a@b", f"{'a' * 250}@x.io"):
        refused = _request(email)
        assert refused.status_code == 400, email
        assert refused.json() == {"detail": "invalid_email"}


def test_without_mail_settings_reset_is_unavailable_and_not_offered(
    catalog: Catalog, outbox: list[EmailMessage], monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(catalog)
    offered = _browser().get("/api/auth/signin-options")
    assert offered.status_code == 200
    assert offered.json() == {"password_reset_available": True}

    for name in (
        "THERAPY_SMTP_USER",
        "THERAPY_SMTP_PASSWORD_FILE",
        "THERAPY_PUBLIC_URL",
    ):
        with monkeypatch.context() as patch:
            patch.delenv(name)

            assert _browser().get("/api/auth/signin-options").json() == {
                "password_reset_available": False
            }, name
            refused = _request("friend@example.test")
            assert refused.status_code == 503, name
            assert refused.json() == {"detail": "password_reset_unavailable"}
    assert outbox == []


def test_an_empty_or_missing_password_file_means_unconfigured(
    catalog: Catalog, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty"
    empty.write_text(" \n", encoding="utf-8")
    for path in (empty, tmp_path / "missing"):
        monkeypatch.setenv("THERAPY_SMTP_PASSWORD_FILE", str(path))
        assert mail.mail_configured() is False
        assert _request("friend@example.test").status_code == 503


def test_one_address_may_ask_only_a_few_times(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    _register(catalog)
    for _ in range(attempts.RESET_EMAIL_REQUESTS):
        assert _request("friend@example.test").status_code == 200

    blocked = _request("FRIEND@example.test")

    assert blocked.status_code == 429
    assert blocked.json() == {"detail": "too_many_attempts"}
    assert int(blocked.headers["retry-after"]) > 0
    assert len(outbox) == attempts.RESET_EMAIL_REQUESTS
    assert _request("other@example.test").status_code == 200


def test_one_client_may_ask_only_a_few_times(catalog: Catalog) -> None:
    for number in range(attempts.RESET_CLIENT_REQUESTS):
        assert _request(f"guess{number}@example.test").status_code == 200

    blocked = _request("someone-else@example.test")

    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0


def test_guessing_tokens_waits_and_never_hashes(
    catalog: Catalog, outbox: list[EmailMessage], monkeypatch: pytest.MonkeyPatch
) -> None:
    hashed: list[str] = []
    real = routes.hash_password

    def counting(password: str) -> Any:
        hashed.append(password)
        return real(password)

    monkeypatch.setattr(routes, "hash_password", counting)
    for number in range(attempts.CLIENT_FAILURES):
        guess = _confirm(f"guess-{number}")
        assert guess.status_code == 400
        assert guess.json() == {"detail": "reset_invalid"}

    blocked = _confirm("one-more-guess")
    inspected = _inspect("one-more-guess")

    assert blocked.status_code == 429
    assert inspected.status_code == 429
    assert hashed == []


def test_inspecting_unknown_tokens_waits(catalog: Catalog) -> None:
    for number in range(attempts.CLIENT_FAILURES):
        assert _inspect(f"guess-{number}").json() == {"state": "invalid"}

    blocked = _inspect("one-more-guess")

    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0


@pytest.mark.parametrize(
    ("password", "detail"),
    [
        ("x" * 7, "password_too_short"),
        ("x" * 129, "password_too_long"),
        ("", "password_too_short"),
    ],
)
def test_a_new_password_outside_its_bounds_is_refused(
    catalog: Catalog, outbox: list[EmailMessage], password: str, detail: str
) -> None:
    _register(catalog)
    _request("friend@example.test")
    token = _token(outbox[0])

    refused = _confirm(token, password)

    assert refused.status_code == 400
    assert refused.json() == {"detail": detail}
    if password:
        assert password not in refused.text
    assert _inspect(token).json() == {"state": "valid"}


def test_the_shortest_new_password_is_accepted(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    _register(catalog)
    _request("friend@example.test")
    token = _token(outbox[0])
    shortest = "é" * 8

    confirmed = _confirm(token, shortest)

    assert confirmed.status_code == 200
    assert _browser().post(
        "/api/auth/sign-in",
        json={"email": "friend@example.test", "password": shortest},
    ).status_code == 200


def test_a_confirmation_missing_its_fields_does_not_echo_them(catalog: Catalog) -> None:
    for body in ({"password": NEW_PASSWORD}, {"token": "secret-token-value"}):
        refused = _browser().post("/api/auth/password-reset/confirm", json=body)
        assert refused.status_code == 400, refused.text
        assert NEW_PASSWORD not in refused.text
        assert "secret-token-value" not in refused.text


def test_the_longest_new_password_is_accepted(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    _register(catalog)
    _request("friend@example.test")
    longest = "é" * 128

    assert _confirm(_token(outbox[0]), longest).status_code == 200
    assert _sign_in("friend@example.test", longest).status_code == 200


def test_a_reset_clears_the_addresss_sign_in_wait(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    _register(catalog)
    for _ in range(attempts.EMAIL_FAILURES):
        _sign_in("friend@example.test", "wrong password!!")
    assert _sign_in("friend@example.test", PASSWORD).status_code == 429
    _request("friend@example.test")

    assert _confirm(_token(outbox[0])).status_code == 200

    assert _sign_in("friend@example.test", NEW_PASSWORD).status_code == 200


def test_a_disabled_account_cannot_use_a_link_sent_before(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    member = _register(catalog)
    _request("friend@example.test")
    token = _token(outbox[0])
    catalog.disable_account(member.get("/api/auth/me").json()["account_id"])

    assert _inspect(token).json() == {"state": "invalid"}
    refused = _confirm(token)
    assert refused.status_code == 400
    assert not _has_session_cookie(refused)


def test_an_account_with_a_link_can_still_be_removed(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    member = _register(catalog)
    _request("friend@example.test")
    token = _token(outbox[0])

    catalog.forget_account(member.get("/api/auth/me").json()["account_id"])

    assert _inspect(token).json() == {"state": "invalid"}


def test_the_email_speaks_the_requested_language(
    catalog: Catalog, outbox: list[EmailMessage]
) -> None:
    _register(catalog)

    assert _request("friend@example.test", lang="es").status_code == 200
    assert _request("friend@example.test", lang="pt").status_code == 200

    spanish, portuguese = (message.get_content() for message in outbox)
    assert "30 minutos" in spanish
    assert "contraseña" in spanish
    assert "30 minutos" in portuguese
    assert "senha" in portuguese


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    "headers",
    [
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Origin": "https://evil.test"},
    ],
)
def test_a_post_from_another_site_is_refused(
    catalog: Catalog,
    outbox: list[EmailMessage],
    path: str,
    headers: dict[str, str],
) -> None:
    _register(catalog)

    refused = _browser().post(
        path,
        json={"email": "friend@example.test", "token": "t", "password": NEW_PASSWORD}
        if path.endswith("confirm")
        else {"email": "friend@example.test"}
        if path.endswith("request")
        else {"token": "t"},
        headers=headers,
    )

    assert refused.status_code == 403
    assert refused.json() == {"detail": "cross_site"}
    assert outbox == []


@pytest.mark.parametrize("mode", ["", "legacy"])
def test_with_accounts_switched_off_the_reset_routes_do_not_exist(
    catalog: Catalog,
    outbox: list[EmailMessage],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    _register(catalog)
    monkeypatch.setenv("THERAPY_AUTH", mode)

    for path in PATHS:
        response = _browser().post(
            path, json={"email": "friend@example.test", "token": "t"}
        )
        assert response.status_code in (404, 405), path
    assert _browser().get("/api/auth/signin-options").status_code in (404, 405)
    assert outbox == []


class _FakeSmtp:
    calls: list[tuple[str, object]]

    def __init__(self, host: str, port: int, **kwargs: object) -> None:
        self.calls = _FakeSmtp.calls
        self.calls.append(("connect", (type(self).__name__, host, port, kwargs)))

    def __enter__(self) -> _FakeSmtp:
        return self

    def __exit__(self, *_: object) -> None:
        self.calls.append(("quit", None))

    def starttls(self, **kwargs: object) -> None:
        self.calls.append(("starttls", kwargs))

    def login(self, user: str, password: str) -> None:
        self.calls.append(("login", (user, password)))

    def send_message(self, message: EmailMessage) -> None:
        self.calls.append(("send", message["To"]))


class _FakeSsl(_FakeSmtp):
    pass


@pytest.mark.parametrize(
    ("port", "kind", "upgrades"),
    [("587", "_FakeSmtp", True), ("465", "_FakeSsl", False)],
)
def test_the_sender_logs_in_only_over_tls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    port: str,
    kind: str,
    upgrades: bool,
) -> None:
    _FakeSmtp.calls = []
    monkeypatch.setattr(smtplib, "SMTP", _FakeSmtp)
    monkeypatch.setattr(smtplib, "SMTP_SSL", _FakeSsl)
    secret_file = tmp_path / "smtp-password"
    secret_file.write_text(f"{APP_PASSWORD}\n", encoding="utf-8")
    monkeypatch.setenv("THERAPY_SMTP_USER", "sender@example.test")
    monkeypatch.setenv("THERAPY_SMTP_PASSWORD_FILE", str(secret_file))
    monkeypatch.setenv("THERAPY_SMTP_FROM", "TheraPy <noreply@example.test>")
    monkeypatch.setenv("THERAPY_SMTP_PORT", port)
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "https://testserver")

    assert mail.send_reset_link(
        "friend@example.test", "https://testserver/signin.html#reset=abc", "en"
    )

    steps = [step for step, _ in _FakeSmtp.calls]
    assert steps == (
        ["connect", "starttls", "login", "send", "quit"]
        if upgrades
        else ["connect", "login", "send", "quit"]
    )
    connect = dict(_FakeSmtp.calls)["connect"]
    assert isinstance(connect, tuple)
    assert connect[0] == kind
    assert connect[1:3] == ("smtp.gmail.com", int(port))
    assert connect[3]["timeout"] == mail.TIMEOUT_SECONDS
    assert dict(_FakeSmtp.calls)["login"] == ("sender@example.test", APP_PASSWORD)
