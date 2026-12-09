"""A locked sign-in may end its own running call and nothing else of voice."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.suites.integration import test_accounts_api
from tests.suites.integration.test_accounts_api import Accounts, browser_with
from tests.suites.integration.test_offer_api import (
    FakeVoiceGateway,
    released_warming_gate,
)
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts.catalog import catalog_for
from therapy.server import app as app_module
from therapy.voice import peer_admission

pytestmark = pytest.mark.integration

accounts = test_accounts_api.accounts
__all__ = ["released_warming_gate"]

OFFER = {"sdp": "offer-sdp", "type": "offer"}
CANDIDATE = {"candidate": "candidate:1 1 udp 1 192.0.2.1 9 typ host", "sdpMid": "0"}


@pytest.fixture
def gateway() -> Iterator[FakeVoiceGateway]:
    fake = FakeVoiceGateway()
    app_module.app.dependency_overrides[app_module.get_voice_gateway] = lambda: fake
    try:
        yield fake
    finally:
        app_module.app.dependency_overrides.clear()


def _offered_then_locked(browser: HttpTestClient) -> str:
    answer = browser.post("/api/offer?new_session=1", json=OFFER)
    assert answer.status_code == 200
    assert browser.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
    assert browser.post("/api/auth/lock").status_code == 200
    return str(answer.json()["pc_id"])


def test_a_locked_sign_in_ends_the_call_it_offered(
    accounts: Accounts, gateway: FakeVoiceGateway
) -> None:
    peer = _offered_then_locked(accounts.owner)

    ended = accounts.owner.post(f"/api/voice/disconnect?pc_id={peer}")

    assert (ended.status_code, ended.json()) == (200, {"disconnected": True})
    assert gateway.disconnected == [peer]


def test_a_locked_sign_in_feeds_no_candidate_to_its_call(
    accounts: Accounts, gateway: FakeVoiceGateway
) -> None:
    peer = _offered_then_locked(accounts.owner)

    fed = accounts.owner.post(f"/api/voice/candidate?pc_id={peer}", json=CANDIDATE)

    assert (fed.status_code, fed.json()) == (423, {"detail": "locked"})


@pytest.mark.parametrize(
    "query",
    [
        "?owner_left=true",
        "?owner_left=true&client_id=page-1&seq=3",
        "?pc_id=peer-of-someone-else",
    ],
)
def test_a_locked_sign_in_ends_nothing_but_its_own_call(
    accounts: Accounts, gateway: FakeVoiceGateway, query: str
) -> None:
    _offered_then_locked(accounts.owner)

    refused = accounts.owner.post(f"/api/voice/disconnect{query}")

    assert (refused.status_code, refused.json()) == (423, {"detail": "locked"})
    assert gateway.disconnected == []


def test_a_locked_disconnect_naming_no_call_ends_nothing(
    accounts: Accounts, gateway: FakeVoiceGateway
) -> None:
    _offered_then_locked(accounts.owner)

    refused = accounts.owner.post("/api/voice/disconnect")

    assert refused.status_code == 422
    assert gateway.disconnected == []


def test_a_locked_sign_in_cannot_end_a_call_another_sign_in_offered(
    data_dir: Path,
    accounts: Accounts,
    client: HttpTestClient,
    gateway: FakeVoiceGateway,
) -> None:
    catalog = catalog_for(data_dir)
    owner = catalog.owner_account()
    assert owner is not None
    other_device = browser_with(catalog.issue_session(owner, method="test"), client)
    peer = other_device.post("/api/offer?new_session=1", json=OFFER).json()["pc_id"]
    assert accounts.owner.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
    assert accounts.owner.post("/api/auth/lock").status_code == 200

    refused = accounts.owner.post(f"/api/voice/disconnect?pc_id={peer}")

    assert (refused.status_code, refused.json()) == (423, {"detail": "locked"})
    assert gateway.disconnected == []


def test_a_call_admits_new_work_only_while_the_sign_in_that_offered_it_is_unlocked(
    accounts: Accounts, gateway: FakeVoiceGateway
) -> None:
    admits = peer_admission.current()
    assert admits is not None
    answer = accounts.owner.post("/api/offer?new_session=1", json=OFFER)
    peer = str(answer.json()["pc_id"])
    assert accounts.owner.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200

    assert admits(peer) is True
    assert admits("peer-nobody-offered") is False
    assert accounts.owner.post("/api/auth/lock").status_code == 200
    assert admits(peer) is False
    unlocked = accounts.owner.post("/api/auth/unlock/pin", json={"pin": "2468"})
    assert unlocked.status_code == 200
    assert admits(peer) is True
    assert accounts.owner.post("/api/auth/sign-out").status_code == 200
    assert admits(peer) is False


def test_another_sign_in_unlocking_does_not_reopen_a_locked_call(
    accounts: Accounts, gateway: FakeVoiceGateway, data_dir: Path, client: HttpTestClient
) -> None:
    peer = _offered_then_locked(accounts.owner)
    catalog = catalog_for(data_dir)
    owner = catalog.owner_account()
    assert owner is not None
    second = browser_with(catalog.issue_session(owner, method="test"), client)
    assert second.post("/api/auth/unlock/pin", json={"pin": "2468"}).status_code == 200

    admits = peer_admission.current()
    assert admits is not None
    assert admits(peer) is False


def test_without_accounts_no_call_admission_check_is_installed() -> None:
    assert peer_admission.current() is None


def _sign_in_of(browser: HttpTestClient) -> str:
    token = str(browser.headers["cookie"]).split("=", 1)[1]
    return hashlib.sha256(token.encode()).hexdigest()


def _active_at(data_dir: Path, sign_in: str) -> float:
    with catalog_for(data_dir)._connect() as connection:  # pyright: ignore[reportPrivateUsage]
        row = connection.execute(
            "SELECT active_at FROM sign_in_sessions WHERE token_hash = ?", (sign_in,)
        ).fetchone()
    return float(row[0])


def _set_active_at(data_dir: Path, sign_in: str, at: float) -> None:
    with catalog_for(data_dir)._write() as connection:  # pyright: ignore[reportPrivateUsage]
        connection.execute("UPDATE sign_in_sessions SET active_at = ? WHERE token_hash = ?", (at, sign_in))


def test_use_of_a_call_is_use_of_the_sign_in_that_offered_it_and_only_while_unlocked(
    accounts: Accounts, gateway: FakeVoiceGateway, data_dir: Path
) -> None:
    answer = accounts.owner.post("/api/offer?new_session=1", json=OFFER)
    peer = str(answer.json()["pc_id"])
    assert accounts.owner.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
    sign_in = _sign_in_of(accounts.owner)
    earlier = time.time() - 30
    _set_active_at(data_dir, sign_in, earlier)

    peer_admission.note_use("peer-nobody-offered")
    assert _active_at(data_dir, sign_in) == earlier
    peer_admission.note_use(peer)
    assert _active_at(data_dir, sign_in) > earlier + 25

    assert accounts.owner.post("/api/auth/lock").status_code == 200
    _set_active_at(data_dir, sign_in, earlier)
    peer_admission.note_use(peer)
    assert _active_at(data_dir, sign_in) == earlier
    admits = peer_admission.current()
    assert admits is not None
    assert admits(peer) is False
