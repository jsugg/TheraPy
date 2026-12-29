"""The app lock over HTTP: a locked sign-in reaches nothing but its unlock.

The sign-in stays for months; what protects the app on a phone someone else
holds is the lock, so the server enforces it rather than a screen over the page.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from tests.suites.integration import test_accounts_api
from tests.suites.integration.test_accounts_api import Accounts
from tests.utils.fake_passkey import FakePasskey, b64url
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts.catalog import PIN_TRIES, PIN_WAIT_SECONDS, Catalog, catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.extensions import Extension, SessionTransition

pytestmark = pytest.mark.integration

accounts = test_accounts_api.accounts


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(catalog_for(data_dir), "_now", clock)
    return clock


@pytest.fixture
def catalog(data_dir: Path) -> Catalog:
    return catalog_for(data_dir)


def _locked_with_pin(browser: HttpTestClient, pin: str) -> None:
    assert browser.put("/api/auth/pin", json={"pin": pin}).status_code == 200
    assert browser.post("/api/auth/lock").status_code == 200


def _device() -> FakePasskey:
    return FakePasskey(rp_id="testserver", origin="https://testserver")


def _register(browser: HttpTestClient, device: FakePasskey) -> int:
    options = browser.post("/api/auth/passkeys/options").json()
    return browser.post(
        "/api/auth/passkeys", json=device.register(options["challenge"])
    ).status_code


def _unlock(browser: HttpTestClient, device: FakePasskey) -> int:
    options = browser.post("/api/auth/unlock/passkey/options")
    assert options.status_code == 200
    challenge = options.json()["challenge"]
    return browser.post(
        "/api/auth/unlock/passkey", json=device.unlock(challenge)
    ).status_code


def test_without_an_app_lock_nothing_is_locked(accounts: Accounts) -> None:
    me = accounts.member.get("/api/auth/me").json()

    assert (me["locked"], me["pin_set"], me["passkeys"]) == (False, False, 0)
    assert me["lock_after_seconds"] == 300
    assert accounts.member.get("/api/sessions").status_code == 200


def test_a_locked_sign_in_reaches_only_its_unlock_until_the_right_pin(
    accounts: Accounts,
) -> None:
    _locked_with_pin(accounts.member, "2468")

    assert accounts.member.get("/api/auth/me").json()["locked"] is True
    refused = accounts.member.get("/api/sessions")
    assert (refused.status_code, refused.json()) == (423, {"detail": "locked"})
    assert accounts.member.put("/api/auth/pin", json={"pin": "1357"}).status_code == 423
    assert accounts.member.post("/api/auth/passkeys/options").status_code == 423

    unlocked = accounts.member.post("/api/auth/unlock/pin", json={"pin": "2468"})

    assert unlocked.status_code == 200
    assert accounts.member.get("/api/auth/me").json()["locked"] is False
    assert accounts.member.get("/api/sessions").status_code == 200


def test_a_locked_owner_can_still_end_a_running_call(accounts: Accounts) -> None:
    _locked_with_pin(accounts.owner, "2468")

    assert accounts.owner.post("/api/offer", json={}).status_code == 423
    assert accounts.owner.post("/api/voice/disconnect", json={}).status_code != 423


def test_wrong_pins_wait_then_end_the_sign_in(
    accounts: Accounts, clock: Clock, catalog: Catalog, monkeypatch: pytest.MonkeyPatch,
) -> None:
    changes: list[SessionTransition] = []
    monkeypatch.setattr("therapy.accounts.routes.get_extensions", lambda: (Extension(on_sign_out=changes.append),))
    signed_in = catalog.resolve_session(accounts.member.headers["cookie"].split("=", 1)[1])
    assert signed_in is not None
    _locked_with_pin(accounts.member, "2468")

    for _ in range(5):
        wrong = accounts.member.post("/api/auth/unlock/pin", json={"pin": "0000"})
        assert (wrong.status_code, wrong.json()) == (403, {"detail": "wrong_pin"})
    waiting = accounts.member.post("/api/auth/unlock/pin", json={"pin": "2468"})
    assert waiting.status_code == 429
    assert waiting.headers["retry-after"] == "900"

    clock.now += 900
    for _ in range(4):
        accounts.member.post("/api/auth/unlock/pin", json={"pin": "0000"})
    assert changes == []
    ended = accounts.member.post("/api/auth/unlock/pin", json={"pin": "0000"})

    assert ended.status_code == 401
    assert SESSION_COOKIE in ended.headers.get("set-cookie", "")
    assert accounts.member.get("/api/auth/me").status_code == 401
    assert changes == [SessionTransition(None, signed_in.account_id, signed_in.session_id)]


def test_one_accounts_pin_never_unlocks_another(accounts: Accounts) -> None:
    _locked_with_pin(accounts.owner, "1111")
    _locked_with_pin(accounts.member, "2222")

    tried = accounts.member.post("/api/auth/unlock/pin", json={"pin": "1111"})

    assert tried.status_code == 403
    assert accounts.member.get("/api/sessions").status_code == 423


def test_fingerprint_or_face_registers_from_an_unlocked_sign_in_and_unlocks(
    accounts: Accounts,
) -> None:
    device = _device()
    assert _register(accounts.member, device) == 201
    assert accounts.member.get("/api/auth/me").json()["passkeys"] == 1
    accounts.member.post("/api/auth/lock")
    assert accounts.member.get("/api/sessions").status_code == 423

    assert _unlock(accounts.member, device) == 200

    assert accounts.member.get("/api/sessions").status_code == 200


def test_a_replayed_unlock_is_refused(accounts: Accounts) -> None:
    device = _device()
    _register(accounts.member, device)
    accounts.member.post("/api/auth/lock")
    challenge = accounts.member.post("/api/auth/unlock/passkey/options").json()[
        "challenge"
    ]
    posted = device.unlock(challenge)
    assert (
        accounts.member.post("/api/auth/unlock/passkey", json=posted).status_code == 200
    )
    accounts.member.post("/api/auth/lock")

    replay = accounts.member.post("/api/auth/unlock/passkey", json=posted)

    assert (replay.status_code, replay.json()) == (400, {"detail": "passkey_rejected"})
    assert accounts.member.get("/api/sessions").status_code == 423


def test_one_accounts_fingerprint_never_unlocks_another(accounts: Accounts) -> None:
    owners = _device()
    _register(accounts.owner, owners)
    _register(accounts.member, _device())
    _locked_with_pin(accounts.member, "2222")

    assert _unlock(accounts.member, owners) == 400
    assert accounts.member.get("/api/sessions").status_code == 423


def test_the_unlock_options_name_only_the_accounts_own_credentials(
    accounts: Accounts,
) -> None:
    _register(accounts.owner, _device())
    mine = _device()
    _register(accounts.member, mine)

    options = accounts.member.post("/api/auth/unlock/passkey/options").json()

    assert options["rp_id"] == "testserver"
    assert len(options["allow"]) == 1
    assert options["allow"][0] == mine.register("x")["credential_id"]


def _id(device: FakePasskey) -> str:
    return b64url(device.credential_id)


def test_each_device_registers_its_own_credential_and_never_replaces_another(
    accounts: Accounts,
) -> None:
    """An authenticator keeps one passkey per user handle, and a synced one reaches the other devices."""
    options = [accounts.member.post("/api/auth/passkeys/options").json() for _ in range(2)]

    assert options[0]["user_id"] != options[1]["user_id"]
    assert all(option["exclude"] == [] for option in options)


def test_a_sign_in_names_the_registrations_of_its_account(accounts: Accounts) -> None:
    _register(accounts.owner, _device())
    phone, computer = _device(), _device()
    _register(accounts.member, phone)
    _register(accounts.member, computer)

    assert accounts.member.get("/api/auth/me").json()["passkey_ids"] == [_id(phone), _id(computer)]
    accounts.member.post("/api/auth/lock")
    back = accounts.member.post("/api/auth/presence", json={"visible": True}).json()
    assert (back["passkeys"], back["passkey_ids"]) == (2, [_id(phone), _id(computer)])


def test_turning_one_device_off_leaves_the_other_working(accounts: Accounts) -> None:
    phone, computer = _device(), _device()
    _register(accounts.member, phone)
    _register(accounts.member, computer)
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})

    removed = accounts.member.delete(f"/api/auth/passkeys/{_id(phone)}")

    assert (removed.status_code, removed.json()) == (200, {"passkeys": 1})
    accounts.member.post("/api/auth/lock")
    assert _unlock(accounts.member, phone) == 400
    assert accounts.member.get("/api/sessions").status_code == 423
    assert _unlock(accounts.member, computer) == 200


def test_without_a_pin_a_registration_stays_until_a_pin_is_set(accounts: Accounts) -> None:
    device = _device()
    _register(accounts.member, device)

    refused = accounts.member.delete(f"/api/auth/passkeys/{_id(device)}")

    assert (refused.status_code, refused.json()) == (409, {"detail": "no_pin"})
    assert accounts.member.get("/api/auth/me").json()["passkeys"] == 1
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    assert accounts.member.delete(f"/api/auth/passkeys/{_id(device)}").status_code == 200
    assert accounts.member.get("/api/auth/me").json()["passkey_ids"] == []


def test_a_locked_sign_in_or_another_account_removes_no_registration(accounts: Accounts) -> None:
    device = _device()
    _register(accounts.member, device)
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    accounts.owner.put("/api/auth/pin", json={"pin": "1357"})

    assert accounts.owner.delete(f"/api/auth/passkeys/{_id(device)}").status_code == 404
    assert accounts.member.delete("/api/auth/passkeys/!").status_code == 404
    assert accounts.anonymous.delete(f"/api/auth/passkeys/{_id(device)}").status_code == 401
    accounts.member.post("/api/auth/lock")
    assert accounts.member.delete(f"/api/auth/passkeys/{_id(device)}").status_code == 423
    assert accounts.member.get("/api/auth/me").json()["passkeys"] == 1


def test_an_app_left_in_the_background_locks_even_if_its_requests_go_on(
    accounts: Accounts, clock: Clock
) -> None:
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    assert (
        accounts.member.post("/api/auth/presence", json={"visible": False}).json()[
            "locked"
        ]
        is False
    )

    for _ in range(5):
        clock.now += 60
        accounts.member.get("/api/auth/me")

    back = accounts.member.post("/api/auth/presence", json={"visible": True})
    assert back.json()["locked"] is True
    assert accounts.member.get("/api/sessions").status_code == 423


def test_an_app_back_within_the_limit_stays_unlocked(
    accounts: Accounts, clock: Clock
) -> None:
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    accounts.member.post("/api/auth/presence", json={"visible": False})
    clock.now += 299

    back = accounts.member.post("/api/auth/presence", json={"visible": True})

    assert back.json()["locked"] is False
    assert accounts.member.get("/api/sessions").status_code == 200


def test_an_app_opened_after_the_limit_starts_locked(
    accounts: Accounts, clock: Clock
) -> None:
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    clock.now += 300

    assert accounts.member.get("/api/auth/me").json()["locked"] is True


def test_unlock_routes_need_a_sign_in(accounts: Accounts) -> None:
    pin = accounts.anonymous.post("/api/auth/unlock/pin", json={"pin": "2468"})
    options = accounts.anonymous.post("/api/auth/unlock/passkey/options")

    assert (pin.status_code, options.status_code) == (401, 401)


def test_a_pin_must_be_digits(accounts: Accounts) -> None:
    assert accounts.member.put("/api/auth/pin", json={"pin": "abcd"}).status_code == 422


def test_wrong_pins_on_a_second_device_never_spend_the_owners_own_tries(
    accounts: Accounts, catalog: Catalog, client: HttpTestClient, clock: Clock
) -> None:
    owner = catalog.owner_account()
    assert owner is not None
    _locked_with_pin(accounts.owner, "2468")
    second_device = test_accounts_api.browser_with(
        catalog.issue_session(owner, method="test"), client
    )

    def wrong_pins_on_the_second_device() -> list[int]:
        return [
            second_device.post("/api/auth/unlock/pin", json={"pin": "0000"}).status_code
            for _ in range(PIN_TRIES)
        ]

    wrong_pins_on_the_second_device()
    # The second device now waits; the owner's own device does not.
    assert second_device.post(
        "/api/auth/unlock/pin", json={"pin": "2468"}
    ).status_code == 429
    unlocked = accounts.owner.post("/api/auth/unlock/pin", json={"pin": "2468"})
    assert unlocked.status_code == 200, unlocked.text
    assert accounts.owner.get("/api/sessions").status_code == 200

    clock.now += PIN_WAIT_SECONDS
    answers = wrong_pins_on_the_second_device()

    assert answers[-1] == 401
    assert second_device.get("/api/auth/me").status_code == 401
    assert accounts.owner.get("/api/auth/me").status_code == 200


def _locked_now(browser: HttpTestClient, report: dict[str, object]) -> bool:
    return bool(browser.post("/api/auth/presence", json=report).json()["locked"])


def test_requests_alone_never_keep_an_unlock_alive(
    accounts: Accounts, clock: Clock
) -> None:
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    for _ in range(4):
        clock.now += 60
        assert accounts.member.get("/api/sessions").status_code == 200

    clock.now += 60

    assert accounts.member.get("/api/sessions").status_code == 423


def test_a_page_in_view_but_untouched_still_locks(
    accounts: Accounts, clock: Clock
) -> None:
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    for _ in range(4):
        clock.now += 60
        assert _locked_now(accounts.member, {"visible": True}) is False

    clock.now += 60

    assert _locked_now(accounts.member, {"visible": True}) is True


def test_the_owner_using_the_page_keeps_it_unlocked(
    accounts: Accounts, clock: Clock
) -> None:
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    for _ in range(10):
        clock.now += 60
        assert _locked_now(accounts.member, {"visible": True, "active": True}) is False

    assert accounts.member.get("/api/sessions").status_code == 200


def test_one_tab_in_view_never_clears_another_tabs_time_away(
    accounts: Accounts, clock: Clock
) -> None:
    accounts.member.put("/api/auth/pin", json={"pin": "2468"})
    assert _locked_now(accounts.member, {"visible": False, "tab": "a"}) is False
    for _ in range(5):
        clock.now += 60
        in_use: dict[str, object] = {"visible": True, "tab": "b", "active": True}
        assert _locked_now(accounts.member, in_use) is False

    clock.now += 10

    assert _locked_now(accounts.member, {"visible": True, "tab": "a"}) is True
    assert accounts.member.get("/api/sessions").status_code == 423


def _kept_in_use_for_eleven_minutes(browser: HttpTestClient, clock: Clock) -> None:
    for _ in range(11):
        clock.now += 60
        used = browser.post(
            "/api/auth/presence", json={"visible": True, "active": True}
        )
        assert used.json()["locked"] is False


def _refused_a_change(browser: HttpTestClient) -> None:
    for method, path, body in (
        ("PUT", "/api/auth/pin", {"pin": "1357"}),
        ("POST", "/api/auth/passkeys/options", None),
        ("POST", "/api/auth/passkeys", _device().register("challenge")),
        ("DELETE", f"/api/auth/passkeys/{_id(_device())}", None),
    ):
        refused = browser.request(method, path, json=body)
        assert (refused.status_code, refused.json()) == (
            403,
            {"detail": "unlock_required"},
        )


def test_an_unlocked_sign_in_past_ten_minutes_changes_no_pin_or_passkey_until_it_unlocks(
    accounts: Accounts, clock: Clock
) -> None:
    assert accounts.member.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
    _kept_in_use_for_eleven_minutes(accounts.member, clock)

    _refused_a_change(accounts.member)
    assert accounts.member.get("/api/sessions").status_code == 200

    unlocked = accounts.member.post("/api/auth/unlock/pin", json={"pin": "2468"})
    assert unlocked.status_code == 200
    assert accounts.member.put("/api/auth/pin", json={"pin": "1357"}).status_code == 200
    assert _register(accounts.member, _device()) == 201


def test_a_stolen_unlocked_cookie_on_another_device_changes_no_pin_or_passkey(
    accounts: Accounts, clock: Clock, client: HttpTestClient
) -> None:
    assert accounts.member.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
    _kept_in_use_for_eleven_minutes(accounts.member, clock)
    other_device = test_accounts_api.browser_with(
        str(accounts.member.headers["cookie"]).split("=", 1)[1], client
    )
    assert other_device.get("/api/auth/me").json()["locked"] is False

    _refused_a_change(other_device)

    assert (
        accounts.member.post("/api/auth/unlock/pin", json={"pin": "1357"}).status_code
        == 403
    )
    assert (
        accounts.member.post("/api/auth/unlock/pin", json={"pin": "2468"}).status_code
        == 200
    )
    assert accounts.member.get("/api/auth/me").json()["passkeys"] == 0


def test_transcript_cache_key_requires_an_unlocked_personal_device(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "/api/auth/transcript-cache"
    assert accounts.anonymous.get(url).status_code == 401
    assert accounts.member.get(url).json().get("key") is None
    _locked_with_pin(accounts.member, "2468")
    assert accounts.member.get(url).status_code == 423
    assert accounts.member.post("/api/auth/unlock/pin", json={"pin": "2468"}).status_code == 200
    reply = accounts.member.get(url)
    assert "no-store" in reply.headers["cache-control"]
    body = reply.json()
    assert len(body["key"]) == 43
    assert body["key"] == accounts.member.get(url).json()["key"]
    me = accounts.member.get("/api/auth/me").json()
    assert body["owner_generation"] == me["owner_generation"]
    assert "key" not in me
    _locked_with_pin(accounts.owner, "1357")
    assert accounts.owner.post("/api/auth/unlock/pin", json={"pin": "1357"}).status_code == 200
    assert accounts.owner.get(url).json()["key"] != body["key"]
    monkeypatch.setattr("therapy.accounts.routes.get_extensions", lambda: (
        Extension(personal_device=lambda event: False),
    ))
    assert accounts.member.get(url).json().get("key") is None


def test_me_reports_personal_device_and_completed_turns_for_deferred_lock_offer(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.memory.store import MemoryStore

    # Shared device: personal_device=False (lock offer stays immediate, no turn count needed).
    monkeypatch.setattr("therapy.accounts.routes.get_extensions", lambda: (
        Extension(personal_device=lambda event: False),
    ))
    shared_me = accounts.member.get("/api/auth/me").json()
    assert shared_me["personal_device"] is False
    assert "completed_turns" not in shared_me

    # Confirmed personal device without a lock: reports personal_device=True and assistant turn count.
    monkeypatch.setattr("therapy.accounts.routes.get_extensions", lambda: (
        Extension(personal_device=lambda event: True),
    ))
    personal_me = accounts.member.get("/api/auth/me").json()
    assert personal_me["personal_device"] is True
    assert personal_me["completed_turns"] == 0

    store = MemoryStore(accounts.member_root)
    sid = store.create_session(persona="luna")
    store.add_turn(sid, "user", "text", "en", "First hello")
    store.add_turn(sid, "assistant", "text", "en", "First reply")
    assert accounts.member.get("/api/auth/me").json()["completed_turns"] == 1
    store.add_turn(sid, "user", "text", "en", "Second hello")
    store.add_turn(sid, "assistant", "text", "en", "Second reply")
    assert accounts.member.get("/api/auth/me").json()["completed_turns"] == 2

    # Once a lock exists, completed_turns is omitted.
    _locked_with_pin(accounts.member, "2468")
    assert accounts.member.post("/api/auth/unlock/pin", json={"pin": "2468"}).status_code == 200
    locked_me = accounts.member.get("/api/auth/me").json()
    assert locked_me["personal_device"] is True
    assert "completed_turns" not in locked_me
