"""The app lock: a sign-in that stays, behind a PIN or the device's fingerprint or face."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tests.utils.fake_passkey import FakePasskey, b64url
from therapy.accounts.catalog import Catalog, SignedIn
from therapy.accounts.unlock import (
    PasskeyRejected,
    b64url_decode,
    verify_assertion,
    verify_registration,
)

ISSUER = "https://issuer.test"
LOCK_AFTER = 300
RP_ID = "therapy.example"
ORIGIN = f"https://{RP_ID}"


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def catalog(tmp_path: Path, clock: Clock) -> Catalog:
    return Catalog(tmp_path, now=clock, lock_after_seconds=LOCK_AFTER)


def _signed_in(catalog: Catalog) -> tuple[str, SignedIn]:
    invitation, _ = catalog.create_invitation(ttl_seconds=60)
    account = catalog.sign_in_with_provider(ISSUER, "s", None, invitation=invitation)
    token = catalog.issue_session(account, method="google")
    signed_in = catalog.resolve_session(token)
    assert signed_in is not None
    return token, signed_in


def _resolve(catalog: Catalog, token: str) -> SignedIn:
    signed_in = catalog.resolve_session(token)
    assert signed_in is not None
    return signed_in


def test_a_catalog_from_before_the_lock_keeps_its_sign_ins(
    tmp_path: Path, clock: Clock
) -> None:
    old = Catalog(tmp_path, now=clock)
    token, signed_in = _signed_in(old)
    with closing(sqlite3.connect(old.path)) as connection:
        for column in ("unlocked_at", "active_at", "away_at", "pin_failures"):
            connection.execute(f"ALTER TABLE sign_in_sessions DROP COLUMN {column}")

    upgraded = Catalog(tmp_path, now=clock, lock_after_seconds=LOCK_AFTER)

    assert not _resolve(upgraded, token).locked
    upgraded.set_pin(signed_in.session_id, "2468")
    assert not _resolve(upgraded, token).locked


def test_a_sign_in_from_before_the_lock_is_recent_only_as_long_as_its_sign_in(
    tmp_path: Path, clock: Clock
) -> None:
    old = Catalog(tmp_path, now=clock)
    _, signed_in = _signed_in(old)
    with closing(sqlite3.connect(old.path)) as connection:
        for column in ("unlocked_at", "active_at", "away_at", "pin_failures"):
            connection.execute(f"ALTER TABLE sign_in_sessions DROP COLUMN {column}")
    clock.now += 11 * 60

    upgraded = Catalog(tmp_path, now=clock, lock_after_seconds=LOCK_AFTER)

    with pytest.raises(PermissionError):
        upgraded.set_pin(signed_in.session_id, "2468")


def test_without_an_unlock_method_a_sign_in_never_locks(
    catalog: Catalog, clock: Clock
) -> None:
    token, _ = _signed_in(catalog)

    clock.now += 10 * LOCK_AFTER

    assert not _resolve(catalog, token).locked


def test_a_fresh_sign_in_is_unlocked_and_stays_so_while_used(
    catalog: Catalog, clock: Clock
) -> None:
    token, signed_in = _signed_in(catalog)
    catalog.set_pin(signed_in.session_id, "2468")

    for _ in range(5):
        clock.now += LOCK_AFTER - 1
        assert catalog.presence(signed_in.session_id, visible=True, active=True) is True
        assert not _resolve(catalog, token).locked


def test_a_sign_in_left_unused_locks_and_stays_locked(
    catalog: Catalog, clock: Clock
) -> None:
    token, signed_in = _signed_in(catalog)
    catalog.set_pin(signed_in.session_id, "2468")

    clock.now += LOCK_AFTER
    assert _resolve(catalog, token).locked
    clock.now += 1
    assert _resolve(catalog, token).locked


def test_requests_in_the_background_do_not_keep_an_away_app_unlocked(
    catalog: Catalog, clock: Clock
) -> None:
    token, signed_in = _signed_in(catalog)
    catalog.set_pin(signed_in.session_id, "2468")

    catalog.presence(signed_in.session_id, visible=False)
    for _ in range(LOCK_AFTER // 60):
        clock.now += 60
        _resolve(catalog, token)

    assert _resolve(catalog, token).locked
    assert catalog.presence(signed_in.session_id, visible=True) is False


def test_coming_back_within_the_limit_keeps_it_unlocked(
    catalog: Catalog, clock: Clock
) -> None:
    token, signed_in = _signed_in(catalog)
    catalog.set_pin(signed_in.session_id, "2468")

    catalog.presence(signed_in.session_id, visible=False)
    clock.now += LOCK_AFTER - 1
    assert catalog.presence(signed_in.session_id, visible=True) is True
    clock.now += LOCK_AFTER - 1

    assert not _resolve(catalog, token).locked


def test_the_right_pin_unlocks_and_marks_the_unlock_time(
    catalog: Catalog, clock: Clock
) -> None:
    token, signed_in = _signed_in(catalog)
    catalog.set_pin(signed_in.session_id, "2468")
    catalog.lock(signed_in.session_id)
    assert _resolve(catalog, token).locked

    clock.now += 50
    assert catalog.unlock_with_pin(signed_in.session_id, "2468").state == "unlocked"

    unlocked = _resolve(catalog, token)
    assert not unlocked.locked
    assert unlocked.unlocked_at == clock.now


def test_a_pin_is_kept_only_as_a_salted_hash(catalog: Catalog) -> None:
    _, signed_in = _signed_in(catalog)

    catalog.set_pin(signed_in.session_id, "246813")

    assert b"246813" not in catalog.path.read_bytes()
    wal = catalog.path.with_name(catalog.path.name + "-wal")
    assert not wal.exists() or b"246813" not in wal.read_bytes()


@pytest.mark.parametrize("pin", ["123", "1234567890123", "12a4", ""])
def test_a_pin_is_four_to_twelve_digits(catalog: Catalog, pin: str) -> None:
    _, signed_in = _signed_in(catalog)

    with pytest.raises(ValueError, match="4 to 12 digits"):
        catalog.set_pin(signed_in.session_id, pin)


def test_a_locked_sign_in_cannot_change_the_pin(catalog: Catalog) -> None:
    _, signed_in = _signed_in(catalog)
    catalog.set_pin(signed_in.session_id, "2468")
    catalog.lock(signed_in.session_id)

    with pytest.raises(PermissionError):
        catalog.set_pin(signed_in.session_id, "1357")


def test_five_wrong_pins_wait_fifteen_minutes_and_ten_end_the_sign_in(
    catalog: Catalog, clock: Clock
) -> None:
    token, signed_in = _signed_in(catalog)
    session = signed_in.session_id
    catalog.set_pin(session, "2468")
    catalog.lock(session)

    states = [catalog.unlock_with_pin(session, "0000").state for _ in range(5)]
    assert states == ["wrong"] * 5
    waiting = catalog.unlock_with_pin(session, "2468")
    assert (waiting.state, waiting.retry_after) == ("wait", 900)

    clock.now += 900
    states = [catalog.unlock_with_pin(session, "0000").state for _ in range(5)]
    assert states == ["wrong"] * 4 + ["signed_out"]
    assert catalog.resolve_session(token) is None


def test_the_right_pin_clears_the_count_of_wrong_ones(catalog: Catalog) -> None:
    _, signed_in = _signed_in(catalog)
    session = signed_in.session_id
    catalog.set_pin(session, "2468")
    catalog.lock(session)

    for _ in range(4):
        catalog.unlock_with_pin(session, "0000")
    catalog.unlock_with_pin(session, "2468")
    catalog.lock(session)

    states = [catalog.unlock_with_pin(session, "0000").state for _ in range(4)]
    assert states == ["wrong"] * 4


def test_the_pin_belongs_to_the_account_not_the_device(catalog: Catalog) -> None:
    _, signed_in = _signed_in(catalog)
    other_device = catalog.issue_session(signed_in.account_id, method="google")
    catalog.set_pin(signed_in.session_id, "2468")
    other = _resolve(catalog, other_device)
    catalog.lock(other.session_id)

    assert catalog.unlock_with_pin(other.session_id, "2468").state == "unlocked"


def test_a_challenge_is_taken_once_for_its_purpose_and_expires(
    catalog: Catalog, clock: Clock
) -> None:
    _, signed_in = _signed_in(catalog)
    session = signed_in.session_id

    challenge = catalog.new_challenge(session, "unlock")
    assert catalog.take_challenge(session, "register") is None
    challenge = catalog.new_challenge(session, "unlock")
    assert catalog.take_challenge(session, "unlock") == challenge
    assert catalog.take_challenge(session, "unlock") is None

    catalog.new_challenge(session, "unlock")
    clock.now += 120
    assert catalog.take_challenge(session, "unlock") is None


def test_a_passkey_unlocks_and_moves_its_count_forward(catalog: Catalog) -> None:
    token, signed_in = _signed_in(catalog)
    session = signed_in.session_id
    catalog.add_passkey(session, b"cred", b"key", -7, 0)
    catalog.lock(session)
    assert _resolve(catalog, token).locked

    stored = catalog.passkey(signed_in.account_id, b"cred")
    assert stored is not None
    assert (stored.public_key, stored.algorithm, stored.sign_count) == (b"key", -7, 0)
    catalog.unlock_with_passkey(session, b"cred", 3)

    assert not _resolve(catalog, token).locked
    after = catalog.passkey(signed_in.account_id, b"cred")
    assert after is not None
    assert after.sign_count == 3


def test_another_accounts_passkey_is_not_found(catalog: Catalog) -> None:
    _, signed_in = _signed_in(catalog)
    catalog.add_passkey(signed_in.session_id, b"cred", b"key", -7, 0)
    invitation, _ = catalog.create_invitation(ttl_seconds=60)
    other = catalog.sign_in_with_provider(ISSUER, "o", None, invitation=invitation)

    assert catalog.passkey(other, b"cred") is None


def test_unlock_methods_say_what_the_account_has(catalog: Catalog) -> None:
    _, signed_in = _signed_in(catalog)
    assert catalog.unlock_methods(signed_in.account_id) == (False, 0)

    catalog.set_pin(signed_in.session_id, "2468")
    catalog.add_passkey(signed_in.session_id, b"cred", b"key", -7, 0)

    assert catalog.unlock_methods(signed_in.account_id) == (True, 1)


# WebAuthn: what the server checks of a fingerprint or face unlock.


def _registered(challenge: str) -> tuple[FakePasskey, int]:
    device = FakePasskey(rp_id=RP_ID, origin=ORIGIN)
    posted = device.register(challenge)
    count = verify_registration(
        client_data_json=b64url_decode(str(posted["client_data_json"])),
        authenticator_data=b64url_decode(str(posted["authenticator_data"])),
        credential_id=b64url_decode(str(posted["credential_id"])),
        public_key=b64url_decode(str(posted["public_key"])),
        algorithm=-7,
        challenge=challenge,
        origin=ORIGIN,
        rp_id=RP_ID,
    )
    return device, count


def _verify(device: FakePasskey, posted: dict[str, object], challenge: str) -> int:
    public_key = _public_key(device)
    return verify_assertion(
        client_data_json=b64url_decode(str(posted["client_data_json"])),
        authenticator_data=b64url_decode(str(posted["authenticator_data"])),
        signature=b64url_decode(str(posted["signature"])),
        public_key=public_key,
        algorithm=-7,
        challenge=challenge,
        origin=ORIGIN,
        rp_id=RP_ID,
        stored_sign_count=device.sign_count - 1 if device.sign_count else 0,
    )


def _public_key(device: FakePasskey) -> bytes:
    return b64url_decode(str(device.register("x")["public_key"]))


def test_a_registration_from_this_site_is_accepted() -> None:
    _, count = _registered("abc")
    assert count == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [("challenge", "other"), ("origin", "https://evil.example")],
)
def test_a_registration_for_another_challenge_or_origin_is_refused(
    field: str, value: str
) -> None:
    device = FakePasskey(rp_id=RP_ID, origin=ORIGIN)
    posted = device.register(
        value if field == "challenge" else "abc",
        origin=value if field == "origin" else None,
    )

    with pytest.raises(PasskeyRejected):
        verify_registration(
            client_data_json=b64url_decode(str(posted["client_data_json"])),
            authenticator_data=b64url_decode(str(posted["authenticator_data"])),
            credential_id=b64url_decode(str(posted["credential_id"])),
            public_key=b64url_decode(str(posted["public_key"])),
            algorithm=-7,
            challenge="abc",
            origin=ORIGIN,
            rp_id=RP_ID,
        )


def test_a_registration_whose_credential_differs_from_its_data_is_refused() -> None:
    device = FakePasskey(rp_id=RP_ID, origin=ORIGIN)
    posted = device.register("abc")

    with pytest.raises(PasskeyRejected):
        verify_registration(
            client_data_json=b64url_decode(str(posted["client_data_json"])),
            authenticator_data=b64url_decode(str(posted["authenticator_data"])),
            credential_id=b"someone else's",
            public_key=b64url_decode(str(posted["public_key"])),
            algorithm=-7,
            challenge="abc",
            origin=ORIGIN,
            rp_id=RP_ID,
        )


def test_a_verified_assertion_unlocks() -> None:
    device, _ = _registered("abc")

    assert _verify(device, device.unlock("def"), "def") == 1


@pytest.mark.parametrize(
    "change",
    [
        {"verified": False},
        {"origin": "https://evil.example"},
        {"rp_id": "evil.example"},
    ],
)
def test_an_assertion_without_verification_or_for_another_site_is_refused(
    change: dict[str, object],
) -> None:
    device, _ = _registered("abc")
    posted = device.unlock("def", **change)  # type: ignore[arg-type]

    with pytest.raises(PasskeyRejected):
        _verify(device, posted, "def")


def test_an_assertion_for_an_old_challenge_is_refused() -> None:
    device, _ = _registered("abc")

    with pytest.raises(PasskeyRejected):
        _verify(device, device.unlock("old"), "def")


def test_an_assertion_signed_by_another_key_is_refused() -> None:
    device, _ = _registered("abc")
    impostor = FakePasskey(rp_id=RP_ID, origin=ORIGIN)
    posted = impostor.unlock("def")

    with pytest.raises(PasskeyRejected):
        verify_assertion(
            client_data_json=b64url_decode(str(posted["client_data_json"])),
            authenticator_data=b64url_decode(str(posted["authenticator_data"])),
            signature=b64url_decode(str(posted["signature"])),
            public_key=_public_key(device),
            algorithm=-7,
            challenge="def",
            origin=ORIGIN,
            rp_id=RP_ID,
            stored_sign_count=0,
        )


def test_a_count_that_goes_back_means_a_copied_key_and_is_refused() -> None:
    device, _ = _registered("abc")
    posted = device.unlock("def", count=4)

    with pytest.raises(PasskeyRejected):
        verify_assertion(
            client_data_json=b64url_decode(str(posted["client_data_json"])),
            authenticator_data=b64url_decode(str(posted["authenticator_data"])),
            signature=b64url_decode(str(posted["signature"])),
            public_key=_public_key(device),
            algorithm=-7,
            challenge="def",
            origin=ORIGIN,
            rp_id=RP_ID,
            stored_sign_count=7,
        )


def test_an_authenticator_that_keeps_no_count_is_accepted() -> None:
    device, _ = _registered("abc")
    posted = device.unlock("def", count=0)

    assert (
        verify_assertion(
            client_data_json=b64url_decode(str(posted["client_data_json"])),
            authenticator_data=b64url_decode(str(posted["authenticator_data"])),
            signature=b64url_decode(str(posted["signature"])),
            public_key=_public_key(device),
            algorithm=-7,
            challenge="def",
            origin=ORIGIN,
            rp_id=RP_ID,
            stored_sign_count=0,
        )
        == 0
    )


def test_b64url_round_trips() -> None:
    assert b64url_decode(b64url(b"\x00\xff\x10")) == b"\x00\xff\x10"


def _register_posted(posted: dict[str, object]) -> int:
    return verify_registration(
        client_data_json=b64url_decode(str(posted["client_data_json"])),
        authenticator_data=b64url_decode(str(posted["authenticator_data"])),
        credential_id=b64url_decode(str(posted["credential_id"])),
        public_key=b64url_decode(str(posted["public_key"])),
        algorithm=-7,
        challenge="abc",
        origin=ORIGIN,
        rp_id=RP_ID,
    )


def test_a_registration_whose_posted_key_is_not_the_authenticators_is_refused() -> None:
    device = FakePasskey(rp_id=RP_ID, origin=ORIGIN)
    other = FakePasskey(rp_id=RP_ID, origin=ORIGIN)

    with pytest.raises(PasskeyRejected):
        _register_posted(device.register("abc", spki_of=other))


@pytest.mark.parametrize(
    "cose",
    [
        b"",
        b"\xa0",
        bytes.fromhex("a401020326200121582000"),
    ],
    ids=["missing", "empty map", "short coordinates"],
)
def test_a_registration_without_a_readable_key_in_its_credential_data_is_refused(
    cose: bytes,
) -> None:
    device = FakePasskey(rp_id=RP_ID, origin=ORIGIN)

    with pytest.raises(PasskeyRejected):
        _register_posted(device.register("abc", cose=cose))


def test_a_registration_whose_key_is_for_another_algorithm_is_refused() -> None:
    device = FakePasskey(rp_id=RP_ID, origin=ORIGIN)

    with pytest.raises(PasskeyRejected):
        _register_posted(device.register("abc", cose_algorithm=-257))


def test_a_call_learns_its_sign_in_locked_by_lapse_without_keeping_it_unlocked(
    catalog: Catalog, clock: Clock
) -> None:
    token, signed_in = _signed_in(catalog)
    catalog.set_pin(signed_in.session_id, "2468")

    clock.now += LOCK_AFTER - 1
    assert catalog.session_locked(signed_in.session_id) is False
    clock.now += 1
    assert catalog.session_locked(signed_in.session_id) is True
    assert _resolve(catalog, token).locked
    assert catalog.session_locked("no-such-sign-in") is True
    catalog.revoke_session(token)
    assert catalog.session_locked(signed_in.session_id) is True


def _unlock(catalog: Catalog, session: str, method: str) -> None:
    if method == "pin":
        assert catalog.unlock_with_pin(session, "2468").state == "unlocked"
    else:
        catalog.unlock_with_passkey(session, b"cred", 1)


def _protected(catalog: Catalog, method: str) -> tuple[str, str]:
    token, signed_in = _signed_in(catalog)
    if method == "pin":
        catalog.set_pin(signed_in.session_id, "2468")
    else:
        catalog.add_passkey(signed_in.session_id, b"cred", b"key", -7, 0)
    return token, signed_in.session_id


@pytest.mark.parametrize("method", ["pin", "passkey"])
def test_the_first_tap_after_unlocking_a_tab_that_was_away_keeps_it_unlocked(
    catalog: Catalog, clock: Clock, method: str
) -> None:
    token, session = _protected(catalog, method)
    catalog.presence(session, visible=False, tab="t")
    clock.now += LOCK_AFTER + 50
    assert catalog.presence(session, visible=True, tab="t") is False
    _unlock(catalog, session, method)

    clock.now += 30

    assert catalog.presence(session, visible=True, tab="t", active=True) is True
    assert not _resolve(catalog, token).locked


@pytest.mark.parametrize("method", ["pin", "passkey"])
def test_going_away_again_after_an_unlock_still_locks(
    catalog: Catalog, clock: Clock, method: str
) -> None:
    token, session = _protected(catalog, method)
    catalog.presence(session, visible=False, tab="t")
    clock.now += LOCK_AFTER + 50
    _unlock(catalog, session, method)
    clock.now += 30
    assert catalog.presence(session, visible=True, tab="t", active=True) is True

    catalog.presence(session, visible=False, tab="t")
    clock.now += LOCK_AFTER + 20

    assert catalog.presence(session, visible=True, tab="t") is False
    assert _resolve(catalog, token).locked


def test_another_tab_away_since_before_an_unlock_is_timed_from_the_unlock(
    catalog: Catalog, clock: Clock
) -> None:
    token, session = _protected(catalog, "pin")
    catalog.presence(session, visible=False, tab="b")
    catalog.presence(session, visible=False, tab="a")
    clock.now += LOCK_AFTER + 50
    _unlock(catalog, session, "pin")

    clock.now += 30
    assert catalog.presence(session, visible=True, tab="a", active=True) is True
    assert catalog.presence(session, visible=True, tab="b", active=True) is True
    assert not _resolve(catalog, token).locked

    catalog.presence(session, visible=False, tab="b")
    _unlock(catalog, session, "pin")
    for _ in range(LOCK_AFTER // 60):
        clock.now += 60
        assert catalog.presence(session, visible=True, tab="a", active=True) is True
    assert catalog.presence(session, visible=True, tab="b") is False
    assert _resolve(catalog, token).locked


def test_stale_background_presence_seq_does_not_overwrite_foreground(
    catalog: Catalog, clock: Clock
) -> None:
    """A delayed keepalive visible=False arriving after visible=True must not stamp away_at."""
    token, session = _protected(catalog, "pin")

    # Foreground return (seq=2) arrives BEFORE the delayed background hide (seq=1).
    assert catalog.presence(session, visible=True, tab="mobile", active=True, seq=2) is True
    assert catalog.presence(session, visible=False, tab="mobile", seq=1) is True

    # Ongoing call activity (note_use keeps active_at fresh) must NOT falsely lock
    # from a stale away_at stamped by the out-of-order hide.
    for _ in range(LOCK_AFTER // 60 + 2):
        clock.now += 60
        assert catalog.note_use(session) is True
    assert not _resolve(catalog, token).locked

    # A newer hide (higher seq) still locks properly after the idle limit.
    assert catalog.presence(session, visible=False, tab="mobile", seq=100) is True
    clock.now += LOCK_AFTER + 10
    assert catalog.presence(session, visible=True, tab="mobile", seq=101) is False
    assert _resolve(catalog, token).locked
