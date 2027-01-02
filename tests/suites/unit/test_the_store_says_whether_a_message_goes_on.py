"""What the store tells whoever finishes a hands-free message with nobody there: which
recordings are its parts, whether another is still to come, and that a recovery job
claims nothing once a live conversation has the session."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from therapy.memory import MemoryStore
from therapy.memory import store as memory
from therapy.memory.store import recovering_under_lease

_PCM = b"\x10\x27" * 800
_PAUSE_S = 5.0


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path)


def _say(store: MemoryStore, session: str, turn: str, mode: str | None = "hands_free") -> None:
    store.accept_voice_intake(session, turn, _PCM, 16_000, capture_mode=mode)


def _recognise(store: MemoryStore, session: str, turn: str) -> dict[str, str]:
    """`turn`, claimed by the job and in words, its reply not yet written."""
    [claimed] = store.claim_pending_voice_intakes(session, claimant="job")
    assert claimed.client_turn_id == turn
    assert claimed.claim_token is not None
    store.add_turn_once(
        session, "user", "voice", "en", turn, client_turn_id=turn,
        voice_intake_claim=claimed.claim_token,
    )
    return {turn: claimed.claim_token}


def _goes_on(store: MemoryStore, session: str, *turns: str, pause_s: float = 0.0) -> bool:
    return store.hands_free_message_goes_on(session, turns, claimant="job", pause_s=pause_s)


@pytest.mark.parametrize(
    ("first", "second", "joins"),
    [
        ("hands_free", "hands_free", True), ("manual", "manual", False),
        ("hands_free", "manual", False), ("manual", "hands_free", False),
        (None, None, False),
    ],
)
def test_only_the_next_part_of_a_hands_free_message_joins_it(
    store: MemoryStore, first: str | None, second: str | None, joins: bool,
) -> None:
    session = store.create_session()
    _say(store, session, "first", first)
    _say(store, session, "second", second)
    held = _recognise(store, session, "first")

    assert _goes_on(store, session, "first") is joins
    claimed = store.claim_pending_voice_intakes(
        session, claimant="job", allow_behind_claims=held, same_message=True,
    )
    assert [intake.client_turn_id for intake in claimed] == (["second"] if joins else [])
    assert _goes_on(store, session, "first") is joins, "still so while the job recognises it"


def test_a_part_already_in_words_joins_too(store: MemoryStore) -> None:
    session = store.create_session()
    _say(store, session, "first")
    _say(store, session, "second")
    first = _recognise(store, session, "first")
    [second] = store.claim_pending_voice_intakes(
        session, claimant="job", allow_behind_claims=first, same_message=True,
    )
    store.add_turn_once(
        session, "user", "voice", "en", "second", client_turn_id="second",
        voice_intake_claim=second.claim_token,
    )
    assert set(store.release_voice_intake_claims_with_ids("job")) == {"first", "second"}

    [again] = store.claim_recognized_voice_intakes(session, claimant="job")
    assert again.client_turn_id == "first"
    assert again.claim_token is not None
    assert store.claim_recognized_voice_intakes(session, claimant="job") == []
    [joined] = store.claim_recognized_voice_intakes(
        session, claimant="job", allow_behind_claims={"first": again.claim_token},
        same_message=True,
    )
    assert joined.client_turn_id == "second"
    assert joined.hands_free


def test_what_was_typed_between_two_parts_makes_them_two_messages(store: MemoryStore) -> None:
    session = store.create_session()
    _say(store, session, "first")
    held = _recognise(store, session, "first")
    store.add_turn_once(session, "user", "text", "en", "typed", client_turn_id="typed")
    _say(store, session, "second")

    assert not _goes_on(store, session, "first")
    assert store.claim_pending_voice_intakes(
        session, claimant="job", allow_behind_claims=held, same_message=True,
    ) == []


def test_a_message_may_go_on_for_one_pause_after_its_newest_part(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    session = store.create_session()
    _say(store, session, "first")
    _recognise(store, session, "first")
    stored = time.time()

    assert _goes_on(store, session, "first", pause_s=_PAUSE_S)
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: stored + _PAUSE_S))
    assert not _goes_on(store, session, "first", pause_s=_PAUSE_S)


@pytest.mark.parametrize(
    ("offset_s", "continues"), [(-0.001, True), (0.0, False)], ids=["just-before", "at-expiry"]
)
def test_the_pause_expires_from_the_stored_intake_time(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch, offset_s: float, continues: bool,
) -> None:
    session = store.create_session()
    _say(store, session, "first")
    _recognise(store, session, "first")
    intake = store.voice_intake("first", include_pcm=False)
    assert intake is not None
    expires = datetime.fromisoformat(intake.created_at).timestamp() + _PAUSE_S
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: expires + offset_s))

    assert _goes_on(store, session, "first", pause_s=_PAUSE_S) is continues


def test_a_push_to_talk_message_is_over_when_it_is_stored(store: MemoryStore) -> None:
    session = store.create_session()
    _say(store, session, "first", "manual")
    _recognise(store, session, "first")
    assert not _goes_on(store, session, "first", pause_s=_PAUSE_S)


def test_a_job_claims_nothing_once_a_live_conversation_has_the_session(store: MemoryStore) -> None:
    session = store.create_session()
    assert store.commit_session_lease(session, 1)
    _say(store, session, "first")
    with recovering_under_lease(session, store.session_lease(session)):
        held = _recognise(store, session, "first")
        assert _goes_on(store, session, "first", pause_s=_PAUSE_S)
        assert store.commit_session_lease(session, 2)
        _say(store, session, "second")

        assert not _goes_on(store, session, "first", pause_s=_PAUSE_S)
        assert store.claim_pending_voice_intakes(
            session, claimant="job", allow_behind_claims=held, same_message=True,
        ) == []
        assert store.release_voice_intake_claims("job") == 1
        assert store.claim_recognized_voice_intakes(session, claimant="job") == []
        assert store.session_owes_voice_work(session) == frozenset(), "the job would never end"
    [live] = store.claim_recognized_voice_intakes(session, claimant="live")
    assert live.client_turn_id == "first"
