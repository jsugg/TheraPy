"""A second voice message is claimed behind the first only by the claimant whose open
request still holds the first one, under a live lease; and no reply commits a later
message ahead of an earlier one still unanswered outside its claims."""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

import pytest

from tests.utils.voice_claim_seed import expire_seeded_voice_claim
from therapy.memory import MemoryStore
from therapy.memory.store import StaleVoiceIntakeClaimError, VoiceIntakeRecord


def _first_recognized(store: MemoryStore) -> tuple[str, VoiceIntakeRecord]:
    """Two recordings accepted in order; the first claimed by `worker` and its words
    stored, its reply not yet written."""
    session_id = uuid.uuid4().hex
    for turn_id in ("first", "second"):
        store.accept_voice_intake(session_id, turn_id, b"\x01\x00" * 8, 16_000)
    [first] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert first.client_turn_id == "first"
    store.add_turn_once(
        session_id, "user", "voice", "en", "part one",
        client_turn_id="first", voice_intake_claim=first.claim_token,
    )
    intake = store.voice_intake("first", include_pcm=False)
    assert intake is not None
    assert intake.state == "transcribed"
    return session_id, first


def test_the_same_claimant_with_a_live_lease_claims_the_second_behind_the_first(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id, first = _first_recognized(store)
    assert first.claim_token is not None

    assert store.claim_pending_voice_intakes(session_id, claimant="worker") == []
    [second] = store.claim_pending_voice_intakes(
        session_id, claimant="worker", allow_behind_claims={"first": first.claim_token},
    )
    assert second.client_turn_id == "second"
    assert second.state == "transcribing"


def test_an_expired_lease_on_the_first_holds_the_second_back(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id, first = _first_recognized(store)
    assert first.claim_token is not None
    expire_seeded_voice_claim(store, first)

    assert store.claim_pending_voice_intakes(
        session_id, claimant="worker", allow_behind_claims={"first": first.claim_token},
    ) == []


def test_a_claim_the_first_is_not_held_under_holds_the_second_back(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id, first = _first_recognized(store)
    assert first.claim_token is not None

    assert store.claim_pending_voice_intakes(
        session_id, claimant="other", allow_behind_claims={"first": "other:token"},
    ) == []
    assert store.claim_pending_voice_intakes(
        session_id, claimant="worker", allow_behind_claims={"second": first.claim_token},
    ) == []


def test_another_claimants_token_holds_the_second_back(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id, first = _first_recognized(store)
    assert first.claim_token is not None

    assert store.claim_pending_voice_intakes(
        session_id, claimant="other", allow_behind_claims={"first": first.claim_token},
    ) == []


def test_a_first_still_being_recognized_holds_the_second_back(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    for turn_id in ("first", "second"):
        store.accept_voice_intake(session_id, turn_id, b"\x01\x00" * 8, 16_000)
    [first] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert first.claim_token is not None

    assert store.claim_pending_voice_intakes(
        session_id, claimant="worker", allow_behind_claims={"first": first.claim_token},
    ) == []


def _second_recognized(
    store: MemoryStore,
) -> tuple[str, VoiceIntakeRecord, VoiceIntakeRecord]:
    session_id, first = _first_recognized(store)
    assert first.claim_token is not None
    [second] = store.claim_pending_voice_intakes(
        session_id, claimant="worker", allow_behind_claims={"first": first.claim_token},
    )
    store.add_turn_once(
        session_id, "user", "voice", "en", "part two",
        client_turn_id="second", voice_intake_claim=second.claim_token,
    )
    return session_id, first, second


def test_a_reply_to_the_second_alone_is_refused_while_the_first_is_unanswered(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id, _first, second = _second_recognized(store)
    assert second.claim_token is not None

    with pytest.raises(StaleVoiceIntakeClaimError):
        store.commit_voice_reply(
            session_id, ["second"], {"second": second.claim_token},
            "voice", "en", "an answer to the second only",
        )
    assert not [t for t in store.session_turns(session_id) if t["role"] == "assistant"]
    intake = store.voice_intake("second", include_pcm=False)
    assert intake is not None
    assert intake.assistant_turn_id is None


def test_one_reply_holding_both_claims_answers_both_in_order(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id, first, second = _second_recognized(store)
    assert first.claim_token is not None
    assert second.claim_token is not None

    assert store.hand_over_voice_intake_claims(
        {"first": first.claim_token}, to_claim=second.claim_token
    ) == ("first",)
    reply = store.commit_voice_reply(
        session_id, ["first", "second"],
        {"first": second.claim_token, "second": second.claim_token},
        "voice", "en", "one answer to both",
    )

    assert reply.inserted
    for turn_id in ("first", "second"):
        intake = store.voice_intake(turn_id, include_pcm=False)
        assert intake is not None
        assert intake.assistant_turn_id == reply.turn_id
    with sqlite3.connect(store.db_path) as connection:
        covered = connection.execute(
            "SELECT covered_by_reply FROM turns WHERE client_turn_id = 'first'"
        ).fetchall()
    assert covered == [(reply.turn_id,)]
