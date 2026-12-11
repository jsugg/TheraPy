"""A stored voice reply the owner talked over is settled as words, under its claim only.

The owner went on speaking while the reply was being voiced: what they did not hear is
not voiced again over what they say next (owner decision 2026-12-10, the one exception
to C3 Part 6). Its stored words never change. Any other way a voice fails is still
voiced again from the store.
"""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

from therapy.memory import MemoryStore

_WORDS = "Here is what I wanted to say about your week."


def _a_reply_being_voiced(store: MemoryStore) -> tuple[str, int, str]:
    """A recognized turn answered by a stored voice reply with no voice yet, its claim
    held by the conversation voicing it."""
    session_id = uuid.uuid4().hex
    store.accept_voice_intake(session_id, "turn", b"\x01\x00" * 32, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert claim.claim_token is not None
    store.add_turn_once(
        session_id, "user", "voice", "en", "how was my week",
        client_turn_id="turn", voice_intake_claim=claim.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id, ["turn"], {"turn": claim.claim_token}, "voice", "en", _WORDS,
    )
    return session_id, reply.turn_id, claim.claim_token


def _reply_row(store: MemoryStore, turn_id: int) -> tuple[object, ...]:
    with sqlite3.connect(store.db_path) as connection:
        row = connection.execute(
            "SELECT role, modality, language, text, audio_path, answers_turn_id"
            " FROM turns WHERE id = ?",
            (turn_id,),
        ).fetchone()
    assert row is not None
    return tuple(row)


def _owes_nothing_ever(store: MemoryStore, session_id: str) -> None:
    """No claim left to lapse, nothing to take up now, and no reply to voice again."""
    store.release_voice_intake_claims("worker")
    store.release_expired_voice_intake_claims()
    assert store.session_owes_voice_work(session_id) == frozenset()
    assert store.claim_pending_voice_replies(session_id, claimant="revoice") == []


def test_a_reply_talked_over_is_settled_as_words_and_never_voiced_again(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id, reply_id, claim = _a_reply_being_voiced(store)
    before = _reply_row(store, reply_id)

    assert store.settle_barge_in_voice_reply(session_id, reply_id, claim_token=claim)

    intake = store.voice_intake("turn", include_pcm=False)
    assert intake is not None
    assert (intake.state, intake.claim_token, intake.claim_expires_at) == (
        "completed", None, None,
    )
    assert intake.assistant_turn_id == reply_id
    [history] = store.session_voice_intakes(session_id)
    assert history["status"] == "completed"
    assert [p.assistant_turn_id for p in store.voice_reply_publications(session_id)] == [
        reply_id
    ]
    assert _reply_row(store, reply_id) == before
    assert before[3] == _WORDS
    assert before[4] is None
    _owes_nothing_ever(store, session_id)
    assert _reply_row(store, reply_id) == before


def test_a_settlement_under_a_claim_that_is_not_the_live_one_changes_nothing(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id, reply_id, claim = _a_reply_being_voiced(store)
    before = _reply_row(store, reply_id)

    assert not store.settle_barge_in_voice_reply(
        session_id, reply_id, claim_token=f"{claim}-stale"
    )
    assert not store.settle_barge_in_voice_reply(
        uuid.uuid4().hex, reply_id, claim_token=claim
    )

    intake = store.voice_intake("turn", include_pcm=False)
    assert intake is not None
    assert (intake.state, intake.claim_token) == ("transcribed", claim)
    assert store.voice_reply_publications(session_id) == []
    assert _reply_row(store, reply_id) == before
    store.release_voice_intake_claims("worker")
    [revoice] = store.claim_pending_voice_replies(session_id, claimant="revoice")
    assert (revoice.assistant_turn_id, revoice.text) == (reply_id, _WORDS)


def test_a_reply_whose_claim_was_given_up_is_not_settled_by_its_old_claim(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id, reply_id, claim = _a_reply_being_voiced(store)
    store.release_voice_intake_claims("worker")
    [revoice] = store.claim_pending_voice_replies(session_id, claimant="revoice")

    assert not store.settle_barge_in_voice_reply(session_id, reply_id, claim_token=claim)
    assert store.voice_intake("turn", include_pcm=False).state == "transcribed"  # type: ignore[union-attr]
    assert store.settle_barge_in_voice_reply(
        session_id, reply_id, claim_token=revoice.claim_token
    )
    _owes_nothing_ever(store, session_id)


def test_a_reply_whose_voice_is_already_stored_is_not_settled_again(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id, reply_id, claim = _a_reply_being_voiced(store)
    assert store.set_turn_audio(
        session_id, reply_id, b"\x02\x00" * 16, 16_000, voice_intake_claim=claim
    )
    voiced = _reply_row(store, reply_id)

    assert not store.settle_barge_in_voice_reply(session_id, reply_id, claim_token=claim)
    assert _reply_row(store, reply_id) == voiced
    assert voiced[4] is not None


def test_a_voice_that_failed_without_a_barge_in_is_still_voiced_again(
    tmp_path: Path,
) -> None:
    """A synthesis error, a stall or a lost peer ends the attempt by its expiry, never
    by settlement: the reply is owed its voice and taken up again."""
    store = MemoryStore(tmp_path)
    session_id, reply_id, claim = _a_reply_being_voiced(store)

    assert store.expire_voice_reply_recovery(
        reply_id, claim_token=claim, permanent=False, retry_delay=0
    )

    assert store.session_owes_voice_work(session_id) == frozenset({"turn"})
    [revoice] = store.claim_pending_voice_replies(session_id, claimant="revoice")
    assert (revoice.assistant_turn_id, revoice.text) == (reply_id, _WORDS)
    assert store.voice_reply_publications(session_id) == []
