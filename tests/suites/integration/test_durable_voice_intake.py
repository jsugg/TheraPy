"""Durable voice-intake ownership, fencing, ordering, and recovery."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.utils.presentation_order import (
    INSERTION_ORDER,
    SENT_ORDER,
    seed_reply_between_two_utterances,
)
from tests.utils.voice_claim_seed import expire_seeded_voice_claim
from therapy.memory import MemoryStore
from therapy.memory import store as memory_store_module
from therapy.memory.store import (
    AnswerMembershipConflict,
    StaleVoiceIntakeClaimError,
    VoiceIntakeCapacityError,
    VoiceIntakeRecord,
)


def _session() -> str:
    return uuid.uuid4().hex


def _accept(store: MemoryStore, session_id: str, turn_id: str, size: int = 8):
    return store.accept_voice_intake(session_id, turn_id, b"\x01\x00" * size, 16_000)


def test_recovery_claims_are_byte_bounded_and_release_expired_owners(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "first", 4)
    _accept(store, session_id, "second", 4)

    first = store.claim_pending_voice_intakes(
        session_id, claimant="dead", limit=10, max_bytes=8, lease_seconds=0
    )
    assert [row.client_turn_id for row in first] == ["first"]
    assert store.release_expired_voice_intake_claims() == 1
    recovered = store.claim_pending_voice_intakes(
        session_id, claimant="live", limit=10, max_bytes=8
    )
    assert [row.client_turn_id for row in recovered] == ["first"]


def test_active_scheduler_renews_claim_before_orphan_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    monkeypatch.setattr(memory_store_module, "time", SimpleNamespace(time=lambda: now))
    lease = memory_store_module.VOICE_INTAKE_CLAIM_LEASE_S
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(
        session_id, claimant="live"
    )
    assert claim.claim_token is not None

    now += lease / 2
    assert store.renew_voice_intake_claims([claim.claim_token], lease_seconds=lease) == 1
    now += lease / 2
    assert store.release_expired_voice_intake_claims() == 0


def _expiry(store: MemoryStore, turn_id: str) -> float:
    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.claim_expires_at is not None
    return intake.claim_expires_at


def test_a_renewal_that_waits_out_the_write_lock_grants_a_whole_lease_from_then(
    tmp_path: Path,
) -> None:
    """F2 / Fable P3-3 (review-920e9c1): a renewal reads `now` once it holds the write
    lock (C3 R3 follow-through 4 §4). Another connection holds the write lock for
    `wait_s` (the stimulus: a timed hold in its own thread, not a wait for state), and
    a renewal waits it out: it still grants a whole lease from when it got the lock.

    Window: the renewal's one call, bounded by `wait_s` and the lock's own wait
    (`CONNECT_TIMEOUT_S`); then the claim's expiry is read once. Reddening value: the
    grant short by about `wait_s`, as at `920e9c1`, which reads `now` before the wait.
    Mutation: `now` read before the lock -> RED."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(
        session_id, claimant="live"
    )
    assert claim.claim_token is not None
    # A renewal must advance past the original lease rather than be masked by MAX.
    lease_s, wait_s = 2 * memory_store_module.VOICE_INTAKE_CLAIM_LEASE_S, 1.0
    locked = threading.Event()
    released_at: list[float] = []

    def hold_the_write_lock() -> None:
        holder = sqlite3.connect(store.db_path, timeout=5.0)
        try:
            holder.execute("BEGIN IMMEDIATE")
            locked.set()
            threading.Event().wait(wait_s)
            released_at.append(time.time())
            holder.rollback()
        finally:
            holder.close()

    holding = threading.Thread(target=hold_the_write_lock)
    holding.start()
    assert locked.wait(5.0), "the write lock was never taken (precondition)"
    renewed = store.renew_voice_intake_claims(
        [claim.claim_token], lease_seconds=lease_s
    )
    holding.join(5.0)
    expires = _expiry(store, "turn")

    print(
        f"[renewal after the lock] renewed={renewed} short_by="
        f"{released_at[0] + lease_s - expires:.3f}s"
    )
    assert renewed == 1
    assert expires >= released_at[0] + lease_s, (
        f"granted {released_at[0] + lease_s - expires:.3f} s short of a whole lease"
    )


def test_every_held_claim_is_renewed_and_none_is_cut_short(tmp_path: Path) -> None:
    """C3 R3 follow-through 4 §4: every held claim is renewed each pass, whatever its
    lease has left, and a renewal never shortens one (`MAX`). A claim with most of its
    lease left is renewed to a lease from now; one renewed with a shorter lease keeps
    its expiry.

    Window: synchronous store calls. Reddening value: rowcount 0, as at `920e9c1`, which
    renews only a claim a lease has passed half way."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(
        session_id, claimant="live", lease_seconds=60
    )
    assert claim.claim_token is not None
    claimed_until = _expiry(store, "turn")

    renewed = store.renew_voice_intake_claims([claim.claim_token], lease_seconds=60)
    renewed_until = _expiry(store, "turn")
    shorter = store.renew_voice_intake_claims([claim.claim_token], lease_seconds=5)
    kept_until = _expiry(store, "turn")

    print(
        f"[every held claim] renewed={renewed} moved="
        f"{renewed_until - claimed_until:.6f}s shorter={shorter} kept={kept_until}"
    )
    assert renewed == 1, "a held claim with most of its lease left was not renewed"
    assert renewed_until >= claimed_until
    assert kept_until == renewed_until, "a shorter renewal cut the claim's lease"


def test_session_order_fence_blocks_later_pending_work_until_earlier_terminal(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "first")
    _accept(store, session_id, "second")
    [first] = store.claim_pending_voice_intakes(session_id, claimant="worker-a")

    assert store.claim_pending_voice_intakes(session_id, claimant="worker-b") == []
    assert store.finish_voice_intake(
        "first", "failed", claim_token=first.claim_token or ""
    )
    [second] = store.claim_pending_voice_intakes(session_id, claimant="worker-b")
    assert second.client_turn_id == "second"


def test_reply_text_commit_is_claim_fenced_atomic_and_idempotent(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "hello",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )

    reply = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "answer",
    )
    replay = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "answer",
    )

    assert reply.inserted
    assert not replay.inserted
    assert replay.turn_id == reply.turn_id
    assert replay.text == "answer"
    assert (
        len(
            [
                turn
                for turn in store.session_turns(session_id)
                if turn["role"] == "assistant"
            ]
        )
        == 1
    )
    intake = store.voice_intake("turn")
    assert intake is not None
    assert intake.state == "transcribed"
    assert intake.assistant_turn_id == reply.turn_id


def test_stale_claim_cannot_commit_reply_or_terminal_failure(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [old] = store.claim_pending_voice_intakes(
        session_id, claimant="old", lease_seconds=0
    )
    store.release_expired_voice_intake_claims()
    [current] = store.claim_pending_voice_intakes(session_id, claimant="current")

    with pytest.raises(StaleVoiceIntakeClaimError):
        store.commit_voice_reply(
            session_id,
            ["turn"],
            {"turn": old.claim_token or ""},
            "voice",
            "en",
            "stale answer",
        )
    assert not store.finish_voice_intake(
        "turn", "unheard", claim_token=old.claim_token or ""
    )
    intake = store.voice_intake("turn")
    assert intake is not None
    assert intake.claim_token == current.claim_token


def test_existing_reply_reuse_rejects_a_stale_claim_and_returns_canonical_text(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [old] = store.claim_pending_voice_intakes(
        session_id, claimant="old"
    )
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "hello",
        client_turn_id="turn",
        voice_intake_claim=old.claim_token,
    )
    committed = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": old.claim_token or ""},
        "voice",
        "en",
        "canonical answer",
    )
    expire_seeded_voice_claim(store, old)
    store.release_expired_voice_intake_claims()
    [recovery] = store.claim_pending_voice_replies(session_id, claimant="recovery")

    with pytest.raises(StaleVoiceIntakeClaimError):
        store.commit_voice_reply(
            session_id,
            ["turn"],
            {"turn": old.claim_token or ""},
            "voice",
            "en",
            "stale answer",
        )
    with pytest.raises(StaleVoiceIntakeClaimError):
        store.set_turn_audio(
            session_id,
            committed.turn_id,
            b"\x03\x00" * 8,
            voice_intake_claim=old.claim_token,
        )
    replay = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": recovery.claim_token},
        "voice",
        "en",
        "stale answer",
    )

    assert replay.turn_id == committed.turn_id
    assert replay.text == "canonical answer"
    assert replay.language == "en"
    assert replay.modality == "voice"


def test_recognized_turn_cannot_be_terminalized_as_unheard(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "hello",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )

    assert not store.finish_voice_intake(
        "turn", "unheard", claim_token=claim.claim_token or ""
    )
    intake = store.voice_intake("turn")
    assert intake is not None
    assert intake.state == "transcribed"


def test_normal_teardown_preserves_committed_recognition(tmp_path: Path) -> None:
    """A replacement pipeline must never make recognized audio decodable again."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="connection")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "canonical words",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )

    assert store.release_voice_intake_claims("connection") == 1
    intake = store.voice_intake("turn")
    assert intake is not None
    assert intake.state == "transcribed"
    assert store.claim_pending_voice_intakes(session_id, claimant="replacement") == []
    [recognized] = store.claim_recognized_voice_intakes(
        session_id, claimant="replacement"
    )
    assert recognized.client_turn_id == "turn"


def test_an_undecoded_turn_goes_back_to_pending_under_its_claim_only(
    tmp_path: Path,
) -> None:
    """D6: a decode the inference service failed returns its recording to be
    decoded again, PCM intact and ahead of every later ordinal; a stale claim
    changes nothing, and the next claim counts as another attempt."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "first")
    _accept(store, session_id, "second")
    [first] = store.claim_pending_voice_intakes(session_id, claimant="worker")

    assert not store.release_voice_intake("first", claim_token="stale")
    assert store.release_voice_intake("first", claim_token=first.claim_token or "")
    assert not store.release_voice_intake("first", claim_token=first.claim_token or "")
    [again] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert again.client_turn_id == "first"
    assert again.pcm == first.pcm
    assert again.state == "transcribing"
    assert again.attempts == first.attempts + 1


def test_a_release_of_a_decode_never_handed_over_gives_its_attempt_back(
    tmp_path: Path,
) -> None:
    """R4ft6c item 6: a claim counts an attempt as it is taken; when its decode never
    reached a model, the claim tried nothing, and its release gives that count back in
    the same claim-fenced write. A stale claim changes nothing, the count included;
    a counted release keeps it; the count never goes below zero.

    Reddening values: attempts 1 after the uncounted release (the count kept), 0
    after the stale one (taken under no claim), or 1 after the counted one."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")

    def attempts() -> int:
        intake = store.voice_intake("turn", include_pcm=False)
        assert intake is not None
        return intake.attempts

    [first] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert attempts() == 1
    deadline = time.time() + 180.0
    assert store.begin_voice_recovery_outage(
        "turn", claim_token=first.claim_token or "", deadline=deadline,
    ) == deadline
    assert not store.release_voice_intake("turn", claim_token="stale", uncounted=True)
    assert attempts() == 1, "a stale claim took an attempt back"
    assert store.release_voice_intake(
        "turn", claim_token=first.claim_token or "", uncounted=True
    )
    assert attempts() == 0, "a decode never handed over stayed an attempt"

    [second] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert store.release_voice_intake("turn", claim_token=second.claim_token or "")
    assert attempts() == 1, "a decode handed over and lost was not counted"

    [third] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert attempts() == 2
    assert store.release_voice_intake(
        "turn", claim_token=third.claim_token or "", uncounted=True
    )
    assert attempts() == 1


def test_recognized_turn_without_a_reply_can_be_requeued_under_its_claim(
    tmp_path: Path,
) -> None:
    """A failed reply stage cannot hold every later ordinal forever."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "first")
    _accept(store, session_id, "second")
    [first] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "recognized words",
        client_turn_id="first",
        voice_intake_claim=first.claim_token,
    )

    assert not store.retry_voice_intake("first", claim_token="stale")
    assert store.retry_voice_intake("first", claim_token=first.claim_token or "")
    [retried] = store.claim_recognized_voice_intakes(session_id, claimant="retry")
    assert retried.client_turn_id == "first"
    assert retried.pcm is None
    assert retried.state == "transcribed"
    assert store.finish_voice_intake(
        "first", "failed", claim_token=retried.claim_token or ""
    )
    [second] = store.claim_pending_voice_intakes(session_id, claimant="next")
    assert second.client_turn_id == "second"


def test_voice_reply_completes_only_after_audio_archive_and_retires_pcm(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn", 32)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "hello",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "answer",
    )

    before_audio = store.voice_intake("turn")
    assert before_audio is not None
    assert before_audio.state == "transcribed"
    assert before_audio.pcm
    assert store.set_turn_audio(
        session_id,
        reply.turn_id,
        b"\x02\x00" * 16,
        16_000,
        voice_intake_claim=claim.claim_token,
    )
    intake = store.voice_intake("turn", include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    assert intake.pcm is None


def test_intake_history_replays_identity_and_terminal_outcome(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert store.finish_voice_intake(
        "turn", "unheard", claim_token=claim.claim_token or ""
    )

    [history] = store.session_voice_intakes(session_id)
    assert history.pop("accepted_at")
    assert isinstance(history.pop("age_ms"), int)
    assert history == {
        "turn_id": "turn",
        "session_id": session_id,
        "ordinal": 1,
        "status": "unheard",
        "outcome": "unheard",
        "revision": 2,
    }


def test_storage_admission_is_bounded_and_commits_with_full_sync(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path, voice_intake_max_bytes=8, voice_intake_max_turns=1)
    session_id = _session()
    _accept(store, session_id, "first", 4)

    with pytest.raises(VoiceIntakeCapacityError):
        _accept(store, session_id, "second", 1)
    assert store.durability_mode() == 2
    assert store.durability_configuration() == ("wal", 2)


def test_storage_admission_rejects_one_record_over_the_byte_limit(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path, voice_intake_max_bytes=8, voice_intake_max_turns=8)

    with pytest.raises(VoiceIntakeCapacityError):
        _accept(store, _session(), "oversized", 5)


def test_recovery_reuses_archived_reply_instead_of_reclaiming_it(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "hello",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "committed answer",
    )
    store.set_turn_audio(session_id, reply.turn_id, b"\x02\x00" * 8, 16_000)

    store.recover_voice_intakes()

    intake = store.voice_intake("turn", include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    assert intake.assistant_turn_id == reply.turn_id
    assert store.claim_pending_voice_intakes(session_id, claimant="recovery") == []
    assert [
        turn["text"]
        for turn in store.session_turns(session_id)
        if turn["role"] == "assistant"
    ] == ["committed answer"]


def test_missing_audio_reply_is_reclaimed_without_repeating_the_model_and_unblocks_order(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "first")
    _accept(store, session_id, "second")
    [first] = store.claim_pending_voice_intakes(
        session_id, claimant="crashed"
    )
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "first words",
        client_turn_id="first",
        voice_intake_claim=first.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id,
        ["first"],
        {"first": first.claim_token or ""},
        "voice",
        "en",
        "already decided",
    )

    expire_seeded_voice_claim(store, first)
    assert store.release_expired_voice_intake_claims() == 1
    [recovery] = store.claim_pending_voice_replies(
        session_id, claimant="next-connection"
    )
    assert recovery.assistant_turn_id == reply.turn_id
    assert recovery.client_turn_ids == ("first",)
    assert recovery.text == "already decided"
    [second] = store.claim_pending_voice_intakes(session_id, claimant="not-blocked")
    assert second.client_turn_id == "second"

    assert store.set_turn_audio(
        session_id,
        reply.turn_id,
        b"\x02\x00" * 8,
        16_000,
        voice_intake_claim=recovery.claim_token,
    )
    completed = store.voice_intake("first", include_pcm=False)
    assert completed is not None
    assert completed.state == "completed"


def test_missing_audio_recovery_retries_without_downgrading_the_voice_reply(
    tmp_path: Path,
) -> None:
    """A transient synthesis timeout preserves the durable playback obligation."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "first")
    _accept(store, session_id, "second")
    [first] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "first words",
        client_turn_id="first",
        voice_intake_claim=first.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id,
        ["first"],
        {"first": first.claim_token or ""},
        "voice",
        "en",
        "the text survives",
    )
    store.release_voice_intake_claims("worker")
    [recovery] = store.claim_pending_voice_replies(session_id, claimant="recovery")

    assert store.expire_voice_reply_recovery(
        reply.turn_id,
        claim_token=recovery.claim_token,
        permanent=False,
        retry_delay=0,
    )
    intake = store.voice_intake("first", include_pcm=False)
    assert intake is not None
    assert intake.state == "transcribed"
    [retry] = store.claim_pending_voice_replies(session_id, claimant="retry")
    assert retry.assistant_turn_id == reply.turn_id
    assert [
        (turn["modality"], turn["text"])
        for turn in store.session_turns(session_id)
        if turn["role"] == "assistant"
    ] == [("voice", "the text survives")]


def test_synthesis_attempts_are_counted_only_when_synthesis_begins(
    tmp_path: Path,
) -> None:
    """Recognition and reply claims do not spend the synthesis retry budget."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [recognition] = store.claim_pending_voice_intakes(session_id, claimant="recognizer")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "recognized once",
        client_turn_id="turn",
        voice_intake_claim=recognition.claim_token,
    )
    assert store.retry_voice_intake("turn", claim_token=recognition.claim_token or "")
    [reply_claim] = store.claim_recognized_voice_intakes(session_id, claimant="reply")
    reply = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": reply_claim.claim_token or ""},
        "voice",
        "en",
        "canonical reply",
    )
    store.release_voice_intake_claims("reply")
    [artifact] = store.claim_pending_voice_replies(session_id, claimant="synthesizer")

    before = store.voice_intake("turn", include_pcm=False)
    assert before is not None
    assert before.synthesis_attempts == 0
    assert (
        store.begin_voice_reply_synthesis(
            reply.turn_id, claim_token=artifact.claim_token
        )
        == 1
    )
    after = store.voice_intake("turn", include_pcm=False)
    assert after is not None
    assert after.synthesis_attempts == 1


def test_wav_preparation_does_not_hold_the_sqlite_writer_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slow WAV preparation must not delay unrelated durable intake writes."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "question",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "answer",
    )
    wav_started = threading.Event()
    release_wav = threading.Event()
    real_prepare_wav = memory_store_module._prepare_wav  # pyright: ignore[reportPrivateUsage]

    def slow_prepare(path: Path, audio: bytes, sample_rate: int) -> Path:
        wav_started.set()
        assert release_wav.wait(timeout=2)
        return real_prepare_wav(path, audio, sample_rate)

    monkeypatch.setattr(memory_store_module, "_prepare_wav", slow_prepare)
    writer = threading.Thread(
        target=store.set_turn_audio,
        args=(session_id, reply.turn_id, b"\x02\x00" * 8, 16_000),
    )
    writer.start()
    assert wav_started.wait(timeout=1)
    try:
        accepted = threading.Event()

        def accept_later() -> None:
            _accept(MemoryStore(tmp_path), session_id, "later")
            accepted.set()

        intake_writer = threading.Thread(target=accept_later)
        intake_writer.start()
        assert accepted.wait(timeout=0.2), "WAV preparation held SQLite's writer lock"
        intake_writer.join(timeout=1)
    finally:
        release_wav.set()
        writer.join(timeout=2)


@pytest.mark.parametrize("failure", ["write", "fsync"])
def test_wav_preparation_removes_temporary_file_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A failed preparation never leaves a generation temp file behind."""
    destination = tmp_path / "reply.wav"

    if failure == "write":

        def fail_write(_writer: object, _audio: bytes) -> None:
            raise OSError("disk full while writing")

        monkeypatch.setattr(
            memory_store_module.wave.Wave_write,
            "writeframes",
            fail_write,
        )
    else:

        def fail_fsync(_fd: int) -> None:
            raise OSError("disk full while syncing")

        monkeypatch.setattr(
            memory_store_module.os,
            "fsync",
            fail_fsync,
        )

    with pytest.raises(OSError, match="disk full"):
        memory_store_module._prepare_wav(  # pyright: ignore[reportPrivateUsage]
            destination, b"\x01\x00" * 8, 16_000
        )

    assert list(tmp_path.glob(".*.tmp")) == []


def test_voice_status_projection_does_not_load_retained_pcm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """History status reads metadata without materializing accepted PCM."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    real_project = memory_store_module._voice_intake_record  # pyright: ignore[reportPrivateUsage]
    observed_pcm: list[object] = []

    def observe_projection(row: sqlite3.Row) -> VoiceIntakeRecord:
        observed_pcm.append(row["pcm"])
        return real_project(row)

    monkeypatch.setattr(memory_store_module, "_voice_intake_record", observe_projection)

    assert store.session_voice_intakes(session_id)
    assert observed_pcm == [None]


def test_permanent_synthesis_failure_is_terminal_but_not_completed(
    tmp_path: Path,
) -> None:
    """Exhausted synthesis reports one honest audio failure state."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "recognized words",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "answer text remains visible",
    )

    assert store.expire_voice_reply_recovery(
        reply.turn_id,
        claim_token=claim.claim_token or "",
        permanent=True,
        retry_delay=0,
    )

    intake = store.voice_intake("turn", include_pcm=False)
    assert intake is not None
    assert intake.state == "failed"
    assert store.claim_pending_voice_replies(session_id, claimant="never") == []
    [history] = store.session_voice_intakes(session_id)
    assert history["status"] == "audio_failed"
    [assistant] = [
        turn for turn in store.session_turns(session_id) if turn["role"] == "assistant"
    ]
    assert assistant["modality"] == "voice"
    assert assistant["audio_path"] is None


def test_reply_artifact_claim_contention_returns_no_work(tmp_path: Path) -> None:
    """Losing an expected artifact claim race cannot kill a scheduler."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(
        session_id, claimant="crashed"
    )
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "words",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )
    store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "answer",
    )
    expire_seeded_voice_claim(store, claim)
    assert store.release_expired_voice_intake_claims() == 1
    barrier = threading.Barrier(3)
    claims: list[list[str]] = []
    failures: list[BaseException] = []

    def claim_reply(claimant: str) -> None:
        try:
            barrier.wait()
            rows = MemoryStore(tmp_path).claim_pending_voice_replies(
                session_id, claimant=claimant
            )
            claims.append([row.claim_token for row in rows])
        except BaseException as error:
            failures.append(error)

    threads = [
        threading.Thread(target=claim_reply, args=("one",)),
        threading.Thread(target=claim_reply, args=("two",)),
    ]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()

    assert failures == []
    assert sorted(len(rows) for rows in claims) == [0, 1]


def test_artifact_publication_wins_atomically_over_generation_expiry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Expiry cannot invalidate a generation after its WAV becomes canonical."""
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "words",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "answer",
    )
    write_started = threading.Event()
    release_write = threading.Event()
    real_publish = memory_store_module._publish_wav  # pyright: ignore[reportPrivateUsage]

    def held_publish(temporary: Path, path: Path) -> None:
        write_started.set()
        assert release_write.wait(timeout=2)
        real_publish(temporary, path)

    monkeypatch.setattr(memory_store_module, "_publish_wav", held_publish)
    publication: list[bool] = []
    expiry: list[bool] = []

    writer = threading.Thread(
        target=lambda: publication.append(
            MemoryStore(tmp_path).set_turn_audio(
                session_id,
                reply.turn_id,
                b"\x03\x00" * 8,
                voice_intake_claim=claim.claim_token,
            )
        )
    )
    writer.start()
    assert write_started.wait(timeout=2)
    expirer = threading.Thread(
        target=lambda: expiry.append(
            MemoryStore(tmp_path).expire_voice_reply_recovery(
                reply.turn_id,
                claim_token=claim.claim_token or "",
                permanent=True,
                retry_delay=0,
            )
        )
    )
    expirer.start()
    release_write.set()
    writer.join(timeout=2)
    expirer.join(timeout=2)

    assert publication == [True]
    assert expiry == [False]
    # The publication completed the reply itself, and recorded it published once.
    assert [
        (row.assistant_turn_id, row.client_turn_ids, row.published_by)
        for row in store.voice_reply_publications(session_id)
    ] == [(reply.turn_id, ("turn",), "worker")]
    intake = store.voice_intake("turn", include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"


def test_startup_recovery_does_not_revoke_a_live_lease(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(
        session_id, claimant="healthy-process", lease_seconds=30
    )

    assert MemoryStore(tmp_path).recover_voice_intakes() == 0
    current = store.voice_intake("turn", include_pcm=False)
    assert current is not None
    assert current.state == "transcribing"
    assert current.claim_token == claim.claim_token


@pytest.mark.parametrize("migrated", [False, True], ids=["fresh", "migrated"])
def test_delete_all_erases_a_session_with_a_committed_voice_reply(
    tmp_path: Path, migrated: bool
) -> None:
    if migrated:
        initial = MemoryStore(tmp_path)
        with initial._connect() as connection:  # pyright: ignore[reportPrivateUsage]
            with connection:
                connection.execute("DROP TABLE voice_intake")
                connection.execute(
                    """
                    CREATE TABLE voice_intake (
                        client_turn_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                        session_ordinal INTEGER NOT NULL,
                        pcm BLOB,
                        sample_rate INTEGER NOT NULL,
                        sample_count INTEGER NOT NULL,
                        sha256 TEXT NOT NULL,
                        state TEXT NOT NULL,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        outcome TEXT,
                        claim_token TEXT,
                        UNIQUE(session_id, session_ordinal)
                    )
                    """
                )
        store = MemoryStore(tmp_path)
    else:
        store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "turn")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "hello",
        client_turn_id="turn",
        voice_intake_claim=claim.claim_token,
    )
    store.commit_voice_reply(
        session_id,
        ["turn"],
        {"turn": claim.claim_token or ""},
        "voice",
        "en",
        "answer",
    )

    store.delete_all()

    assert store.sessions() == []
    assert store.voice_intake("turn") is None


def test_audio_archive_syncs_file_and_directory_before_completion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    turn_id = store.add_turn(session_id, "assistant", "voice", "en", "answer")
    calls: list[int] = []
    real_fsync: Callable[[int], None] = os.fsync

    def observe_fsync(fd: int) -> None:
        calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr("therapy.memory.store.os.fsync", observe_fsync)

    store.set_turn_audio(session_id, turn_id, b"\x01\x00" * 8, 16_000)

    assert len(calls) == 2, "the WAV and its parent directory were not both synced"


def _presentation_positions(
    data_dir: Path, table: str, key: str, session_id: str
) -> dict[object, int | None]:
    """Read each row's raw presentation position; no public reader exposes it."""
    with sqlite3.connect(data_dir / "therapy-v2.db") as connection:
        rows = connection.execute(
            f"SELECT {key}, presentation_seq FROM {table} WHERE session_id = ?",  # noqa: S608 - fixed identifiers, no caller input
            (session_id,),
        ).fetchall()
    return {row[0]: row[1] for row in rows}


def test_utterances_sent_together_are_presented_before_the_reply_that_raced_them(
    tmp_path: Path,
) -> None:
    """AC-3: send order wins over the race between decode and reply archiving.

    Observation window: the two store readers after both exchanges commit. The
    causal reader keeps insertion order (model context depends on it); the
    transcript reader must show both utterances before either reply.
    """
    store = MemoryStore(tmp_path)
    session_id = _session()

    seed_reply_between_two_utterances(store, session_id)

    causal = store.session_turns(session_id)
    transcript = store.session_transcript(session_id)
    assert [turn["text"] for turn in causal] == list(INSERTION_ORDER)
    assert [turn["role"] for turn in causal] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert [turn["text"] for turn in transcript] == list(SENT_ORDER), (
        "my second message surfaced after a reply that never saw it"
    )
    assert [turn["role"] for turn in transcript] == [
        "user",
        "user",
        "assistant",
        "assistant",
    ]
    assert [turn["presentation_seq"] for turn in transcript] == [1, 2, 3, 4]
    # The transcript also says which message each reply answers.
    assert [turn["answers_turn_id"] for turn in transcript] == [None, None, 1, 3]
    assert [
        {key: value for key, value in turn.items() if key not in ("presentation_seq", "answers_turn_id")}
        for turn in transcript
    ] == sorted(causal, key=lambda turn: SENT_ORDER.index(str(turn["text"])))


def test_a_retried_utterance_keeps_its_place_in_the_conversation(
    tmp_path: Path,
) -> None:
    """Re-accepting audio or replaying a stored turn never takes a new position.

    Observation window: the raw positions after every retry. A retry that
    allocated would show up as a moved intake or as a gap before the next turn.
    """
    store = MemoryStore(tmp_path)
    session_id = _session()
    _accept(store, session_id, "first")
    _accept(store, session_id, "second")

    _accept(store, session_id, "second")
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker", limit=1)
    stored = store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "First words.",
        client_turn_id="first",
        voice_intake_claim=claim.claim_token,
    )
    typed = store.add_turn_once(
        session_id, "user", "text", "en", "Typed.", client_turn_id="typed"
    )
    replays = (
        store.add_turn_once(
            session_id, "user", "voice", "en", "First words.", client_turn_id="first"
        ),
        store.add_turn_once(
            session_id, "user", "text", "en", "Typed.", client_turn_id="typed"
        ),
    )
    reply = store.add_turn(session_id, "assistant", "text", "en", "Go on.")

    assert [replay.inserted for replay in replays] == [False, False]
    assert _presentation_positions(
        tmp_path, "voice_intake", "client_turn_id", session_id
    ) == {"first": 1, "second": 2}
    assert _presentation_positions(tmp_path, "turns", "id", session_id) == {
        stored.turn_id: 1,
        typed.turn_id: 3,
        reply: 4,
    }, "a deduplicated write spent a position in my conversation"


@pytest.mark.parametrize("primary_won", [False, True], ids=["shared-winner", "primary-settled"])
def test_claimed_member_is_bound_only_to_the_reply_that_covers_it(
    tmp_path: Path, primary_won: bool,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    typed = store.add_turn(session, "user", "text", "en", "What is the number?")
    if primary_won:
        store.commit_answer(session, typed, "text", "en", "42.")
    _accept(store, session, "fresh")
    [claimed] = store.claim_pending_voice_intakes(session, claimant="worker")
    token = claimed.claim_token
    assert token is not None
    spoken = store.add_turn_once(
        session, "user", "voice", "en", "When is sunset?",
        client_turn_id="fresh", voice_intake_claim=token,
    ).turn_id

    try:
        result = store.commit_answer(
            session, typed, "text", "en", "42. Sunset is at six.", claims={"fresh": token},
        )
    except AnswerMembershipConflict:
        if not primary_won:
            raise
        result = None

    intake = store.voice_intake("fresh")
    assert intake is not None
    if primary_won:
        assert intake.assistant_turn_id is None, "a losing reply bound unrelated claimed speech"
        assert intake.state == "transcribed"
        assert intake.claim_token == token
        assert store.release_voice_intake_claims("worker") == 1
        [ready] = store.claim_recognized_voice_intakes(session, claimant="returning")
        assert ready.client_turn_id == "fresh"
    else:
        assert result is not None
        assert intake.assistant_turn_id == result.turn_id
        with sqlite3.connect(store.db_path) as connection:
            membership = connection.execute(
                "SELECT covered_by_reply FROM turns WHERE id = ?", (spoken,)
            ).fetchone()
        assert membership == (result.turn_id,), "claimed answer membership was stored only on intake"


def test_mixed_retry_charge_requires_the_current_recording_claim(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    typed = store.add_turn(session, "user", "text", "en", "Typed question.")
    _accept(store, session, "recording")
    [claim] = store.claim_pending_voice_intakes(session, claimant="worker")
    token = claim.claim_token
    assert token is not None
    spoken = store.add_turn_once(
        session, "user", "voice", "en", "Recognized question.",
        client_turn_id="recording", voice_intake_claim=token,
    ).turn_id

    assert store.charge_unattributed_shared_failure(
        session, (typed,), claims={"recording": "retired"},
    ) is None
    with sqlite3.connect(store.db_path) as connection:
        assert connection.execute(
            "SELECT reconnect_attempt_count FROM turns WHERE id = ?", (typed,),
        ).fetchone() == (0,)
    assert store.charge_unattributed_shared_failure(
        session, (typed,), claims={"recording": token},
    ) == (typed, spoken)
    assert store.charge_unattributed_shared_failure(
        session, (typed,), claims={"recording": token},
    ) is None

    retained = store.voice_intake("recording")
    assert retained is not None
    assert retained.pcm == b"\x01\x00" * 8
    assert retained.state == "transcribed"
    assert retained.claim_token is None
    assert retained.attempts == 2
    with sqlite3.connect(store.db_path) as connection:
        assert connection.execute(
            "SELECT reconnect_attempt_count FROM turns WHERE id = ?", (typed,),
        ).fetchone() == (1,)
