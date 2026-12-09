"""Durable receipt settlement has one clock and one owner across SQLite writers."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

import pytest

from tests.utils.voice_answer_pair import recognize_answer_pair
from therapy import write_fence
from therapy.memory import store as memory
from therapy.memory.store import (
    MemoryStore,
    StaleVoiceIntakeClaimError,
    VoiceReplyWriteResult,
)
from therapy.voice.recovery_policy import (
    VOICE_RECOVERY_ATTEMPTS,
    RecoveryProgress,
    ReplyAudioProgress,
    voice_commit_wait_s,
)

_PCM = b"\x13\x00" * 16
_T = 110.0
_SETTLE = voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
_GUARD = _SETTLE
_JOB = "recovery-receipt-owner"


@dataclass
class _Clock:
    now: float = 100.0

    def time(self) -> float:
        return self.now


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[MemoryStore, _Clock, str]:
    clock = _Clock()
    monkeypatch.setattr(memory, "time", clock)
    store = MemoryStore(tmp_path)
    return store, clock, uuid4().hex


def _claim(store: MemoryStore, session: str, *, last: bool = False, lease: float | None = None) -> str:
    store.accept_voice_intake(session, "U", _PCM, 16_000)
    if last:
        for _ in range(VOICE_RECOVERY_ATTEMPTS - 1):
            assert store.claim_voice_intake("U", claimant="earlier")
            assert store.release_voice_intake_claims("earlier") == 1
    claim = store.claim_voice_intake("U", claimant=_JOB, lease_seconds=lease)
    assert claim is not None
    assert claim.claim_token is not None
    return claim.claim_token


def _commit_answer_pair(
    store: MemoryStore, session: str, first: str, first_claim: str, second: str, text: str,
    *, claimant: str,
) -> tuple[int, VoiceReplyWriteResult, str]:
    question, claims = recognize_answer_pair(
        store, session, first, first_claim, second, _PCM, claimant=claimant,
    )
    token = claims[second]
    assert store.hand_over_voice_intake_claims({first: claims[first]}, to_claim=token) == (first,)
    reply = store.commit_voice_reply(
        session, [first, second], dict.fromkeys(claims, token), "voice", "en", text,
    )
    assert reply.verdict == "won"
    return question, reply, token


def _sweep(store: MemoryStore) -> list[str]:
    return store.sessions_owing_voice_work(datetime.now(UTC), None, 10)


@pytest.mark.parametrize(
    "peer_receipt",
    ["omitted", "gap", "acknowledged", "acknowledged-resent", "wrong-epoch", "acknowledged-expires",
     "complete", "registered-omission", "foreign-audio"],
)
def test_reply_receipts_require_proof_for_every_actual_bound_member(
    authority: tuple[MemoryStore, _Clock, str], monkeypatch: pytest.MonkeyPatch, peer_receipt: str,
) -> None:
    store, clock, session = authority
    token = _claim(store, session)
    question, reply, token = _commit_answer_pair(
        store, session, "U", token, "joined", "canonical", claimant="producer",
    )
    same_answer = store.commit_answer(session, question, "voice", "en", "not a second answer")
    assert same_answer.turn_id == reply.turn_id
    member = store.voice_intake("joined")
    assert member is not None
    assert (member.assistant_turn_id, member.claim_token) == (reply.turn_id, token)

    other_session = uuid4().hex
    store.accept_voice_intake(other_session, "independent", _PCM, 16_000)
    other = store.claim_voice_intake("independent", claimant="independent")
    assert other is not None
    assert other.claim_token is not None
    clock.now += 1
    first_at = clock.now
    peer_first_due = _T if peer_receipt == "gap" else _T + _SETTLE
    initial = (
        RecoveryProgress("U", token, "voice", 1, first_at, _T + _SETTLE),
        RecoveryProgress("joined", token, "voice", 1, first_at, peer_first_due),
    )
    assert store.record_voice_recovery_progress(initial) == initial

    clock.now = _T + 0.5
    live = RecoveryProgress("U", token, "voice", 2, clock.now, _T + 2 * _SETTLE, first_at)
    if peer_receipt == "registered-omission":
        live = replace(live, reply_audio=ReplyAudioProgress(reply.turn_id, ("U", "joined")))
    elif peer_receipt == "foreign-audio":
        live = replace(live, reply_audio=ReplyAudioProgress(question, ("U",)))
    peer = replace(live, turn_id="joined")
    independent = RecoveryProgress("independent", other.claim_token, "recording", 1, clock.now, live.deadline)
    if peer_receipt in {"acknowledged", "acknowledged-resent", "wrong-epoch", "acknowledged-expires"}:
        # Persist the prior partial ACK possible on the old writer, without giving input authority.
        with closing(sqlite3.connect(store.db_path)) as writer, writer:
            writer.execute(
                """UPDATE voice_intake SET recovery_seq = ?, recovery_phase = ?,
                       recovery_observed_at = ?, recovery_due = ?
                   WHERE client_turn_id = ? AND claim_token = ?""",
                (peer.sequence, peer.phase, peer.observed_at,
                 initial[1].deadline if peer_receipt == "wrong-epoch" else peer.deadline,
                 peer.turn_id, token),
            )
    items: tuple[RecoveryProgress, ...] = (live, independent)
    if peer_receipt == "gap":
        # Only this member's bridge starts at, not before, its durable semantic cutoff.
        items = (*items, replace(peer, bridged_since=peer_first_due))
    elif peer_receipt in {"acknowledged-resent", "complete"}:
        items = (*items, peer)
    if peer_receipt == "acknowledged-expires":
        cutoff = (clock.now + _T + _SETTLE) / 2
        with closing(sqlite3.connect(store.db_path)) as writer, writer:
            writer.execute("UPDATE voice_intake SET claim_expires_at = ? WHERE client_turn_id = 'joined'", (cutoff,))
        durable = write_fence.durable

        @contextmanager
        def cross_ack_lease() -> Generator[None]:
            clock.now = cutoff
            with durable():
                yield

        monkeypatch.setattr(write_fence, "durable", cross_ack_lease)

    expected = ((live, independent, peer) if peer_receipt == "complete"
                else (live, independent) if peer_receipt in {"acknowledged", "acknowledged-resent"}
                else (independent,))
    acknowledged = store.record_voice_recovery_progress(items)
    assert acknowledged == expected, "receipt group disregarded actual bound-member coverage"
    with closing(sqlite3.connect(store.db_path)) as reader:
        live_epoch, independent_epoch = (
            reader.execute("SELECT recovery_seq FROM voice_intake WHERE client_turn_id = ?", (name,)).fetchone()
            for name in ("U", "independent")
        )
    assert live_epoch == (live.sequence if live in expected else initial[0].sequence,)
    assert independent_epoch == (independent.sequence,)
    for name in ("U", "joined"):
        intake = store.voice_intake(name)
        assert intake is not None
        assert (intake.assistant_turn_id, intake.claim_token, intake.pcm) == (reply.turn_id, token, _PCM)


@pytest.mark.parametrize(
    "first", ["main", "reaper", "claim", "claim-recognition", "claim-reply", "startup", "receipt"],
)
def test_a_good_third_claim_survives_either_order_of_the_sqlite_writes(
    authority: tuple[MemoryStore, _Clock, str], first: str,
) -> None:
    store, clock, session = authority
    token = _claim(store, session, last=True)
    if first in {"claim-recognition", "claim-reply"}:
        store.add_turn_once(session, "user", "voice", "en", "words",
                            client_turn_id="U", voice_intake_claim=token)
    if first == "claim-reply":
        store.commit_voice_reply(session, ["U"], {"U": token}, "voice", "en", "answer")
    clock.now = 101.0
    assert store.record_voice_recovery_progress([
        RecoveryProgress("U", token, "recording", 1, clock.now, _T),
    ])
    receipt = RecoveryProgress("U", token, "recognition", 3, _T + 0.2, _T + _SETTLE, _T - 0.2)
    clock.now = _T + 0.3
    if first == "main":
        assert _sweep(store) == []
    elif first == "reaper":
        assert store.release_expired_voice_intake_claims() == 0
    elif first == "claim":
        assert store.claim_pending_voice_intakes(session, claimant="spare") == []
    elif first == "claim-recognition":
        assert store.claim_recognized_voice_intakes(session, claimant="spare") == []
    elif first == "claim-reply":
        assert store.claim_pending_voice_replies(session, claimant="spare") == []
    elif first == "startup":
        assert store.recover_voice_intakes() == 0
    assert store.fenced_headless_work(_JOB) is None
    assert store.record_voice_recovery_progress([receipt]) == (receipt,)
    assert _sweep(store) == []
    assert store.live_voice_intake_claims([token]) == {token}
    assert store.fenced_headless_work(_JOB) is None
    row = store.voice_intake("U")
    assert row is not None
    assert (row.claim_token, row.attempts, row.pcm) == (token, VOICE_RECOVERY_ATTEMPTS, _PCM)


@pytest.mark.parametrize("park", ["waiting-for-lock", "before-commit"])
def test_receipt_clock_is_checked_after_the_real_writer_wait_and_before_commit(
    authority: tuple[MemoryStore, _Clock, str], monkeypatch: pytest.MonkeyPatch, park: str,
) -> None:
    store, clock, session = authority
    token = _claim(store, session)
    clock.now = 101.0
    assert store.record_voice_recovery_progress([
        RecoveryProgress("U", token, "recording", 1, clock.now, _T),
    ])
    receipt = RecoveryProgress("U", token, "request", 2, _T - 0.2, _T + 2 * _SETTLE)
    clock.now = _T + 0.3
    at_boundary = threading.Event()
    resume = threading.Event()
    attempted_update = threading.Event()
    receipt_thread: list[int] = []
    real_connect = MemoryStore._connect  # pyright: ignore[reportPrivateUsage]

    def trace(sql: str) -> None:
        if not receipt_thread or threading.get_ident() != receipt_thread[0]:
            return
        normalized = sql.strip().upper()
        if normalized.startswith("UPDATE VOICE_INTAKE"):
            attempted_update.set()
        boundary = (normalized.startswith("BEGIN") if park == "waiting-for-lock"
                    else normalized.startswith("UPDATE VOICE_INTAKE"))
        if boundary:
            at_boundary.set()
            if park == "before-commit":
                resume.wait(_GUARD)

    @contextmanager
    def watched(db: MemoryStore) -> Generator[sqlite3.Connection]:
        with real_connect(db) as connection:
            connection.set_trace_callback(trace)
            try:
                yield connection
            finally:
                connection.set_trace_callback(None)

    monkeypatch.setattr(MemoryStore, "_connect", watched)
    def file_receipt() -> tuple[RecoveryProgress, ...]:
        receipt_thread.append(threading.get_ident())
        return store.record_voice_recovery_progress([receipt])

    with closing(sqlite3.connect(store.db_path)) as holder, ThreadPoolExecutor(max_workers=1) as executor:
        if park == "waiting-for-lock":
            holder.execute("BEGIN IMMEDIATE")
        written = executor.submit(file_receipt)
        try:
            assert at_boundary.wait(_GUARD), "the receipt never reached SQLite"
            clock.now = _T + _SETTLE
        finally:
            holder.rollback()
            resume.set()
        assert written.result(timeout=_GUARD) == ()
    assert attempted_update.is_set() == (park == "before-commit")
    assert _sweep(store) == [session]
    assert store.fenced_headless_work(_JOB) == token
    assert store.record_voice_recovery_progress([receipt]) == ()


@pytest.mark.parametrize("earliest_first", [True, False], ids=["early-first", "late-first"])
def test_a_receipt_expiring_at_commit_cannot_roll_back_a_timely_other_claim(
    authority: tuple[MemoryStore, _Clock, str], monkeypatch: pytest.MonkeyPatch, earliest_first: bool,
) -> None:
    store, clock, later_session = authority
    later = _claim(store, later_session, last=True)
    main = MemoryStore(store.db_path.parent)
    earlier_session = uuid4().hex
    claimant = f"{_JOB}-early"
    store.accept_voice_intake(earlier_session, "A", _PCM, 16_000)
    first = store.claim_voice_intake("A", claimant=claimant)
    assert first is not None
    assert first.claim_token is not None
    earlier = first.claim_token
    question, reply, earlier = _commit_answer_pair(
        store, earlier_session, "A", earlier, "A-sibling", "answer", claimant=claimant,
    )
    joined = store.commit_answer(earlier_session, question, "voice", "en", "not a second answer")
    assert joined.turn_id == reply.turn_id
    bound = store.voice_intake("A-sibling")
    assert bound is not None
    assert (bound.assistant_turn_id, bound.claim_token) == (reply.turn_id, earlier)

    # Both settlement cutoffs fit within the original raw lease.
    early_cutoff = _T + _SETTLE
    remaining_lease = clock.now + memory.VOICE_INTAKE_CLAIM_LEASE_S - early_cutoff
    late_due = _T + remaining_lease / 2
    late_cutoff = late_due + _SETTLE
    clock.now += 1.0
    first_observed = clock.now
    initial = (
        RecoveryProgress("A", earlier, "voice", 1, first_observed, _T),
        RecoveryProgress("A-sibling", earlier, "voice", 1, first_observed, late_due),
        RecoveryProgress("U", later, "recording", 1, first_observed, late_due),
    )
    assert store.record_voice_recovery_progress(initial) == initial
    clock.now = _T + (_T - first_observed) / 2
    new_due = late_cutoff + _SETTLE
    batch = (
        RecoveryProgress("A", earlier, "voice", 2, clock.now, new_due, first_observed),
        RecoveryProgress("A-sibling", earlier, "voice", 2, clock.now, new_due, first_observed),
        RecoveryProgress("U", later, "recognition", 2, clock.now, new_due, first_observed),
    )
    later_only = batch[-1]
    receipts = batch if earliest_first else tuple(reversed(batch))

    receipt_at_commit, continue_commit, main_at_begin, main_acquired = (
        threading.Event() for _ in range(4)
    )
    receipt_thread: list[int] = []
    main_thread: list[int] = []
    real_durable = write_fence.durable
    real_execute = cast(
        Callable[[sqlite3.Connection, str, object], sqlite3.Cursor], sqlite3.Connection.execute,
    )

    @contextmanager
    def parked_commit() -> Generator[None]:
        if receipt_thread == [threading.get_ident()]:
            receipt_at_commit.set()
            assert continue_commit.wait(_GUARD), "receipt writer never released its test barrier"
        with real_durable():
            yield

    def observed_execute(
        connection: sqlite3.Connection, sql: str, parameters: object = (), /,
    ) -> sqlite3.Cursor:
        if main_thread != [threading.get_ident()] or sql != "BEGIN IMMEDIATE":
            return real_execute(connection, sql, parameters)
        main_at_begin.set()
        result = real_execute(connection, sql, parameters)
        # The sweep's clock crosses B only once SQLite actually hands it the lock.
        clock.now = late_cutoff
        main_acquired.set()
        return result

    def file_receipts() -> tuple[RecoveryProgress, ...]:
        receipt_thread.append(threading.get_ident())
        return store.record_voice_recovery_progress(receipts)

    def reconcile_as_main() -> list[str]:
        main_thread.append(threading.get_ident())
        return _sweep(main)

    monkeypatch.setattr(write_fence, "durable", parked_commit)
    monkeypatch.setattr(write_fence.FencedConnection, "execute", observed_execute)
    with ThreadPoolExecutor(max_workers=2) as executor:
        filed = executor.submit(file_receipts)
        try:
            assert receipt_at_commit.wait(_GUARD), "both receipts never entered the real commit path"
            sweep = executor.submit(reconcile_as_main)
            assert main_at_begin.wait(_GUARD), "main never reached SQLite's write-lock boundary"
            assert not main_acquired.is_set(), "the parked receipt writer did not own the SQLite lock"
            clock.now = early_cutoff
        finally:
            continue_commit.set()
        acknowledged = filed.result(timeout=_GUARD)
        discovered = sweep.result(timeout=_GUARD)

    assert main_acquired.is_set()
    assert later_only in acknowledged, "the expired generation discarded a timely independent receipt"
    assert acknowledged == (later_only,), "a member of the expired voice generation was acknowledged"
    assert later_session not in discovered
    assert store.live_voice_intake_claims((earlier, later)) == {later}
    assert store.fenced_headless_work(claimant) == earlier
    row = store.voice_intake("U")
    assert row is not None
    assert (row.claim_token, row.attempts, row.pcm) == (later, VOICE_RECOVERY_ATTEMPTS, _PCM)
    for turn in ("A", "A-sibling"):
        expired = store.voice_intake(turn)
        assert expired is not None
        assert (expired.claim_token, expired.pcm) == (None, _PCM)
    assert store.record_voice_recovery_progress([batch[0]]) == ()


def test_late_first_progress_duplicates_and_heartbeats_cannot_move_the_cutoff(
    authority: tuple[MemoryStore, _Clock, str],
) -> None:
    store, clock, session = authority
    token = _claim(store, session, last=True)
    clock.now = 101.0
    first = RecoveryProgress("U", token, "recording", 1, clock.now, _T)
    assert store.record_voice_recovery_progress([first]) == (first,)
    clock.now = _T + 0.3
    past = clock.now + 2 * _SETTLE
    for invalid in (
        RecoveryProgress("U", token, "request", 2, clock.now, past),
        RecoveryProgress("U", token, "recording", 1, first.observed_at, past),
        RecoveryProgress("U", token, "recording", 2, first.observed_at, past),
    ):
        assert store.record_voice_recovery_progress([invalid]) == ()
    assert store.renew_voice_intake_claims([token]) == 0
    assert store.live_voice_intake_claims([token]) == {token}
    clock.now = _T + _SETTLE
    assert _sweep(store) == []
    row = store.voice_intake("U")
    assert row is not None
    assert (row.status, row.pcm, row.attempts) == ("failed", _PCM, VOICE_RECOVERY_ATTEMPTS)
    assert store.fenced_headless_work(_JOB) == token


@pytest.mark.parametrize("stage", ["recognition", "answer", "publication"])
@pytest.mark.parametrize("clock_wins", ["semantic", "raw-lease"])
def test_late_writes_cannot_win_before_the_sweeper_runs(
    authority: tuple[MemoryStore, _Clock, str], stage: str, clock_wins: str,
) -> None:
    store, clock, session = authority
    lease = 5.0 if clock_wins == "raw-lease" else None
    token = _claim(store, session, lease=lease)
    clock.now = 101.0
    deadline = _T + 2 * _SETTLE if clock_wins == "raw-lease" else _T
    accepted = RecoveryProgress("U", token, "recording", 1, clock.now, deadline)
    assert store.record_voice_recovery_progress([accepted]) == (accepted,)

    def recognize() -> None:
        store.add_turn_once(session, "user", "voice", "en", "words",
                            client_turn_id="U", voice_intake_claim=token)

    def answer() -> int:
        return store.commit_voice_reply(session, ["U"], {"U": token}, "voice", "en", "answer").turn_id

    if stage != "recognition":
        recognize()
    reply = answer() if stage == "publication" else None
    clock.now = 105.0 if clock_wins == "raw-lease" else _T + _SETTLE
    def write() -> None:
        if stage == "recognition":
            recognize()
        elif stage == "answer":
            answer()
        else:
            assert reply is not None
            store.set_turn_audio(session, reply, _PCM, voice_intake_claim=token)

    with pytest.raises(StaleVoiceIntakeClaimError, match="no longer current"):
        write()
    assert not store.finish_voice_intake("U", "failed", claim_token=token)
    assert not store.retry_voice_intake("U", claim_token=token)
    assert not store.release_voice_intake("U", claim_token=token, uncounted=True)
    assert store.renew_voice_intake_claims([token]) == 0
    assert store.live_voice_intake_claims([token]) == set()
    assert store.release_expired_voice_intake_claims() == 1
    assert store.fenced_headless_work(_JOB) == token
    assert store.voice_reply_publications(session) == []


@pytest.mark.parametrize(
    ("operation", "cut", "outcome"),
    [
        ("archive", "raw", "expired"), ("archive", "semantic", "expired"),
        ("archive", "raw", "current"), ("archive", "semantic", "current"),
        ("archive", "raw", "revoked"),
        ("unheard", "raw", "expired"), ("unheard", "semantic", "expired"),
        ("unheard", "raw", "current"), ("unheard", "raw", "revoked"),
        ("recognition", "raw", "expired"), ("recognition", "raw", "current"),
        ("answer", "raw", "expired"), ("answer", "raw", "current"),
        ("transfer", "raw", "expired"), ("transfer", "raw", "current"),
    ],
)
def test_exact_claim_write_checks_the_clock_after_the_process_fence(
    authority: tuple[MemoryStore, _Clock, str], monkeypatch: pytest.MonkeyPatch,
    operation: Literal["archive", "unheard", "recognition", "answer", "transfer"],
    cut: Literal["raw", "semantic"], outcome: Literal["expired", "current", "revoked"],
) -> None:
    """Keep the real SQLite writer queued behind a process-fence wait."""
    store, clock, session = authority
    token = _claim(store, session, lease=_T - clock.now if cut == "raw" else None)
    clock.now += 1
    # The raw arm has receipt time left, and the semantic arm has raw lease left.
    due = _T + _SETTLE if cut == "raw" else _T
    checkpoint = RecoveryProgress("U", token, "recording", 1, clock.now, due)
    assert store.record_voice_recovery_progress([checkpoint]) == (checkpoint,)
    cutoff = _T if cut == "raw" else _T + _SETTLE
    if operation in {"archive", "answer", "transfer"}:
        store.add_turn_once(session, "user", "voice", "en", "actual words", client_turn_id="U", voice_intake_claim=token)
    reply = (
        store.commit_voice_reply(session, ["U"], {"U": token}, "voice", "en", "answer").turn_id
        if operation == "archive" else None
    )
    recipient: str | None = None
    if operation == "transfer":
        store.accept_voice_intake(session, "recipient", _PCM, 16_000)
        # A legacy grouped boundary can already have two recognized owners.
        recipient = f"recipient:{uuid4().hex}"
        with closing(sqlite3.connect(store.db_path)) as seed, seed:
            seed.execute(
                "UPDATE voice_intake SET state = 'transcribing', claim_token = ?,"
                " claim_expires_at = ?, recovery_due = ? WHERE client_turn_id = 'recipient'",
                (recipient, clock.now + memory.VOICE_INTAKE_CLAIM_LEASE_S, due),
            )
        store.add_turn_once(
            session, "user", "voice", "en", "recipient words", client_turn_id="recipient",
            voice_intake_claim=recipient,
        )
    main = MemoryStore(store.db_path.parent)
    parked, main_at_begin, main_through_begin = (threading.Event() for _ in range(3))

    class ObservedFence(write_fence.WriteFence):
        @contextmanager
        def committing(self) -> Generator[bool]:
            if threading.current_thread().name.startswith("exact-owner"):
                parked.set()
            with super().committing() as allowed:
                yield allowed

    fence = ObservedFence()
    monkeypatch.setattr(write_fence, "WRITES", fence)

    def sweep() -> list[str]:
        def trace(sql: str) -> None:
            if sql.strip().upper() == "BEGIN IMMEDIATE":
                main_at_begin.set()
            if "UPDATE voice_intake" in sql:
                main_through_begin.set()

        with main._connect() as connection:  # pyright: ignore[reportPrivateUsage]
            connection.set_trace_callback(trace)
            try:
                return _sweep(main)
            finally:
                connection.set_trace_callback(None)

    def write() -> object:
        if operation == "archive":
            assert reply is not None
            return store.set_turn_audio(session, reply, _PCM, voice_intake_claim=token)
        if operation == "unheard":
            return store.finish_voice_intake("U", "unheard", claim_token=token)
        if operation == "recognition":
            return store.add_turn_once(
                session, "user", "voice", "en", "actual words", client_turn_id="U", voice_intake_claim=token,
            )
        if operation == "transfer":
            assert recipient is not None
            return store.hand_over_voice_intake_claims({"U": token}, to_claim=recipient)
        return store.commit_voice_reply(session, ["U"], {"U": token}, "text", "en", "completed words")

    before = store.voice_intake("U")
    assert before is not None
    settlement: Future[list[str]] | None = None
    clock.now = cutoff - 1
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="exact-owner") as owner, ThreadPoolExecutor(max_workers=1) as other:
        with fence.committing():
            task = owner.submit(write)
            assert parked.wait(_GUARD), "the exact writer did not reach the held process fence"
            if outcome != "revoked":
                settlement = other.submit(sweep)
                assert main_at_begin.wait(_GUARD), "main did not queue for the SQLite writer"
                assert not main_through_begin.is_set(), "main passed the SQLite writer while the claim held it"
            if outcome == "expired":
                clock.now = cutoff
            if outcome == "revoked":
                fence.revoke()
        if outcome == "revoked":
            with pytest.raises(write_fence.DurableWritesRevoked):
                task.result(timeout=_GUARD)
        elif outcome == "expired" and operation in {"archive", "recognition", "answer"}:
            with pytest.raises(StaleVoiceIntakeClaimError, match="no longer current"):
                task.result(timeout=_GUARD)
        else:
            result = task.result(timeout=_GUARD)
            expected = (
                () if operation == "transfer" else False
            ) if outcome == "expired" else (("U",) if operation == "transfer" else True)
            if operation in {"archive", "transfer", "unheard"}:
                assert result == expected, f"{operation} used authority from before the process fence"
        if outcome != "revoked":
            assert settlement is not None
            settlement.result(timeout=_GUARD)

    row = store.voice_intake("U")
    assert row is not None
    archive = store.db_path.parent / "audio" / session
    if outcome != "current":
        assert row.pcm == _PCM, "a fenced write erased the recoverable PCM"
        assert store.voice_reply_publications(session) == [], "a fenced write left a publication receipt"
        assert not list(archive.glob("*")), "a fenced write left a WAV or staging file"
        if reply is not None:
            assert store.turn_audio_path(session, reply) is None
        if outcome == "revoked":
            assert row == before
        else:
            assert row.claim_token is None
            assert row.status == "processing"
            assert row.attempts == before.attempts
        if operation == "recognition":
            assert store.stored_client_turn("U") is None
        if operation == "answer":
            assert all(turn["role"] != "assistant" for turn in store.session_turns(session))
        return
    if operation == "archive":
        assert reply is not None
        assert store.turn_audio_path(session, reply) in list(archive.iterdir())
        [published] = store.voice_reply_publications(session)
        assert (published.assistant_turn_id, published.client_turn_ids, row.status) == (reply, ("U",), "completed")
    elif operation == "unheard":
        assert (row.status, row.pcm) == ("unheard", b"")
    elif operation == "answer":
        assert row.status == "completed"
    elif operation == "recognition":
        assert row.state == "transcribed"
        assert store.stored_client_turn("U") is not None
    else:
        assert row.claim_token == recipient


def test_a_voice_writer_never_holds_process_authority_while_waiting_for_sqlite(
    authority: tuple[MemoryStore, _Clock, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _clock, session = authority
    token = _claim(store, session)
    at_sqlite = threading.Event()
    fence = write_fence.WriteFence()
    monkeypatch.setattr(write_fence, "WRITES", fence)

    def unheard() -> bool:
        with store._connect() as connection:  # pyright: ignore[reportPrivateUsage]
            def trace(sql: str) -> None:
                if sql.strip().upper() == "BEGIN IMMEDIATE":
                    at_sqlite.set()

            connection.set_trace_callback(trace)
            try:
                return store.finish_voice_intake("U", "unheard", claim_token=token)
            finally:
                with suppress(sqlite3.ProgrammingError):
                    connection.set_trace_callback(None)

    with ThreadPoolExecutor(max_workers=1) as workers, closing(sqlite3.connect(store.db_path)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        attempt = workers.submit(unheard)
        try:
            assert at_sqlite.wait(_GUARD), "unheard settlement never queued at SQLite"
            gate = fence._lock  # pyright: ignore[reportPrivateUsage]
            assert gate.acquire(blocking=False), "SQLite lock wait blocked process revocation"
            try:
                fence.revoke()
            finally:
                gate.release()
        finally:
            blocker.rollback()
        with pytest.raises(write_fence.DurableWritesRevoked):
            attempt.result(timeout=_GUARD)
    row = store.voice_intake("U")
    assert row is not None
    assert (row.claim_token, row.pcm) == (token, _PCM)


def test_exact_voice_write_keeps_the_process_fence_through_sqlite_commit(
    authority: tuple[MemoryStore, _Clock, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _clock, session = authority
    token = _claim(store, session)
    entered, proceed = threading.Event(), threading.Event()
    fence = write_fence.WriteFence()
    commit = write_fence.FencedConnection.commit
    monkeypatch.setattr(write_fence, "WRITES", fence)

    def held_commit(connection: write_fence.FencedConnection) -> None:
        entered.set()
        assert proceed.wait(_GUARD), "the SQLite commit barrier never unwound"
        commit(connection)

    monkeypatch.setattr(write_fence.FencedConnection, "commit", held_commit)
    with ThreadPoolExecutor(max_workers=1) as workers:
        write = workers.submit(store.finish_voice_intake, "U", "unheard", claim_token=token)
        try:
            assert entered.wait(_GUARD), "the terminal PCM write did not reach SQLite commit"
            gate = fence._lock  # pyright: ignore[reportPrivateUsage]
            unlocked = gate.acquire(blocking=False)
            if unlocked:
                gate.release()
            assert not unlocked, "voice write released process authority before SQLite commit"
        finally:
            proceed.set()
        assert write.result(timeout=_GUARD)
    row = store.voice_intake("U")
    assert row is not None
    assert (row.status, row.pcm) == ("unheard", b"")


def test_failed_claimed_publication_does_not_leave_a_wav_without_its_intakes(
    authority: tuple[MemoryStore, _Clock, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _clock, session = authority
    token = _claim(store, session)
    store.add_turn_once(session, "user", "voice", "en", "words", client_turn_id="U", voice_intake_claim=token)
    reply = store.commit_voice_reply(session, ["U"], {"U": token}, "voice", "en", "answer").turn_id
    publish = memory._publish_wav  # pyright: ignore[reportPrivateUsage]

    def fail_after_rename(source: Path, destination: Path) -> None:
        publish(source, destination)
        raise OSError("simulated publication failure after rename")

    with monkeypatch.context() as injected:
        injected.setattr(memory, "_publish_wav", fail_after_rename)
        with pytest.raises(OSError, match="simulated publication failure after rename"):
            store.set_turn_audio(session, reply, _PCM, voice_intake_claim=token)
    row = store.voice_intake("U")
    assert row is not None
    assert (row.status, row.claim_token, row.pcm) == ("processing", token, _PCM)
    assert store.voice_reply_publications(session) == []
    assert store.turn_audio_path(session, reply) is None
    assert not list((store.db_path.parent / "audio" / session).glob("*")), "rolled-back publication leaked a WAV"
    assert store.set_turn_audio(session, reply, _PCM, voice_intake_claim=token)


def test_claimed_publication_requires_every_bound_intake_under_the_live_generation(
    authority: tuple[MemoryStore, _Clock, str],
) -> None:
    store, clock, session = authority
    token = _claim(store, session)
    question, answer, token = _commit_answer_pair(
        store, session, "U", token, "sibling", "answer", claimant="joining",
    )
    reply = answer.turn_id
    joined = store.commit_answer(session, question, "voice", "en", "not a second answer")
    assert joined.turn_id == reply
    bound = store.voice_intake("sibling")
    assert bound is not None
    assert bound.claim_token == token
    with closing(sqlite3.connect(store.db_path)) as writer, writer:
        writer.execute("UPDATE voice_intake SET claim_expires_at = ? WHERE client_turn_id = 'sibling'", (clock.now,))
    assert store.live_voice_intake_claims([token]) == {token}, "the other member must still be current"
    with pytest.raises(StaleVoiceIntakeClaimError, match="artifact claim is no longer current"):
        store.set_turn_audio(session, reply, _PCM, voice_intake_claim=token)
    assert store.voice_reply_publications(session) == []
    assert store.turn_audio_path(session, reply) is None
    assert not list((store.db_path.parent / "audio" / session).glob("*"))
    for name in ("U", "sibling"):
        intake = store.voice_intake(name)
        assert intake is not None
        assert (intake.status, intake.pcm, intake.claim_token) == ("processing", _PCM, token)


def test_prefix_release_cannot_relabel_a_settled_headless_fence_as_death(
    authority: tuple[MemoryStore, _Clock, str],
) -> None:
    store, clock, session = authority
    token = _claim(store, session)
    clock.now = 101.0
    assert store.record_voice_recovery_progress([
        RecoveryProgress("U", token, "recording", 1, clock.now, _T),
    ])
    clock.now = _T + _SETTLE
    assert store.release_voice_intake_claims_with_ids(_JOB) == ()
    assert store.fenced_headless_work(_JOB) == token
    assert store.sessions_with_retired_voice_claims([session]) == {session}
