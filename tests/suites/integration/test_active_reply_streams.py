"""Integration tests for durable `active_reply_streams` leases and recovery.

Exercises the cross-worker `S1 playing + U2 + synthetic second writer + SIGKILL`
race trace, transaction-bound `presentation_seq` allocation, CAS fencing,
display-outbox ordering by `presentation_seq`, reaping across all six
arbitration entrypoints, durable `assistant_commit_outbox` replay, `U2`
pre-history gating in `TextTurnService`, and `DataSovereignty` compatibility.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, closing, contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.suites.unit.test_data_operations import BOOT
from tests.suites.unit.test_data_operations import ownership as ownership
from tests.utils.hosted_session import NoFinalizer
from therapy import data_operations as operations
from therapy import extensions
from therapy.data import DataSovereignty
from therapy.dialogue import text_turn as text_turn_mod
from therapy.dialogue.text_turn import TextTurnService
from therapy.extensions import AssistantTurnCommit, WorkerPolicy
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.user_model import UserModel
from therapy.memory.display_lease import publisher_alive, publisher_identity
from therapy.memory.lease import LeaseClock
from therapy.memory.store import (
    ACTIVE_REPLY_STREAM_LEASE_S,
    AnswerMembershipConflict,
    MemoryStore,
    ReplyStreamConflictError,
    StaleTranscriptGenerationError,
    StaleVoiceIntakeClaimError,
    VoiceReplyOutOfOrderError,
    allocate_presentation_seq,
    track_display_delivery,
)
from therapy.voice.contracts import OfferOrderingToken, PageRef
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import PushLedger
from therapy.voice.recovery_policy import VOICE_RECOVERY_ATTEMPTS
from therapy.voice.workers.dispatch_state import (
    AccountId,
    DispatchState,
    Incarnation,
    Offer,
    OfferOutcome,
    PcId,
    Reserved,
    SessionId,
    WorkerIndex,
)
from therapy.voice.workers.dispatcher import WorkerDispatcher

pytestmark = pytest.mark.integration

PCM = b"\x01\x00" * 160


class _SpyResponder:
    """Async responder recording every invocation's text and prior history."""

    def __init__(self, reply: str = "Answer to U2") -> None:
        self.reply = reply
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    async def respond(
        self,
        text: str,
        context: object,
        *,
        history: list[Any],
        language: str = "en",
        persona: str | None = None,
        style: Any = None,
    ) -> str:
        del context, language, persona, style
        self.calls.append((text, [dict(item) for item in history]))
        return self.reply


def _make_text_service(
    root: Path,
    store: MemoryStore,
    responder: _SpyResponder,
    *,
    hosted: bool | Callable[[str, str], bool] = False,
) -> TextTurnService:
    model = UserModel(root)
    context = ContextAssembler(model, store)

    def _empty_assemble(
        _topic: str, _session: str, *, require_stored_session: bool = False
    ) -> dict[str, object]:
        assert require_stored_session
        return {}

    context.assemble = _empty_assemble  # type: ignore[method-assign]
    hosted_check: Callable[[str, str], bool] = (
        hosted if callable(hosted) else (lambda _owner, _sid: hosted)
    )
    return TextTurnService(
        store=store,
        model=model,
        context=context,
        responder=responder,
        is_session_hosted=hosted_check,
    )


def _spawn_live_publisher(data_dir: Path) -> tuple[subprocess.Popen[str], str]:
    """Spawn a subprocess holding a real `flock`-backed publisher identity."""
    code = (
        "import sys; from pathlib import Path; "
        "from therapy.memory.display_lease import publisher_identity; "
        "print(publisher_identity(Path(sys.argv[1])), flush=True); "
        "sys.stdin.read()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(data_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    identity = proc.stdout.readline().strip()
    assert len(identity) == 32, f"failed to acquire publisher identity: {identity!r}"
    assert publisher_alive(data_dir, identity)
    return proc, identity


def _kill_publisher(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
    if proc.stdin is not None:
        proc.stdin.close()
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()


def _seed_transcribed_voice_turn(
    store: MemoryStore,
    session_id: str,
    client_turn_id: str,
    text: str,
    *,
    claimant: str = "worker-1",
) -> tuple[int, str, int]:
    """Accept, claim, and transcribe one voice intake; return (turn_id, claim_token, pseq)."""
    store.accept_voice_intake(session_id, client_turn_id, PCM, 16_000)
    claimed = store.claim_voice_intake(client_turn_id, claimant=claimant)
    assert claimed is not None
    assert claimed.claim_token is not None
    write = store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        text,
        client_turn_id=client_turn_id,
        voice_intake_claim=claimed.claim_token,
    )
    assert write.inserted
    assert write.presentation_seq is not None
    return write.turn_id, claimed.claim_token, write.presentation_seq


def _raw_turn(store: MemoryStore, turn_id: int) -> dict[str, Any]:
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)).fetchone()
        assert row is not None
        return dict(row)


def _raw_intake(store: MemoryStore, client_turn_id: str) -> dict[str, Any]:
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM voice_intake WHERE client_turn_id = ?", (client_turn_id,)
        ).fetchone()
        assert row is not None
        return dict(row)


def _count_rows(store: MemoryStore, table: str, where: str = "", params: tuple[object, ...] = ()) -> int:
    with closing(sqlite3.connect(store.db_path)) as conn:
        sql = f"SELECT COUNT(*) FROM {table}" + (f" WHERE {where}" if where else "")
        row = conn.execute(sql, params).fetchone()
        assert row is not None
        return int(row[0])


def test_schema_columns_constraints_and_visibility(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    with closing(sqlite3.connect(store.db_path)) as conn:
        stream_cols = {row[1] for row in conn.execute("PRAGMA table_info(active_reply_streams)")}
        required = {
            "stream_id",
            "session_id",
            "answers_turn_id",
            "covered_turn_ids_json",
            "client_turn_ids_json",
            "voice_reply_id",
            "claim_token",
            "presentation_seq",
            "language",
            "committed_text",
            "safety_action",
            "publisher_owner",
            "owner_generation",
            "lease_epoch",
            "started_at",
            "lease_expires_at",
        }
        assert required <= stream_cols

        turn_cols = [str(row[1]) for row in conn.execute("PRAGMA table_info(turns)")]
        assert turn_cols[-2:] == ["observation_state", "interrupted_reason"]

        outbox_info = list(conn.execute("PRAGMA table_info(assistant_commit_outbox)"))
        pk_cols = [str(row[1]) for row in sorted((r for r in outbox_info if r[5] > 0), key=lambda r: r[5])]
        assert pk_cols == ["account_id", "owner_generation", "session_id", "turn_id"]

    sid = store.create_session()
    u1, tok1, u1_pseq = _seed_transcribed_voice_turn(store, sid, "c-vis-1", "Hello there")
    assert u1_pseq == 1
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Provisional S1.",
        language="en",
        client_turn_ids=["c-vis-1"],
        claim_token=tok1,
    )
    assert stream is not None
    assert stream.presentation_seq == 2
    assert stream.lease_epoch == 1
    assert math.isclose(stream.lease_expires_at - stream.started_at, ACTIVE_REPLY_STREAM_LEASE_S)

    # Turns remain immutable/empty of assistant rows while the stream is live.
    assert _count_rows(store, "turns", "session_id = ? AND role = 'assistant'", (sid,)) == 0
    assert [t["role"] for t in store.session_transcript(sid)] == ["user"]
    assert [t["role"] for t in store.session_turns(sid)] == ["user"]

    # Shared allocator counts the live reservation even with no later turn.
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        assert allocate_presentation_seq(conn, sid) == 3
        assert store.allocate_presentation_seq(conn, sid) == 3
        conn.rollback()

    # DB unique constraint on (session_id, presentation_seq) rejects duplicate seq.
    u2 = store.add_turn(sid, "user", "text", "en", "Second")
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO active_reply_streams (
                    stream_id, session_id, answers_turn_id, covered_turn_ids_json,
                    client_turn_ids_json, voice_reply_id, claim_token, presentation_seq,
                    language, committed_text, safety_action, publisher_owner,
                    owner_generation, lease_epoch, started_at, lease_expires_at
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, 'en', 'dup', 0, ?, ?, 1, 1.0, 9999999999.0)
                """,
                (
                    uuid.uuid4().hex,
                    sid,
                    u2,
                    json.dumps([u2]),
                    "[]",
                    stream.presentation_seq,
                    publisher_identity(tmp_path),
                    store.transcript_generation(),
                ),
            )


def test_cross_worker_sigkill_race_with_shared_allocator_and_unhosted_http_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits: list[AssistantTurnCommit] = []
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(on_assistant_turn_committed=commits.append),),
    )
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    generation = store.transcript_generation()

    u1, tok1, u1_pseq = _seed_transcribed_voice_turn(store, sid, "c-race-1", "First user utterance")
    assert u1_pseq == 1

    proc, dead_owner = _spawn_live_publisher(tmp_path)
    try:
        s1_text = "First spoken sentence."
        stream = store.reserve_reply_stream(
            sid,
            u1,
            committed_text=s1_text,
            language="en",
            client_turn_ids=["c-race-1"],
            claim_token=tok1,
            publisher_owner=dead_owner,
        )
        assert stream is not None
        assert stream.presentation_seq == 2
        assert _count_rows(store, "turns", "session_id = ? AND role = 'assistant'", (sid,)) == 0

        # Admit U2 (pseq=3) while S1 is live.
        _, u2_write, _, _ = store.accept_http_turn(
            sid, "Follow up question", "en", submission_id="u2-race-sub", expected_generation=generation
        )
        assert u2_write.presentation_seq == 3

        # Synthetic second writer (clarification-style) sharing the allocator gets pseq=4.
        with closing(sqlite3.connect(store.db_path)) as conn:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("BEGIN IMMEDIATE")
            c1_pseq = store.allocate_presentation_seq(conn, sid)
            assert c1_pseq == 4
            c1_row = conn.execute(
                """
                INSERT INTO turns (session_id, ts, role, modality, language, text, presentation_seq)
                VALUES (?, '2026-12-17T00:00:00+00:00', 'assistant', 'text', 'en', 'Synthetic note', ?)
                RETURNING id
                """,
                (sid, c1_pseq),
            ).fetchone()
            assert c1_row is not None
            c1_id = int(c1_row[0])
            conn.commit()

        # Live lease MUST never be stolen while publisher_alive is True and unexpired.
        assert store.reap_dead_reply_streams(session_id=sid, queue_display=True) == []
        assert (
            store.takeover_reply_stream(
                stream.stream_id,
                publisher_owner=dead_owner,
                lease_epoch=stream.lease_epoch,
                owner_generation=stream.owner_generation,
            )
            is None
        )
        assert store.release_expired_voice_intake_claims() == 0
        assert store.claim_recognized_voice_intakes(sid, claimant="worker-2") == []
        assert store.get_reply_stream(stream.stream_id) is not None

        # Simulate real SIGKILL of worker 1.
        _kill_publisher(proc)
        assert not publisher_alive(tmp_path, dead_owner)
    finally:
        _kill_publisher(proc)

    # Also expire U1's voice_intake claim to prove promotion does not require a live intake claim.
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE voice_intake SET claim_expires_at = ?, recovery_due = ? WHERE client_turn_id = ?",
            (time.time() - 120.0, time.time() - 120.0, "c-race-1"),
        )

    # Unhosted /api/turn(U2) must reap S1 without queueing A1 in answer_display_outbox.
    responder = _SpyResponder("Answer to U2")
    service = _make_text_service(tmp_path, store, responder, hosted=False)
    result = asyncio.run(
        service.turn("Follow up question", "en", session_id=sid, submission_id="u2-race-sub")
    )
    assert not result.deferred
    assert result.reply == "Answer to U2"

    a1_result = store.reconnect_answer(sid, u1)
    assert a1_result is not None
    a1 = _raw_turn(store, a1_result.turn_id)
    a2 = _raw_turn(store, result.answer_id)
    c1 = _raw_turn(store, c1_id)

    assert a1["text"] == s1_text
    assert a1["audio_path"] is None
    assert a1["interrupted_reason"] == "publisher_lost"
    assert a1["answers_turn_id"] == u1
    assert u1_pseq < a1["presentation_seq"] < u2_write.presentation_seq < c1["presentation_seq"] < a2["presentation_seq"]
    assert (a1["presentation_seq"], u2_write.presentation_seq, c1["presentation_seq"], a2["presentation_seq"]) == (
        2,
        3,
        4,
        5,
    )

    intake = _raw_intake(store, "c-race-1")
    assert intake["state"] == "completed"
    assert intake["assistant_turn_id"] == a1["id"]
    assert intake["claim_token"] is None
    assert intake["pcm"] == b""

    # Never re-voiced or re-answered.
    assert store.claim_pending_voice_replies(sid, claimant="worker-2") == []
    assert store.claim_recognized_voice_intakes(sid, claimant="worker-2") == []
    assert store.active_reply_streams(sid) == []

    # Unhosted promotion queued NO display outbox row for A1 (so A2 did not deadlock).
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (a1["id"],)) == 0
    assert _count_rows(store, "answer_display_outbox", "answer_id = ? AND state = 'delivered'", (a2["id"],)) == 1

    # U2's responder saw [U1, Assistant(S1)] + U2 exactly once, no duplicates.
    assert responder.calls == [
        (
            "Follow up question",
            [
                {"role": "user", "content": "First user utterance"},
                {"role": "assistant", "content": s1_text},
            ],
        )
    ]

    # Extension commit hook received A1 with safety_action=False (safety actions never stream).
    a1_commits = [c for c in commits if c.turn_id == a1["id"]]
    assert len(a1_commits) == 1
    assert a1_commits[0].safety_action is False
    assert a1_commits[0].session_id == sid
    assert a1_commits[0].generation == generation


def test_voice_recovery_promotion_queues_display_and_orders_outbox_by_presentation_seq(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-ord-1", "Earlier question")
    dead_owner = uuid.uuid4().hex  # No flock marker -> dead immediately.

    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Earlier partial reply.",
        language="en",
        client_turn_ids=["c-ord-1"],
        claim_token=tok1,
        publisher_owner=dead_owner,
    )
    assert stream is not None
    assert stream.presentation_seq == 2

    # Insert a later assistant turn C1 (lower id than promoted A1, higher presentation_seq=4)
    # and queue it in answer_display_outbox BEFORE A1 is promoted.
    store.add_turn(sid, "user", "text", "en", "Later question")  # pseq=3
    with track_display_delivery(True):
        c1_id = store.add_turn(sid, "assistant", "text", "en", "Later note")  # pseq=4

    # Expire U1's voice intake claim and clear its claim token (retired state).
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE voice_intake SET claim_token = NULL, claim_expires_at = ?, "
            "recovery_phase = 'retired', recovery_due = ? WHERE client_turn_id = ?",
            (time.time() - 60.0, time.time() - 60.0, "c-ord-1"),
        )

    # Even with default-False _track_display_delivery ContextVar, voice recovery queues display!
    with track_display_delivery(False):
        changed = store.recover_voice_intakes()
    assert changed >= 1

    a1_res = store.reconnect_answer(sid, u1)
    assert a1_res is not None
    a1 = _raw_turn(store, a1_res.turn_id)
    assert a1["id"] > c1_id
    assert a1["presentation_seq"] == 2
    assert a1["audio_path"] is None
    assert a1["interrupted_reason"] == "publisher_lost"
    assert _raw_intake(store, "c-ord-1")["state"] == "completed"
    assert store.claim_pending_voice_replies(sid, claimant="worker-2") == []
    assert _count_rows(store, "answer_display_outbox", "answer_id = ? AND state = 'pending'", (a1["id"],)) == 1

    gen = store.transcript_generation()
    tok_a = uuid.uuid4().hex
    tok_c = uuid.uuid4().hex
    # C1 has lower id but higher pseq -> MUST wait behind A1!
    assert store.reserve_answer_display(sid, c1_id, tok_c, gen) == "wait"

    # Immediately after crash promotion (with NO manual publisher_owner UPDATE),
    # recoverable_answer_display(before=c1_id) finds A1 so a live worker can publish it.
    recoverable = store.recoverable_answer_display(sid, gen, before=c1_id)
    assert recoverable is not None
    assert recoverable.turn_id == a1["id"]

    assert store.reserve_answer_display(sid, a1["id"], tok_a, gen) == "reserved"
    assert store.acknowledge_answer_display(sid, a1["id"], tok_a, gen)
    assert store.reserve_answer_display(sid, c1_id, tok_c, gen) == "reserved"


def test_reap_queue_display_is_explicit_not_contextvar(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-ctx-1", "Hi")
    store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Partial",
        language="en",
        client_turn_ids=["c-ctx-1"],
        claim_token=tok1,
        publisher_owner=uuid.uuid4().hex,
    )
    with track_display_delivery(True):
        promoted = store.reap_dead_reply_streams(session_id=sid, queue_display=False)
    assert len(promoted) == 1
    assert promoted[0].queued_display is False
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (promoted[0].turn_id,)) == 0

    u2, tok2, _ = _seed_transcribed_voice_turn(store, sid, "c-ctx-2", "Hi again")
    store.reserve_reply_stream(
        sid,
        u2,
        committed_text="Partial 2",
        language="en",
        client_turn_ids=["c-ctx-2"],
        claim_token=tok2,
        publisher_owner=uuid.uuid4().hex,
    )
    with track_display_delivery(False):
        promoted2 = store.reap_dead_reply_streams(session_id=sid, queue_display=True)
    assert len(promoted2) == 1
    assert promoted2[0].queued_display is True
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (promoted2[0].turn_id,)) == 1


def test_a_withdrawn_stream_leaves_its_turn_owed_under_its_claim(tmp_path: Path) -> None:
    """A stream withdrawn by its publisher commits nothing: no turn, no stream or member
    row, its intake still transcribed under its claim, and the turn free for one whole
    answer. A stale lease withdraws nothing."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-withdraw-1", "Hello")
    stream = store.reserve_reply_stream(
        sid, u1, committed_text="S1.", language="en", client_turn_ids=["c-withdraw-1"],
        claim_token=tok1, publisher_owner=owner,
    )
    assert stream is not None
    extended = store.append_reply_stream(
        stream.stream_id, " S2.", publisher_owner=owner, lease_epoch=stream.lease_epoch,
        owner_generation=stream.owner_generation, segment_ordinal=2,
    )
    assert extended is not None
    assert not store.withdraw_reply_stream(
        stream.stream_id, publisher_owner=owner, lease_epoch=stream.lease_epoch,
        owner_generation=stream.owner_generation,
    )
    assert store.withdraw_reply_stream(
        extended.stream_id, publisher_owner=owner, lease_epoch=extended.lease_epoch,
        owner_generation=extended.owner_generation,
    )
    assert store.active_reply_streams(sid) == []
    assert _count_rows(store, "active_reply_stream_members") == 0
    assert _count_rows(store, "turns", "role = 'assistant'") == 0
    intake = _raw_intake(store, "c-withdraw-1")
    assert (intake["state"], intake["claim_token"], intake["assistant_turn_id"]) == (
        "transcribed", tok1, None,
    )
    write = store.commit_voice_reply(
        sid, ["c-withdraw-1"], {"c-withdraw-1": tok1}, "voice", "en", "S1. S2. S3.",
    )
    assert write.inserted
    assert _count_rows(store, "turns", "role = 'assistant'") == 1


def test_append_renew_finalize_takeover_cas_and_cancellation(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-cas-1", "Hello")

    # Cancelled event prevents reservation and allocates no sequence.
    cancelled = threading.Event()
    cancelled.set()
    assert (
        store.reserve_reply_stream(
            sid,
            u1,
            committed_text="Never",
            language="en",
            client_turn_ids=["c-cas-1"],
            claim_token=tok1,
            cancelled=cancelled,
        )
        is None
    )
    assert store.active_reply_streams(sid) == []

    t0 = 10_000.0
    s1 = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="S1.",
        language="en",
        client_turn_ids=["c-cas-1"],
        claim_token=tok1,
        publisher_owner=owner,
        expected_generation=gen,
        lease_ttl_s=15.0,
        now=t0,
    )
    assert s1 is not None
    assert s1.lease_epoch == 1
    assert s1.segment_ordinal == 1
    assert s1.presentation_seq == 2

    # Wrong generation rejected on reserve of another turn.
    u_other = store.add_turn(sid, "user", "text", "en", "Other")
    with pytest.raises(StaleTranscriptGenerationError):
        store.reserve_reply_stream(
            sid, u_other, committed_text="X", language="en", expected_generation="0" * 32
        )

    # Append S2 succeeds and bumps epoch to 2.
    s2 = store.append_reply_stream(
        s1.stream_id,
        " S2.",
        publisher_owner=owner,
        lease_epoch=1,
        owner_generation=gen,
        segment_ordinal=2,
        lease_ttl_s=15.0,
        now=t0 + 3.0,
    )
    assert s2 is not None
    assert s2.lease_epoch == 2
    assert s2.segment_ordinal == 2
    assert s2.committed_text == "S1. S2."
    assert math.isclose(s2.lease_expires_at, t0 + 18.0)

    # Non-monotonic segment ordinal rejected.
    assert (
        store.append_reply_stream(
            s1.stream_id, " dup", publisher_owner=owner, lease_epoch=2, owner_generation=gen,
            segment_ordinal=2, now=t0 + 4.0,
        )
        is None
    )
    # Stale epoch rejected on append, renew, finalize, takeover.
    assert (
        store.append_reply_stream(
            s1.stream_id, " S3", publisher_owner=owner, lease_epoch=1, owner_generation=gen,
            segment_ordinal=3, now=t0 + 4.0,
        )
        is None
    )
    assert (
        store.renew_reply_stream(
            s1.stream_id, publisher_owner=owner, lease_epoch=1, owner_generation=gen, now=t0 + 4.0
        )
        is None
    )
    assert (
        store.finalize_reply_stream(
            s1.stream_id, publisher_owner=owner, lease_epoch=1, owner_generation=gen, now=t0 + 4.0
        )
        is None
    )
    assert (
        store.takeover_reply_stream(
            s1.stream_id, publisher_owner=owner, lease_epoch=1, owner_generation=gen, now=t0 + 100.0
        )
        is None
    )
    # Wrong owner / wrong generation rejected.
    assert (
        store.renew_reply_stream(
            s1.stream_id, publisher_owner=uuid.uuid4().hex, lease_epoch=2, owner_generation=gen, now=t0 + 4.0
        )
        is None
    )
    assert (
        store.renew_reply_stream(
            s1.stream_id, publisher_owner=owner, lease_epoch=2, owner_generation="f" * 32, now=t0 + 4.0
        )
        is None
    )
    # Expired lease rejected on append, renew, finalize.
    assert (
        store.append_reply_stream(
            s1.stream_id, " late", publisher_owner=owner, lease_epoch=2, owner_generation=gen, now=t0 + 20.0
        )
        is None
    )
    assert (
        store.renew_reply_stream(
            s1.stream_id, publisher_owner=owner, lease_epoch=2, owner_generation=gen, now=t0 + 20.0
        )
        is None
    )
    assert (
        store.finalize_reply_stream(
            s1.stream_id, publisher_owner=owner, lease_epoch=2, owner_generation=gen, now=t0 + 20.0
        )
        is None
    )

    # Renew succeeds (epoch 3).
    s3 = store.renew_reply_stream(
        s1.stream_id, publisher_owner=owner, lease_epoch=2, owner_generation=gen, lease_ttl_s=15.0, now=t0 + 5.0
    )
    assert s3 is not None
    assert s3.lease_epoch == 3
    assert math.isclose(s3.lease_expires_at, t0 + 20.0)
    assert s3.committed_text == "S1. S2."

    # Stale-epoch takeover with matching publisher_owner MUST fail even after lease expiry!
    assert (
        store.takeover_reply_stream(
            s1.stream_id, publisher_owner=owner, lease_epoch=2, owner_generation=gen, now=t0 + 30.0
        )
        is None
    )
    still = store.get_reply_stream(s1.stream_id)
    assert still is not None
    assert still.lease_epoch == 3

    # Normal finalize under current epoch 3 succeeds and keeps reserved pseq=2, interrupted_reason=None.
    fin = store.finalize_reply_stream(
        s1.stream_id,
        publisher_owner=owner,
        lease_epoch=3,
        owner_generation=gen,
        final_text="S1. S2. S3.",
        queue_display=True,
        now=t0 + 6.0,
    )
    assert fin is not None
    assert fin.presentation_seq == 2
    assert fin.interrupted_reason is None
    assert fin.text == "S1. S2. S3."
    assert store.get_reply_stream(s1.stream_id) is None
    row = _raw_turn(store, fin.turn_id)
    assert row["presentation_seq"] == 2
    assert row["interrupted_reason"] is None
    # Normal voice finalize leaves voice_intake transcribed under its live claim for set_turn_audio.
    intake = _raw_intake(store, "c-cas-1")
    assert intake["state"] == "transcribed"
    assert intake["assistant_turn_id"] == fin.turn_id
    assert intake["claim_token"] == tok1
    assert store.set_turn_audio(sid, fin.turn_id, PCM, voice_intake_claim=tok1)
    assert _raw_intake(store, "c-cas-1")["state"] == "completed"

    # Interrupted finalize (e.g. barge-in) settles voice_intake words-only in the same tx.
    u2, tok2, _ = _seed_transcribed_voice_turn(store, sid, "c-cas-2", "Second voice")
    b1 = store.reserve_reply_stream(
        sid,
        u2,
        committed_text="Cut off here.",
        language="en",
        client_turn_ids=["c-cas-2"],
        claim_token=tok2,
        publisher_owner=owner,
        now=t0 + 7.0,
    )
    assert b1 is not None
    b_fin = store.finalize_reply_stream(
        b1.stream_id,
        publisher_owner=owner,
        lease_epoch=1,
        owner_generation=gen,
        interrupted_reason="barge_in",
        queue_display=True,
        now=t0 + 8.0,
    )
    assert b_fin is not None
    assert b_fin.interrupted_reason == "barge_in"
    assert _raw_turn(store, b_fin.turn_id)["audio_path"] is None
    assert _raw_turn(store, b_fin.turn_id)["interrupted_reason"] == "barge_in"
    assert _raw_intake(store, "c-cas-2")["state"] == "completed"
    assert store.claim_pending_voice_replies(sid, claimant="worker-2") == []

    # Expired lease on an ALIVE publisher promotes with interrupted_reason='lease_expired'.
    u3 = store.add_turn(sid, "user", "text", "en", "Third")
    e1 = store.reserve_reply_stream(
        sid, u3, committed_text="Stalled task.", language="en", publisher_owner=owner, lease_ttl_s=5.0, now=t0
    )
    assert e1 is not None
    reaped = store.reap_dead_reply_streams(session_id=sid, queue_display=False, now=t0 + 6.0)
    assert len(reaped) == 1
    assert reaped[0].interrupted_reason == "lease_expired"


def test_competing_writer_fencing_and_multiturn_overlap(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    gen = store.transcript_generation()

    u0, tok0, _ = _seed_transcribed_voice_turn(store, sid, "c-ov-0", "Part zero", claimant="worker-1")
    store.accept_voice_intake(sid, "c-ov-1", PCM, 16_000)
    c1_rec = store.claim_pending_voice_intakes(
        sid, claimant="worker-1", allow_behind_claims={"c-ov-0": tok0}
    )
    assert len(c1_rec) == 1
    assert c1_rec[0].claim_token is not None
    tok1 = c1_rec[0].claim_token
    u1_w = store.add_turn_once(
        sid, "user", "voice", "en", "Part one", client_turn_id="c-ov-1", voice_intake_claim=tok1
    )
    u1 = u1_w.turn_id
    # Consolidate c-ov-0 and c-ov-1 under tok1 before release intent.
    assert store.hand_over_voice_intake_claims({"c-ov-0": tok0}, to_claim=tok1) == ("c-ov-0",)

    # Reserve [U0, U1] under one live stream.
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Answering both.",
        language="en",
        client_turn_ids=["c-ov-0", "c-ov-1"],
        claim_token=tok1,
        covered_turn_ids=[u0, u1],
        publisher_owner=owner,
    )
    assert stream is not None
    assert stream.covered_turn_ids == (u0, u1)

    # _behind_own_claims MUST NOT let a later pending intake jump behind a live stream!
    store.accept_voice_intake(sid, "c-ov-2", PCM, 16_000)
    assert (
        store.claim_pending_voice_intakes(
            sid, claimant="worker-1", allow_behind_claims={"c-ov-0": tok1, "c-ov-1": tok1}
        )
        == []
    )

    # Overlapping reservations fail ([U0], [U1], [U0, U1]).
    with pytest.raises(ReplyStreamConflictError):
        store.reserve_reply_stream(sid, u0, committed_text="Conflict 0", language="en")
    with pytest.raises(ReplyStreamConflictError):
        store.reserve_reply_stream(sid, u1, committed_text="Conflict 1", language="en")

    # Direct commit_answer targeting U1 or merging U0 fails.
    u_txt = store.add_turn(sid, "user", "text", "en", "Typed U2")
    with pytest.raises(ReplyStreamConflictError):
        store.commit_answer(sid, u1, "text", "en", "Steal U1")
    with pytest.raises(AnswerMembershipConflict):
        store.commit_answer(sid, u_txt, "text", "en", "Merge U0", covered_turn_ids=[u0])

    # admit_reconnect_answer refuses U0 and U1 while live.
    assert not store.admit_reconnect_answer(sid, u1, uuid.uuid4().hex, hold_seconds=10.0)
    assert not store.admit_reconnect_answer(sid, u0, uuid.uuid4().hex, hold_seconds=10.0)

    # hand_over_voice_intake_claims cannot steal c-ov-0 or c-ov-1 (even to a live claim in same session).
    sid_other = store.create_session()
    _, tok_other, _ = _seed_transcribed_voice_turn(store, sid_other, "c-other", "Other", claimant="worker-2")
    assert store.hand_over_voice_intake_claims({"c-ov-0": tok1, "c-ov-1": tok1}, to_claim=tok_other) == ()
    assert _raw_intake(store, "c-ov-0")["claim_token"] == tok1
    assert _raw_intake(store, "c-ov-1")["claim_token"] == tok1
    with pytest.raises(ValueError, match="to_claim"):
        store.hand_over_voice_intake_claims({"c-other": tok_other}, to_claim=tok1)

    # retry_voice_intake / finish_voice_intake / release_voice_intake_claims leave live stream intakes alone.
    assert not store.retry_voice_intake("c-ov-0", claim_token=tok1)
    assert not store.finish_voice_intake("c-ov-0", "failed", claim_token=tok1)
    assert store.release_voice_intake_claims_with_ids("worker-1") == ()

    # _settle_voice_recovery MUST NOT fail/retire c-ov-0/c-ov-1 while stream is live,
    # even if voice_intake's own claim expired and attempts hit VOICE_RECOVERY_ATTEMPTS.
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE voice_intake SET claim_expires_at = ?, recovery_due = ?, attempts = ? "
            "WHERE client_turn_id IN ('c-ov-0', 'c-ov-1')",
            (time.time() - 60.0, time.time() - 60.0, VOICE_RECOVERY_ATTEMPTS),
        )
    assert store.release_expired_voice_intake_claims() == 0
    assert _raw_intake(store, "c-ov-0")["state"] == "transcribed"
    assert _raw_intake(store, "c-ov-1")["state"] == "transcribed"

    # retire_exhausted_reconnect_answer leaves U1 alone while live.
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE turns SET reconnect_attempt_count = ? WHERE id = ?",
            (VOICE_RECOVERY_ATTEMPTS, u1),
        )
    assert store.retire_exhausted_reconnect_answer(sid, turn_id=u1, expected_generation=gen) is None

    # Reverse overlap: [U_a] live, try [U_a, U_b].
    u_a = store.add_turn(sid_other, "user", "text", "en", "A")
    u_b = store.add_turn(sid_other, "user", "text", "en", "B")
    assert store.reserve_reply_stream(sid_other, u_a, committed_text="Only A", language="en") is not None
    with pytest.raises(ReplyStreamConflictError):
        store.reserve_reply_stream(
            sid_other, u_b, committed_text="A and B", language="en", covered_turn_ids=[u_a, u_b]
        )

    # Stale claim token on reserve raises StaleVoiceIntakeClaimError; out-of-order raises VoiceReplyOutOfOrderError.
    sid3 = store.create_session()
    _, tok_a, _ = _seed_transcribed_voice_turn(store, sid3, "c-ooo-1", "First", claimant="w")
    store.accept_voice_intake(sid3, "c-ooo-2", PCM, 16_000)
    rec_b = store.claim_pending_voice_intakes(sid3, claimant="w", allow_behind_claims={"c-ooo-1": tok_a})
    assert len(rec_b) == 1
    assert rec_b[0].claim_token is not None
    tok_b = rec_b[0].claim_token
    u_b3 = store.add_turn_once(
        sid3, "user", "voice", "en", "Second", client_turn_id="c-ooo-2", voice_intake_claim=tok_b
    ).turn_id
    with pytest.raises(StaleVoiceIntakeClaimError):
        store.reserve_reply_stream(
            sid3, None, committed_text="Bad", language="en", client_turn_ids=["c-ooo-1"], claim_token="w:wrong"
        )
    with pytest.raises(VoiceReplyOutOfOrderError):
        store.reserve_reply_stream(
            sid3, u_b3, committed_text="Ahead", language="en", client_turn_ids=["c-ooo-2"], claim_token=tok_b
        )


def test_live_stream_blocks_u2_http_turn_until_finalized(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    gen = store.transcript_generation()

    # Non-intake live speech turn (intake_owned=False) so unhosted /api/turn would
    # previously have generated a duplicate answer for U1 at text_turn.py:634.
    u1 = store.add_turn(sid, "user", "voice", "en", "Live spoken U1")
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE turns SET reconnect_attempt_count = ? WHERE id = ?",
            (VOICE_RECOVERY_ATTEMPTS, u1),
        )
    stream = store.reserve_reply_stream(
        sid, u1, committed_text="S1.", language="en", publisher_owner=owner
    )
    assert stream is not None

    responder = _SpyResponder("Reply to U2")
    service = _make_text_service(tmp_path, store, responder, hosted=False)

    async def scenario() -> None:
        task = asyncio.create_task(service.turn("Typed U2", "en", session_id=sid))
        await asyncio.sleep(0.25)
        assert not task.done(), "U2 must wait while earlier U1 stream is live"
        assert responder.calls == [], f"responder fired before S1 finalized: {responder.calls}"
        assert _raw_turn(store, u1)["reconnect_failure_turn"] is None

        # Finalize S1 -> "S1. S2."
        fin = store.finalize_reply_stream(
            stream.stream_id,
            publisher_owner=owner,
            lease_epoch=stream.lease_epoch,
            owner_generation=gen,
            final_text="S1. S2.",
            queue_display=False,
        )
        assert fin is not None

        result = await asyncio.wait_for(task, timeout=5.0)
        assert result.reply == "Reply to U2"
        assert responder.calls == [
            (
                "Typed U2",
                [
                    {"role": "user", "content": "Live spoken U1"},
                    {"role": "assistant", "content": "S1. S2."},
                ],
            )
        ]

    asyncio.run(scenario())


def test_direct_answer_waits_for_earlier_live_stream_before_reading_history(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    gen = store.transcript_generation()

    u1 = store.add_turn(sid, "user", "text", "en", "First question")
    stream = store.reserve_reply_stream(
        sid, u1, committed_text="Part 1.", language="en", publisher_owner=owner
    )
    assert stream is not None
    u2 = store.add_turn(sid, "user", "text", "en", "Second question")
    attempt = uuid.uuid4().hex
    assert store.admit_reconnect_answer(sid, u2, attempt, hold_seconds=10.0, oldest_first=False)

    responder = _SpyResponder("Second answer")
    service = _make_text_service(tmp_path, store, responder, hosted=False)

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(
            service._answer(  # pyright: ignore[reportPrivateUsage]
                sid, u2, "Second question", "en", gen, attempt, loop.time() + 5.0, track_display=False
            )
        )
        await asyncio.sleep(0.2)
        assert responder.calls == []
        fin = store.finalize_reply_stream(
            stream.stream_id,
            publisher_owner=owner,
            lease_epoch=stream.lease_epoch,
            owner_generation=gen,
            final_text="Part 1. Part 2.",
            queue_display=False,
        )
        assert fin is not None
        answer, _ = await asyncio.wait_for(task, timeout=5.0)
        assert answer.text == "Second answer"
        assert responder.calls == [
            (
                "Second question",
                [
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "Part 1. Part 2."},
                ],
            )
        ]

    asyncio.run(scenario())


def test_durable_assistant_commit_outbox_survives_crash_and_replays_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u1 = store.add_turn(sid, "user", "text", "en", "Check in")
    store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Committed prefix.",
        language="en",
        publisher_owner=uuid.uuid4().hex,
    )

    # Simulate crash immediately after SQLite commit, before hook delivery.
    promoted = store.reap_dead_reply_streams(session_id=sid, queue_display=False, deliver_commits=False)
    assert len(promoted) == 1
    assert store.reap_dead_reply_streams(session_id=sid, queue_display=False, deliver_commits=False) == []
    store.invalidate_connections()

    # Reopen in a simulated fresh worker.
    reopened = MemoryStore(tmp_path)
    pending = reopened.pending_assistant_commits(session_id=sid)
    assert len(pending) == 1
    event = pending[0]
    assert event.turn_id == promoted[0].turn_id
    assert event.safety_action is False
    assert event.interrupted_reason == "publisher_lost"
    assert event.attempts == 0
    assert event.delivered_at is None

    # Hook failure keeps the event pending and increments attempts without storing message text.
    received: list[AssistantTurnCommit] = []
    should_fail = True

    def _hook(commit: AssistantTurnCommit) -> None:
        if should_fail:
            raise RuntimeError("transient sink failure")
        received.append(commit)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_hook),))
    assert reopened.drain_assistant_commit_outbox(session_id=sid) == 0
    still_pending = reopened.pending_assistant_commits(session_id=sid)
    assert len(still_pending) == 1
    assert still_pending[0].attempts == 1
    assert still_pending[0].last_error == "RuntimeError"
    assert still_pending[0].delivered_at is None

    # Next drain delivers once and subsequent drains are no-ops.
    should_fail = False
    assert reopened.drain_assistant_commit_outbox(session_id=sid) == 1
    assert reopened.pending_assistant_commits(session_id=sid) == []
    assert reopened.drain_assistant_commit_outbox(session_id=sid) == 0
    assert len(received) == 1
    assert received[0].turn_id == promoted[0].turn_id
    assert received[0].safety_action is False


@pytest.mark.parametrize(
    "entrypoint",
    [
        "voice_recovery",
        "answer_user_turn",
        "admit_reconnect_answer",
        "oldest_blocking_user_turn",
        "owed_reconnect_reply",
        "claim_recognized_voice_intakes",
    ],
)
def test_reap_wired_across_all_six_entrypoints(tmp_path: Path, entrypoint: str) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-ep-1", "Question 1")
    store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Saved S1.",
        language="en",
        client_turn_ids=["c-ep-1"],
        claim_token=tok1,
        publisher_owner=uuid.uuid4().hex,
    )
    u2 = store.add_turn(sid, "user", "text", "en", "Question 2")

    if entrypoint == "voice_recovery":
        assert store.release_expired_voice_intake_claims() >= 1
    elif entrypoint == "answer_user_turn":
        lost = store.commit_answer(sid, u1, "text", "en", "Competing reply", reap_queue_display=False)
        assert lost.verdict == "lost"
        assert lost.text == "Saved S1."
    elif entrypoint == "admit_reconnect_answer":
        assert store.admit_reconnect_answer(
            sid, u2, uuid.uuid4().hex, hold_seconds=10.0, oldest_first=True, reap_queue_display=False
        )
        assert _count_rows(store, "answer_display_outbox") == 0
    elif entrypoint == "oldest_blocking_user_turn":
        assert store.oldest_blocking_user_turn(sid, before_turn_id=u2, reap_queue_display=False) is None
        assert _count_rows(store, "answer_display_outbox") == 0
    elif entrypoint == "owed_reconnect_reply":
        assert store.owed_reconnect_reply(sid, turn_id=u1, reap_queue_display=False) is None
        assert _count_rows(store, "answer_display_outbox") == 0
    elif entrypoint == "claim_recognized_voice_intakes":
        store.accept_voice_intake(sid, "c-ep-2", PCM, 16_000)
        # Reaping U1 completes c-ep-1 without claiming it again, unblocking c-ep-2.
        assert store.claim_recognized_voice_intakes(sid, claimant="worker-2") == []
        assert _count_rows(store, "answer_display_outbox") == 1
        assert [r.client_turn_id for r in store.claim_pending_voice_intakes(sid, claimant="worker-2")] == ["c-ep-2"]

    assert store.active_reply_streams(sid) == []
    a1 = store.reconnect_answer(sid, u1)
    assert a1 is not None
    assert a1.text == "Saved S1."
    assert not a1.has_audio
    assert _raw_turn(store, a1.turn_id)["interrupted_reason"] == "publisher_lost"
    assert _raw_intake(store, "c-ep-1")["state"] == "completed"


def test_data_sovereignty_export_restore_and_cleanup(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, ownership: object
) -> None:
    # Keep source and legacy roots outside tmp_path so DataOperations(tmp_path)
    # root publication does not swap their directory inodes underneath open handles.
    src_root = tmp_path_factory.mktemp("src")
    data = DataSovereignty(src_root)
    sid1 = data.store.create_session()
    sid2 = data.store.create_session()
    u1 = data.store.add_turn(sid1, "user", "text", "en", "First")
    data.store.reserve_reply_stream(
        sid1, u1, committed_text="Truncated.", language="en", publisher_owner=uuid.uuid4().hex
    )
    promoted = data.store.reap_dead_reply_streams(session_id=sid1, queue_display=False, deliver_commits=False)
    assert len(promoted) == 1
    a1_id = promoted[0].turn_id

    u2 = data.store.add_turn(sid1, "user", "text", "en", "Second")
    data.store.commit_answer(sid1, u2, "text", "en", "Complete.")

    # Leave an active stream and a second session's stream/outbox during export.
    u3 = data.store.add_turn(sid2, "user", "text", "en", "Other session")
    data.store.reserve_reply_stream(sid2, u3, committed_text="Live ephemeral.", language="en")

    snapshot = json.loads(data.export_json())
    assert "active_reply_streams" not in snapshot["tables"]
    assert "assistant_commit_outbox" not in snapshot["tables"]
    exported_a1 = next(row for row in snapshot["tables"]["turns"] if row["id"] == a1_id)
    assert exported_a1["interrupted_reason"] == "publisher_lost"

    # Target with pre-existing ephemeral rows: validate_snapshot preserves, restore clears.
    # Reuse tmp_path directly so the `ownership` fixture lock matches the enrolled root.
    dst = DataSovereignty(tmp_path)
    stale_sid = dst.store.create_session()
    stale_u = dst.store.add_turn(stale_sid, "user", "text", "en", "Stale")
    dst.store.reserve_reply_stream(stale_sid, stale_u, committed_text="Stale live.", language="en")
    stale_u2 = dst.store.add_turn(stale_sid, "user", "text", "en", "Stale 2")
    dst.store.reserve_reply_stream(
        stale_sid, stale_u2, committed_text="Stale dead.", language="en", publisher_owner=uuid.uuid4().hex
    )
    dst.store.reap_dead_reply_streams(session_id=stale_sid, queue_display=False, deliver_commits=False)
    assert _count_rows(dst.store, "active_reply_streams") == 1
    assert _count_rows(dst.store, "assistant_commit_outbox") == 1

    dst.validate_snapshot(snapshot, verify_constraints=True)
    assert _count_rows(dst.store, "active_reply_streams") == 1
    assert _count_rows(dst.store, "assistant_commit_outbox") == 1

    dst.restore_snapshot(snapshot)
    assert _count_rows(dst.store, "active_reply_streams") == 0
    assert _count_rows(dst.store, "assistant_commit_outbox") == 0
    assert _raw_turn(dst.store, a1_id)["interrupted_reason"] == "publisher_lost"
    assert _raw_turn(dst.store, u1)["interrupted_reason"] is None

    dst.store.invalidate_connections()
    dst.model.invalidate_connections()
    state = operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)  # type: ignore[arg-type]
    assert state.phase == "BOOT"

    # Legacy snapshot without `interrupted_reason` restores cleanly with NULL.
    legacy = json.loads(json.dumps(snapshot))
    for row in legacy["tables"]["turns"]:
        row.pop("interrupted_reason", None)
    legacy_root = tmp_path_factory.mktemp("legacy_dst")
    legacy_dst = DataSovereignty(legacy_root)
    legacy_dst.restore_snapshot(legacy)
    assert _raw_turn(legacy_dst.store, a1_id)["interrupted_reason"] is None

    # delete_session cascades sid1's outbox and live streams only; owner_wipe wipes everything.
    u4 = data.store.add_turn(sid1, "user", "text", "en", "Live on sid1")
    data.store.reserve_reply_stream(sid1, u4, committed_text="Sid1 live.", language="en")
    assert _count_rows(data.store, "active_reply_streams", "session_id = ?", (sid1,)) == 1
    assert data.store.delete_session(sid1)
    assert _count_rows(data.store, "assistant_commit_outbox", "session_id = ?", (sid1,)) == 0
    assert _count_rows(data.store, "active_reply_streams", "session_id = ?", (sid1,)) == 0
    assert _count_rows(data.store, "active_reply_streams", "session_id = ?", (sid2,)) == 1

    data.delete_all()
    assert _count_rows(data.store, "active_reply_streams") == 0
    assert _count_rows(data.store, "assistant_commit_outbox") == 0


def test_hosted_http_turn_queues_display_and_same_turn_waits_for_live_stream(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    owner = publisher_identity(tmp_path)

    # 1. Hosted /api/turn(U2) reaping a dead stream queues display for A1 (A2 waits/defers behind A1).
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-host-1", "Spoken U1")
    store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Dead prefix.",
        language="en",
        client_turn_ids=["c-host-1"],
        claim_token=tok1,
        publisher_owner=uuid.uuid4().hex,
    )
    _, u2_w, _, _ = store.accept_http_turn(
        sid, "Typed U2", "en", submission_id="host-u2", expected_generation=gen
    )
    assert store.admit_reconnect_answer(
        sid, u2_w.turn_id, uuid.uuid4().hex, hold_seconds=5.0, oldest_first=True, reap_queue_display=True
    )
    a1 = store.reconnect_answer(sid, u1)
    assert a1 is not None
    assert _count_rows(store, "answer_display_outbox", "answer_id = ? AND state = 'pending'", (a1.turn_id,)) == 1

    # 2. Same-turn HTTP poll waits cleanly while a live stream owns U3 (no spurious 409).
    sid2 = store.create_session()
    _, u3_w, _, _ = store.accept_http_turn(
        sid2, "Same turn", "en", submission_id="same-u3", expected_generation=gen
    )
    live = store.reserve_reply_stream(
        sid2, u3_w.turn_id, committed_text="First part.", language="en", publisher_owner=owner
    )
    assert live is not None
    assert store.owed_reconnect_reply(sid2, turn_id=u3_w.turn_id, reap_queue_display=False) == u3_w.turn_id

    responder = _SpyResponder("Should not run")
    service = _make_text_service(tmp_path, store, responder, hosted=False)

    async def scenario() -> None:
        task = asyncio.create_task(
            service.turn("Same turn", "en", session_id=sid2, submission_id="same-u3")
        )
        await asyncio.sleep(0.15)
        assert not task.done()
        assert responder.calls == []
        fin = store.finalize_reply_stream(
            live.stream_id,
            publisher_owner=owner,
            lease_epoch=live.lease_epoch,
            owner_generation=gen,
            final_text="First part. Complete.",
            queue_display=False,
        )
        assert fin is not None
        res = await asyncio.wait_for(task, timeout=5.0)
        assert res.answer_id == fin.turn_id
        assert res.reply == "First part. Complete."
        assert responder.calls == []

    asyncio.run(scenario())


def test_commit_voice_reply_conflicts_while_live_and_loses_after_death(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-cvr-1", "Voice 1")
    proc, dead_owner = _spawn_live_publisher(tmp_path)
    try:
        stream = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="Streamed voice S1.",
            language="en",
            client_turn_ids=["c-cvr-1"],
            claim_token=tok1,
            publisher_owner=dead_owner,
        )
        assert stream is not None
        with pytest.raises(ReplyStreamConflictError):
            store.commit_voice_reply(sid, ["c-cvr-1"], {"c-cvr-1": tok1}, "voice", "en", "Overwrite")
        _kill_publisher(proc)
    finally:
        _kill_publisher(proc)

    lost = store.commit_voice_reply(
        sid, ["c-cvr-1"], {"c-cvr-1": tok1}, "voice", "en", "Late reply", reap_queue_display=False
    )
    assert lost.verdict == "lost"
    assert lost.text == "Streamed voice S1."
    assert not lost.has_audio


def test_hosted_sigkill_promotion_is_immediately_recoverable_without_manual_owner(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-sig-1", "Spoken U1")

    proc, dead_owner = _spawn_live_publisher(tmp_path)
    try:
        stream = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="Spoken prefix A1.",
            language="en",
            client_turn_ids=["c-sig-1"],
            claim_token=tok1,
            publisher_owner=dead_owner,
        )
        assert stream is not None
        assert stream.presentation_seq == 2
        _kill_publisher(proc)
    finally:
        _kill_publisher(proc)

    promoted = store.reap_dead_reply_streams(session_id=sid, queue_display=True)
    assert len(promoted) == 1
    a1_id = promoted[0].turn_id

    u2 = store.add_turn(sid, "user", "text", "en", "Typed U2")
    with track_display_delivery(True):
        a2_id = store.commit_answer(sid, u2, "text", "en", "Reply A2").turn_id

    tok_a2 = uuid.uuid4().hex
    assert store.reserve_answer_display(sid, a2_id, tok_a2, gen) == "wait"

    # Real hosted recovery path: no manual UPDATE on answer_display_outbox.
    recoverable = store.recoverable_answer_display(sid, gen, before=a2_id)
    assert recoverable is not None
    assert recoverable.turn_id == a1_id

    tok_a1 = uuid.uuid4().hex
    assert store.reserve_answer_display(sid, a1_id, tok_a1, gen) == "reserved"
    assert store.acknowledge_answer_display(sid, a1_id, tok_a1, gen)
    assert store.reserve_answer_display(sid, a2_id, tok_a2, gen) == "reserved"


def test_u2_admitted_behind_untranscribed_u1_sees_s1_reserved_before_history_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    owner = publisher_identity(tmp_path)

    # U1 is an earlier voice intake still being transcribed when U2 is admitted.
    store.accept_voice_intake(sid, "c-late-s1", PCM, 16_000)
    claimed = store.claim_voice_intake("c-late-s1", claimant="voice-worker")
    assert claimed is not None
    assert claimed.claim_token is not None
    tok1 = claimed.claim_token
    _, u2_w, _, _ = store.accept_http_turn(
        sid, "Did you catch that?", "en", submission_id="late-u2", expected_generation=gen
    )
    attempt = uuid.uuid4().hex
    assert store.admit_reconnect_answer(
        sid,
        u2_w.turn_id,
        attempt,
        hold_seconds=10.0,
        oldest_first=True,
        allow_earlier_pending_voice=True,
    )

    # Between admission/gate and the history read, U1 finishes transcribing and reserves live S1.
    orig_hist = store.resolved_http_history_with_pending_voice
    injected = False

    def _inject_s1_then_read(
        session_id: str, before_turn_id: int, *args: object, **kwargs: object
    ) -> tuple[list[dict[str, object]], bool]:
        nonlocal injected
        if not injected:
            injected = True
            u1_w = store.add_turn_once(
                sid, "user", "voice", "en", "Earlier spoken U1",
                client_turn_id="c-late-s1", voice_intake_claim=tok1,
            )
            reserved = store.reserve_reply_stream(
                sid,
                u1_w.turn_id,
                committed_text="Live prefix S1.",
                language="en",
                client_turn_ids=["c-late-s1"],
                claim_token=tok1,
                publisher_owner=owner,
            )
            assert reserved is not None
        return orig_hist(session_id, before_turn_id, *args, **kwargs)  # type: ignore[arg-type,return-value]

    monkeypatch.setattr(store, "resolved_http_history_with_pending_voice", _inject_s1_then_read)
    responder = _SpyResponder("Reply to U2")
    service = _make_text_service(tmp_path, store, responder, hosted=False)

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        answer, _ = await asyncio.wait_for(
            service._answer(  # pyright: ignore[reportPrivateUsage]
                sid, u2_w.turn_id, "Did you catch that?", "en", gen, attempt,
                loop.time() + 5.0, allow_pending_voice=True, track_display=False,
            ),
            timeout=5.0,
        )
        assert answer.text == "Reply to U2"

    asyncio.run(scenario())
    assert injected
    assert responder.calls == [
        (
            "Did you catch that?",
            [
                {"role": "user", "content": "Earlier spoken U1"},
                {"role": "assistant", "content": "Live prefix S1."},
            ],
        )
    ]


def test_u2_answers_with_live_s1_projected_without_timing_out_into_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-live-s1", "First spoken U1")
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Already on air S1.",
        language="en",
        client_turn_ids=["c-live-s1"],
        claim_token=tok1,
        publisher_owner=owner,
        lease_ttl_s=30.0,
    )
    assert stream is not None

    # Tight admission observation window: S1 stays live the entire time.
    monkeypatch.setattr(text_turn_mod, "recognized_reply_observation_s", lambda: 0.4)
    responder = _SpyResponder("Reply to U2 while S1 live")
    service = _make_text_service(tmp_path, store, responder, hosted=False)
    result = asyncio.run(
        asyncio.wait_for(service.turn("Follow up U2", "en", session_id=sid), timeout=3.0)
    )
    assert result.reply == "Reply to U2 while S1 live"
    assert not result.deferred
    assert responder.calls == [
        (
            "Follow up U2",
            [
                {"role": "user", "content": "First spoken U1"},
                {"role": "assistant", "content": "Already on air S1."},
            ],
        )
    ]
    # S1 itself remains untouched in active_reply_streams (turns still append-only).
    assert store.get_reply_stream(stream.stream_id) is not None
    assert _raw_turn(store, result.answer_id)["presentation_seq"] > stream.presentation_seq


def test_unhosted_history_read_does_not_queue_display_when_publisher_dies_mid_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-unh-1", "Spoken U1")
    proc, owner = _spawn_live_publisher(tmp_path)
    try:
        stream = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="Died between reaps.",
            language="en",
            client_turn_ids=["c-unh-1"],
            claim_token=tok1,
            publisher_owner=owner,
        )
        assert stream is not None
        u2 = store.add_turn(sid, "user", "text", "en", "Typed U2")

        orig_reap = store.reap_dead_reply_streams

        def _kill_after_first_reap(*args: object, **kwargs: object) -> list[Any]:
            res = orig_reap(*args, **kwargs)
            _kill_publisher(proc)
            return res

        monkeypatch.setattr(store, "reap_dead_reply_streams", _kill_after_first_reap)
        orig_hist = store.resolved_http_history_with_pending_voice

        def _kill_before_hist(*args: object, **kwargs: object) -> tuple[list[dict[str, object]], bool]:
            _kill_publisher(proc)
            return orig_hist(*args, **kwargs)  # type: ignore[arg-type,return-value]

        monkeypatch.setattr(store, "resolved_http_history_with_pending_voice", _kill_before_hist)
        service = _make_text_service(tmp_path, store, _SpyResponder(), hosted=False)
        history, _ = service._history_with_pending_voice(  # pyright: ignore[reportPrivateUsage]
            sid, before_turn_id=u2, reap_queue_display=False
        )
    finally:
        _kill_publisher(proc)

    a1 = store.reconnect_answer(sid, u1)
    assert a1 is not None
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (a1.turn_id,)) == 0
    assert history == [
        {"role": "user", "content": "Spoken U1"},
        {"role": "assistant", "content": "Died between reaps."},
    ]


def test_reconnect_cleanup_and_shared_failure_charge_fenced_against_active_stream(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()

    # 1. release_reconnect_answer on the last attempt after S1 is reserved must not
    # write a failure note or poison takeover.
    u1 = store.add_turn(sid, "user", "text", "en", "Question 1")
    attempt_tok = uuid.uuid4().hex
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE turns SET reconnect_attempt_count = ? WHERE id = ?",
            (VOICE_RECOVERY_ATTEMPTS - 1, u1),
        )
    assert store.admit_reconnect_answer(sid, u1, attempt_tok, hold_seconds=10.0)
    proc1, owner1 = _spawn_live_publisher(tmp_path)
    try:
        s1 = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="Released S1.",
            language="en",
            reconnect_token=attempt_tok,
            publisher_owner=owner1,
        )
        assert s1 is not None
        assert (
            store.release_reconnect_answer(sid, u1, attempt_tok, language="en", never_dispatched=False)
            is None
        )
        row_u1 = _raw_turn(store, u1)
        assert row_u1["reconnect_failure_turn"] is None
        assert row_u1["reconnect_attempt_token"] == attempt_tok
        _kill_publisher(proc1)
    finally:
        _kill_publisher(proc1)

    promoted1 = store.takeover_reply_stream(
        s1.stream_id,
        publisher_owner=owner1,
        lease_epoch=s1.lease_epoch,
        owner_generation=gen,
        queue_display=False,
    )
    assert promoted1 is not None
    assert promoted1.text == "Released S1."
    assert _raw_turn(store, u1)["reconnect_failure_turn"] is None

    # 2. charge_failed_shared_member on a turn owned by an active stream must not
    # increment attempts or record a failure note; and if dead, reaps first.
    u2 = store.add_turn(sid, "user", "text", "en", "Question 2")
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE turns SET reconnect_attempt_count = ? WHERE id = ?",
            (VOICE_RECOVERY_ATTEMPTS - 1, u2),
        )
    proc2, owner2 = _spawn_live_publisher(tmp_path)
    try:
        s2 = store.reserve_reply_stream(
            sid, u2, committed_text="Released S2.", language="en", publisher_owner=owner2
        )
        assert s2 is not None
        assert store.charge_failed_shared_member(sid, u2, language="en") is None
        row_u2 = _raw_turn(store, u2)
        assert row_u2["reconnect_attempt_count"] == VOICE_RECOVERY_ATTEMPTS - 1
        assert row_u2["reconnect_failure_turn"] is None
        _kill_publisher(proc2)
    finally:
        _kill_publisher(proc2)

    # Dead publisher: charge_failed_shared_member reaps S2 first and writes no failure note.
    assert store.charge_failed_shared_member(sid, u2, language="en") is None
    assert store.get_reply_stream(s2.stream_id) is None
    assert _raw_turn(store, u2)["reconnect_failure_turn"] is None
    ans2 = store.reconnect_answer(sid, u2)
    assert ans2 is not None
    assert ans2.text == "Released S2."


def test_normal_finalize_succeeds_words_only_after_intake_claim_expires(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-exp-1", "Voice question")

    t0 = 20_000.0
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="First clause.",
        language="en",
        modality="voice",
        client_turn_ids=["c-exp-1"],
        claim_token=tok1,
        publisher_owner=owner,
        lease_ttl_s=15.0,
        now=t0,
    )
    assert stream is not None

    # Expire the underlying voice_intake claim while the stream lease remains current.
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE voice_intake SET claim_expires_at = ?, recovery_due = ? WHERE client_turn_id = ?",
            (t0 - 10.0, t0 - 10.0, "c-exp-1"),
        )

    fin = store.finalize_reply_stream(
        stream.stream_id,
        publisher_owner=owner,
        lease_epoch=stream.lease_epoch,
        owner_generation=gen,
        final_text="First clause. Complete answer.",
        queue_display=False,
        now=t0 + 2.0,
    )
    assert fin is not None
    assert fin.modality == "voice"
    assert fin.text == "First clause. Complete answer."
    assert fin.interrupted_reason is None
    assert store.get_reply_stream(stream.stream_id) is None
    row = _raw_turn(store, fin.turn_id)
    assert row["audio_path"] is None
    assert row["modality"] == "voice"
    intake = _raw_intake(store, "c-exp-1")
    assert intake["state"] == "completed"
    assert intake["assistant_turn_id"] == fin.turn_id
    assert intake["claim_token"] is None
    assert store.claim_pending_voice_replies(sid, claimant="worker-2") == []


def test_crash_promotion_settles_covered_secondary_voice_intake(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u_voice, _, _ = _seed_transcribed_voice_turn(store, sid, "c-sec-1", "Spoken earlier")
    u_text = store.add_turn(sid, "user", "text", "en", "Typed primary")
    dead_owner = uuid.uuid4().hex

    # Reserve text primary covering the voice turn without listing c-sec-1 in client_turn_ids.
    stream = store.reserve_reply_stream(
        sid,
        u_text,
        committed_text="Answering both turns.",
        language="en",
        modality="text",
        covered_turn_ids=[u_voice],
        publisher_owner=dead_owner,
    )
    assert stream is not None

    promoted = store.reap_dead_reply_streams(session_id=sid, queue_display=False)
    assert len(promoted) == 1
    a_id = promoted[0].turn_id

    intake = _raw_intake(store, "c-sec-1")
    assert intake["state"] == "completed"
    assert intake["assistant_turn_id"] == a_id
    assert intake["claim_token"] is None
    assert _raw_turn(store, u_voice)["covered_by_reply"] == a_id

    # Voice queue is unblocked for a subsequent intake.
    store.accept_voice_intake(sid, "c-sec-2", PCM, 16_000)
    assert [r.client_turn_id for r in store.claim_pending_voice_intakes(sid, claimant="worker-2")] == [
        "c-sec-2"
    ]


def test_assistant_commit_outbox_drains_over_100_and_retries_on_traffic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    dead_owner = uuid.uuid4().hex

    # 1. Enqueue 125 pending outbox rows (exceeding single batch of 100) directly via turns/outbox.
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        for idx in range(125):
            row = conn.execute(
                "INSERT INTO turns (session_id, ts, role, modality, language, text, presentation_seq) "
                "VALUES (?, '2026-12-17T00:00:00+00:00', 'assistant', 'text', 'en', ?, ?) RETURNING id",
                (sid, f"Reply {idx}", idx + 1),
            ).fetchone()
            assert row is not None
            conn.execute(
                "INSERT INTO assistant_commit_outbox "
                "(account_id, owner_generation, session_id, turn_id, safety_action, created_at) "
                "VALUES ('default', ?, ?, ?, 0, ?)",
                (gen, sid, int(row[0]), f"2026-12-17T00:00:{idx:06d}+00:00"),
            )

    delivered_ids: list[int] = []
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(on_assistant_turn_committed=lambda c: delivered_ids.append(c.turn_id)),),
    )
    assert store.drain_assistant_commit_outbox() == 125
    assert len(delivered_ids) == 125
    assert store.pending_assistant_commits() == []

    # 2. Transient hook failure during reap retries on normal traffic (no reboot/recover_voice_intakes).
    u1 = store.add_turn(sid, "user", "text", "en", "Trigger transient")
    store.reserve_reply_stream(
        sid, u1, committed_text="Prefix.", language="en", publisher_owner=dead_owner
    )
    fail_now = True
    retried: list[int] = []

    def _flaky_hook(commit: AssistantTurnCommit) -> None:
        if fail_now:
            raise RuntimeError("temporary outage")
        retried.append(commit.turn_id)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_flaky_hook),))
    promoted = store.reap_dead_reply_streams(session_id=sid, queue_display=False)
    assert len(promoted) == 1
    assert retried == []
    assert len(store.pending_assistant_commits(session_id=sid)) == 1

    # Next drain while still failing must attempt the row once (no infinite loop).
    assert store.drain_assistant_commit_outbox(session_id=sid) == 0
    assert store.pending_assistant_commits(session_id=sid)[0].attempts == 2

    # Once the hook recovers, normal claim traffic drains the pending event.
    fail_now = False
    store.claim_recognized_voice_intakes(sid, claimant="worker-2")
    assert retried == [promoted[0].turn_id]
    assert store.pending_assistant_commits(session_id=sid) == []


def test_safety_action_stream_reservation_is_rejected(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u1 = store.add_turn(sid, "user", "text", "en", "Need help")
    with pytest.raises(ValueError, match="safety-action"):
        store.reserve_reply_stream(
            sid, u1, committed_text="Crisis reply.", language="en", safety_action=True
        )
    assert store.active_reply_streams(sid) == []

    # DB CHECK constraint also blocks safety_action = 1 directly.
    with closing(sqlite3.connect(store.db_path)) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO active_reply_streams (
                    stream_id, session_id, answers_turn_id, covered_turn_ids_json,
                    client_turn_ids_json, voice_reply_id, claim_token, presentation_seq,
                    language, committed_text, safety_action, publisher_owner,
                    owner_generation, lease_epoch, started_at, lease_expires_at
                ) VALUES (?, ?, ?, ?, '[]', NULL, NULL, 99, 'en', 'raw', 1, ?, ?, 1, 1.0, 9999999999.0)
                """,
                (uuid.uuid4().hex, sid, u1, json.dumps([u1]), publisher_identity(tmp_path), store.transcript_generation()),
            )


def test_mixed_null_display_sequences_are_cycle_free(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()

    # Create three pending answers with (id, presentation_seq) = (1, 100), (2, NULL), (3, 10).
    ids: list[int] = []
    for pseq in (100, None, 10):
        with closing(sqlite3.connect(store.db_path)) as conn, conn:
            row = conn.execute(
                "INSERT INTO turns (session_id, ts, role, modality, language, text, presentation_seq) "
                "VALUES (?, '2026-12-17T00:00:00+00:00', 'assistant', 'text', 'en', 'msg', ?) RETURNING id",
                (sid, pseq),
            ).fetchone()
            assert row is not None
            aid = int(row[0])
            conn.execute(
                "INSERT INTO answer_display_outbox (answer_id, session_id, deadline) VALUES (?, ?, ?)",
                (aid, sid, time.time() + 300.0),
            )
            ids.append(aid)
    a_100, a_null, a_10 = ids

    # Strict total order (presentation_seq IS NULL, presentation_seq, answer_id):
    # a_10 (0, 10, id3) < a_100 (0, 100, id1) < a_null (1, NULL, id2).
    assert store.reserve_answer_display(sid, a_100, uuid.uuid4().hex, gen) == "wait"
    assert store.reserve_answer_display(sid, a_null, uuid.uuid4().hex, gen) == "wait"
    tok_10 = uuid.uuid4().hex
    assert store.reserve_answer_display(sid, a_10, tok_10, gen) == "reserved"
    assert store.acknowledge_answer_display(sid, a_10, tok_10, gen)

    assert store.reserve_answer_display(sid, a_null, uuid.uuid4().hex, gen) == "wait"
    tok_100 = uuid.uuid4().hex
    assert store.reserve_answer_display(sid, a_100, tok_100, gen) == "reserved"
    assert store.acknowledge_answer_display(sid, a_100, tok_100, gen)

    tok_null = uuid.uuid4().hex
    assert store.reserve_answer_display(sid, a_null, tok_null, gen) == "reserved"
    assert store.acknowledge_answer_display(sid, a_null, tok_null, gen)


def test_deleting_secondary_covered_turn_does_not_strand_stream(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    u_sec = store.add_turn(sid, "user", "text", "en", "Secondary turn")
    u_pri = store.add_turn(sid, "user", "text", "en", "Primary turn")
    dead_owner = uuid.uuid4().hex

    stream = store.reserve_reply_stream(
        sid,
        u_pri,
        committed_text="Covers both.",
        language="en",
        modality="text",
        covered_turn_ids=[u_sec, u_pri],
        publisher_owner=dead_owner,
    )
    assert stream is not None

    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("DELETE FROM turns WHERE id = ?", (u_sec,))

    promoted = store.reap_dead_reply_streams(session_id=sid, queue_display=False)
    assert len(promoted) == 1
    assert promoted[0].answers_turn_id == u_pri
    assert promoted[0].covered_turn_ids == (u_pri,)
    assert store.active_reply_streams(sid) == []
    ans = store.reconnect_answer(sid, u_pri)
    assert ans is not None
    assert ans.text == "Covers both."


def test_normal_finalize_rejects_dead_publisher_before_expiry(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    u1 = store.add_turn(sid, "user", "text", "en", "Hello")

    proc, dead_owner = _spawn_live_publisher(tmp_path)
    t0 = 30_000.0
    try:
        stream = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="Partial.",
            language="en",
            publisher_owner=dead_owner,
            lease_ttl_s=60.0,
            now=t0,
        )
        assert stream is not None
        _kill_publisher(proc)
    finally:
        _kill_publisher(proc)

    # Lease is not expired (t0 + 1 < t0 + 60), yet publisher is dead -> normal finalize rejected.
    assert (
        store.finalize_reply_stream(
            stream.stream_id,
            publisher_owner=dead_owner,
            lease_epoch=stream.lease_epoch,
            owner_generation=gen,
            final_text="Should not finalize as uninterrupted.",
            queue_display=False,
            now=t0 + 1.0,
        )
        is None
    )
    assert store.get_reply_stream(stream.stream_id) is not None
    # Takeover still promotes cleanly as interrupted.
    promoted = store.takeover_reply_stream(
        stream.stream_id,
        publisher_owner=dead_owner,
        lease_epoch=stream.lease_epoch,
        owner_generation=gen,
        queue_display=False,
        now=t0 + 1.0,
    )
    assert promoted is not None
    assert promoted.interrupted_reason == "publisher_lost"


def test_outbox_delivery_prevents_reentrancy_and_skips_read_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()

    # 1. Same-thread recursion from reap_dead_reply_streams -> hook -> reap/drain.
    u1 = store.add_turn(sid, "user", "text", "en", "Recurse on reap")
    store.reserve_reply_stream(
        sid, u1, committed_text="Reaped once.", language="en", publisher_owner=uuid.uuid4().hex
    )
    seen_reap: list[int] = []

    def _reentrant_reap_hook(commit: AssistantTurnCommit) -> None:
        seen_reap.append(commit.turn_id)
        if len(seen_reap) <= 3:
            store.reap_dead_reply_streams(session_id=sid, queue_display=False)
            assert store.drain_assistant_commit_outbox(session_id=sid) == 0

    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_reentrant_reap_hook),)
    )
    promoted1 = store.reap_dead_reply_streams(session_id=sid, queue_display=False)
    assert len(promoted1) == 1
    assert seen_reap == [promoted1[0].turn_id]
    assert store.pending_assistant_commits(session_id=sid) == []

    # 2. Same-thread recursion from drain_assistant_commit_outbox -> hook -> reap/drain.
    u2 = store.add_turn(sid, "user", "text", "en", "Recurse on drain")
    store.reserve_reply_stream(
        sid, u2, committed_text="Drained once.", language="en", publisher_owner=uuid.uuid4().hex
    )
    promoted2 = store.reap_dead_reply_streams(session_id=sid, queue_display=False, deliver_commits=False)
    assert len(promoted2) == 1
    seen_drain: list[int] = []

    def _reentrant_drain_hook(commit: AssistantTurnCommit) -> None:
        seen_drain.append(commit.turn_id)
        if len(seen_drain) <= 3:
            store.reap_dead_reply_streams(session_id=sid, queue_display=False)
            assert store.drain_assistant_commit_outbox(session_id=sid) == 0

    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_reentrant_drain_hook),)
    )
    assert store.drain_assistant_commit_outbox(session_id=sid) == 1
    assert seen_drain == [promoted2[0].turn_id]
    assert store.pending_assistant_commits(session_id=sid) == []

    # 3. Concurrent in-process thread cannot deliver the same still-pending event twice.
    u3 = store.add_turn(sid, "user", "text", "en", "Concurrent drain")
    store.reserve_reply_stream(
        sid, u3, committed_text="Concurrent once.", language="en", publisher_owner=uuid.uuid4().hex
    )
    promoted3 = store.reap_dead_reply_streams(session_id=sid, queue_display=False, deliver_commits=False)
    assert len(promoted3) == 1
    entered = threading.Event()
    release = threading.Event()
    seen_concurrent: list[int] = []

    def _blocking_hook(commit: AssistantTurnCommit) -> None:
        seen_concurrent.append(commit.turn_id)
        entered.set()
        release.wait(timeout=5.0)

    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_blocking_hook),)
    )
    t1_result: list[int] = []
    t1 = threading.Thread(
        target=lambda: t1_result.append(store.drain_assistant_commit_outbox(session_id=sid))
    )
    t1.start()
    try:
        assert entered.wait(timeout=5.0)
        assert store.drain_assistant_commit_outbox(session_id=sid) == 0
        assert store.reap_dead_reply_streams(session_id=sid, queue_display=False) == []
    finally:
        release.set()
        t1.join(timeout=5.0)
    assert t1_result == [1]
    assert seen_concurrent == [promoted3[0].turn_id]

    # 3b. Concurrent thread draining while reap_dead_reply_streams dispatches a promoted event.
    u3b = store.add_turn(sid, "user", "text", "en", "Concurrent reap dispatch")
    store.reserve_reply_stream(
        sid, u3b, committed_text="Dispatched once.", language="en", publisher_owner=uuid.uuid4().hex
    )
    entered_b = threading.Event()
    release_b = threading.Event()
    seen_concurrent_b: list[int] = []

    def _blocking_hook_b(commit: AssistantTurnCommit) -> None:
        seen_concurrent_b.append(commit.turn_id)
        entered_b.set()
        release_b.wait(timeout=5.0)

    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_blocking_hook_b),)
    )
    t2_reaped: list[int] = []
    t2 = threading.Thread(
        target=lambda: t2_reaped.extend(
            item.turn_id for item in store.reap_dead_reply_streams(session_id=sid, queue_display=False)
        )
    )
    t2.start()
    try:
        assert entered_b.wait(timeout=5.0)
        assert store.drain_assistant_commit_outbox(session_id=sid) == 0
    finally:
        release_b.set()
        t2.join(timeout=5.0)
    assert len(t2_reaped) == 1
    assert seen_concurrent_b == t2_reaped

    # 4. Reaping or draining inside read_snapshot() skips hook delivery and keeps snapshot pinned.
    u4 = store.add_turn(sid, "user", "text", "en", "Pending inside snapshot")
    store.reserve_reply_stream(
        sid, u4, committed_text="Snapshot pending.", language="en", publisher_owner=uuid.uuid4().hex
    )
    promoted4 = store.reap_dead_reply_streams(session_id=sid, queue_display=False, deliver_commits=False)
    assert len(promoted4) == 1
    u_dead = store.add_turn(sid, "user", "text", "en", "Dead inside snapshot")
    store.reserve_reply_stream(
        sid, u_dead, committed_text="Unreaped inside snapshot.", language="en", publisher_owner=uuid.uuid4().hex
    )
    seen_snap: list[int] = []
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(on_assistant_turn_committed=lambda c: seen_snap.append(c.turn_id)),),
    )

    with store.read_snapshot():
        # Pin the WAL read view on this thread's connection.
        before_count = len(store.session_transcript(sid, include_audio_duration=False))
        snap_conn = store._thread_local.conn  # pyright: ignore[reportPrivateUsage]
        assert snap_conn.in_transaction
        with closing(sqlite3.connect(store.db_path)) as other, other:
            other.execute(
                "INSERT INTO turns (session_id, ts, role, modality, language, text, presentation_seq) "
                "VALUES (?, '2026-12-17T00:00:00+00:00', 'user', 'text', 'en', 'Committed later', 999)",
                (sid,),
            )
        assert store.reap_dead_reply_streams(session_id=sid, queue_display=False) == []
        assert store.drain_assistant_commit_outbox(session_id=sid) == 0
        assert seen_snap == []
        assert store._thread_local.conn is snap_conn  # pyright: ignore[reportPrivateUsage]
        assert snap_conn.in_transaction
        assert len(store.session_transcript(sid, include_audio_duration=False)) == before_count

    assert len(store.session_transcript(sid, include_audio_duration=False)) == before_count + 1
    assert [ev.turn_id for ev in store.pending_assistant_commits(session_id=sid)] == [promoted4[0].turn_id]
    assert store.drain_assistant_commit_outbox(session_id=sid) == 1
    assert seen_snap == [promoted4[0].turn_id]


def test_outbox_drain_stops_and_preserves_new_event_after_restore_snapshot(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.memory import store as store_mod

    src_root = tmp_path_factory.mktemp("outbox_restore_src")
    src = DataSovereignty(src_root)
    sid_snap = src.store.create_session()
    u_snap = src.store.add_turn(sid_snap, "user", "text", "en", "Restored question")
    u_snap_done = src.store.add_turn(sid_snap, "user", "text", "en", "Restored done question")
    snapshot = json.loads(src.export_json())

    dst = DataSovereignty(tmp_path)
    store = dst.store
    gen1 = store.transcript_generation()
    sid1 = store.create_session()
    u1 = store.add_turn(sid1, "user", "text", "en", "Pre-restore 1")
    u2 = store.add_turn(sid1, "user", "text", "en", "Pre-restore 2")
    store.reserve_reply_stream(
        sid1, u1, committed_text="Old 1.", language="en", publisher_owner=uuid.uuid4().hex
    )
    old_promoted = store.reap_dead_reply_streams(session_id=sid1, queue_display=False, deliver_commits=False)
    store.reserve_reply_stream(
        sid1, u2, committed_text="Old 2.", language="en", publisher_owner=uuid.uuid4().hex
    )
    old_promoted.extend(
        store.reap_dead_reply_streams(session_id=sid1, queue_display=False, deliver_commits=False)
    )
    assert len(old_promoted) == 2

    # 1. Restore snapshot between drain pages (batch_size=1) and queue a new G2 commit.
    new_turn_ids: list[int] = []
    delivered_g2_turn_ids: list[int] = []
    seen: list[int] = []

    orig_voice_write = store_mod._voice_write  # pyright: ignore[reportPrivateUsage]
    in_restore_setup = False
    post_restore_writes = 0

    def _count_post_restore_writes(connection: sqlite3.Connection, *, enforce_process: bool = True) -> Any:
        nonlocal post_restore_writes
        if new_turn_ids and not in_restore_setup:
            post_restore_writes += 1
        return orig_voice_write(connection, enforce_process=enforce_process)

    def _restore_on_first(commit: AssistantTurnCommit) -> None:
        nonlocal in_restore_setup
        seen.append(commit.turn_id)
        if not new_turn_ids:
            in_restore_setup = True
            try:
                dst.restore_snapshot(snapshot)
                assert store.transcript_generation() != gen1
                store.reserve_reply_stream(
                    sid_snap,
                    u_snap,
                    committed_text="Post-restore valid.",
                    language="en",
                    publisher_owner=uuid.uuid4().hex,
                )
                fresh = store.reap_dead_reply_streams(
                    session_id=sid_snap, queue_display=False, deliver_commits=False
                )
                assert len(fresh) == 1
                new_turn_ids.append(fresh[0].turn_id)
                store.reserve_reply_stream(
                    sid_snap,
                    u_snap_done,
                    committed_text="Post-restore already delivered.",
                    language="en",
                    publisher_owner=uuid.uuid4().hex,
                )
                fresh_done = store.reap_dead_reply_streams(
                    session_id=sid_snap, queue_display=False, deliver_commits=False
                )
                assert len(fresh_done) == 1
                delivered_g2_turn_ids.append(fresh_done[0].turn_id)
                with closing(sqlite3.connect(store.db_path)) as conn, conn:
                    conn.execute(
                        "UPDATE assistant_commit_outbox SET delivered_at = '2020-01-01T00:00:00+00:00' "
                        "WHERE turn_id = ?",
                        (fresh_done[0].turn_id,),
                    )
            finally:
                in_restore_setup = False

    monkeypatch.setattr(store_mod, "_voice_write", _count_post_restore_writes)
    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_restore_on_first),)
    )
    assert store.drain_assistant_commit_outbox(batch_size=1, retention_s=0.0) == 0
    monkeypatch.setattr(store_mod, "_voice_write", orig_voice_write)
    # Only the in-flight page-1 event's write-lock check may run after restore; page 2
    # must stop at its generation re-read without scanning or acquiring a write lock for E_new.
    assert post_restore_writes == 1
    assert seen == [old_promoted[0].turn_id]
    pending = store.pending_assistant_commits(session_id=sid_snap)
    assert len(pending) == 1
    assert pending[0].turn_id == new_turn_ids[0]
    assert pending[0].owner_generation == store.transcript_generation()
    assert pending[0].attempts == 0
    assert (
        _count_rows(store, "assistant_commit_outbox", "turn_id = ?", (delivered_g2_turn_ids[0],)) == 1
    )

    # A subsequent drain in the restored generation delivers the new commit once.
    seen.clear()
    assert store.drain_assistant_commit_outbox(session_id=sid_snap, retention_s=3600.0) == 1
    assert seen == new_turn_ids
    assert store.pending_assistant_commits(session_id=sid_snap) == []

    # 2. Restore right before the stale-row DELETE acquires _voice_write must not delete the new row.
    future_gen = uuid.uuid4().hex
    assert future_gen != store.transcript_generation()
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO assistant_commit_outbox "
            "(account_id, owner_generation, session_id, turn_id, safety_action, created_at) "
            "VALUES ('default', ?, ?, ?, 0, '2026-12-17T00:00:00.000000+00:00')",
            (future_gen, sid_snap, u_snap),
        )
    restored_before_delete = False

    def _restore_before_stale_delete(connection: sqlite3.Connection, *, enforce_process: bool = True) -> Any:
        nonlocal restored_before_delete
        if not restored_before_delete:
            restored_before_delete = True
            # Restore via a separate DataSovereignty handle so `connection` stays open
            # (mirroring a concurrent worker restoring right before the write lock).
            DataSovereignty(tmp_path).restore_snapshot(snapshot, target_restore_token=future_gen)
            with closing(sqlite3.connect(store.db_path)) as conn, conn:
                conn.execute(
                    "INSERT INTO assistant_commit_outbox "
                    "(account_id, owner_generation, session_id, turn_id, safety_action, created_at) "
                    "VALUES ('default', ?, ?, ?, 0, '2026-12-17T00:00:01.000000+00:00')",
                    (future_gen, sid_snap, u_snap),
                )
        return orig_voice_write(connection, enforce_process=enforce_process)

    monkeypatch.setattr(store_mod, "_voice_write", _restore_before_stale_delete)
    assert store.drain_assistant_commit_outbox(batch_size=10) == 0
    assert restored_before_delete
    surviving = store.pending_assistant_commits(session_id=sid_snap)
    assert len(surviving) == 1
    assert surviving[0].owner_generation == future_gen
    assert surviving[0].turn_id == u_snap


def test_orphaned_u2_behind_live_s1_allows_u3_without_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-live-s1-f3", "Spoken U1")
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Live S1 prefix.",
        language="en",
        client_turn_ids=["c-live-s1-f3"],
        claim_token=tok1,
        publisher_owner=owner,
        lease_ttl_s=30.0,
    )
    assert stream is not None
    u2 = store.add_turn(sid, "user", "text", "en", "Orphaned U2")

    class _PerPromptResponder(_SpyResponder):
        async def respond(
            self,
            text: str,
            context: object,
            *,
            history: list[Any],
            language: str = "en",
            persona: str | None = None,
            style: Any = None,
        ) -> str:
            await super().respond(text, context, history=history, language=language, persona=persona, style=style)
            return f"Reply to: {text}"

    monkeypatch.setattr(text_turn_mod, "recognized_reply_observation_s", lambda: 0.8)
    responder = _PerPromptResponder()
    service = _make_text_service(tmp_path, store, responder, hosted=False)
    result = asyncio.run(
        asyncio.wait_for(service.turn("Follow-up U3", "en", session_id=sid), timeout=3.0)
    )
    assert result.reply == "Reply to: Follow-up U3"
    assert not result.deferred
    assert not result.processing_failed
    assert store.get_reply_stream(stream.stream_id) is not None
    a2 = store.reconnect_answer(sid, u2)
    assert a2 is not None
    assert a2.text == "Reply to: Orphaned U2"
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (a2.turn_id,)) == 0
    assert responder.calls == [
        (
            "Orphaned U2",
            [
                {"role": "user", "content": "Spoken U1"},
                {"role": "assistant", "content": "Live S1 prefix."},
            ],
        ),
        (
            "Follow-up U3",
            [
                {"role": "user", "content": "Spoken U1"},
                {"role": "assistant", "content": "Live S1 prefix."},
                {"role": "user", "content": "Orphaned U2"},
                {"role": "assistant", "content": "Reply to: Orphaned U2"},
            ],
        ),
    ]

    # Direct blocker query skips stream-owned U1 only when allow_earlier_active_streams=True.
    u4_orphan = store.add_turn(sid, "user", "text", "en", "Orphaned U4")
    u5_probe = store.add_turn(sid, "user", "text", "en", "Probe U5")
    b_strict = store.oldest_blocking_user_turn(sid, before_turn_id=u5_probe, reap_queue_display=False)
    assert b_strict is not None
    assert b_strict.turn_id == u1
    assert b_strict.has_active_stream is True
    b_skip = store.oldest_blocking_user_turn(
        sid, before_turn_id=u5_probe, allow_earlier_active_streams=True, reap_queue_display=False
    )
    assert b_skip is not None
    assert b_skip.turn_id == u4_orphan
    assert b_skip.has_active_stream is False


def test_live_stream_covering_u1_and_u3_visible_in_u2_history_and_gate(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    owner = publisher_identity(tmp_path)
    gen = store.transcript_generation()

    # 1. S1 has primary answers_turn_id=U3 and also covers earlier U1; U2 lies between them.
    sid = store.create_session()
    u1 = store.add_turn(sid, "user", "text", "en", "First U1")
    u2 = store.add_turn(sid, "user", "text", "en", "Middle U2")
    u3 = store.add_turn(sid, "user", "text", "en", "Third U3")
    s1 = store.reserve_reply_stream(
        sid,
        u3,
        committed_text="Combined S1.",
        language="en",
        modality="text",
        covered_turn_ids=[u1, u3],
        publisher_owner=owner,
        lease_ttl_s=30.0,
    )
    assert s1 is not None

    assert [s.stream_id for s in store.earlier_active_reply_streams(sid, u2, reap_queue_display=False)] == [
        s1.stream_id
    ]
    assert store.earlier_active_reply_streams(sid, u1, reap_queue_display=False) == []
    assert not store.admit_reconnect_answer(
        sid, u2, uuid.uuid4().hex, hold_seconds=5.0, oldest_first=True, reap_queue_display=False
    )
    expected = [
        {"role": "user", "text": "First U1"},
        {"role": "assistant", "text": "Combined S1."},
    ]
    live_history, has_pending = store.resolved_http_history_with_pending_voice(
        sid, u2, reap_queue_display=False
    )
    assert has_pending is False
    assert live_history == expected

    finalized = store.finalize_reply_stream(
        s1.stream_id,
        publisher_owner=owner,
        lease_epoch=s1.lease_epoch,
        owner_generation=gen,
        final_text="Combined S1.",
        queue_display=False,
    )
    assert finalized is not None
    final_history, _ = store.resolved_http_history_with_pending_voice(sid, u2, reap_queue_display=False)
    assert final_history == expected

    # A stream covering only U3 (not U1) must not appear before U2.
    sid_later = store.create_session()
    l_u2 = store.add_turn(sid_later, "user", "text", "en", "Only U2")
    l_u3 = store.add_turn(sid_later, "user", "text", "en", "Only U3")
    store.reserve_reply_stream(
        sid_later, l_u3, committed_text="Later only.", language="en", modality="text", publisher_owner=owner
    )
    assert store.earlier_active_reply_streams(sid_later, l_u2, reap_queue_display=False) == []
    assert store.resolved_http_history(sid_later, l_u2) == []

    # 2. Projected S1 covering [U1, U3] stays in exact presentation_seq order before later-committed A1b.
    sid2 = store.create_session()
    p_u1 = store.add_turn(sid2, "user", "text", "en", "P U1")
    p_u1b = store.add_turn(sid2, "user", "text", "en", "P U1b")
    p_u2 = store.add_turn(sid2, "user", "text", "en", "P U2")
    p_u3 = store.add_turn(sid2, "user", "text", "en", "P U3")
    p_s1 = store.reserve_reply_stream(
        sid2,
        p_u3,
        committed_text="P S1.",
        language="en",
        modality="text",
        covered_turn_ids=[p_u1, p_u3],
        publisher_owner=owner,
        lease_ttl_s=30.0,
    )
    assert p_s1 is not None
    p_a1b = store.commit_answer(sid2, p_u1b, "text", "en", "P A1b.", reap_queue_display=False)
    assert p_s1.presentation_seq < _raw_turn(store, p_a1b.turn_id)["presentation_seq"]
    expected_ordered = [
        {"role": "user", "text": "P U1"},
        {"role": "user", "text": "P U1b"},
        {"role": "assistant", "text": "P S1."},
        {"role": "assistant", "text": "P A1b."},
    ]
    assert store.resolved_http_history(sid2, p_u2) == expected_ordered

    p_final = store.finalize_reply_stream(
        p_s1.stream_id,
        publisher_owner=owner,
        lease_epoch=p_s1.lease_epoch,
        owner_generation=gen,
        final_text="P S1.",
        queue_display=False,
    )
    assert p_final is not None
    assert store.resolved_http_history(sid2, p_u2) == expected_ordered


def test_unhosted_exhaustion_cleanup_does_not_queue_a1_on_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-exh-1", "Spoken U1")
    proc, owner = _spawn_live_publisher(tmp_path)
    killed = False
    try:
        stream = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="On air before exhaustion SIGKILL.",
            language="en",
            client_turn_ids=["c-exh-1"],
            claim_token=tok1,
            publisher_owner=owner,
            lease_ttl_s=30.0,
        )
        assert stream is not None
        _, u2_write, _, _ = store.accept_http_turn(
            sid, "Exhausted U2", "en", submission_id="sub-exh-u2", expected_generation=gen
        )
        with closing(sqlite3.connect(store.db_path)) as conn, conn:
            conn.execute(
                "UPDATE turns SET reconnect_attempt_count = ?, reconnect_attempt_token = NULL, "
                "reconnect_attempt_expires = NULL WHERE id = ?",
                (VOICE_RECOVERY_ATTEMPTS, u2_write.turn_id),
            )

        orig_exhausted = store.is_turn_exhausted

        def _kill_after_exhausted_check(session_id: str, turn_id: int) -> bool:
            nonlocal killed
            result = orig_exhausted(session_id, turn_id)
            if result and turn_id == u2_write.turn_id and not killed:
                killed = True
                _kill_publisher(proc)
            return result

        monkeypatch.setattr(store, "is_turn_exhausted", _kill_after_exhausted_check)
        monkeypatch.setattr(text_turn_mod, "recognized_reply_observation_s", lambda: 1.0)
        service = _make_text_service(tmp_path, store, _SpyResponder(), hosted=False)
        result = asyncio.run(
            asyncio.wait_for(
                service.turn("Exhausted U2", "en", session_id=sid, submission_id="sub-exh-u2"),
                timeout=2.5,
            )
        )
    finally:
        _kill_publisher(proc)

    assert killed
    assert result.processing_failed is True
    assert result.deferred is False
    assert "couldn't be processed" in result.reply
    a1 = store.reconnect_answer(sid, u1)
    assert a1 is not None
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (a1.turn_id,)) == 0
    assert (
        _count_rows(
            store,
            "answer_display_outbox",
            "answer_id = ? AND state = 'delivered'",
            (result.answer_id,),
        )
        == 1
    )

    # Hosted blocker retirement keeps track_display=False for the failure note while still queueing A1.
    sid_hosted = store.create_session()
    hu1, htok1, _ = _seed_transcribed_voice_turn(store, sid_hosted, "c-exh-h1", "Hosted U1")
    store.reserve_reply_stream(
        sid_hosted,
        hu1,
        committed_text="Hosted dead stream.",
        language="en",
        client_turn_ids=["c-exh-h1"],
        claim_token=htok1,
        publisher_owner=uuid.uuid4().hex,
    )
    hu2 = store.add_turn(sid_hosted, "user", "text", "en", "Hosted exhausted blocker")
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE turns SET reconnect_attempt_count = ?, reconnect_attempt_token = NULL, "
            "reconnect_attempt_expires = NULL WHERE id = ?",
            (VOICE_RECOVERY_ATTEMPTS, hu2),
        )
    hosted_service = _make_text_service(tmp_path, store, _SpyResponder(), hosted=True)
    assert hosted_service._retire_exhausted(  # pyright: ignore[reportPrivateUsage]
        sid_hosted, hu2, gen, "default", False
    )
    ha1 = store.reconnect_answer(sid_hosted, hu1)
    assert ha1 is not None
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (ha1.turn_id,)) == 1
    hf2 = _raw_turn(store, hu2)["reconnect_failure_turn"]
    assert hf2 is not None
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (hf2,)) == 0


def test_outbox_reentry_across_store_handles_and_promotion_vs_drain_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()

    # 1a. Hook opens a second MemoryStore(tmp_path) during reap_dead_reply_streams
    # and calls drain_assistant_commit_outbox() / reap_dead_reply_streams() -> no recursion.
    u1 = store.add_turn(sid, "user", "text", "en", "Cross-handle reap")
    store.reserve_reply_stream(
        sid, u1, committed_text="Reaped once across handles.", language="en", publisher_owner=uuid.uuid4().hex
    )
    seen_reap: list[int] = []

    def _cross_handle_reap_hook(commit: AssistantTurnCommit) -> None:
        seen_reap.append(commit.turn_id)
        if len(seen_reap) <= 3:
            second = MemoryStore(tmp_path)
            assert second.drain_assistant_commit_outbox(session_id=sid) == 0
            assert second.reap_dead_reply_streams(session_id=sid, queue_display=False) == []

    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_cross_handle_reap_hook),)
    )
    promoted1 = store.reap_dead_reply_streams(session_id=sid, queue_display=False)
    assert len(promoted1) == 1
    assert seen_reap == [promoted1[0].turn_id]
    assert store.pending_assistant_commits(session_id=sid) == []

    # 1b. Hook opens a second MemoryStore(tmp_path) during drain_assistant_commit_outbox.
    u2 = store.add_turn(sid, "user", "text", "en", "Cross-handle drain")
    store.reserve_reply_stream(
        sid, u2, committed_text="Drained once across handles.", language="en", publisher_owner=uuid.uuid4().hex
    )
    promoted2 = store.reap_dead_reply_streams(session_id=sid, queue_display=False, deliver_commits=False)
    assert len(promoted2) == 1
    seen_drain: list[int] = []

    def _cross_handle_drain_hook(commit: AssistantTurnCommit) -> None:
        seen_drain.append(commit.turn_id)
        if len(seen_drain) <= 3:
            second = MemoryStore(tmp_path)
            assert second.drain_assistant_commit_outbox(session_id=sid) == 0
            assert second.reap_dead_reply_streams(session_id=sid, queue_display=False) == []

    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_cross_handle_drain_hook),)
    )
    assert store.drain_assistant_commit_outbox(session_id=sid) == 1
    assert seen_drain == [promoted2[0].turn_id]
    assert store.pending_assistant_commits(session_id=sid) == []

    # 1c. Concurrent thread using a second MemoryStore(tmp_path) cannot duplicate an in-flight event.
    u3 = store.add_turn(sid, "user", "text", "en", "Cross-handle concurrent")
    store.reserve_reply_stream(
        sid, u3, committed_text="Concurrent across handles.", language="en", publisher_owner=uuid.uuid4().hex
    )
    promoted3 = store.reap_dead_reply_streams(session_id=sid, queue_display=False, deliver_commits=False)
    assert len(promoted3) == 1
    entered = threading.Event()
    release = threading.Event()
    seen_concurrent: list[int] = []

    def _blocking_cross_hook(commit: AssistantTurnCommit) -> None:
        seen_concurrent.append(commit.turn_id)
        entered.set()
        release.wait(timeout=5.0)

    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=_blocking_cross_hook),)
    )
    t1_result: list[int] = []
    t1 = threading.Thread(
        target=lambda: t1_result.append(store.drain_assistant_commit_outbox(session_id=sid))
    )
    t1.start()
    try:
        assert entered.wait(timeout=5.0)
        other_store = MemoryStore(tmp_path)
        assert other_store.drain_assistant_commit_outbox(session_id=sid) == 0
        assert other_store.reap_dead_reply_streams(session_id=sid, queue_display=False) == []
    finally:
        release.set()
        t1.join(timeout=5.0)
    assert t1_result == [1]
    assert seen_concurrent == [promoted3[0].turn_id]

    # 1d. Second MemoryStore(tmp_path) on the same thread inside read_snapshot() skips delivery.
    u4 = store.add_turn(sid, "user", "text", "en", "Cross-handle snapshot")
    store.reserve_reply_stream(
        sid, u4, committed_text="Snapshot across handles.", language="en", publisher_owner=uuid.uuid4().hex
    )
    promoted4 = store.reap_dead_reply_streams(session_id=sid, queue_display=False, deliver_commits=False)
    assert len(promoted4) == 1
    seen_snap: list[int] = []
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(on_assistant_turn_committed=lambda c: seen_snap.append(c.turn_id)),),
    )
    with store.read_snapshot():
        other_snap_store = MemoryStore(tmp_path)
        assert other_snap_store.drain_assistant_commit_outbox(session_id=sid) == 0
        assert seen_snap == []
    assert store.drain_assistant_commit_outbox(session_id=sid) == 1
    assert seen_snap == [promoted4[0].turn_id]


def test_outbox_promotion_vs_concurrent_drain_does_not_double_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()

    # Same-store concurrent drain delivers an event AFTER promotion commits and BEFORE
    # the promotion thread calls _dispatch_promoted_commits -> must not dispatch a second time.
    u5 = store.add_turn(sid, "user", "text", "en", "Promotion vs drain race")
    store.reserve_reply_stream(
        sid, u5, committed_text="Promote once not twice.", language="en", publisher_owner=uuid.uuid4().hex
    )
    seen_race: list[int] = []
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(on_assistant_turn_committed=lambda c: seen_race.append(c.turn_id)),),
    )
    orig_dispatch = store._dispatch_promoted_commits  # pyright: ignore[reportPrivateUsage]
    drained_before_dispatch: list[int] = []

    def _drain_before_promoted_dispatch(promoted: list[Any]) -> None:
        if promoted and not drained_before_dispatch:
            # Simulate a concurrent thread draining the freshly committed outbox row
            # right before the promotion thread dispatches it.
            drain_thread = threading.Thread(
                target=lambda: drained_before_dispatch.append(
                    store.drain_assistant_commit_outbox(session_id=sid)
                )
            )
            drain_thread.start()
            drain_thread.join(timeout=5.0)
            assert not drain_thread.is_alive()
        orig_dispatch(promoted)

    monkeypatch.setattr(store, "_dispatch_promoted_commits", _drain_before_promoted_dispatch)
    promoted5 = store.reap_dead_reply_streams(session_id=sid, queue_display=False)
    assert len(promoted5) == 1
    assert drained_before_dispatch == [1]
    assert seen_race == [promoted5[0].turn_id]
    assert store.pending_assistant_commits(session_id=sid) == []


def test_history_order_late_transcribed_u1_and_u3_sharing_a1_before_a2(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    owner = publisher_identity(tmp_path)
    gen = store.transcript_generation()

    # Exact reproduction: U1 (late voice, pseq=1) + U3 (pseq=3) share A1 at pseq=4,
    # while U2 (pseq=2) has A2 at pseq=5; read history for U4 (pseq=6) both while
    # A1 is a live projected stream and after A1 is finalized.
    sid = store.create_session()
    store.accept_voice_intake(sid, "c-late-u1", PCM, 16_000)
    claimed_u1 = store.claim_voice_intake("c-late-u1", claimant="voice-worker")
    assert claimed_u1 is not None
    assert claimed_u1.claim_token is not None
    tok1 = claimed_u1.claim_token

    u2 = store.add_turn(sid, "user", "text", "en", "Typed U2")
    u3 = store.add_turn(sid, "user", "text", "en", "Typed U3")
    u1_write = store.add_turn_once(
        sid,
        "user",
        "voice",
        "en",
        "Late voice U1",
        client_turn_id="c-late-u1",
        voice_intake_claim=tok1,
    )
    u1 = u1_write.turn_id
    assert _raw_turn(store, u1)["presentation_seq"] == 1
    assert _raw_turn(store, u2)["presentation_seq"] == 2
    assert _raw_turn(store, u3)["presentation_seq"] == 3
    assert u2 < u3 < u1

    a1_stream = store.reserve_reply_stream(
        sid,
        u3,
        committed_text="Reply A1.",
        language="en",
        modality="text",
        client_turn_ids=["c-late-u1"],
        claim_token=tok1,
        covered_turn_ids=[u1, u3],
        publisher_owner=owner,
        lease_ttl_s=30.0,
    )
    assert a1_stream is not None
    assert a1_stream.presentation_seq == 4

    a2 = store.commit_answer(sid, u2, "text", "en", "Reply A2.", reap_queue_display=False)
    assert _raw_turn(store, a2.turn_id)["presentation_seq"] == 5

    u4 = store.add_turn(sid, "user", "text", "en", "Follow-up U4")
    assert _raw_turn(store, u4)["presentation_seq"] == 6

    expected = [
        {"role": "user", "text": "Late voice U1"},
        {"role": "user", "text": "Typed U3"},
        {"role": "assistant", "text": "Reply A1."},
        {"role": "user", "text": "Typed U2"},
        {"role": "assistant", "text": "Reply A2."},
    ]
    live_history, live_pending = store.resolved_http_history_with_pending_voice(
        sid, u4, reap_queue_display=False
    )
    assert live_pending is False
    assert live_history == expected

    a1_final = store.finalize_reply_stream(
        a1_stream.stream_id,
        publisher_owner=owner,
        lease_epoch=a1_stream.lease_epoch,
        owner_generation=gen,
        final_text="Reply A1.",
        queue_display=False,
    )
    assert a1_final is not None
    assert _raw_turn(store, a1_final.turn_id)["presentation_seq"] == 4
    assert a1_final.turn_id > a2.turn_id

    final_history, final_pending = store.resolved_http_history_with_pending_voice(
        sid, u4, reap_queue_display=False
    )
    assert final_pending is False
    assert final_history == expected

    # Preserve timeout causality when an earlier exchange (U0 -> A0) completed before late U1
    # finished transcribing: A0 stays ahead of late U1, while A1 still precedes A2.
    sid2 = store.create_session()
    store.accept_voice_intake(sid2, "c-late-u1-b", PCM, 16_000)
    claimed_u1_b = store.claim_voice_intake("c-late-u1-b", claimant="voice-worker")
    assert claimed_u1_b is not None
    assert claimed_u1_b.claim_token is not None
    tok1_b = claimed_u1_b.claim_token

    u0 = store.add_turn(sid2, "user", "text", "en", "Earlier U0")
    a0 = store.commit_answer(sid2, u0, "text", "en", "Still transcribing A0.", reap_queue_display=False)
    u2_b = store.add_turn(sid2, "user", "text", "en", "Middle U2")
    u3_b = store.add_turn(sid2, "user", "text", "en", "Later U3")
    u1_b = store.add_turn_once(
        sid2,
        "user",
        "voice",
        "en",
        "Late voice U1b",
        client_turn_id="c-late-u1-b",
        voice_intake_claim=tok1_b,
    ).turn_id
    a1_b_stream = store.reserve_reply_stream(
        sid2,
        u3_b,
        committed_text="Reply A1b.",
        language="en",
        modality="text",
        client_turn_ids=["c-late-u1-b"],
        claim_token=tok1_b,
        covered_turn_ids=[u1_b, u3_b],
        publisher_owner=owner,
        lease_ttl_s=30.0,
    )
    assert a1_b_stream is not None
    a2_b = store.commit_answer(sid2, u2_b, "text", "en", "Reply A2b.", reap_queue_display=False)
    assert _raw_turn(store, a0.turn_id)["presentation_seq"] < a1_b_stream.presentation_seq
    assert a1_b_stream.presentation_seq < _raw_turn(store, a2_b.turn_id)["presentation_seq"]
    u4_b = store.add_turn(sid2, "user", "text", "en", "Follow-up U4b")

    expected_b = [
        {"role": "user", "text": "Earlier U0"},
        {"role": "assistant", "text": "Still transcribing A0."},
        {"role": "user", "text": "Late voice U1b"},
        {"role": "user", "text": "Later U3"},
        {"role": "assistant", "text": "Reply A1b."},
        {"role": "user", "text": "Middle U2"},
        {"role": "assistant", "text": "Reply A2b."},
    ]
    live_b, _ = store.resolved_http_history_with_pending_voice(sid2, u4_b, reap_queue_display=False)
    assert live_b == expected_b
    a1_b_final = store.finalize_reply_stream(
        a1_b_stream.stream_id,
        publisher_owner=owner,
        lease_epoch=a1_b_stream.lease_epoch,
        owner_generation=gen,
        final_text="Reply A1b.",
        queue_display=False,
    )
    assert a1_b_final is not None
    final_b, _ = store.resolved_http_history_with_pending_voice(sid2, u4_b, reap_queue_display=False)
    assert final_b == expected_b


def test_hosting_flip_to_unhosted_before_worker_reap_does_not_queue_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    gen = store.transcript_generation()

    # 1. Exhaustion retirement race: session is hosted when the event loop dispatches
    # run_in_thread(_retire_exhausted, ...), then publisher dies and hosting flips to False
    # right before the retirement worker runs retire_exhausted_reconnect_answer().
    sid = store.create_session()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-race-retire", "Spoken U1")
    proc, owner = _spawn_live_publisher(tmp_path)
    hosted = True
    flipped = False
    try:
        stream = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="On air before hosting race.",
            language="en",
            client_turn_ids=["c-race-retire"],
            claim_token=tok1,
            publisher_owner=owner,
            lease_ttl_s=30.0,
        )
        assert stream is not None
        _, u2_write, _, _ = store.accept_http_turn(
            sid, "Exhausted U2", "en", submission_id="sub-race-u2", expected_generation=gen
        )
        with closing(sqlite3.connect(store.db_path)) as conn, conn:
            conn.execute(
                "UPDATE turns SET reconnect_attempt_count = ?, reconnect_attempt_token = NULL, "
                "reconnect_attempt_expires = NULL WHERE id = ?",
                (VOICE_RECOVERY_ATTEMPTS, u2_write.turn_id),
            )

        orig_retire = store.retire_exhausted_reconnect_answer

        def _flip_unhosted_in_worker(*args: object, **kwargs: object) -> tuple[int, str] | None:
            nonlocal hosted, flipped
            if not flipped:
                flipped = True
                _kill_publisher(proc)
                hosted = False
            return orig_retire(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(store, "retire_exhausted_reconnect_answer", _flip_unhosted_in_worker)
        monkeypatch.setattr(text_turn_mod, "recognized_reply_observation_s", lambda: 1.0)
        service = _make_text_service(
            tmp_path, store, _SpyResponder(), hosted=lambda _owner, _sid: hosted
        )
        result = asyncio.run(
            asyncio.wait_for(
                service.turn("Exhausted U2", "en", session_id=sid, submission_id="sub-race-u2"),
                timeout=3.0,
            )
        )
    finally:
        _kill_publisher(proc)

    assert flipped
    assert result.processing_failed is True
    assert result.deferred is False
    assert "couldn't be processed" in result.reply
    a1 = store.reconnect_answer(sid, u1)
    assert a1 is not None
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (a1.turn_id,)) == 0
    assert (
        _count_rows(
            store,
            "answer_display_outbox",
            "answer_id = ? AND state = 'delivered'",
            (result.answer_id,),
        )
        == 1
    )

    # 2. Normal admission/reap race: session is hosted when run_in_thread starts
    # admit_reconnect_answer(), then publisher dies and hosting flips to False before
    # the worker promotes the dead stream.
    sid2 = store.create_session()
    u1_b, tok1_b, _ = _seed_transcribed_voice_turn(store, sid2, "c-race-admit", "Spoken U1b")
    proc2, owner2 = _spawn_live_publisher(tmp_path)
    hosted2 = True
    flipped2 = False
    try:
        stream2 = store.reserve_reply_stream(
            sid2,
            u1_b,
            committed_text="On air before admit race.",
            language="en",
            client_turn_ids=["c-race-admit"],
            claim_token=tok1_b,
            publisher_owner=owner2,
            lease_ttl_s=30.0,
        )
        assert stream2 is not None
        orig_admit = store.admit_reconnect_answer

        def _flip_unhosted_in_admit(*args: object, **kwargs: object) -> bool:
            nonlocal hosted2, flipped2
            if not flipped2 and args and args[0] == sid2:
                flipped2 = True
                _kill_publisher(proc2)
                hosted2 = False
            return orig_admit(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(store, "admit_reconnect_answer", _flip_unhosted_in_admit)
        responder2 = _SpyResponder("Reply to U2b")
        service2 = _make_text_service(
            tmp_path, store, responder2, hosted=lambda _owner, _sid: hosted2
        )
        result2 = asyncio.run(
            asyncio.wait_for(service2.turn("Follow-up U2b", "en", session_id=sid2), timeout=3.0)
        )
    finally:
        _kill_publisher(proc2)

    assert flipped2
    assert result2.deferred is False
    assert result2.reply == "Reply to U2b"
    a1_b = store.reconnect_answer(sid2, u1_b)
    assert a1_b is not None
    assert _count_rows(store, "answer_display_outbox", "answer_id = ?", (a1_b.turn_id,)) == 0


def test_orphaned_promoted_display_after_late_host_loss_does_not_stall_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the session loses its host AFTER the retirement worker samples hosting
    as True (so A1 still lands in answer_display_outbox with a dead publisher_owner),
    HTTP must reconcile the orphaned promoted entry instead of blocking for the
    full 60-second display deadline — while keeping hosted recovery intact."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-late-host-u1", "Spoken U1")
    proc, owner = _spawn_live_publisher(tmp_path)
    hosted = True
    sampled_true_then_lost_host = False
    try:
        stream = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="A1 partial promoted just before host dropped.",
            language="en",
            client_turn_ids=["c-late-host-u1"],
            claim_token=tok1,
            publisher_owner=owner,
            lease_ttl_s=30.0,
        )
        assert stream is not None
        _sid_out, u2_write, _, _ = store.accept_http_turn(
            sid, "Exhausted U2", "en", submission_id="sub-late-host-u2", expected_generation=gen
        )
        with closing(sqlite3.connect(store.db_path)) as conn, conn:
            conn.execute(
                "UPDATE turns SET reconnect_attempt_count = ?, reconnect_attempt_token = NULL, "
                "reconnect_attempt_expires = NULL WHERE id = ?",
                (VOICE_RECOVERY_ATTEMPTS, u2_write.turn_id),
            )
        _kill_publisher(proc)

        def _hosting_flips_after_sampling(_owner: str, _sid: str) -> bool:
            nonlocal hosted, sampled_true_then_lost_host
            current = hosted
            if current and not sampled_true_then_lost_host:
                # Worker samples True inside _materialize_reply_stream, then host drops
                # before the promoted row is even committed to answer_display_outbox.
                sampled_true_then_lost_host = True
                hosted = False
            return current

        monkeypatch.setattr(text_turn_mod, "recognized_reply_observation_s", lambda: 1.0)
        service = _make_text_service(
            tmp_path, store, _SpyResponder(), hosted=_hosting_flips_after_sampling
        )
        result = asyncio.run(
            asyncio.wait_for(
                service.turn("Exhausted U2", "en", session_id=sid, submission_id="sub-late-host-u2"),
                timeout=3.0,
            )
        )
    finally:
        _kill_publisher(proc)

    assert sampled_true_then_lost_host
    assert result.processing_failed is True
    assert result.deferred is False
    assert "couldn't be processed" in result.reply
    a1 = store.reconnect_answer(sid, u1)
    assert a1 is not None
    assert (
        _count_rows(
            store,
            "answer_display_outbox",
            "answer_id = ? AND state = 'deferred'",
            (a1.turn_id,),
        )
        == 1
    )
    assert (
        _count_rows(
            store,
            "answer_display_outbox",
            "answer_id = ? AND state = 'delivered'",
            (result.answer_id,),
        )
        == 1
    )

    # Positive control: when the session IS hosted, a crash-promoted entry stays
    # pending for the live host to recover (never deferred prematurely).
    sid_hosted = store.create_session()
    gen_h = store.transcript_generation()
    u1_h, tok1_h, _ = _seed_transcribed_voice_turn(store, sid_hosted, "c-hosted-u1", "Hosted U1")
    dead_owner = uuid.uuid4().hex
    stream_h = store.reserve_reply_stream(
        sid_hosted,
        u1_h,
        committed_text="Hosted A1 partial.",
        language="en",
        client_turn_ids=["c-hosted-u1"],
        claim_token=tok1_h,
        publisher_owner=dead_owner,
        lease_ttl_s=30.0,
    )
    assert stream_h is not None
    promoted_h = store.reap_dead_reply_streams(session_id=sid_hosted, queue_display=True)
    assert len(promoted_h) == 1
    recoverable = store.recoverable_answer_display(sid_hosted, gen_h)
    assert recoverable is not None
    assert recoverable.turn_id == promoted_h[0].turn_id

    # Host-reattachment race: HTTP samples unhosted on the event loop, then a host
    # attaches before the deferral worker writes. A1 must stay pending and recoverable.
    sid_reattach = store.create_session()
    gen_r = store.transcript_generation()
    u1_r, tok1_r, _ = _seed_transcribed_voice_turn(store, sid_reattach, "c-reattach-u1", "Reattach U1")
    dead_owner_r = uuid.uuid4().hex
    stream_r = store.reserve_reply_stream(
        sid_reattach,
        u1_r,
        committed_text="Reattach A1 partial.",
        language="en",
        client_turn_ids=["c-reattach-u1"],
        claim_token=tok1_r,
        publisher_owner=dead_owner_r,
        lease_ttl_s=30.0,
    )
    assert stream_r is not None
    promoted_r = store.reap_dead_reply_streams(session_id=sid_reattach, queue_display=True)
    assert len(promoted_r) == 1
    a1_r = promoted_r[0].turn_id

    hosted_r = False
    reattached = False
    orig_defer = store.defer_orphaned_promoted_displays

    def _reattach_before_defer(*args: object, **kwargs: object) -> int:
        nonlocal hosted_r, reattached
        if not reattached and args and args[0] == sid_reattach:
            reattached = True
            hosted_r = True
            # Simulate the newly attached host recovering and acknowledging A1 once
            # HTTP keeps it pending instead of deferring it.
            rec = store.recoverable_answer_display(sid_reattach, gen_r)
            result_count = orig_defer(*args, **kwargs)  # type: ignore[arg-type]
            if result_count == 0 and rec is not None:
                tok_rec = uuid.uuid4().hex
                assert store.reserve_answer_display(sid_reattach, rec.turn_id, tok_rec, gen_r) == "reserved"
                assert store.acknowledge_answer_display(sid_reattach, rec.turn_id, tok_rec, gen_r)
            return result_count
        return orig_defer(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "defer_orphaned_promoted_displays", _reattach_before_defer)
    service_r = _make_text_service(
        tmp_path,
        store,
        _SpyResponder("Reply after reattach"),
        hosted=lambda _owner, _sid: hosted_r,
    )
    res_r = asyncio.run(
        asyncio.wait_for(service_r.turn("Follow-up after reattach", "en", session_id=sid_reattach), timeout=3.0)
    )
    assert reattached
    assert res_r.deferred is False
    assert res_r.reply == "Reply after reattach"
    assert (
        _count_rows(
            store,
            "answer_display_outbox",
            "answer_id = ? AND state = 'delivered'",
            (a1_r,),
        )
        == 1
    )


def test_two_live_streams_synthetic_ids_do_not_collide_with_real_turn_ids(
    tmp_path: Path,
) -> None:
    """With two live streams (A1 covering U1, A2 covering U2) after an earlier
    settled turn U0/A0, projected synthetic IDs must stay strictly above every real
    turn ID so U1, A1, U2, A2 order identically both live and after finalization."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    proc, owner = _spawn_live_publisher(tmp_path)
    try:
        # Settled U0 -> A0 ensures existing_ids is non-empty (smaller than U2's real id).
        u0 = store.add_turn(sid, "user", "text", "en", "Turn U0")
        tok0 = uuid.uuid4().hex
        assert store.admit_reconnect_answer(
            sid, u0, tok0, hold_seconds=30.0, expected_generation=gen
        )
        store.commit_answer(sid, u0, "text", "en", "Reply A0", reconnect_token=tok0, expected_generation=gen)

        u1 = store.add_turn(sid, "user", "text", "en", "Turn U1")
        s1 = store.reserve_reply_stream(
            sid,
            u1,
            committed_text="Live A1",
            language="en",
            modality="text",
            publisher_owner=owner,
            lease_ttl_s=60.0,
        )
        assert s1 is not None

        u2 = store.add_turn(sid, "user", "text", "en", "Turn U2")
        s2 = store.reserve_reply_stream(
            sid,
            u2,
            committed_text="Live A2",
            language="en",
            modality="text",
            publisher_owner=owner,
            lease_ttl_s=60.0,
        )
        assert s2 is not None

        u3 = store.add_turn(sid, "user", "text", "en", "Turn U3")

        live_turns, _ = store.resolved_http_history_with_pending_voice(
            sid, u3, reap_queue_display=False
        )
        assert [(t["role"], t["text"]) for t in live_turns] == [
            ("user", "Turn U0"),
            ("assistant", "Reply A0"),
            ("user", "Turn U1"),
            ("assistant", "Live A1"),
            ("user", "Turn U2"),
            ("assistant", "Live A2"),
        ]

        assert store.finalize_reply_stream(
            s1.stream_id,
            final_text="Live A1",
            publisher_owner=owner,
            lease_epoch=s1.lease_epoch,
            owner_generation=gen,
            queue_display=False,
        ) is not None
        assert store.finalize_reply_stream(
            s2.stream_id,
            final_text="Live A2",
            publisher_owner=owner,
            lease_epoch=s2.lease_epoch,
            owner_generation=gen,
            queue_display=False,
        ) is not None

        final_turns, _ = store.resolved_http_history_with_pending_voice(
            sid, u3, reap_queue_display=False
        )
        assert [(t["role"], t["text"]) for t in final_turns] == [
            ("user", "Turn U0"),
            ("assistant", "Reply A0"),
            ("user", "Turn U1"),
            ("assistant", "Live A1"),
            ("user", "Turn U2"),
            ("assistant", "Live A2"),
        ]
    finally:
        _kill_publisher(proc)


def _make_warm_dispatcher() -> WorkerDispatcher:
    dispatcher = WorkerDispatcher(
        worker_count=1,
        leases=LeaseClock(1),
        ledger=PushLedger(lambda _sid: 0),
        resume_grace_s=0.0,
        release_claims=lambda _pc_id: (),
        owes_work=lambda _sid: frozenset(),
        owing_sessions=lambda _since, _after, _limit: [],
        close_attempts=lambda _incarnation: 0,
        finalizer=NoFinalizer(),
    )
    dispatcher._state.worker_warm(WorkerIndex(1), Incarnation("w1"))  # pyright: ignore[reportPrivateUsage]
    return dispatcher


def _seed_promoted_orphan(store: MemoryStore, label: str) -> tuple[str, str, int]:
    sid = store.create_session()
    gen = store.transcript_generation()
    u1, tok1, _ = _seed_transcribed_voice_turn(
        store, sid, f"c-{label}-u1", f"{label} U1"
    )
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text=f"{label} A1 partial.",
        language="en",
        client_turn_ids=[f"c-{label}-u1"],
        claim_token=tok1,
        publisher_owner=uuid.uuid4().hex,
        lease_ttl_s=30.0,
    )
    assert stream is not None
    promoted = store.reap_dead_reply_streams(session_id=sid, queue_display=True)
    assert len(promoted) == 1
    return sid, gen, promoted[0].turn_id


def test_defer_orphaned_promoted_display_serializes_with_dispatcher_slot_registration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reserving a real dispatcher slot cannot interleave between `should_defer`
    returning True and SQLite committing `state = 'deferred'`.

    Mutation: removing `hosting_guard` lets `state.offer` reserve the slot right
    before `UPDATE answer_display_outbox` while A1 still becomes `deferred` and
    `recoverable_answer_display()` returns None -> RED. Removing the explicit
    `connection.commit()` inside `hosting_guard` lets the resumed host observe
    A1 still `pending` right after `state.offer` returns -> RED.
    """
    store = MemoryStore(tmp_path)
    db_path = store._db_path  # pyright: ignore[reportPrivateUsage]

    def _read_outbox_state(answer_id: int) -> str | None:
        with closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
            row = conn.execute(
                "SELECT state FROM answer_display_outbox WHERE answer_id = ?",
                (answer_id,),
            ).fetchone()
        return None if row is None else str(row[0])

    # Case 1: Offer arrives after the final hosting check, right before SQLite
    # applies the UPDATE. The dispatcher's hosting lock must block `state.offer`
    # until the deferral UPDATE has committed durably.
    dispatcher = _make_warm_dispatcher()
    state = dispatcher._state  # pyright: ignore[reportPrivateUsage]
    sid_mid, gen_mid, a1_mid = _seed_promoted_orphan(store, "race-mid")

    before_update_entered = threading.Event()
    offer_started = threading.Event()
    offer_done = threading.Event()
    offer_checked_db = threading.Event()
    reserved_before_update = False
    offer_outcome: OfferOutcome | None = None
    state_at_offer_return: str | None = None
    recoverable_at_offer_return: object = "unset"
    saw_hosting_guard = False

    def _offer_mid() -> None:
        nonlocal offer_outcome, state_at_offer_return, recoverable_at_offer_return
        assert before_update_entered.wait(5.0)
        offer_started.set()
        offer_outcome = state.offer(
            Offer(
                account=AccountId(DEFAULT_ACCOUNT_ID),
                session=SessionId(sid_mid),
                pc_id=None,
                ordering=None,
                shows_ack=False,
                now=0.0,
            )
        )
        offer_done.set()
        state_at_offer_return = _read_outbox_state(a1_mid)
        recoverable_at_offer_return = store.recoverable_answer_display(sid_mid, gen_mid)
        offer_checked_db.set()

    orig_connect = store._connect  # pyright: ignore[reportPrivateUsage]
    armed_mid = True

    def _trace_mid(sql: str) -> None:
        nonlocal armed_mid, reserved_before_update
        if armed_mid and "UPDATE answer_display_outbox" in sql and "'deferred'" in sql:
            armed_mid = False
            before_update_entered.set()
            reserved_before_update = offer_done.wait(0.25)

    @contextmanager
    def _traced_connect() -> Generator[sqlite3.Connection, None, None]:
        with orig_connect() as conn:
            conn.set_trace_callback(_trace_mid)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    orig_defer = store.defer_orphaned_promoted_displays

    def _wrapped_defer(*args: Any, **kwargs: Any) -> int:
        nonlocal saw_hosting_guard
        raw_guard = kwargs.get("hosting_guard")
        if raw_guard is not None and args and args[0] == sid_mid:
            saw_hosting_guard = True
            inner_guard_factory: Callable[[], AbstractContextManager[object]] = raw_guard

            @contextmanager
            def _pause_after_release() -> Generator[None]:
                with inner_guard_factory():
                    yield
                # Still inside `_voice_write` (before `connection.__exit__`):
                # wait for the newly attached host thread to inspect SQLite so an
                # uncommitted UPDATE is caught immediately.
                assert offer_checked_db.wait(2.0)

            kwargs = {**kwargs, "hosting_guard": _pause_after_release}
        return orig_defer(*args, **kwargs)

    monkeypatch.setattr(store, "_connect", _traced_connect)
    monkeypatch.setattr(store, "defer_orphaned_promoted_displays", _wrapped_defer)

    offer_thread = threading.Thread(target=_offer_mid, daemon=True)
    offer_thread.start()
    try:
        service = _make_text_service(
            tmp_path,
            store,
            _SpyResponder("Reply after serialized defer"),
            hosted=dispatcher.hosts_session,
        )
        res = asyncio.run(
            asyncio.wait_for(
                service.turn("Follow-up during race", "en", session_id=sid_mid),
                timeout=5.0,
            )
        )
    finally:
        before_update_entered.set()
        offer_checked_db.set()
        offer_thread.join(timeout=5.0)
        assert not offer_thread.is_alive()

    assert before_update_entered.is_set()
    assert offer_started.is_set()
    assert isinstance(offer_outcome, Reserved)
    assert not reserved_before_update, (
        f"slot reserved before UPDATE ran while A1 ended {_read_outbox_state(a1_mid)!r} "
        f"and recoverable_answer_display()={store.recoverable_answer_display(sid_mid, gen_mid)!r}"
    )
    assert saw_hosting_guard
    assert state_at_offer_return == "deferred"
    assert recoverable_at_offer_return is None
    assert res.deferred is False
    assert res.reply == "Reply after serialized defer"
    assert _read_outbox_state(a1_mid) == "deferred"

    # Case 2: Offer arrives while deferral already holds SQLite's write lock and
    # reads candidates, before entering `hosting_guard`. Slot registration must
    # succeed immediately (no lock inversion), and A1 must stay pending and
    # recoverable for the newly attached host.
    dispatcher2 = _make_warm_dispatcher()
    state2 = dispatcher2._state  # pyright: ignore[reportPrivateUsage]
    sid_early, gen_early, a1_early = _seed_promoted_orphan(store, "race-early")
    armed_early = True
    early_outcome: OfferOutcome | None = None
    early_defer_count: int | None = None
    early_recoverable_id: int | None = None

    def _trace_early(sql: str) -> None:
        nonlocal armed_early, early_outcome
        if armed_early and "SELECT outbox.answer_id, outbox.publisher_owner" in sql:
            armed_early = False
            holder: list[OfferOutcome] = []

            def _run_offer() -> None:
                holder.append(
                    state2.offer(
                        Offer(
                            account=AccountId(DEFAULT_ACCOUNT_ID),
                            session=SessionId(sid_early),
                            pc_id=None,
                            ordering=None,
                            shows_ack=False,
                            now=0.0,
                        )
                    )
                )

            t = threading.Thread(target=_run_offer, daemon=True)
            t.start()
            t.join(timeout=2.0)
            assert not t.is_alive(), "state.offer blocked while reading candidate rows"
            early_outcome = holder[0]

    @contextmanager
    def _traced_connect_early() -> Generator[sqlite3.Connection, None, None]:
        with orig_connect() as conn:
            conn.set_trace_callback(_trace_early)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    def _defer_and_recover_early(*args: Any, **kwargs: Any) -> int:
        nonlocal early_defer_count, early_recoverable_id
        count = orig_defer(*args, **kwargs)
        if args and args[0] == sid_early and early_defer_count is None:
            early_defer_count = count
            rec = store.recoverable_answer_display(sid_early, gen_early)
            early_recoverable_id = None if rec is None else rec.turn_id
            if rec is not None:
                tok = uuid.uuid4().hex
                assert (
                    store.reserve_answer_display(sid_early, rec.turn_id, tok, gen_early)
                    == "reserved"
                )
                assert store.acknowledge_answer_display(
                    sid_early, rec.turn_id, tok, gen_early
                )
        return count

    monkeypatch.setattr(store, "_connect", _traced_connect_early)
    monkeypatch.setattr(
        store, "defer_orphaned_promoted_displays", _defer_and_recover_early
    )
    service2 = _make_text_service(
        tmp_path,
        store,
        _SpyResponder("Reply after early offer"),
        hosted=dispatcher2.hosts_session,
    )
    res2 = asyncio.run(
        asyncio.wait_for(
            service2.turn("Follow-up after early offer", "en", session_id=sid_early),
            timeout=5.0,
        )
    )
    assert isinstance(early_outcome, Reserved)
    assert early_defer_count == 0
    assert early_recoverable_id == a1_early
    assert _read_outbox_state(a1_early) == "delivered"
    assert res2.deferred is False
    assert res2.reply == "Reply after early offer"

    # Case 3: `app._account_hosts` / `app._account_hosting_lock` auto-discovery
    # and serialization of `recovery_started` and `session_bound`, plus fail-loud
    # `hosting_lock()` on an unlocked standalone `DispatchState`.
    from therapy.server import app as app_mod

    monkeypatch.setattr(store, "_connect", orig_connect)
    monkeypatch.setattr(store, "defer_orphaned_promoted_displays", orig_defer)
    with pytest.raises(RuntimeError, match="hosting_lock"):
        DispatchState(worker_count=1, resume_grace_s=0.0).hosting_lock()

    monkeypatch.setattr(app_mod, "_voice_gateway", None)
    with app_mod._account_hosting_lock():  # pyright: ignore[reportPrivateUsage]
        assert not app_mod._account_hosts(DEFAULT_ACCOUNT_ID, "missing")  # pyright: ignore[reportPrivateUsage]

    dispatcher3 = _make_warm_dispatcher()
    state3 = dispatcher3._state  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(app_mod, "_voice_gateway", dispatcher3)
    app_service = _make_text_service(
        tmp_path,
        store,
        _SpyResponder("Reply via app predicate"),
        hosted=app_mod._account_hosts,  # pyright: ignore[reportPrivateUsage]
    )
    discovered_guard = app_service._hosting_guard  # pyright: ignore[reportPrivateUsage]
    assert discovered_guard is not None

    unbound = state3.offer(
        Offer(
            account=AccountId(DEFAULT_ACCOUNT_ID),
            session=None,
            pc_id=None,
            ordering=OfferOrderingToken("page-unbound", 1),
            shows_ack=False,
            now=0.0,
        )
    )
    assert isinstance(unbound, Reserved)

    bind_done = threading.Event()
    recovery_done = threading.Event()
    with discovered_guard():
        bind_thread = threading.Thread(
            target=lambda: (
                state3.session_bound(unbound.slot, SessionId("bound-session")),
                bind_done.set(),
            ),
            daemon=True,
        )
        recovery_thread = threading.Thread(
            target=lambda: (
                state3.recovery_started(
                    AccountId(DEFAULT_ACCOUNT_ID),
                    SessionId("recovered-session"),
                    WorkerIndex(1),
                    PcId("recovery-claimant"),
                    v=0,
                ),
                recovery_done.set(),
            ),
            daemon=True,
        )
        bind_thread.start()
        recovery_thread.start()
        assert not bind_done.wait(0.15)
        assert not recovery_done.wait(0.15)
    bind_thread.join(timeout=2.0)
    recovery_thread.join(timeout=2.0)
    assert bind_done.is_set()
    assert recovery_done.is_set()
    assert app_mod._account_hosts(DEFAULT_ACCOUNT_ID, "bound-session")  # pyright: ignore[reportPrivateUsage]
    assert app_mod._account_hosts(DEFAULT_ACCOUNT_ID, "recovered-session")  # pyright: ignore[reportPrivateUsage]

    # Case 4: every remaining slot mutation (`answered`, `peer_connected`, `built`,
    # `committed`, `owner_left_softly`, `turns_answered`, `intake_dispatched`,
    # `departure_started`, `owner_left`) also serializes behind `hosting_lock()`.
    answered_done = threading.Event()
    with discovered_guard():
        ans_thread = threading.Thread(
            target=lambda: (
                state3.answered(unbound.slot, PcId("pc-unbound"), 1),
                answered_done.set(),
            ),
            daemon=True,
        )
        ans_thread.start()
        assert not answered_done.wait(0.15)
        slot_before = state3.slot(unbound.slot)
        assert slot_before is not None
        assert slot_before.state.name == "RESERVED"
    ans_thread.join(timeout=2.0)
    assert answered_done.is_set()
    slot_after = state3.slot(unbound.slot)
    assert slot_after is not None
    assert slot_after.state.name == "PENDING"

    step_actions: tuple[tuple[str, Callable[[], object]], ...] = (
        ("peer_connected", lambda: state3.peer_connected(unbound.slot, 2)),
        ("built", lambda: state3.built(unbound.slot, g=1, v=3, lease_g=1)),
        ("committed", lambda: state3.committed(unbound.slot, 4)),
        ("intake_dispatched", lambda: state3.intake_dispatched(unbound.slot, ("t-1",))),
        ("turns_answered", lambda: state3.turns_answered(unbound.slot, ("t-1",))),
    )
    for label, action in step_actions:
        step_done = threading.Event()

        def _run_step(
            fn: Callable[[], object] = action, ev: threading.Event = step_done
        ) -> None:
            fn()
            ev.set()

        with discovered_guard():
            step_thread = threading.Thread(target=_run_step, daemon=True)
            step_thread.start()
            assert not step_done.wait(0.1), f"{label} ran while hosting_lock was held"
        step_thread.join(timeout=2.0)
        assert step_done.is_set(), f"{label} never finished after releasing hosting_lock"

    # Exercise `owner_left` with a known page while the slot is LIVE so neither
    # `committed_slot()` nor `cancel_attempt()` acquires a nested lock; removing
    # `owner_left`'s outer `with self._hosting_lock:` flips `page_left` while held.
    live_before = state3.slot(unbound.slot)
    assert live_before is not None
    assert live_before.state.name == "LIVE"
    assert live_before.page_left is False
    owner_left_done = threading.Event()
    with discovered_guard():
        owner_left_thread = threading.Thread(
            target=lambda: (
                state3.owner_left(
                    AccountId(DEFAULT_ACCOUNT_ID),
                    page=PageRef("page-unbound", 1),
                    pc_id=PcId("pc-unbound"),
                    named_turn_ids=(),
                ),
                owner_left_done.set(),
            ),
            daemon=True,
        )
        owner_left_thread.start()
        assert not owner_left_done.wait(0.15), "owner_left ran while hosting_lock was held"
        live_during = state3.slot(unbound.slot)
        assert live_during is not None
        assert live_during.page_left is False
    owner_left_thread.join(timeout=2.0)
    assert owner_left_done.is_set()
    live_after = state3.slot(unbound.slot)
    assert live_after is not None
    assert live_after.page_left is True

    tail_actions: tuple[tuple[str, Callable[[], object]], ...] = (
        ("owner_left_softly", lambda: state3.owner_left_softly(unbound.slot, 5)),
        ("departure_started", lambda: state3.departure_started(unbound.slot, 6)),
    )
    for label, action in tail_actions:
        step_done = threading.Event()

        def _run_tail(
            fn: Callable[[], object] = action, ev: threading.Event = step_done
        ) -> None:
            fn()
            ev.set()

        with discovered_guard():
            step_thread = threading.Thread(target=_run_tail, daemon=True)
            step_thread.start()
            assert not step_done.wait(0.1), f"{label} ran while hosting_lock was held"
        step_thread.join(timeout=2.0)
        assert step_done.is_set(), f"{label} never finished after releasing hosting_lock"


def test_takeover_rechecks_pending_withdrawal_inside_write_lock(tmp_path: Path) -> None:
    """A takeover waiting behind `BEGIN IMMEDIATE` must recheck pending withdrawal intent
    after acquiring the write lock so it deletes the reservation instead of promoting it."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-takeover-race", "Spoken U1")
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Undelivered opening.",
        language="en",
        client_turn_ids=["c-takeover-race"],
        claim_token=tok1,
        publisher_owner=owner,
        lease_ttl_s=0.5,
    )
    assert stream is not None

    blocker = sqlite3.connect(store.db_path, isolation_level=None)
    started = threading.Event()
    result_box: list[Any] = []
    error_box: list[BaseException] = []

    def _run_takeover() -> None:
        started.set()
        try:
            result_box.append(
                store.takeover_reply_stream(
                    stream.stream_id,
                    publisher_owner=stream.publisher_owner,
                    lease_epoch=stream.lease_epoch,
                    owner_generation=stream.owner_generation,
                    interrupted_reason="lease_expired",
                    queue_display=False,
                    now=time.time() + 60.0,
                )
            )
        except BaseException as exc:
            error_box.append(exc)

    blocker.execute("BEGIN IMMEDIATE")
    worker = threading.Thread(target=_run_takeover, daemon=True)
    try:
        worker.start()
        assert started.wait(timeout=2.0)
        time.sleep(0.1)
        assert worker.is_alive(), "takeover returned before write lock was released"
        store.note_pending_reply_stream_withdrawal(
            stream.stream_id,
            publisher_owner=stream.publisher_owner,
            lease_epoch=stream.lease_epoch,
            owner_generation=stream.owner_generation,
        )
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert error_box == []
    assert result_box == [None]
    assert store.active_reply_streams(sid) == []
    assert _count_rows(store, "turns", "session_id = ? AND role = 'assistant'", (sid,)) == 0


def test_cross_process_reaper_honors_pending_withdrawal(tmp_path: Path) -> None:
    """Withdrawal intent recorded in one worker process must be honored by a second
    process reaping the expired lease."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-cross-proc", "Spoken U1")
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Cross-process withdrawn opening.",
        language="en",
        client_turn_ids=["c-cross-proc"],
        claim_token=tok1,
        publisher_owner=owner,
        lease_ttl_s=0.5,
    )
    assert stream is not None

    store.note_pending_reply_stream_withdrawal(
        stream.stream_id,
        publisher_owner=stream.publisher_owner,
        lease_epoch=stream.lease_epoch,
        owner_generation=stream.owner_generation,
    )

    reap_script = (
        "import json, sys, time; "
        "from pathlib import Path; "
        "from therapy.memory.store import MemoryStore; "
        "store = MemoryStore(Path(sys.argv[1])); "
        "promoted = store.reap_dead_reply_streams(now=time.time() + 60.0, queue_display=False); "
        "print(json.dumps(len(promoted)))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", reap_script, str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "0"
    assert store.active_reply_streams(sid) == []
    assert _count_rows(store, "turns", "session_id = ? AND role = 'assistant'", (sid,)) == 0


def test_high_volume_pending_withdrawals_are_not_evicted_before_commit(tmp_path: Path) -> None:
    """Recording more than 256 pending withdrawals must never evict an earlier live
    withdrawal marker before its reservation is deleted."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-high-vol", "Spoken U1")
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="First pending withdrawal.",
        language="en",
        client_turn_ids=["c-high-vol"],
        claim_token=tok1,
        publisher_owner=owner,
        lease_ttl_s=0.5,
    )
    assert stream is not None

    store.note_pending_reply_stream_withdrawal(
        stream.stream_id,
        publisher_owner=stream.publisher_owner,
        lease_epoch=stream.lease_epoch,
        owner_generation=stream.owner_generation,
    )
    for idx in range(260):
        store.note_pending_reply_stream_withdrawal(
            f"other-stream-{idx}",
            publisher_owner=owner,
            lease_epoch=1,
            owner_generation=stream.owner_generation,
        )

    promoted = store.reap_dead_reply_streams(now=time.time() + 60.0, queue_display=False)
    assert promoted == []
    assert store.active_reply_streams(sid) == []
    assert _count_rows(store, "turns", "session_id = ? AND role = 'assistant'", (sid,)) == 0


def test_revoked_write_fence_withdraw_does_not_publish_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker whose durable write fence has been revoked must not publish a pending
    withdrawal marker before hitting SQLite."""
    from therapy import write_fence

    store = MemoryStore(tmp_path)
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-revoked-fence", "Spoken U1")
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Opening from fenced worker.",
        language="en",
        client_turn_ids=["c-revoked-fence"],
        claim_token=tok1,
        publisher_owner=owner,
        lease_ttl_s=0.5,
    )
    assert stream is not None

    revoked_fence = write_fence.WriteFence()
    revoked_fence.revoke()
    monkeypatch.setattr(write_fence, "WRITES", revoked_fence)

    with pytest.raises(write_fence.DurableWritesRevoked):
        store.withdraw_reply_stream(
            stream.stream_id,
            publisher_owner=stream.publisher_owner,
            lease_epoch=stream.lease_epoch,
            owner_generation=stream.owner_generation,
        )

    marker_dir = tmp_path / ".pending-stream-withdrawals"
    assert not marker_dir.exists() or list(marker_dir.iterdir()) == []

    # A fresh unrevoked worker reaping the expired stream must still promote it
    # rather than observing a marker published after fence revocation.
    monkeypatch.setattr(write_fence, "WRITES", write_fence.WriteFence())
    promoted = store.reap_dead_reply_streams(now=time.time() + 60.0, queue_display=False)
    assert len(promoted) == 1
    assert promoted[0].inserted is True


def test_owner_erase_removes_pending_stream_withdrawal_markers(tmp_path: Path) -> None:
    """Owner erase (`DataSovereignty.delete_all`) must remove leftover pending
    stream-withdrawal marker files."""
    data = DataSovereignty(tmp_path)
    store = data.store
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-owner-erase", "Spoken U1")
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Opening before owner erase.",
        language="en",
        client_turn_ids=["c-owner-erase"],
        claim_token=tok1,
        publisher_owner=owner,
    )
    assert stream is not None
    store.note_pending_reply_stream_withdrawal(
        stream.stream_id,
        publisher_owner=stream.publisher_owner,
        lease_epoch=stream.lease_epoch,
        owner_generation=stream.owner_generation,
    )
    marker_dir = tmp_path / ".pending-stream-withdrawals"
    assert marker_dir.is_dir()
    assert list(marker_dir.iterdir()) != []

    data.delete_all()
    assert not marker_dir.exists()


def test_owner_erase_reports_partial_erase_when_pending_withdrawal_marker_cannot_be_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If removing pending withdrawal markers fails (e.g. unwritable directory),
    `DataSovereignty.delete_all` must raise `DataPartialErase` rather than silently succeeding."""
    import errno
    import shutil

    from therapy.data import DataPartialErase

    data = DataSovereignty(tmp_path)
    store = data.store
    sid = store.create_session()
    owner = publisher_identity(tmp_path)
    u1, tok1, _ = _seed_transcribed_voice_turn(store, sid, "c-owner-erase-fail", "Spoken U1")
    stream = store.reserve_reply_stream(
        sid,
        u1,
        committed_text="Opening before unwritable erase.",
        language="en",
        client_turn_ids=["c-owner-erase-fail"],
        claim_token=tok1,
        publisher_owner=owner,
    )
    assert stream is not None
    store.note_pending_reply_stream_withdrawal(
        stream.stream_id,
        publisher_owner=stream.publisher_owner,
        lease_epoch=stream.lease_epoch,
        owner_generation=stream.owner_generation,
    )
    marker_dir = tmp_path / ".pending-stream-withdrawals"
    assert marker_dir.is_dir()
    if os.geteuid() != 0:
        marker_dir.chmod(0o500)
    else:
        real_rmtree = shutil.rmtree

        def _deny_marker_rmtree(
            path: str | os.PathLike[str],
            ignore_errors: bool = False,
        ) -> None:
            if Path(os.fspath(path)).resolve() == marker_dir.resolve():
                if ignore_errors:
                    return
                raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
            real_rmtree(path, ignore_errors=ignore_errors)

        monkeypatch.setattr(shutil, "rmtree", _deny_marker_rmtree)
    try:
        with pytest.raises(DataPartialErase):
            data.delete_all()
        assert marker_dir.exists()
    finally:
        marker_dir.chmod(0o700)


def test_pending_withdrawal_marker_never_recreates_deleted_account_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent member erase deleting the account root right after an existence check
    must never have `note_pending_reply_stream_withdrawal` recreate the account directory."""
    import shutil

    account_root = tmp_path / "member-account"
    account_root.mkdir()
    store = MemoryStore(account_root)
    real_exists = Path.exists
    erased = False

    def racing_exists(self_path: Path) -> bool:
        nonlocal erased
        if not erased and self_path.resolve() == account_root.resolve():
            erased = True
            shutil.rmtree(account_root)
            return True
        return real_exists(self_path)

    monkeypatch.setattr(Path, "exists", racing_exists)
    # If the implementation does not call Path.exists() at all, delete directly first.
    store.note_pending_reply_stream_withdrawal(
        "stream-after-member-erase",
        publisher_owner="a" * 32,
        lease_epoch=1,
        owner_generation="gen-1",
    )
    if not erased:
        shutil.rmtree(account_root)
        store.note_pending_reply_stream_withdrawal(
            "stream-after-member-erase-2",
            publisher_owner="a" * 32,
            lease_epoch=1,
            owner_generation="gen-1",
        )
    monkeypatch.undo()
    assert not account_root.exists()


def test_finalizing_live_stream_can_latch_late_safety_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    user = store.add_turn(sid, "user", "text", "en", "Can we talk?")
    owner = publisher_identity(tmp_path)
    stream = store.reserve_reply_stream(
        sid, user, committed_text="I hear you.", language="en", publisher_owner=owner,
    )
    assert stream is not None
    assert not stream.safety_action
    result = store.finalize_reply_stream(
        stream.stream_id, publisher_owner=owner, lease_epoch=stream.lease_epoch,
        owner_generation=stream.owner_generation, safety_action=True, deliver_commits=False,
    )
    assert result is not None
    assert result.safety_action
    [pending] = store.pending_assistant_commits(session_id=sid)
    assert pending.safety_action
    received: list[AssistantTurnCommit] = []
    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=received.append),),
    )
    assert store.drain_assistant_commit_outbox(session_id=sid) == 1
    [commit] = received
    assert commit.turn_id == result.turn_id
    assert commit.safety_action
