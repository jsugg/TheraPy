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
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from tests.suites.unit.test_data_operations import BOOT
from tests.suites.unit.test_data_operations import ownership as ownership
from therapy import data_operations as operations
from therapy import extensions
from therapy.data import DataSovereignty
from therapy.dialogue.text_turn import TextTurnService
from therapy.extensions import AssistantTurnCommit, WorkerPolicy
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.user_model import UserModel
from therapy.memory.display_lease import publisher_alive, publisher_identity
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
from therapy.voice.recovery_policy import VOICE_RECOVERY_ATTEMPTS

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
    hosted: bool = False,
) -> TextTurnService:
    model = UserModel(root)
    context = ContextAssembler(model, store)

    def _empty_assemble(
        _topic: str, _session: str, *, require_stored_session: bool = False
    ) -> dict[str, object]:
        assert require_stored_session
        return {}

    context.assemble = _empty_assemble  # type: ignore[method-assign]
    return TextTurnService(
        store=store,
        model=model,
        context=context,
        responder=responder,
        is_session_hosted=lambda _owner, _sid: hosted,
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
            safety_action=True,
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

    # Extension commit hook received A1 with safety_action=True (and A2 with False).
    a1_commits = [c for c in commits if c.turn_id == a1["id"]]
    assert len(a1_commits) == 1
    assert a1_commits[0].safety_action is True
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
    assert store.reserve_answer_display(sid, a1["id"], tok_a, gen) == "reserved"

    # Simulate A1's display publisher dying before ack: recoverable_answer_display(before=c1_id) finds A1!
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE answer_display_outbox SET publisher_owner = ? WHERE answer_id = ?",
            (uuid.uuid4().hex, a1["id"]),
        )
    recoverable = store.recoverable_answer_display(sid, gen, before=c1_id)
    assert recoverable is not None
    assert recoverable.turn_id == a1["id"]

    tok_a2 = uuid.uuid4().hex
    assert store.reserve_answer_display(sid, a1["id"], tok_a2, gen) == "reserved"
    assert store.acknowledge_answer_display(sid, a1["id"], tok_a2, gen)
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
        safety_action=True,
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
    assert event.safety_action is True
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
    assert received[0].safety_action is True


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

