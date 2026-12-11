"""Only a turn eligible for a worker can spend its placement allowance."""

import sqlite3
from collections.abc import Mapping
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from therapy import write_fence
from therapy.memory import store as memory
from therapy.memory.store import MemoryStore, VoiceIntakeRecord
from therapy.voice.recovery_policy import recovery_placement_budget_s

PCM = b"\x13\x00" * 16

type _SQLiteValue = str | int | float | bytes | None


def _pending(store: MemoryStore, turn: str) -> VoiceIntakeRecord:
    intake = store.voice_intake(turn)
    assert intake is not None
    assert (intake.state, intake.attempts, intake.pcm) == ("pending_transcription", 0, PCM)
    return intake


@pytest.mark.parametrize("place", [True, False], ids=["claim-when-next", "expire-when-next"])
def test_ordinally_blocked_work_carries_its_first_placement_window_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, place: bool,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    budget = recovery_placement_budget_s(memory.VOICE_INTAKE_CLAIM_LEASE_S)
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    session = uuid4().hex
    store.accept_voice_intake(session, "first", PCM, 16_000)
    first = store.claim_voice_intake("first", claimant="healthy", lease_seconds=2 * budget)
    assert first is not None
    assert first.claim_token is not None
    second = store.accept_voice_intake(session, "second", PCM, 16_000)

    now += budget + 1
    assert store.renew_voice_intake_claims([first.claim_token]) == 1
    assert store.claim_pending_voice_intakes(session, claimant="idle") == []
    assert store.voice_intake("second") == second, "the newer turn spent placement behind its predecessor"
    store = MemoryStore(tmp_path)
    assert store.finish_voice_intake("first", "unheard", claim_token=first.claim_token)
    assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == [session]
    _pending(store, "second")
    if place:
        now += budget - 1
        later = store.claim_voice_intake("second", claimant="next")
        assert later is not None
        assert later.attempts == 1
    else:
        now += budget
        assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == []
        expired = store.voice_intake("second")
        assert expired is not None
        assert (expired.status, expired.attempts, expired.pcm) == ("failed", 0, PCM)


def test_reopened_predecessor_pauses_but_cannot_refill_a_later_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    budget = recovery_placement_budget_s(memory.VOICE_INTAKE_CLAIM_LEASE_S)
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    session = uuid4().hex
    store.accept_voice_intake(session, "first", PCM, 16_000)
    first = store.claim_voice_intake("first", claimant="original")
    assert first is not None
    assert first.claim_token is not None
    assert store.finish_voice_intake("first", "failed", claim_token=first.claim_token)
    failed = store.voice_intake("first")
    assert failed is not None
    store.accept_voice_intake(session, "second", PCM, 16_000)

    now += budget / 2
    assert store.retry_failed_voice_intake(session, "first", revision=failed.revision) == "queued"
    resumed = store.claim_voice_intake("first", claimant="retry", lease_seconds=2 * budget)
    assert resumed is not None
    assert resumed.claim_token is not None
    now += budget
    assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == []
    _pending(store, "second")
    assert store.finish_voice_intake("first", "unheard", claim_token=resumed.claim_token)
    assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == [session]
    now += budget / 2
    assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == []
    expired = store.voice_intake("second")
    assert expired is not None
    assert (expired.status, expired.attempts, expired.pcm) == ("failed", 0, PCM)


@pytest.mark.parametrize(
    "transition", [
        "unheard", "canonical-binding", "reopened", "within-window",
        "canonical-binding-within", "reopened-within",
    ],
)
def test_placement_is_charged_from_the_writer_not_first_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transition: str,
) -> None:
    now = 100.0
    budget = recovery_placement_budget_s(memory.VOICE_INTAKE_CLAIM_LEASE_S)
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    writer = MemoryStore(tmp_path)
    session = writer.create_session()
    writer.accept_voice_intake(session, "first", PCM, 16_000)
    first = writer.claim_voice_intake("first", claimant="owner", lease_seconds=2 * budget)
    assert first is not None
    token = first.claim_token
    assert token is not None
    if transition.startswith("reopened"):
        assert writer.finish_voice_intake("first", "failed", claim_token=token)
        failed = writer.voice_intake("first")
        assert failed is not None
        writer.accept_voice_intake(session, "second", PCM, 16_000)
        now += budget / 2
        assert writer.retry_failed_voice_intake(session, "first", revision=failed.revision) == "queued"
        first = writer.claim_voice_intake("first", claimant="owner-retry", lease_seconds=2 * budget)
        assert first is not None
        token = first.claim_token
        assert token is not None
    else:
        writer.accept_voice_intake(session, "second", PCM, 16_000)

    # This interval exceeds the placement allowance but A still owns the ordinal head.
    now += 1.5 * budget
    _pending(writer, "second")
    assert writer.claim_pending_voice_intakes(session, claimant="blocked") == []
    if transition.startswith("canonical-binding"):
        question = writer.add_turn_once(
            session, "user", "voice", "en", "first", client_turn_id="first", voice_intake_claim=token,
        )
        reply = writer.commit_answer(session, question.turn_id, "voice", "en", "answer", claims={"first": token})
        assert reply.verdict == "won"
        assert not reply.has_audio
    else:
        assert writer.finish_voice_intake("first", "unheard", claim_token=token)
    writer.invalidate_connections()
    # No reader or reaper runs between the writer transition and this later claimer.
    if transition in {"unheard", "canonical-binding"}:
        now += 1.25 * budget
    elif transition == "reopened-within":
        now += budget / 4
    else:
        now += 0.75 * budget
    successor = MemoryStore(tmp_path)
    claimed = successor.claim_voice_intake("second", claimant="successor")
    if "within" in transition:
        assert claimed is not None, "genuine blocking consumed the successor's placement window"
        assert (claimed.attempts, claimed.pcm) == (1, PCM)
        return

    assert claimed is None, "discovery refunded time that was already eligible"
    failed = successor.voice_intake("second")
    assert failed is not None
    assert (failed.status, failed.attempts, failed.pcm) == ("failed", 0, PCM)
    assert successor.retry_failed_voice_intake(session, "second", revision=failed.revision - 1) == "conflict"
    assert successor.retry_failed_voice_intake(session, "second", revision=failed.revision) == "queued"
    retried = successor.claim_voice_intake("second", claimant="explicit-retry")
    assert retried is not None
    assert (retried.attempts, retried.pcm) == (1, PCM)


def test_return_to_placement_behind_a_reopened_predecessor_starts_paused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    budget = recovery_placement_budget_s(memory.VOICE_INTAKE_CLAIM_LEASE_S)
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store = MemoryStore(tmp_path)
    session = store.create_session()
    store.accept_voice_intake(session, "first", PCM, 16_000)
    first = store.claim_voice_intake("first", claimant="first-owner")
    assert first is not None
    assert first.claim_token is not None
    assert store.finish_voice_intake("first", "failed", claim_token=first.claim_token)
    failed = store.voice_intake("first")
    assert failed is not None
    store.accept_voice_intake(session, "second", PCM, 16_000)
    second = store.claim_voice_intake("second", claimant="second-owner", lease_seconds=2 * budget)
    assert second is not None
    assert second.claim_token is not None
    assert store.retry_failed_voice_intake(session, "first", revision=failed.revision) == "queued"
    first = store.claim_voice_intake("first", claimant="first-retry", lease_seconds=2 * budget)
    assert first is not None
    assert first.claim_token is not None

    assert store.release_voice_intake("second", claim_token=second.claim_token)
    now += 1.25 * budget
    assert store.finish_voice_intake("first", "unheard", claim_token=first.claim_token)
    now += budget / 2
    second = store.claim_voice_intake("second", claimant="successor")
    assert second is not None, "release started charging while the recording was still blocked"
    assert (second.attempts, second.pcm) == (2, PCM)


def test_legacy_unblock_without_a_writer_timestamp_gets_no_invented_credit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    budget = recovery_placement_budget_s(memory.VOICE_INTAKE_CLAIM_LEASE_S)
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    original = MemoryStore(tmp_path)
    session = original.create_session()
    original.accept_voice_intake(session, "first", PCM, 16_000)
    original.accept_voice_intake(session, "second", PCM, 16_000)
    # An old writer could leave a pause open after terminalizing the blocker.
    with closing(sqlite3.connect(original.db_path)) as connection, connection:
        connection.execute(
            "UPDATE voice_intake SET state = 'unheard', pcm = X'' WHERE client_turn_id = 'first'",
        )
    original.invalidate_connections()
    now += 1.25 * budget
    store = MemoryStore(tmp_path)
    assert store.claim_voice_intake("second", claimant="after-restart") is None, (
        "a historically stranded pause manufactured a fresh allowance"
    )
    failed = store.voice_intake("second")
    assert failed is not None
    assert (failed.status, failed.attempts, failed.pcm) == ("failed", 0, PCM)


def test_settling_the_blocker_cannot_dispatch_a_successor_with_no_time_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    budget = recovery_placement_budget_s(memory.VOICE_INTAKE_CLAIM_LEASE_S)
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store = MemoryStore(tmp_path)
    session = store.create_session()
    store.accept_voice_intake(session, "first", PCM, 16_000)
    first = store.claim_voice_intake("first", claimant="owner")
    assert first is not None
    assert first.claim_token is not None
    assert store.finish_voice_intake("first", "failed", claim_token=first.claim_token)
    failed = store.voice_intake("first")
    assert failed is not None
    store.accept_voice_intake(session, "second", PCM, 16_000)
    now += budget
    assert store.retry_failed_voice_intake(session, "first", revision=failed.revision) == "queued"
    now += budget
    assert store.claim_pending_voice_intakes(session, claimant="discover-and-claim") == [], (
        "one transaction settled the blocker and dispatched a successor with no remaining time"
    )
    store.sessions_owing_voice_work(datetime.fromtimestamp(now, UTC), None, 1)
    second = store.voice_intake("second")
    assert second is not None
    assert (second.status, second.attempts, second.pcm) == ("failed", 0, PCM)


def test_the_ordinal_writer_looks_up_only_the_indexed_session_head(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    with closing(sqlite3.connect(store.db_path)) as connection:
        query = memory._ORDINAL_HEAD  # pyright: ignore[reportPrivateUsage]
        plan = [str(row[3]) for row in connection.execute("EXPLAIN QUERY PLAN " + query, {"session": "unused"})]
    assert any("voice_intake_ordinal_head_idx (session_id=?)" in row for row in plan), plan
    assert all("SCAN" not in row and "TEMP B-TREE" not in row for row in plan), plan


def test_a_revoked_boot_cannot_install_the_voice_authority_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial = MemoryStore(tmp_path)
    indexes = ("voice_intake_answer_idx", "voice_intake_ordinal_head_idx")
    with closing(sqlite3.connect(initial.db_path)) as connection, connection:
        connection.execute("DROP INDEX voice_intake_answer_idx")
        connection.execute("DROP INDEX voice_intake_ordinal_head_idx")
    initial.invalidate_connections()
    fence = write_fence.WriteFence()
    execute = sqlite3.Connection.execute

    def revoke_after_schema_read(
        connection: sqlite3.Connection,
        sql: str,
        parameters: tuple[_SQLiteValue, ...] | Mapping[str, _SQLiteValue] = (),
        /,
    ) -> sqlite3.Cursor:
        result = execute(connection, sql, parameters)
        if sql == "PRAGMA table_info(voice_intake)":
            fence.revoke()
        return result

    refused = False
    with monkeypatch.context() as cut:
        cut.setattr(write_fence, "WRITES", fence)
        cut.setattr(write_fence.FencedConnection, "execute", revoke_after_schema_read)
        try:
            MemoryStore(tmp_path)
        except write_fence.DurableWritesRevoked:
            refused = True
    query = "SELECT name FROM sqlite_master WHERE type = 'index' AND name IN (?, ?) ORDER BY name"
    with closing(sqlite3.connect(initial.db_path)) as connection:
        assert connection.execute(query, indexes).fetchall() == [], "revoked DDL escaped the process fence"
    assert refused, "the revoked boot did not surface an authority failure"
    current = MemoryStore(tmp_path)
    with closing(sqlite3.connect(current.db_path)) as connection:
        assert connection.execute(query, indexes).fetchall() == [(index,) for index in indexes]
