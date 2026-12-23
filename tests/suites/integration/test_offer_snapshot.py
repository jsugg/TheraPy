"""Host HTTP contracts for an offer's read snapshot and response boundary."""

import asyncio
import io
import json
import sqlite3
import sys
import threading
from collections.abc import AsyncGenerator, Callable, Collection, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import httpx
import pytest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from therapy.memory import MemoryStore
from therapy.memory.store import RowDict, resume_window_secs
from therapy.observability import telemetry
from therapy.observability.model import WorkloadClass
from therapy.server import app as server
from therapy.server.offer_snapshot import OfferSnapshotReader
from therapy.voice.contracts import (
    EphemeralSession,
    OfferOrderingToken,
    SessionTarget,
    WebRTCAnswer,
    WebRTCOffer,
)

_OFFER = {"type": "offer", "sdp": "fixture"}


class _Gateway:
    async def negotiate(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        ordering: OfferOrderingToken | None = None,
    ) -> WebRTCAnswer:
        return WebRTCAnswer(type="answer", sdp="fixture", pc_id="peer")

    async def close(self) -> None:
        pass


@asynccontextmanager
async def _serving(
    monkeypatch: pytest.MonkeyPatch, *, asgi: ASGIApp = server.app
) -> AsyncGenerator[httpx.AsyncClient]:
    warmed = asyncio.Event()

    async def gateway_ready() -> None:
        monkeypatch.setattr(server, "_voice_gateway", _Gateway())

    async def freeze() -> None:
        asyncio.get_running_loop().call_soon(warmed.set)

    async def no_catch_up() -> list[str]:
        return []

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_GC_FREEZE", "0")
    monkeypatch.setattr(server, "_prewarm_done", False)
    monkeypatch.setattr(server, "_start_the_worker_pool", lambda: None)
    monkeypatch.setattr(server, "_bring_the_voice_gateway_up", gateway_ready)
    monkeypatch.setattr(server, "_warm_the_sentence_splitter", lambda: None)
    monkeypatch.setattr(server, "_freeze_the_startup_heap", freeze)
    monkeypatch.setattr(server, "_catch_up_on_finalization", no_catch_up)
    store_factory = server._store  # pyright: ignore[reportPrivateUsage]
    store_factory.cache_clear()
    try:
        async with server.lifespan(server.app):
            await warmed.wait()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=asgi), base_url="http://therapy"
            ) as client:
                yield client
    finally:
        store_factory.cache_clear()


def test_offer_snapshot_does_not_wait_on_realtime_and_fresh_reads_nothing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    store.add_turn(session, "user", "text", "en", "Kept")

    async def exercise() -> None:
        async with _serving(monkeypatch) as http:
            live_store = server._store  # pyright: ignore[reportPrivateUsage]
            store_reads: list[str] = []
            pool_for = telemetry.executor_for
            entered = asyncio.Event()
            release = threading.Event()
            reading = asyncio.Event()
            release_read = threading.Event()
            loop = asyncio.get_running_loop()

            def get_store() -> MemoryStore:
                name = threading.current_thread().name
                store_reads.append(name)
                assert name.startswith("offer-snapshot"), "snapshot did not leave the loop"
                loop.call_soon_threadsafe(reading.set)
                release_read.wait()
                return live_store()

            def park() -> None:
                loop.call_soon_threadsafe(entered.set)
                release.wait()

            def pool_for_offer(workload: WorkloadClass) -> ThreadPoolExecutor:
                # RED at submission, without waiting for timeout behind the parked slot.
                assert workload is not WorkloadClass.REALTIME, "offer joined the shared queue"
                return pool_for(workload)

            with ThreadPoolExecutor(max_workers=1) as realtime:
                parked = realtime.submit(park)
                try:
                    await entered.wait()
                    with monkeypatch.context() as parked_pool:
                        parked_pool.setattr(server, "_store", get_store)
                        parked_pool.setitem(telemetry._executors, WorkloadClass.REALTIME, realtime)  # pyright: ignore[reportPrivateUsage]
                        parked_pool.setattr(telemetry, "executor_for", pool_for_offer)
                        offer = asyncio.create_task(http.post(f"/api/offer?session={session}", json=_OFFER))
                        reader_entered = asyncio.create_task(reading.wait())
                        try:
                            done, _ = await asyncio.wait(
                                {offer, reader_entered}, return_when=asyncio.FIRST_COMPLETED
                            )
                            if offer in done:
                                raise AssertionError(f"offer ended before store entry: {await offer}")
                            assert (await http.get("/health")).status_code == 200
                        finally:
                            release_read.set()
                            reader_entered.cancel()
                            await asyncio.gather(reader_entered, return_exceptions=True)
                        resumed = await offer
                        assert resumed.status_code == 200
                        assert len(store_reads) == 1
                        assert store_reads[0].startswith("offer-snapshot")
                        store_reads.clear()
                        snapshot_reads: list[str] = []
                        orig_transcript = MemoryStore.session_transcript
                        orig_resume = MemoryStore.resume_candidate

                        def spy_transcript(
                            self: MemoryStore, *args: object, **kwargs: object
                        ) -> list[RowDict]:
                            snapshot_reads.append("transcript")
                            return orig_transcript(self, *args, **kwargs)  # pyright: ignore[reportArgumentType]

                        def spy_resume(
                            self: MemoryStore, *args: object, **kwargs: object
                        ) -> str | None:
                            snapshot_reads.append("resume")
                            return orig_resume(self, *args, **kwargs)  # pyright: ignore[reportArgumentType]

                        parked_pool.setattr(MemoryStore, "session_transcript", spy_transcript)
                        parked_pool.setattr(MemoryStore, "resume_candidate", spy_resume)
                        fresh = await http.post("/api/offer?new_session=1", json=_OFFER)
                        assert fresh.status_code == 200
                        assert all(name.startswith("offer-snapshot") for name in store_reads)
                        assert not snapshot_reads
                        assert "voice_intakes" not in fresh.json()
                        assert not parked.done()
                finally:
                    release_read.set()
                    release.set()

    asyncio.run(exercise())


def test_a_resume_reads_one_wal_snapshot_and_returns_intake_state(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session("nico")
    store.add_turn(session, "user", "text", "en", "Before")
    intake = store.accept_voice_intake(session, "recording", b"\x16\x00", 16_000)
    transcript = MemoryStore.session_transcript
    commits: list[str] = []

    def transcript_then_commit(
        self: MemoryStore, session_id: str, *, limit: int | None = None,
    ) -> list[RowDict]:
        rows = transcript(self, session_id, limit=limit)
        with closing(sqlite3.connect(data_dir / "therapy-v2.db", timeout=0)) as writer, writer:
            writer.execute("UPDATE turns SET text = 'After' WHERE session_id = ?", (session_id,))
            writer.execute(
                "UPDATE voice_intake SET state = 'failed', revision = revision + 1 WHERE session_id = ?",
                (session_id,),
            )
        commits.append(session_id)
        return rows

    async def exercise() -> None:
        async with _serving(monkeypatch) as http:
            monkeypatch.setattr(MemoryStore, "session_transcript", transcript_then_commit)
            response = await http.post(f"/api/offer?session={session}&new_session=1", json=_OFFER)
            assert response.status_code == 200
            answer = response.json()
            assert answer["session_id"] == session
            assert answer["persona"] == "nico"
            assert [turn["text"] for turn in answer["turns"]] == ["Before"]
            # Mutation: dropping BEGIN shows the new intake beside the old transcript.
            assert [(row["status"], row["revision"]) for row in answer.get("voice_intakes", ())] == [
                ("processing", intake.revision)
            ]
            assert commits == [session]
            current = store.voice_intake("recording")
            assert current is not None
            assert current.revision == intake.revision + 1

    asyncio.run(exercise())


def test_a_long_resume_limits_both_store_reads_before_a_second_offer(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared reader projects only the two tail windows, not the whole history."""
    store = MemoryStore(data_dir)
    large, small = store.create_session(), store.create_session()
    # More than two full wire windows; insertion order intentionally differs from presentation.
    window = 40
    history = 3 * window + 1
    when = "2026-01-01T00:00:00+00:00"
    with closing(sqlite3.connect(data_dir / "therapy-v2.db")) as writer, writer:
        writer.executemany(
            "INSERT INTO turns(session_id, ts, role, modality, language, text, presentation_seq)"
            " VALUES (?, ?, 'user', 'text', 'en', ?, ?)",
            [(large, when, f"line {i}", i) for i in reversed(range(1, history + 1))],
        )
        writer.executemany(
            "INSERT INTO voice_intake(client_turn_id, session_id, session_ordinal, pcm,"
            " sample_rate, sample_count, sha256, state, created_at, updated_at, presentation_seq)"
            " VALUES (?, ?, ?, X'', 16000, 1, 'fixture', 'completed', ?, ?, ?)",
            [(f"voice-{i}", large, i, when, when, i) for i in range(1, history + 1)],
        )
    store.add_turn(small, "user", "text", "en", "small history")

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered, second_submitted = asyncio.Event(), asyncio.Event()
        release = threading.Event()
        sizes: list[tuple[str, str, int]] = []
        actual_read = OfferSnapshotReader.read
        actual_turns, actual_intakes = MemoryStore.session_transcript, MemoryStore.session_voice_intakes
        submissions = 0

        async def submitted[R](reader: OfferSnapshotReader, snapshot: Callable[[], R]) -> R:
            nonlocal submissions
            submissions += 1
            if submissions == 2:
                second_submitted.set()
            return await actual_read(reader, snapshot)

        def turns(
            db: MemoryStore, session: str, *, limit: int | None = None,
            include_audio_duration: bool = True,
        ) -> list[RowDict]:
            rows = actual_turns(
                db, session, limit=limit, include_audio_duration=include_audio_duration
            )
            sizes.append(("turns", session, len(rows)))
            if session == large:
                loop.call_soon_threadsafe(entered.set)
                release.wait()
            return rows

        def intakes(
            db: MemoryStore, session: str, *, limit: int | None = None,
            after: int | None = None, naming: Collection[str] = (),
        ) -> list[RowDict]:
            rows = actual_intakes(db, session, limit=limit, after=after, naming=naming)
            sizes.append(("intakes", session, len(rows)))
            return rows

        async with _serving(monkeypatch) as http:
            monkeypatch.setattr(OfferSnapshotReader, "read", submitted)
            monkeypatch.setattr(MemoryStore, "session_transcript", turns)
            monkeypatch.setattr(MemoryStore, "session_voice_intakes", intakes)
            # The offer body allowance is a test hang guard, not an AC-12 latency assertion.
            async with asyncio.timeout(server._OFFER_BODY_DEADLINE_S):  # pyright: ignore[reportPrivateUsage]
                first = asyncio.create_task(http.post(f"/api/offer?session={large}", json=_OFFER))
                try:
                    await entered.wait()
                    second = asyncio.create_task(http.post(f"/api/offer?session={small}", json=_OFFER))
                    await second_submitted.wait()
                finally:
                    release.set()
                resumed, next_offer = await asyncio.gather(first, second)
        assert resumed.status_code == next_offer.status_code == 200
        assert sizes == [
            ("turns", large, window), ("intakes", large, window),
            ("turns", small, 1), ("intakes", small, 0),
        ]
        assert [item["text"] for item in resumed.json()["turns"]] == [
            f"line {i}" for i in range(history - window + 1, history + 1)
        ]
        assert [item["ordinal"] for item in resumed.json()["voice_intakes"]] == list(
            range(history - window + 1, history + 1)
        )
        assert [item["text"] for item in next_offer.json()["turns"]] == ["small history"]

    asyncio.run(exercise())


def test_implicit_resume_walks_indexed_latest_rows_before_the_queued_explicit_offer(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measure candidate work despite newer unfinalized shells and a queued offer."""
    store = MemoryStore(data_dir)
    small, large = store.create_session(), store.create_session()
    store.add_turn(small, "user", "text", "en", "small history")
    window = 40
    # A wire window of full windows makes a full scan visibly larger than returning one row.
    history = window * window
    now = datetime.now(UTC)
    stale = (now - timedelta(seconds=2 * resume_window_secs())).isoformat()
    viable_at = now.isoformat()
    # Non-viable rows are newer than the only recent viable intake.
    invalid_at = (now + timedelta.resolution).isoformat()
    path = data_dir / "therapy-v2.db"
    shells = [uuid4().hex for _ in range(history)]
    with closing(sqlite3.connect(path)) as writer, writer:
        writer.executemany(
            "INSERT INTO sessions(id, started_at, ended_at) VALUES (?, ?, ?)",
            [(uuid4().hex, invalid_at, invalid_at) for _ in range(history)],
        )
        writer.executemany(
            "INSERT INTO sessions(id, started_at) VALUES (?, ?)",
            [(shell, invalid_at) for shell in shells],
        )
        # Cycle through empty, unheard and legacy empty-failed shells with no turns.
        shell_kinds = (None, "unheard", "failed")
        writer.executemany(
            "INSERT INTO voice_intake(client_turn_id, session_id, session_ordinal, pcm,"
            " sample_rate, sample_count, sha256, state, created_at, updated_at, presentation_seq)"
            " VALUES (?, ?, 1, X'', 16000, 1, 'fixture', ?, ?, ?, 1)",
            [(f"shell-{shell}", shell, kind, invalid_at, invalid_at)
             for index, shell in enumerate(shells) if (kind := shell_kinds[index % len(shell_kinds)]) is not None],
        )
        writer.execute("UPDATE sessions SET started_at = ? WHERE id = ?", (viable_at, large))
        writer.execute("UPDATE sessions SET started_at = ? WHERE id = ?", (stale, small))
        writer.executemany(
            "INSERT INTO turns(session_id, ts, role, modality, language, text, presentation_seq)"
            " VALUES (?, ?, 'user', 'text', 'en', ?, ?)",
            [(large, stale, f"before {i}", i) for i in reversed(range(1, history + 1))],
        )
        writer.executemany(
            "INSERT INTO voice_intake(client_turn_id, session_id, session_ordinal, pcm,"
            " sample_rate, sample_count, sha256, state, created_at, updated_at, presentation_seq)"
            " VALUES (?, ?, ?, X'', 16000, 1, 'fixture', ?, ?, ?, ?)",
            [(f"invalid-{i}", large, i, "unheard" if i % 2 else "failed", invalid_at, invalid_at, i)
             for i in range(1, history + 1)],
        )
        # A recent retained failure is still viable for Retry, unlike a legacy empty failure.
        writer.execute(
            "INSERT INTO voice_intake(client_turn_id, session_id, session_ordinal, pcm,"
            " sample_rate, sample_count, sha256, state, created_at, updated_at, presentation_seq)"
            " VALUES ('retained', ?, ?, X'1000', 16000, 1, 'fixture', 'failed', ?, ?, ?)",
            (large, history + 1, viable_at, viable_at, history + 1),
        )

    actual_snapshot = MemoryStore.read_snapshot
    expected = {
        "select id from sessions": "sessions_eligible_resume_idx",
        "select ts from turns": "turns_implicit_resume_activity_idx",
        "select created_at from voice_intake": "voice_intake_implicit_resume_activity_idx",
    }
    measurements: list[tuple[str, str, int]] = []

    @contextmanager
    def measured_snapshot(db: MemoryStore) -> Generator[None]:
        active: str | None = None
        statements: dict[str, str] = {}
        steps: dict[str, int] = {}

        def trace(sql: str) -> None:
            nonlocal active
            normalized = " ".join(sql.lower().split())
            active = next((key for key in expected if normalized.startswith(key)), None)
            if "order by turns.presentation_seq desc, turns.id desc limit" in normalized:
                active = "turn-tail"
            elif "order by session_ordinal desc limit" in normalized:
                active = "intake-tail"
            if active is not None:
                statements[active] = sql
                steps[active] = 0

        def step() -> int:
            if active is not None:
                steps[active] += 1
            return 0

        with actual_snapshot(db), db._connect() as reader:  # pyright: ignore[reportPrivateUsage]
            reader.set_trace_callback(trace)
            reader.set_progress_handler(step, 1)
            try:
                yield
            finally:
                reader.set_progress_handler(None, 0)
                reader.set_trace_callback(None)
                for selector, sql in statements.items():
                    plan = " | ".join(str(row[3]) for row in reader.execute("EXPLAIN QUERY PLAN " + sql))
                    measurements.append((selector, plan, steps[selector]))

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered, queued = asyncio.Event(), asyncio.Event()
        release = threading.Event()
        actual_turns = MemoryStore.session_transcript
        actual_submit = OfferSnapshotReader.read
        reader_visits: list[str] = []
        submissions = 0

        async def submit[R](reader: OfferSnapshotReader, snapshot: Callable[[], R]) -> R:
            nonlocal submissions
            submissions += 1
            if submissions == 2:
                queued.set()
            return await actual_submit(reader, snapshot)

        def transcript(db: MemoryStore, session: str, *, limit: int | None = None) -> list[RowDict]:
            reader_visits.append(session)
            if session == large:
                loop.call_soon_threadsafe(entered.set)
                release.wait()
            return actual_turns(db, session, limit=limit)

        async with _serving(monkeypatch) as http:
            monkeypatch.setattr(MemoryStore, "read_snapshot", measured_snapshot)
            monkeypatch.setattr(MemoryStore, "session_transcript", transcript)
            monkeypatch.setattr(OfferSnapshotReader, "read", submit)
            async with asyncio.timeout(server._OFFER_BODY_DEADLINE_S):  # pyright: ignore[reportPrivateUsage]
                implicit = asyncio.create_task(http.post("/api/offer", json=_OFFER))
                entered_task = asyncio.create_task(entered.wait())
                try:
                    done, _ = await asyncio.wait({implicit, entered_task}, return_when=asyncio.FIRST_COMPLETED)
                    if implicit in done:
                        raise AssertionError(f"the implicit offer did not enter the resolved large view: {await implicit}")
                    explicit = asyncio.create_task(http.post(f"/api/offer?session={small}", json=_OFFER))
                    await queued.wait()
                    assert reader_visits == [large], "the queued offer entered the active reader's view"
                    with closing(sqlite3.connect(path, timeout=0)) as writer, writer:
                        writer.execute("UPDATE turns SET text = 'after' WHERE session_id = ?", (large,))
                        writer.execute("UPDATE voice_intake SET state = 'unheard', pcm = X'' WHERE client_turn_id = 'retained'")
                finally:
                    release.set()
                    entered_task.cancel()
                    await asyncio.gather(entered_task, return_exceptions=True)
                implicit_response, explicit_response = await asyncio.gather(implicit, explicit)

        assert implicit_response.status_code == explicit_response.status_code == 200
        big = implicit_response.json()
        assert big["session_id"] == large
        assert [row["text"] for row in big["turns"]] == [
            f"before {i}" for i in range(history - window + 1, history + 1)
        ]
        assert len(big["voice_intakes"]) == window
        retained = big["voice_intakes"][-1]
        assert (retained["turn_id"], retained["status"], retained["retryable"]) == ("retained", "failed", True)
        assert explicit_response.json()["session_id"] == small
        assert [row["text"] for row in explicit_response.json()["turns"]] == ["small history"]
        assert reader_visits == [large, small]
        with actual_snapshot(store):
            assert store.resume_candidate(resume_window_secs()) is None, "the concurrent write did not age out the candidate"

    asyncio.run(exercise())
    assert [selector for selector, _plan, _steps in measurements] == [
        *expected, "turn-tail", "intake-tail", "turn-tail", "intake-tail",
    ]
    print(f"implicit resume and queued explicit offer: {measurements!r}")
    for selector, plan, steps in measurements:
        if selector in expected:
            assert expected[selector] in plan, f"{selector} did not use its bounded index: {measurements!r}"
        assert "TEMP B-TREE" not in plan, f"{selector} sorted an unbounded candidate set: {plan}"
        # Even one instruction per history row is already an unbounded scan.
        assert 0 < steps < history, f"{selector} inspected history-scale work: {steps}"


def test_offer_timing_reaches_final_asgi_send(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    session = MemoryStore(data_dir).create_session()
    ticks: Iterator[int] = iter(range(6))
    timing = sys.modules.get("therapy.voice.offer_timing")
    if timing is not None:
        monkeypatch.setattr(timing, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks)))

    def events() -> list[dict[str, object]]:
        return [cast(dict[str, object], json.loads(line)) for line in broad_log.getvalue().splitlines()]

    def phases() -> list[dict[str, object]]:
        return [row for row in events() if row.get("event.name") == "voice.offer_timing"]

    async def observed(scope: Scope, receive: Receive, send: Send) -> None:
        async def deliver(message: Message) -> None:
            if message["type"] == "http.response.body" and not message.get("more_body"):
                assert not any(row["operation"] == "response_complete" for row in phases())
            await send(message)

        await server.app(scope, receive, deliver)

    async def exercise() -> None:
        async with _serving(monkeypatch, asgi=observed) as http:
            assert [row["event.name"] for row in events() if row.get("event.name") == "voice.offer_snapshot_ready"] == [
                "voice.offer_snapshot_ready"
            ], "the dedicated reader had not entered before readiness"
            response = await http.post(f"/api/offer?session={session}", json=_OFFER)
            assert response.status_code == 200
            notices = phases()
            assert [row["operation"] for row in notices] == [
                "snapshot_submitted", "snapshot_entered", "snapshot_exited",
                "handler_complete", "response_started", "response_complete",
            ]
            trace = response.headers["X-Therapy-Offer-Trace"]
            assert {row["trace_id"] for row in notices} == {trace}
            assert [row["monotonic_ns"] for row in notices] == list(range(6))

    asyncio.run(exercise())


def test_materializing_explicit_session_is_rechecked_outside_the_old_view(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual materialization outranks a stale loop-owned capability."""
    writer = MemoryStore(data_dir)
    session = uuid4().hex
    original = MemoryStore.has_session
    materialized = False

    def read_then_materialize(self: MemoryStore, session_id: str) -> bool:
        nonlocal materialized
        present = original(self, session_id)
        if not materialized and session_id == session:
            assert not present
            materialized = writer.ensure_session(session, persona="nico")
        return present

    def ephemeral(
        self: _Gateway, session_id: str, *, account_id: str
    ) -> EphemeralSession | None:
        del account_id
        return EphemeralSession("luna") if session_id == session else None

    async def exercise() -> None:
        async with _serving(monkeypatch) as http:
            monkeypatch.setattr(MemoryStore, "has_session", read_then_materialize)
            monkeypatch.setattr(_Gateway, "ephemeral_session", ephemeral, raising=False)
            response = await http.post(f"/api/offer?session={session}", json=_OFFER)
            assert response.status_code == 200
            assert materialized
            assert response.json()["persona"] == "nico"

    asyncio.run(exercise())
