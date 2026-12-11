"""Decode-start receipt authority through the live scheduler and SQLite."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable, Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import pytest
from pipecat.frames.frames import Frame, StartFrame, VADUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from therapy.acceptance import AcceptanceEmbedding
from therapy.inference import client
from therapy.inference.decode_progress import WEDGED_NOTICE_S
from therapy.inference.types import DecodedUtterance
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.headless import HeadlessEndpoint, HeadlessTransport
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.user_model import UserModel
from therapy.memory import store as memory
from therapy.memory.store import MemoryStore, TurnWriteResult
from therapy.observability.model import WorkloadClass
from therapy.voice.recovery_policy import RecoveryProgress, voice_commit_wait_s

_STT = pipeline.MultilingualWhisperSTTService
_TTS = pipeline._DeterministicTestTTS  # pyright: ignore[reportPrivateUsage]
_STARTED = pipeline._DecodeStartedFrame  # pyright: ignore[reportPrivateUsage]
_HOLDS = pipeline._ClaimHolds  # pyright: ignore[reportPrivateUsage]
_ASSEMBLER = pipeline.UserTurnAssembler
_SETTLE = voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
# Four nonzero samples per waveform period, over a tenth of a second at 16 kHz.
_PCM = b"\x00\x27\x10\x17\x00\xd9\xf0\xe8" * 400
_WORDS = "These words came from the stale decode."
type Checkpoint = tuple[str, int, float, float]
type Cut = Literal[
    "stale", "replacement", "waiting", "waiter-replaced", "waiter-recorded", "waiter-committed", "departing",
    "waiter-persist-queued",
]
type PersistVoice = Callable[[bytes, str, str, str | None, str | None], pipeline.PersistedVoiceTurn | None]
type Subject = pipeline._HoldSubject  # pyright: ignore[reportPrivateUsage]
type Phase = pipeline._ClaimPhase  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "cut", ["stale", "replacement", "waiting", "waiter-replaced", "waiter-recorded", "waiter-committed", "departing",
            "waiter-persist-queued"],
)
def test_decode_start_receipts_follow_the_handed_over_claim(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, cut: Cut,
) -> None:
    """Old A resumes after real claim B; only B's first handoff can move B's due."""
    store = MemoryStore(data_dir)
    main = MemoryStore(data_dir)
    session = store.create_session()
    wall_start = time.time()
    loop_start = time.monotonic()
    elapsed = 0.0
    live_predecessor = cut not in {"stale", "replacement"}

    class Clock:
        def monotonic(self) -> float:
            return loop_start + elapsed

        def time(self) -> float:
            return wall_start + elapsed

        def __getattr__(self, name: str) -> object:
            return getattr(time, name)

    clock = Clock()
    monkeypatch.setattr(pipeline, "time", clock)
    monkeypatch.setattr(pipeline, "_recovery_wall_time", clock.time)
    monkeypatch.setattr(memory, "time", clock)
    monkeypatch.setenv("THERAPY_TEST_MODE", "0")
    monkeypatch.setenv("THERAPY_INFERENCE_PROCESS", "0")
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(data_dir / "unopened-inference"))
    monkeypatch.setenv("THERAPY_INFERENCE_DEADLINE_S", str(WEDGED_NOTICE_S))
    monkeypatch.setattr(pipeline, "make_llm_service", pipeline.DeterministicTestLLM)
    def voice(_settings: object, **_: object) -> _TTS:
        return _TTS()

    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    def context(model: UserModel, memory_store: MemoryStore) -> ContextAssembler:
        return ContextAssembler(model, memory_store, embedder=AcceptanceEmbedding())

    monkeypatch.setattr(pipeline, "ContextAssembler", context)

    def checkpoint(turn: str) -> Checkpoint:
        with closing(sqlite3.connect(store.db_path)) as connection:
            row = connection.execute(
                """SELECT claim_token, recovery_seq, recovery_observed_at, recovery_due
                   FROM voice_intake WHERE session_id = ? AND client_turn_id = ?""",
                (session, turn),
            ).fetchone()
        assert row is not None
        token, seq, seen, due = row
        assert isinstance(token, str)
        assert isinstance(seq, int)
        assert isinstance(seen, float)
        assert isinstance(due, float)
        assert seen < due
        return token, seq, seen, due

    def no_stale_words() -> None:
        with closing(sqlite3.connect(store.db_path)) as connection:
            assert not connection.execute(
                "SELECT id FROM turns WHERE session_id = ? AND text = ?", (session, _WORDS),
            ).fetchall(), "the old decode published its words after losing the claim"

    async def exercise() -> None:
        nonlocal elapsed
        pulse = asyncio.Event()
        first, second, native = (asyncio.Event() for _ in range(3))
        live_service: asyncio.Queue[_STT] = asyncio.Queue()
        let_first, let_second, let_native = (asyncio.Event() for _ in range(3))
        park_receipts, receipts_sampled, finish_pass = (asyncio.Event() for _ in range(3))
        allow_next_receipts = asyncio.Event()
        closing_pipeline = False
        starts = 0
        calls = 0
        passes = 0
        renewals: list[tuple[str, ...]] = []
        local_cut: list[tuple[float, float, float]] = []
        checked_waiter: list[tuple[Checkpoint, Checkpoint]] = []
        seen: list[PersistVoice] = []
        assemblers: list[_ASSEMBLER] = []
        persist_queued, admit_persist = asyncio.Event(), asyncio.Event()
        persistence: asyncio.Task[pipeline.StageOutcome] | None = None
        source_cut: list[tuple[float, float]] = []
        written, finish_write = threading.Event(), threading.Event()

        if cut == "waiter-committed":
            original_write = cast(Callable[..., TurnWriteResult], MemoryStore.add_turn_once)

            def see_commit(*args: object, **kwargs: object) -> TurnWriteResult:
                result = original_write(*args, **kwargs)
                if kwargs.get("client_turn_id") == "waiter":
                    written.set()
                    assert finish_write.wait(_SETTLE), "the fixture did not join its recognition writer"
                return result

            monkeypatch.setattr(MemoryStore, "add_turn_once", see_commit)

        class Assembler(_ASSEMBLER):
            def __init__(
                self, *args: object, persist_client_turn: PersistVoice, **kwargs: object,
            ) -> None:
                seen.append(persist_client_turn)
                cast(Callable[..., None], super().__init__)(*args, persist_client_turn=persist_client_turn, **kwargs)
                assemblers.append(self)

        offload = pipeline.run_in_thread

        async def park_persistence(
            workload: WorkloadClass, function: Callable[..., object], *args: object, **kwargs: object,
        ) -> object:
            if cut == "waiter-persist-queued" and seen and function is seen[0]:
                persist_queued.set()
                await admit_persist.wait()
            return await cast(Callable[..., Awaitable[object]], offload)(workload, function, *args, **kwargs)

        monkeypatch.setattr(pipeline, "run_in_thread", park_persistence)

        class Speech(_STT):
            async def push_frame(
                self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM,
            ) -> None:
                nonlocal starts
                turn = None if live_predecessor else "recording"
                if isinstance(frame, _STARTED) and frame.client_turn_id == turn:
                    starts += 1
                    if starts == 1:
                        first.set()
                        await let_first.wait()
                    elif starts == 2:
                        second.set()
                        await let_second.wait()
                await super().push_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    live_service.put_nowait(self)

        class Transport(HeadlessTransport):
            def __init__(self, *, webrtc_connection: object, params: object) -> None:
                super().__init__()

        class Recogniser:
            async def transcribe(self, _samples: bytes, **_options: object) -> DecodedUtterance:
                nonlocal calls
                calls += 1
                if calls == 1 and not live_predecessor:
                    return DecodedUtterance(_WORDS, "en", 0.95, 1, 0, False)
                native.set()
                await let_native.wait()
                return DecodedUtterance("", None, 0.0, 0, 0, False)

        class Holds(_HOLDS):
            def deadline(self, turn: str, token: str) -> float:
                with self._lock:
                    [hold] = [h for h in self._holds[("turn", turn)] if h.claim == token]
                    return hold.renew_until

            async def flush_recovery_progress(
                self, record: Callable[[Sequence[RecoveryProgress]], tuple[RecoveryProgress, ...]],
            ) -> None:
                if receipts_sampled.is_set():
                    await allow_next_receipts.wait()
                await super().flush_recovery_progress(record)
                if park_receipts.is_set():
                    park_receipts.clear()
                    receipts_sampled.set()
                    await finish_pass.wait()

            def _commit_receipts(self) -> None:
                self.acknowledge_recovery_progress(store.record_voice_recovery_progress(self.recovery_progress()))

            def hold_again(
                self, phase: Phase, *, subjects: Collection[Subject], for_s: float,
                semantic_subjects: Collection[Subject] = (), claim: str | None = None,
                origin: tuple[Subject, str] | None = None, waiters: Collection[tuple[Subject, str]] = (),
            ) -> None:
                nonlocal elapsed
                renew = super().hold_again

                def forward() -> None:
                    renew(
                        phase, subjects=subjects, for_s=for_s, semantic_subjects=semantic_subjects,
                        claim=claim, origin=origin, waiters=waiters,
                    )

                if closing_pipeline or phase != "recording":
                    forward()
                    return
                if not live_predecessor:
                    token = checkpoint("recording")[0]
                    before = self.deadline("recording", token)
                    forward()
                    source_cut.append((before, self.deadline("recording", token)))
                    return

                def change_waiter() -> str:
                    token = checkpoint("waiter")[0]
                    if cut == "waiter-replaced":
                        assert main.release_voice_intake_claims(token.rpartition(":")[0]) == 1
                        replacement = main.claim_voice_intake("waiter", claimant="replacement-waiter")
                        assert replacement is not None
                        assert replacement.claim_token is not None
                        self.end((token,))
                        token = replacement.claim_token
                        self.hold(("turn", "waiter"), (("waiter", token),), phase, for_s=for_s)
                    elif cut in {"waiter-recorded", "waiter-committed"}:
                        [persist] = seen
                        assert persist(_PCM, "The waiter already has its words.", "en", "waiter", token) is not None
                    self._commit_receipts()
                    return token

                # Park at the real callback/hold boundary, after candidate selection.
                with ThreadPoolExecutor(max_workers=1) as worker:
                    work = worker.submit(change_waiter)
                    try:
                        if cut == "waiter-committed":
                            assert written.wait(_SETTLE), "the recognition writer did not commit"
                            row = main.voice_intake("waiter")
                            assert row is not None
                            assert row.state == "transcribed"
                            token = checkpoint("waiter")[0]
                        else:
                            token = work.result(timeout=_SETTLE)
                        elapsed += WEDGED_NOTICE_S / 2
                        due_before = self.deadline("waiter", token)
                        receipt_before = checkpoint("waiter")
                        forward()
                        due_after = self.deadline("waiter", token)
                        self._commit_receipts()
                        checked_waiter.append((receipt_before, checkpoint("waiter")))
                        local_cut.append((due_before, due_after, clock.monotonic() + for_s))
                    finally:
                        finish_write.set()
                    work.result(timeout=_SETTLE)

            def due(self, now: float) -> tuple[tuple[str, ...], tuple[pipeline._ClaimHold, ...]]:  # pyright: ignore[reportPrivateUsage]
                allowed, lapsed = super().due(now)
                renewals.append(allowed)
                return allowed, lapsed

        register = pipeline._register_voice_intake_scheduler  # pyright: ignore[reportPrivateUsage]

        def observe_registration(name: str, slot: object, wakeup: asyncio.Event) -> None:
            if name == session:
                wait = wakeup.wait

                async def after_pass() -> Literal[True]:
                    nonlocal passes
                    passes += 1
                    pulse.set()
                    return await wait()

                monkeypatch.setattr(wakeup, "wait", after_pass)
            register(name, slot, wakeup)

        async def observe(check: Callable[[], bool]) -> None:
            while not check():
                pulse.clear()
                if not check():
                    await pulse.wait()

        async def flush() -> None:
            before = passes
            assert pipeline.wake_voice_intake_owner(session)
            await observe(lambda: passes > before)

        monkeypatch.setattr(pipeline, "MultilingualWhisperSTTService", Speech)
        monkeypatch.setattr(pipeline, "UserTurnAssembler", Assembler)
        monkeypatch.setattr(pipeline, "SmallWebRTCTransport", Transport)
        monkeypatch.setattr(pipeline, "_ClaimHolds", Holds)
        monkeypatch.setattr(pipeline, "_register_voice_intake_scheduler", observe_registration)
        monkeypatch.setattr(client, "inference_client", Recogniser)
        if not live_predecessor:
            store.accept_voice_intake(session, "recording", _PCM, 16_000)
        endpoint = cast(SmallWebRTCConnection, HeadlessEndpoint("decode-receipt-probe"))
        bot = asyncio.create_task(pipeline.run_bot(
            endpoint, resume_session_id=session, resume_session_resolved=True,
        ))
        release_departure: Callable[[], None] | None = None
        try:
            async with asyncio.timeout(_SETTLE):
                if live_predecessor:
                    stt = await live_service.get()
                    monkeypatch.setattr(stt, "_audio_buffer", bytearray(_PCM))
                    await stt.queue_frame(VADUserStoppedSpeakingFrame())
                await first.wait()
                if live_predecessor:
                    store.accept_voice_intake(session, "waiter", _PCM, 16_000)
                    await flush()
                await flush()
                initial = checkpoint("waiter" if live_predecessor else "recording")
                token_a = initial[0]
                if not live_predecessor:
                    assert main.release_voice_intake_claims(token_a.rpartition(":")[0]) == 1
                    await flush()
                    await flush()
                    initial = checkpoint("recording")
                    assert initial[0] != token_a, "the scheduler did not replace the real fenced claim"
                    assert not second.is_set()
                token, seq, observed, due = initial
                if cut == "waiter-persist-queued":
                    [assembler] = assemblers
                    buffer = assembler._buffer  # pyright: ignore[reportPrivateUsage]
                    buffer.file_under("waiter", token)
                    buffer.add_audio(_PCM, "waiter")
                    buffer.add_text("The waiter has final words before persistence.", "en", "waiter")
                    persistence = asyncio.create_task(assembler._drain_the_turn([], {}))  # pyright: ignore[reportPrivateUsage]
                    await persist_queued.wait()
                if cut == "departing":
                    release_departure = pipeline.claim_pipeline_departure(endpoint)
                # The source starts one notice window before its own semantic deadline.
                elapsed = due - wall_start - WEDGED_NOTICE_S
                let_first.set()
                if not live_predecessor:
                    await second.wait()
                    await flush()
                    no_stale_words()
                    assert checkpoint("recording") == initial, "stale A renewed B's durable decode checkpoint"
                    [(before, after)] = source_cut
                    assert after == before, "stale A extended B's exact local deadline"
                if cut == "stale":
                    # Keep the raw lease live across the clock jump without advancing the receipt.
                    assert main.renew_voice_intake_claims((token,)) == 1
                    assert checkpoint("recording") == initial
                    held = main.voice_intake("recording")
                    assert held is not None
                    assert held.claim_expires_at is not None
                    elapsed = due - wall_start + _SETTLE + WEDGED_NOTICE_S
                    assert held.claim_expires_at > clock.time(), "the raw lease, not the semantic cutoff, expired"
                    assert main.live_voice_intake_claims((token,)) == frozenset()
                    offered = main.sessions_owing_voice_work(datetime.fromtimestamp(clock.time(), UTC), None, 1)
                    assert offered == [session]
                    ended = main.voice_intake("recording")
                    assert ended is not None
                    assert ended.claim_token is None
                    assert ended.pcm == _PCM
                    return
                if cut == "replacement":
                    park_receipts.set()
                    assert pipeline.wake_voice_intake_owner(session)
                    await receipts_sampled.wait()
                let_second.set()
                await native.wait()
                if live_predecessor:
                    [(due_before, due_after, proposed)] = local_cut
                    [(receipt_before, receipt_after)] = checked_waiter
                    assert proposed > due_before, "the local-cut fixture cannot expose a false extension"
                    assert receipt_before == receipt_after, "queue protection fabricated the waiter's semantic progress"
                    if cut == "waiter-replaced":
                        assert receipt_before[0] != token
                        assert due_after == due_before, "a sampled waiter extended its replacement's local deadline"
                        return
                    if cut in {"waiter-recorded", "waiter-committed"}:
                        stored = main.voice_intake("waiter")
                        assert stored is not None
                        assert stored.state == "transcribed"
                        assert receipt_before[0] == token
                        assert due_after == due_before, "a sampled waiter extended a recording which already has words"
                        return
                    if cut == "waiter-persist-queued":
                        assert due_after == due_before, "final words queued for persistence borrowed decoder time"
                        admit_persist.set()
                        assert persistence is not None
                        assert await persistence == "success"
                        stored = main.voice_intake("waiter")
                        assert stored is not None
                        assert stored.claim_token == token
                        assert stored.state == "transcribed"
                        return
                    if cut == "departing":
                        assert due_after == due_before, "a departing live decode extended another recording"
                        return
                    assert due_after == proposed, "the healthy decode no longer protected its actual queue"
                finish_pass.set()
                await flush()
                if cut == "waiting":
                    assert calls == 1, "the durable waiter began before its predecessor finished"
                    assert checkpoint("waiter") == initial, "queue protection fabricated the waiter's semantic progress"
                    elapsed = due - wall_start + WEDGED_NOTICE_S
                    await flush()
                    assert token in renewals[-1], "the healthy decode no longer protected its actual queue"
                else:
                    # The completed pass sampled before B entered native. The
                    # next pass must commit B's receipt before we read it.
                    assert checkpoint("recording") == initial, "the pre-callback pass changed B's checkpoint"
                    allow_next_receipts.set()
                    await flush()
                    actual = checkpoint("recording")
                    assert actual[0] == token
                    assert actual[1] > seq, "the current decode did not advance its own durable checkpoint"
                    assert actual[2] > observed
                    assert actual[3] > due
                    _, (local_before, local_after) = source_cut
                    assert local_after > local_before, "the current decode did not extend its own local deadline"
                    elapsed = due - wall_start + _SETTLE + WEDGED_NOTICE_S
                    assert main.live_voice_intake_claims((token,)) == frozenset({token})
        finally:
            admit_persist.set()
            if persistence is not None:
                await asyncio.gather(persistence, return_exceptions=True)
            if release_departure is not None:
                release_departure()
            closing_pipeline = True
            bot.cancel()
            finish_pass.set()
            allow_next_receipts.set()
            let_first.set()
            let_second.set()
            let_native.set()
            (result,) = await asyncio.gather(bot, return_exceptions=True)
            if isinstance(result, Exception):
                raise result

    asyncio.run(exercise())
