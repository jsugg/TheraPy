"""Run the durable retry through the real voice pipeline with gated model edges."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import Callable, Collection, Coroutine, Sequence
from contextlib import closing
from datetime import UTC, datetime
from typing import Literal, cast
from uuid import uuid4

import pytest
from pipecat.frames.frames import (
    Frame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import (
    FrameCallback,
    FrameDirection,
    FrameProcessor,
)

from therapy import write_fence
from therapy.acceptance import AcceptanceEmbedding
from therapy.inference import client
from therapy.inference.types import DecodedUtterance
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.user_model import UserModel
from therapy.memory import store as memory
from therapy.memory.store import (
    AnswerMembershipConflict,
    MemoryStore,
    VoiceIntakeRecord,
    VoiceReplyRecovery,
)
from therapy.voice import departure
from therapy.voice.departure import current_departure_claim
from therapy.voice.recovery_policy import VOICE_SYNTHESIS_ATTEMPTS, RecoveryProgress

type RetryOrder = Literal[
    "queued-before-handler", "first-handoff", "native", "retry-ingress",
    "expired", "fenced", "no-blocker", "already-passed", "departure-prehandoff",
    "departure-reserved", "departure-committed",
    "join-before-snapshot", "join-after-snapshot", "join-after-ack", "join-replaced", "join-gap",
    "join-budget-page-one", "join-budget-page-two", "join-budget-penultimate", "join-budget-publication",
]
RETRY_ORDERS: tuple[RetryOrder, ...] = (
    "queued-before-handler", "first-handoff", "native", "retry-ingress",
    "expired", "fenced", "no-blocker", "already-passed", "departure-prehandoff",
    "departure-reserved", "departure-committed",
    "join-before-snapshot", "join-after-snapshot", "join-after-ack", "join-replaced", "join-gap",
    "join-budget-page-one", "join-budget-page-two", "join-budget-penultimate", "join-budget-publication",
)
_STT = pipeline.MultilingualWhisperSTTService
_VADStop = pipeline._SchedulerReplayVADUserStoppedSpeakingFrame  # pyright: ignore[reportPrivateUsage]
_DecodeStarted = pipeline._DecodeStartedFrame  # pyright: ignore[reportPrivateUsage]
_RetryStart = pipeline._CanonicalReplyStartFrame  # pyright: ignore[reportPrivateUsage]
_RetryEnd = pipeline._CanonicalReplyEndFrame  # pyright: ignore[reportPrivateUsage]
_Voice = pipeline._DeterministicTestTTS  # pyright: ignore[reportPrivateUsage]
_Execution = pipeline._SynthesisExecutionFrame  # pyright: ignore[reportPrivateUsage]
_Supervisor = pipeline._SynthesisExecutionSupervisor  # pyright: ignore[reportPrivateUsage]
_PRESTART = pipeline._VOICE_REPLY_PRESTART_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
_ARTIFACT = pipeline._VOICE_REPLY_ARTIFACT_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
_VOICE_HOLD = pipeline._VOICE_HOLD_S  # pyright: ignore[reportPrivateUsage]
_COMMIT = pipeline._COMMIT_OUTCOME_WAIT_S  # pyright: ignore[reportPrivateUsage]
# A tenth of a second of nonzero PCM; the real replay can surround it with silence.
_PCM = b"\x10\x27\xf0\xd8" * (16_000 // 10 // 2)


class RetryPublication:
    """One original reply, a separate accepted recording, and a controlled native edge."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, store: MemoryStore, order: RetryOrder) -> None:
        self.store = store
        self.main_store = MemoryStore(store.db_path.parent)
        self.origin = time.monotonic()
        self.wall_origin = time.time()
        self.elapsed = 0.0
        self._install_clocks(monkeypatch)
        self.order = order
        self.session = uuid4().hex
        self.turn = "canonical-retry"
        self.speech = "separate-recording"
        self.sibling = "sibling-audio"
        self.departing = order in {"departure-prehandoff", "departure-reserved", "departure-committed"}
        self.parked_claim: str | None = None
        self.claim_return = threading.Event()
        self.late_join = order.startswith("join-")
        self.budget_case = order.startswith("join-budget-")
        self.prior_starts = (
            VOICE_SYNTHESIS_ATTEMPTS - 1 if self.budget_case and order != "join-budget-penultimate" else 1
        )
        self.joined = "late-canonical-member"
        self.members = (self.turn, self.joined) if self.late_join else (self.turn,)
        self.own_answers: list[tuple[int, str]] = []
        self.park_receipt_after: float | None = None
        self.receipt_snapshot: tuple[RecoveryProgress, ...] = ()
        self.receipt_return = threading.Event()
        self.valid_wait = self.departing or order in {"queued-before-handler", "first-handoff", "native", "retry-ingress"}
        self.sibling_id, _, self.sibling_question_id = (
            self._seed(self.sibling, counted=False) if self.valid_wait else (None, None, None)
        )
        self.reply_id, self.seed_token, self.question_id = self._seed(self.turn, counted=True)
        self.claims: list[VoiceReplyRecovery] = []
        self.assembled: list[VoiceReplyRecovery] = []
        self.submitted: list[VoiceReplyRecovery] = []
        self.end_admitted: list[VoiceReplyRecovery] = []
        self.begun: list[int] = []
        self.ingress: list[VoiceReplyRecovery] = []
        self.voices: list[_Execution] = []
        self.voice_handoffs: list[_Execution] = []
        self.detach_outcomes: list[object] = []
        self.audio_observed = 0
        self.receipts: list[RecoveryProgress] = []
        self.sibling_steps: asyncio.Queue[bool] = asyncio.Queue()
        self.stops: list[_VADStop] = []
        self.publications: list[tuple[str, int, str | None, bool]] = []
        self.retirement: list[object] = []
        self.hold_lapses: list[object] = []
        self.scheduler_errors: list[object] = []
        self.pass_times: list[float] = []
        self.scheduler_waits = 0
        self.scheduler_idle = False
        self.entered: list[str] = []
        self.speech_pcm: list[bytes] = []
        self.stt_ready = asyncio.Event()
        self.speech_release = asyncio.Event()
        self.admit_speech = asyncio.Event()
        self.awaiting_admission = False
        self.retry_gate = asyncio.Event()
        self.sibling_audio = asyncio.Event()
        self.changed = asyncio.Event()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.checked = False
        self._install(monkeypatch)
        self.decode_s = pipeline._decode_deadline_s()  # pyright: ignore[reportPrivateUsage]
        self.stop_s = self.decode_s * pipeline._DECODES_IN_STT  # pyright: ignore[reportPrivateUsage]
        # Setup/seed release, sibling publication, retry publication and orderly stop.
        self.guard_s = self.stop_s + _PRESTART + _VOICE_HOLD + 4 * _COMMIT
        # The threaded integration driver includes startup before exercise and drain after it.
        self.join_s = self.guard_s + 2 * _COMMIT

    def _seed(self, turn: str, *, counted: bool) -> tuple[int, str, int]:
        """Persist an answer without audio; keep R temporarily unavailable to the worker."""
        self.store.accept_voice_intake(self.session, turn, b"\x10\x27", 16_000)
        claimant = f"seed-{turn}"
        [claimed] = self.store.claim_pending_voice_intakes(self.session, claimant=claimant)
        token = claimed.claim_token
        assert token is not None
        own_claim = token
        if self.late_join:
            # Two claimed members, built as production builds them: `turn` fails, the second is
            # recognized, `turn` is Retried and recognized, and one reply answers both.
            assert self.store.finish_voice_intake(turn, "failed", claim_token=token)
            self.store.accept_voice_intake(self.session, self.joined, _PCM, 16_000)
            [second] = self.store.claim_pending_voice_intakes(self.session, claimant=claimant)
            assert second.client_turn_id == self.joined
            token = second.claim_token
            assert token is not None
            self.store.add_turn_once(
                self.session, "user", "voice", "en", self.joined,
                client_turn_id=self.joined, voice_intake_claim=token,
            )
            failed = self.store.voice_intake(turn)
            assert failed is not None
            assert self.store.retry_failed_voice_intake(self.session, turn, revision=failed.revision) == "queued"
            [again] = self.store.claim_pending_voice_intakes(self.session, claimant=claimant)
            assert again.claim_token is not None
            own_claim = again.claim_token
        question = self.store.add_turn_once(
            self.session, "user", "voice", "en", turn,
            client_turn_id=turn, voice_intake_claim=own_claim,
        )
        if self.late_join:
            assert self.store.hand_over_voice_intake_claims({turn: own_claim}, to_claim=token) == (turn,)
        members = (turn, self.joined) if self.late_join else (turn,)
        reply = self.store.commit_voice_reply(
            self.session, list(members), dict.fromkeys(members, token), "voice", "en", f"Answer to {turn}.",
        )
        assert reply.verdict == "won"
        if counted:
            assert self.store.begin_voice_reply_synthesis(reply.turn_id, claim_token=token) == 1
            if self.prior_starts > 1:
                for count in range(2, self.prior_starts + 1):
                    assert self.store.expire_voice_reply_recovery(
                        reply.turn_id, claim_token=token, permanent=False, retry_delay=0,
                    )
                    [retry] = self.store.claim_pending_voice_replies(self.session, claimant=claimant)
                    token = retry.claim_token
                    assert self.store.begin_voice_reply_synthesis(reply.turn_id, claim_token=token) == count
        else:
            assert self.store.release_voice_intake_claims(claimant) == 1
        return reply.turn_id, token, question.turn_id

    def _pulse(self) -> None:
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self.changed.set)

    async def _wait(self, predicate: Callable[[], bool], witness: str) -> None:
        try:
            # One pipeline pass and its storage/observer handoff, not a host-load sleep.
            async with asyncio.timeout(_PRESTART + _COMMIT):
                while not predicate():
                    self.changed.clear()
                    if not predicate():
                        await self.changed.wait()
        except TimeoutError as error:
            raise AssertionError(witness) from error

    @property
    def now(self) -> float:
        return self.origin + self.elapsed

    @property
    def wall_now(self) -> float:
        return self.wall_origin + self.elapsed

    def _install_clocks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        scenario = self

        class Clock:
            def __getattr__(self, name: str) -> object:
                return getattr(time, name)

            def monotonic(self) -> float:
                return scenario.now

            def time(self) -> float:
                return scenario.wall_now

            def monotonic_ns(self) -> int:
                return round(scenario.now * 1e9)

            def time_ns(self) -> int:
                return round(scenario.wall_now * 1e9)

        clock = Clock()
        monkeypatch.setattr(pipeline, "time", clock)
        monkeypatch.setattr(pipeline, "_recovery_wall_time", clock.time)
        monkeypatch.setattr(memory, "time", clock)
        monkeypatch.setattr(departure, "time", clock)

    def _check_durable_claim(self, retry: VoiceReplyRecovery) -> None:
        """Run main's actual settlement and read its committed SQLite result."""
        assert memory.time.time() == self.wall_now, "SQLite did not cross the pipeline's virtual deadline"
        assert pipeline._recovery_wall_time() == self.wall_now, "receipt observation used a different wall clock"  # pyright: ignore[reportPrivateUsage]
        # A different store instance has its own SQLite connections, like main.
        owed = self.main_store.sessions_owing_voice_work(datetime.fromtimestamp(self.wall_now, UTC), None, 1)
        assert owed == [], "main offered this live decode's retry for recovery"
        with closing(sqlite3.connect(f"{self.main_store.db_path.as_uri()}?mode=ro", uri=True)) as connection:
            row = connection.execute(
                """SELECT claim_token, synthesis_attempts, recovery_due, claim_expires_at
                   FROM voice_intake WHERE client_turn_id = ? AND session_id = ?""",
                (self.turn, self.session),
            ).fetchone()
        assert row is not None
        token, attempts, phase_due, raw_due = row
        assert (token, attempts) == (retry.claim_token, retry.synthesis_attempts), (
            "main's settlement fenced the retry or spent its attempt while its decode was valid"
        )
        assert isinstance(phase_due, float)
        assert phase_due > self.wall_now
        assert isinstance(raw_due, float)
        assert raw_due > self.wall_now

    def _install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep provider/model outputs fake; leave frame handlers and durable writes real."""
        scenario = self
        monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
        monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
        monkeypatch.setattr(pipeline, "make_llm_service", pipeline.DeterministicTestLLM)
        canonical = pipeline._canonical_reply_response_frames  # pyright: ignore[reportPrivateUsage]

        def canonical_frames(recovery: VoiceReplyRecovery) -> tuple[Frame, ...]:
            frames = canonical(recovery)
            if recovery.assistant_turn_id == scenario.reply_id:
                scenario.assembled.append(recovery)
                scenario._pulse()
            return frames

        monkeypatch.setattr(pipeline, "_canonical_reply_response_frames", canonical_frames)
        def context(model: UserModel, store: MemoryStore) -> ContextAssembler:
            return ContextAssembler(model, store, embedder=AcceptanceEmbedding())

        monkeypatch.setattr(pipeline, "ContextAssembler", context)

        class Speech(_STT):
            def __init__(self, *args: object, **kwargs: object) -> None:
                cast(Callable[..., None], super().__init__)(*args, **kwargs)
                self.add_event_handler("on_before_process_frame", self._before)  # pyright: ignore[reportUnknownMemberType]

            async def _before(self, _stt: FrameProcessor, frame: Frame) -> None:
                if (
                    isinstance(frame, _VADStop) and frame.client_turn_id == scenario.speech
                    and (scenario.departing or scenario.order in {"queued-before-handler", "retry-ingress", "expired", "fenced"})
                ):
                    await scenario._park_speech("queued-before-handler")

            async def queue_frame(
                self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM,
                callback: FrameCallback | None = None,
            ) -> None:
                if (
                    isinstance(frame, _VADStop) and frame.client_turn_id == scenario.speech
                    and scenario.order == "retry-ingress"
                ):
                    scenario.awaiting_admission = True
                    scenario._pulse()
                    await scenario.admit_speech.wait()
                if isinstance(frame, _RetryStart) and frame.recovery.assistant_turn_id == scenario.reply_id:
                    scenario.submitted.append(frame.recovery)
                    scenario._pulse()
                    if scenario.order == "native":
                        await scenario.retry_gate.wait()
                await super().queue_frame(frame, direction, callback)
                if isinstance(frame, _VADStop) and frame.client_turn_id == scenario.speech:
                    scenario.stops.append(frame)
                    scenario._pulse()
                if isinstance(frame, _RetryEnd) and frame.recovery.assistant_turn_id == scenario.reply_id:
                    scenario.end_admitted.append(frame.recovery)
                    scenario._pulse()

            async def push_frame(
                self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM,
            ) -> None:
                if (
                    isinstance(frame, _DecodeStarted) and frame.client_turn_id == scenario.speech
                    and scenario.order == "first-handoff"
                ):
                    await scenario._park_speech("first-handoff")
                await super().push_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    scenario.stt_ready.set()
                if isinstance(frame, _RetryEnd) and frame.recovery.assistant_turn_id == scenario.reply_id:
                    scenario.ingress.append(frame.recovery)
                    scenario._pulse()

        class Recogniser:
            async def transcribe(self, pcm: bytes, **_options: object) -> DecodedUtterance:
                scenario.speech_pcm.append(pcm)
                if scenario.order in {"native", "already-passed"}:
                    await scenario._park_speech("native")
                # A completed no-words verdict settles U2 separately, without asking the provider.
                return DecodedUtterance("", None, 0.0, 0, 0, False)

        class Voice(_Voice):
            async def queue_frame(
                self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM,
                callback: FrameCallback | None = None,
            ) -> None:
                await super().queue_frame(frame, direction, callback)
                if isinstance(frame, _Execution):
                    scenario.voice_handoffs.append(frame)
                    scenario._pulse()

            async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
                if isinstance(frame, _Execution):
                    scenario.voices.append(frame)
                    scenario._pulse()
                await super().process_frame(frame, direction)

            async def _synthesize(self, context_id: str, direction: FrameDirection) -> None:
                if (
                    scenario.late_join or (
                        scenario.departing
                        and self._active_execution_id == scenario.voice_handoffs[0].execution_id
                    )
                ):
                    await self.push_frame(TTSStartedFrame(context_id=context_id), direction)
                    while await scenario.sibling_steps.get():
                        await self.push_frame(TTSAudioRawFrame(
                            audio=b"\x10\x00", sample_rate=24_000, num_channels=1, context_id=context_id,
                        ), direction)
                    await self.push_frame(TTSStoppedFrame(context_id=context_id), direction)
                    return
                if scenario.order in {"no-blocker", "already-passed"}:
                    await scenario.retry_gate.wait()
                await super()._synthesize(context_id, direction)

            async def push_frame(
                self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM,
            ) -> None:
                if scenario.valid_wait and isinstance(frame, TTSAudioRawFrame):
                    await scenario.sibling_audio.wait()
                await super().push_frame(frame, direction)

        class Supervisor(_Supervisor):
            async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
                await super().process_frame(frame, direction)
                if isinstance(frame, TTSAudioRawFrame):
                    scenario.audio_observed += 1
                    scenario._pulse()

        def bind_voice(_settings: object, **_: object) -> Voice:
            return Voice()

        monkeypatch.setattr(pipeline, "MultilingualWhisperSTTService", Speech)
        monkeypatch.setattr(pipeline, "_bind_connection_voice", bind_voice)
        if self.departing or self.late_join:
            monkeypatch.setattr(pipeline, "_SynthesisExecutionSupervisor", Supervisor)
        monkeypatch.setattr(client, "inference_client", Recogniser)
        self._observe_store(monkeypatch)

    def _observe_store(self, monkeypatch: pytest.MonkeyPatch) -> None:
        claim_replies = MemoryStore.claim_pending_voice_replies
        sweep_replies = MemoryStore.complete_published_voice_replies
        archive = MemoryStore.set_turn_audio
        emit = pipeline.emit_event
        start = MemoryStore.begin_voice_reply_synthesis
        record_progress = MemoryStore.record_voice_recovery_progress
        register = pipeline._register_voice_intake_scheduler  # pyright: ignore[reportPrivateUsage]
        commit = write_fence.FencedConnection.commit
        scenario = self

        def park(token: str) -> None:
            scenario.parked_claim = token
            scenario._pulse()
            assert scenario.claim_return.wait(_COMMIT), "test did not release the reserved reply"

        def commit_before_return(connection: write_fence.FencedConnection) -> None:
            reservation = current_departure_claim()
            if reservation is not None and scenario.turn in reservation.reserved and scenario.parked_claim is None:
                candidate = connection.execute(
                    "SELECT claim_token FROM voice_intake WHERE session_id = ? AND client_turn_id = ?",
                    (scenario.session, scenario.turn),
                ).fetchone()
                if candidate is not None and isinstance(candidate[0], str):
                    park(candidate[0])
            commit(connection)

        def register_witness(session: str, slot: object, wakeup: asyncio.Event) -> None:
            if session == scenario.session:
                wait = wakeup.wait

                async def wait_after_pass() -> Literal[True]:
                    scenario.scheduler_waits += 1
                    scenario.scheduler_idle = True
                    scenario._pulse()
                    try:
                        return await wait()
                    finally:
                        scenario.scheduler_idle = False

                monkeypatch.setattr(wakeup, "wait", wait_after_pass)
            register(session, slot, wakeup)

        def claim(
            store: MemoryStore, session_id: str, *, claimant: str,
            lease_seconds: float | None = None, excluding: Collection[str] = (),
        ) -> list[VoiceReplyRecovery]:
            replies = claim_replies(
                store, session_id, claimant=claimant, lease_seconds=lease_seconds, excluding=excluding,
            )
            if session_id == scenario.session:
                scenario.claims.extend(replies)
                scenario._pulse()
                if scenario.order == "departure-committed":
                    for reply in replies:
                        if reply.assistant_turn_id == scenario.reply_id:
                            park(reply.claim_token)
            return replies

        def sweep(store: MemoryStore, session: str) -> tuple[int, ...]:
            repaired = sweep_replies(store, session)
            if session == scenario.session:
                scenario.pass_times.append(scenario.now)
                scenario._pulse()
            return repaired

        def begin(store: MemoryStore, turn_id: int, *, claim_token: str) -> int | None:
            attempts = start(store, turn_id, claim_token=claim_token)
            if attempts is not None:
                scenario.begun.append(turn_id)
                scenario._pulse()
            return attempts

        def publish(
            store: MemoryStore, session: str, turn_id: int, audio: bytes, sample_rate: int = 16_000,
            *, voice_intake_claim: str | None = None,
        ) -> bool:
            wrote = archive(store, session, turn_id, audio, sample_rate, voice_intake_claim=voice_intake_claim)
            scenario.publications.append((session, turn_id, voice_intake_claim, wrote))
            scenario._pulse()
            return wrote

        def receipt(store: MemoryStore, progress: Sequence[RecoveryProgress]) -> tuple[RecoveryProgress, ...]:
            after = scenario.park_receipt_after
            if after is not None and any(
                row.turn_id == scenario.turn and row.observed_at > after for row in progress
            ):
                scenario.park_receipt_after = None
                scenario.receipt_snapshot = tuple(progress)
                scenario._pulse()
                assert scenario.receipt_return.wait(_COMMIT), "test did not release the captured receipt"
            accepted = record_progress(store, progress)
            scenario.receipts.extend(accepted)
            return accepted

        def observe(name: str, **fields: object) -> None:
            cast(Callable[..., None], emit)(name, **fields)
            if name == "voice.pipeline_retired" and fields.get("session_id") == scenario.session:
                scenario.retirement.append(fields.get("reason"))
                scenario._pulse()
            if name == "voice.answer_detached" and fields.get("session_id") == scenario.session:
                scenario.detach_outcomes.append(fields.get("outcome"))
                scenario._pulse()
            if name == "voice.turn_refused" and fields.get("turn_id") == scenario.speech:
                scenario._pulse()
            if name == "voice.intake_scheduler_retry":
                scenario.scheduler_errors.append(fields.get("error_type"))
                scenario._pulse()
            if name == "voice.claim_hold_lapsed" and fields.get("assistant_turn_ids") == (scenario.reply_id,):
                scenario.hold_lapses.append(fields.get("turn_ids"))
                scenario._pulse()

        monkeypatch.setattr(MemoryStore, "claim_pending_voice_replies", claim)
        if self.order == "departure-reserved":
            monkeypatch.setattr(write_fence.FencedConnection, "commit", commit_before_return)
        monkeypatch.setattr(MemoryStore, "complete_published_voice_replies", sweep)
        monkeypatch.setattr(MemoryStore, "begin_voice_reply_synthesis", begin)
        monkeypatch.setattr(MemoryStore, "set_turn_audio", publish)
        if self.departing or self.late_join:
            monkeypatch.setattr(MemoryStore, "record_voice_recovery_progress", receipt)
        monkeypatch.setattr(pipeline, "emit_event", observe)
        monkeypatch.setattr(pipeline, "_register_voice_intake_scheduler", register_witness)

    async def _park_speech(self, stage: str) -> None:
        self.entered.append(stage)
        self._pulse()
        await self.speech_release.wait()

    def _accept_speech(self) -> None:
        # The held replay needs genuine non-silence; the gate brackets these stored samples.
        self.store.accept_voice_intake(self.session, self.speech, _PCM, 16_000)
        assert pipeline.wake_voice_intake_owner(self.session)

    def _retry(self) -> None:
        assert self.store.release_voice_intake_claims_with_ids(f"seed-{self.turn}") == self.members
        assert pipeline.wake_voice_intake_owner(self.session)

    def _owned(self, turn: str) -> VoiceIntakeRecord:
        row = self.store.voice_intake(turn, include_pcm=False)
        assert row is not None
        return row

    def _published(self, turn_id: int) -> bool:
        return any(reply == turn_id for _session, reply, _claim, _wrote in self.publications)

    async def _check_pass(self, elapsed: float) -> None:
        assert elapsed >= self.elapsed
        # Keep the actual scheduler visiting well inside each separate raw lease.
        step = memory.VOICE_INTAKE_CLAIM_LEASE_S / 2
        while self.elapsed + step < elapsed and not self.retirement:
            await self._check_one_cut(self.elapsed + step)
        if not self.retirement:
            await self._check_one_cut(elapsed)

    async def _check_one_cut(self, elapsed: float) -> None:
        # Advance only between passes; arrival at the next wait proves expiry
        # evaluation completed, not just that its earlier store read returned.
        await self._wait(
            lambda: self.scheduler_idle or bool(self.retirement),
            "the real scheduler never finished its previous pass",
        )
        if self.retirement:
            return
        waiting = self.scheduler_waits
        before = len(self.pass_times)
        self.elapsed = elapsed
        assert pipeline.wake_voice_intake_owner(self.session)
        await self._wait(
            lambda: bool(self.retirement) or self.scheduler_waits > waiting,
            "the real scheduler never evaluated the advanced pre-start clock",
        )
        assert not self.scheduler_errors
        assert self.now in self.pass_times[before:]

    async def exercise(self, stop: Callable[[], Coroutine[object, object, None]], *, connection: object) -> None:
        """Drive only boundaries; the scheduler, STT, relay and archiver do the work."""
        self.loop = asyncio.get_running_loop()
        try:
            async with asyncio.timeout(self.guard_s):
                await self.stt_ready.wait()
                if self.sibling_id is not None:
                    await self._wait(lambda: self.sibling_id in self.begun, "sibling audio never started")
                if self.late_join:
                    self._retry()
                    retry = await self._registered_retry()
                    if self.budget_case:
                        await self._joined_budget(retry)
                    else:
                        await self._live_join(retry)
                    self.checked = True
                    await stop()
                    return
                if self.order in {"no-blocker", "already-passed"}:
                    self._retry()
                    await self._wait(
                        lambda: any(frame.turn_id == self.reply_id for frame in self.voices),
                        "retry did not pass STT to its gated voice",
                    )
                if self.order != "no-blocker":
                    self._accept_speech()
                    if self.order == "retry-ingress":
                        await self._wait(
                            lambda: self.awaiting_admission, "the accepted stop never reached the STT boundary",
                        )
                        assert not self.stops, "speech was admitted before retry dispatch"
                        self._retry()
                    else:
                        await self._parked_stop()
                        if self.order != "already-passed":
                            self._retry()
                if self.order in {"departure-reserved", "departure-committed"}:
                    await self._wait(lambda: self.parked_claim is not None, "the actual SQLite claim never reached the park")
                    await self._departure_prehandoff(None, connection)
                else:
                    retry = await self._registered_retry()
                    if self.departing:
                        await self._departure_prehandoff(retry, connection)
                    elif self.valid_wait:
                        await self._positive(retry)
                    else:
                        await self._negative(retry)
                self.checked = True
                if self.valid_wait:
                    await stop()
        finally:
            self.release()

    async def _registered_retry(self) -> VoiceReplyRecovery:
        await self._wait(
            lambda: any(item.assistant_turn_id == self.reply_id for item in self.claims),
            "scheduler did not claim the stored unvoiced reply",
        )
        [retry] = [item for item in self.claims if item.assistant_turn_id == self.reply_id]
        if self.order == "retry-ingress":
            # Keep the actual STT stop ahead of the claimed canonical frames.
            await self._wait(lambda: self.assembled == [retry], "the scheduler did not build the claimed retry")
            assert not self.submitted
            self.admit_speech.set()
            await self._parked_stop()
            await self._wait(lambda: self.end_admitted == [retry], "the retry end never crossed into STT")
        await self._wait(lambda: bool(self.submitted), "the claimed retry was not submitted to STT")
        assert self.submitted == [retry]
        assert (retry.session_id, retry.client_turn_ids, retry.synthesis_attempts) == (
            self.session, self.members, self.prior_starts,
        )
        assert retry.claim_token != self.seed_token
        return retry

    def _join_member(self, *, turn: str = "third-recording") -> None:
        """A second writer tries to join the stored answer, is refused, and answers and voices its own."""
        store = self.main_store
        store.accept_voice_intake(self.session, turn, _PCM, 16_000)
        claim = store.claim_voice_intake(turn, claimant="incoming-connection")
        assert claim is not None
        token = claim.claim_token
        assert token is not None
        spoken = store.add_turn_once(
            self.session, "user", "voice", "en", "another recording",
            client_turn_id=turn, voice_intake_claim=token,
        )
        members = self._receipt_rows()
        with pytest.raises(AnswerMembershipConflict):
            store.commit_answer(
                self.session, self.question_id, "voice", "en", "not a second answer", claims={turn: token},
            )
        assert self._receipt_rows() == members, "a refused join changed the stored answer's members"
        row = store.voice_intake(turn)
        assert row is not None
        assert (row.assistant_turn_id, row.claim_token, row.pcm) == (None, token, _PCM)
        own = store.commit_answer(self.session, spoken.turn_id, "voice", "en", "its own answer", claims={turn: token})
        assert own.verdict == "won"
        assert own.turn_id != self.reply_id
        assert store.begin_voice_reply_synthesis(own.turn_id, claim_token=token) == 1, (
            "the refused recording's own answer did not start with its own budget"
        )
        assert store.set_turn_audio(self.session, own.turn_id, _PCM, voice_intake_claim=token)
        voiced = store.voice_intake(turn, include_pcm=False)
        assert voiced is not None
        assert (voiced.status, voiced.assistant_turn_id, voiced.synthesis_attempts) == ("completed", own.turn_id, 1)
        self.own_answers.append((own.turn_id, token))

    def _publications(self) -> dict[int, tuple[str, ...]]:
        return {
            record.assistant_turn_id: record.client_turn_ids
            for record in self.main_store.voice_reply_publications(self.session)
        }

    def _receipt_rows(self) -> dict[str, tuple[object, ...]]:
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            return {
                turn: tuple(receipt)
                for turn, *receipt in connection.execute(
                    """SELECT client_turn_id, recovery_seq, recovery_observed_at, recovery_due,
                              claim_token, synthesis_attempts
                       FROM voice_intake WHERE assistant_turn_id = ? ORDER BY session_ordinal""",
                    (self.reply_id,),
                )
            }

    async def _next_audio(self) -> None:
        observed = self.audio_observed
        self.sibling_steps.put_nowait(True)
        await self._wait(lambda: self.audio_observed > observed, "incumbent audio did not reach the real supervisor")

    async def _joined_budget(self, retry: VoiceReplyRecovery) -> None:
        await self._wait(lambda: self.begun == [self.reply_id], "the incumbent synthesis never really started")
        await self._check_pass(_ARTIFACT / 2)
        await self._next_audio()
        await self._check_pass(self.elapsed)
        live = self._owned(self.turn)
        assert live.synthesis_attempts == self.prior_starts + 1
        await asyncio.to_thread(self._join_member)
        [(own, _)] = self.own_answers
        if self.order == "join-budget-publication":
            assert self._owned(self.joined).synthesis_attempts == live.synthesis_attempts, (
                "the two members do not share the live canonical budget"
            )
            self.sibling_steps.put_nowait(False)
            await self._wait(lambda: self._published(self.reply_id), "the live final synthesis did not publish")
            assert self._publications() == {self.reply_id: (self.turn, self.joined), own: ("third-recording",)}
            assert self._owned(self.turn).status == self._owned(self.joined).status == "completed"
            return

        assert live.claim_expires_at is not None
        await self._wait(lambda: self.scheduler_idle, "worker not parked before independent main settlement")
        # Cross the raw bound between worker passes; the next writer is main, not the worker's orderly release.
        self.elapsed = live.claim_expires_at - self.wall_origin + _ARTIFACT / 2
        store = self.main_store
        page = 1 if self.order == "join-budget-page-one" else 2
        store.sessions_owing_voice_work(datetime.fromtimestamp(self.wall_now, UTC), None, page)
        if self.order == "join-budget-page-one":
            assert self._owned(self.turn).status == self._owned(self.joined).status == "audio_failed", (
                "one main page split canonical exhaustion"
            )
        replacement = store.claim_pending_voice_replies(self.session, claimant="successor")
        if self.order == "join-budget-penultimate":
            assert len(replacement) == 1, "one automatic synthesis should remain after losing start two"
            [last] = replacement
            assert last.client_turn_ids == (self.turn, self.joined)
            assert last.synthesis_attempts == VOICE_SYNTHESIS_ATTEMPTS - 1
            assert store.begin_voice_reply_synthesis(self.reply_id, claim_token=last.claim_token) == VOICE_SYNTHESIS_ATTEMPTS
            final = self._owned(self.turn)
            assert final.claim_expires_at is not None
            self.elapsed = final.claim_expires_at - self.wall_origin + _ARTIFACT / 2
            store.sessions_owing_voice_work(datetime.fromtimestamp(self.wall_now, UTC), None, page)
            replacement = store.claim_pending_voice_replies(self.session, claimant="after-last")
        assert replacement == [], "the two-member answer bought a fourth automatic synthesis"
        assert self._publications() == {own: ("third-recording",)}
        original, joined = (store.voice_intake(turn) for turn in (self.turn, self.joined))
        assert original is not None
        assert joined is not None
        assert (original.status, original.pcm, original.attempts) == ("audio_failed", b"\x10\x27", 1)
        assert (joined.status, joined.pcm, joined.attempts) == ("audio_failed", _PCM, 1)
        if self.order == "join-budget-page-two":
            self._join_member(turn="member-after-exhaustion")
            assert store.claim_pending_voice_replies(self.session, claimant="after-join") == [], (
                "a refused join reopened the exhausted answer's automatic synthesis"
            )

        assert store.retry_failed_voice_intake(self.session, self.joined, revision=joined.revision - 1) == "conflict"
        assert store.retry_failed_voice_intake(self.session, self.joined, revision=joined.revision) == "queued"
        [owner_retry] = store.claim_pending_voice_replies(self.session, claimant="owner-retry")
        assert owner_retry.assistant_turn_id == self.reply_id
        assert owner_retry.synthesis_attempts == 0
        assert self._owned(self.turn).attempts == self._owned(self.joined).attempts == 1
        assert store.begin_voice_reply_synthesis(self.reply_id, claim_token=owner_retry.claim_token) == 1
        assert store.retry_failed_voice_intake(self.session, self.turn, revision=original.revision) == "already_queued"
        assert self._owned(self.turn).synthesis_attempts == 1
        assert self._owned(self.turn).claim_token == owner_retry.claim_token

    async def _live_join(self, retry: VoiceReplyRecovery) -> None:
        await self._wait(lambda: self.begun == [self.reply_id], "the incumbent synthesis never started")
        # Deliver each audio witness well inside the ordinary artifact silence bound.
        step = _ARTIFACT / 2
        await self._check_pass(step)
        await self._next_audio()
        await self._check_pass(step)
        before = self._receipt_rows()[self.turn]
        seq, observed, original_due, _, attempts = before
        assert isinstance(seq, int)
        assert seq > 0
        assert observed == self.wall_now
        assert isinstance(original_due, float)
        assert attempts == retry.synthesis_attempts + 1
        await self._check_pass(2 * step)
        if self.order == "join-after-ack":
            await self._next_audio()
            await self._check_pass(self.elapsed)
            before = self._receipt_rows()[self.turn]
            assert isinstance(before[0], int)
            assert before[0] > seq
            await self._check_pass(self.elapsed + step)
        blocked_rows: dict[str, tuple[object, ...]] | None = None
        if self.order in {"join-after-snapshot", "join-replaced"}:
            self.park_receipt_after = cast(float, before[1])
            await self._next_audio()
            evaluation = asyncio.create_task(self._check_pass(self.elapsed))
            try:
                await self._wait(lambda: bool(self.receipt_snapshot), "producer did not file a new audio snapshot")
                await asyncio.to_thread(self._join_member)
                if self.order == "join-replaced":
                    assert self.main_store.expire_voice_reply_recovery(
                        self.reply_id, claim_token=retry.claim_token, permanent=False, retry_delay=0,
                    )
                    [replacement] = self.main_store.claim_pending_voice_replies(self.session, claimant="new-owner")
                    assert replacement.claim_token != retry.claim_token
                    assert set(replacement.client_turn_ids) == {self.turn, self.joined}
                    blocked_rows = self._receipt_rows()
            finally:
                self.receipt_return.set()
                await evaluation
            if self.order == "join-replaced":
                assert self._receipt_rows() == blocked_rows, "a queued old observation changed the replacement generation"
                assert not self._published(self.reply_id)
                return
            assert self._receipt_rows()[self.joined][1] == self.wall_now, (
                "the captured audio epoch did not reach both members"
            )
        else:
            await asyncio.to_thread(self._join_member)
            if self.order == "join-gap":
                # Give this member a checkpoint under the same token that lapsed before any chain audio can bridge.
                with closing(sqlite3.connect(self.store.db_path)) as connection, connection:
                    connection.execute(
                        "UPDATE voice_intake SET recovery_due = ? WHERE client_turn_id = ?",
                        (self.wall_origin, self.joined),
                    )
                blocked_rows = self._receipt_rows()
            await self._next_audio()
            await self._check_pass(self.elapsed)
            if self.order == "join-gap":
                assert self._receipt_rows() == blocked_rows, "audio bridged a different member's isolated gap"
                assert not self._published(self.reply_id)
                return
        copied_due = before[2]
        assert isinstance(copied_due, float)
        while self.wall_now + step <= copied_due + _COMMIT:
            await self._check_pass(self.elapsed + step)
            assert not self.retirement, "a live late-bound reply retired"
            await self._next_audio()
            await self._check_pass(self.elapsed)
        await self._wait(lambda: self.scheduler_idle, "scheduler did not reach its wait before main's cut")
        # Main wins the writer at the old cutoff while the worker is between passes.
        self.elapsed = copied_due + _COMMIT - self.wall_origin + step / 2
        owed = self.main_store.sessions_owing_voice_work(datetime.fromtimestamp(self.wall_now, UTC), None, 1)
        assert owed == [], "main retired a healthy incumbent after a refused join"
        rows = self._receipt_rows()
        assert rows[self.turn][3:] == (retry.claim_token, attempts), "main fenced a healthy late-bound generation"
        assert rows[self.turn][:4] == rows[self.joined][:4], "actual audio did not settle both members at one epoch"
        for turn in (self.turn, self.joined):
            intake = self.store.voice_intake(turn)
            assert intake is not None
            assert intake.pcm
        self.sibling_steps.put_nowait(False)
        await self._wait(
            lambda: self._published(self.reply_id) and self._owned(self.joined).status == "completed",
            "the incumbent did not archive and complete both members",
        )
        [(own, own_claim)] = self.own_answers
        assert self.publications == [
            (self.session, own, own_claim, True), (self.session, self.reply_id, retry.claim_token, True),
        ]
        assert self._publications() == {self.reply_id: (self.turn, self.joined), own: ("third-recording",)}
        assert not self.retirement

    async def _parked_stop(self) -> None:
        await self._wait(lambda: bool(self.stops and self.entered), "accepted speech never parked in real STT")
        [stop] = self.stops
        speech = self._owned(self.speech)
        assert stop.claim_token == speech.claim_token
        assert speech.attempts == 1
        stage = (
            "queued-before-handler"
            if self.departing or self.order in {"retry-ingress", "expired", "fenced"} else
            "native" if self.order == "already-passed" else self.order
        )
        assert self.entered == [stage]

    async def _departure_prehandoff(self, retry: VoiceReplyRecovery | None, connection: object) -> None:
        sibling = self.sibling_id
        assert sibling is not None
        [first] = [item for item in self.claims if item.assistant_turn_id == sibling]
        [first_execution] = self.voice_handoffs
        assert first_execution.turn_id == sibling
        assert not self.ingress
        awaiting_registration = retry is None
        answered = pipeline.owed_turns(connection).answering
        if awaiting_registration:
            assert self.turn not in answered, "the scheduler registered the pending voice before freeze"
            assert not self.submitted
            visible = self._owned(self.turn)
            assert visible.claim_token == (self.parked_claim if self.order == "departure-committed" else None)
        else:
            assert self.turn in answered
        deliver = pipeline.owner_left_deliver(connection)
        assert deliver is not None
        delivery = asyncio.ensure_future(deliver())
        try:
            await self._wait(lambda: self.detach_outcomes == ["started"], "owner-left never began its wait")
            scope = pipeline.departure_work(connection)
            assert scope.frozen_voice_order() == (first_execution.execution_id,)
            allowed = scope.allowed()
            assert allowed is not None
            assert {self.sibling, self.turn} <= allowed
            if retry is None:
                self.claim_return.set()
                retry = await self._registered_retry()
                assert retry.claim_token == self.parked_claim
            initial = self._owned(self.turn)
            assert initial.claim_token == retry.claim_token
            assert initial.claim_expires_at is not None
            self.sibling_audio.set()
            self.speech_release.set()
            await self._wait(
                lambda: self.ingress == [retry] and any(frame.turn_id == self.reply_id for frame in self.voice_handoffs)
                and self._owned(self.speech).status == "unheard",
                "the original retry did not hand on behind the frozen voice after STT settled",
            )
            [retried] = [frame for frame in self.voice_handoffs if frame.turn_id == self.reply_id]
            assert retried.claim_token == retry.claim_token
            handed_at = self.elapsed
            # A stays inside its own artifact bound while B crosses the original durable lease.
            step = min(_ARTIFACT, _PRESTART) / 2
            while self.wall_now <= initial.claim_expires_at or self.elapsed - handed_at <= _PRESTART:
                await self._check_pass(self.elapsed + step)
                assert not self.retirement, "the pre-handoff owed generation lost its frozen predecessor credit"
                observed = self.audio_observed
                self.sibling_steps.put_nowait(True)
                await self._wait(
                    lambda observed=observed: self.audio_observed > observed, "A's audio did not reach the supervisor",
                )
                await self._check_pass(self.elapsed)
                assert not self.hold_lapses
                row = self._owned(self.turn)
                assert (row.claim_token, row.synthesis_attempts) == (retry.claim_token, retry.synthesis_attempts)
                assert self.begun == [sibling]
                assert not self._published(sibling)
                assert not self._published(self.reply_id)
            await asyncio.to_thread(self._check_durable_claim, retry)
            assert any(
                receipt.turn_id == self.turn and receipt.claim == retry.claim_token and receipt.phase == "voice"
                and receipt.observed_at > self.wall_origin + handed_at + _PRESTART
                for receipt in self.receipts
            ), "A's post-handoff progress did not renew B's exact durable hold"
            self.sibling_steps.put_nowait(False)
            await self._wait(
                lambda: self._published(self.reply_id)
                and all(self._owned(turn).status == "completed" for turn in (self.sibling, self.turn)),
                "both frozen voices did not publish and complete",
            )
            await delivery
            assert self.detach_outcomes == ["started", "success"]
            assert [item for item in self.publications if item[1] in {sibling, self.reply_id}] == [
                (self.session, sibling, first.claim_token, True),
                (self.session, self.reply_id, retry.claim_token, True),
            ], repr(self.publications)
            self._assert_separate_recording()
            assert self.begun == [sibling, self.reply_id]
        finally:
            self.sibling_steps.put_nowait(False)
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)

    async def _positive(self, retry: VoiceReplyRecovery) -> None:
        sibling = self.sibling_id
        assert sibling is not None
        initial = self._owned(self.turn)
        assert initial.claim_token == retry.claim_token
        assert initial.claim_expires_at is not None
        self.sibling_audio.set()
        await self._wait(lambda: self._published(sibling), "sibling audio did not reach the real archive")
        assert any(reply == sibling and wrote for _session, reply, _claim, wrote in self.publications)
        # This evaluation is past pre-start, but before the ordinary claim hold can lapse.
        await self._check_pass(_PRESTART + _PRESTART / 4)
        assert not self.retirement, "the valid decode did not protect its queued retry"
        # Cross the ordinary phase deadline and its existing commit settlement window.
        elapsed = _VOICE_HOLD + _COMMIT + _PRESTART / 4
        assert _PRESTART < elapsed < self.decode_s
        await self._check_pass(elapsed)
        assert self.wall_now > initial.claim_expires_at, "the initial durable lease was never crossed"
        assert not self.hold_lapses, "the retry's independent claim hold lapsed"
        assert not self.retirement, "the valid decode did not protect its queued retry"
        await asyncio.to_thread(self._check_durable_claim, retry)
        still = self._owned(self.turn)
        assert (still.claim_token, still.synthesis_attempts) == (retry.claim_token, 1), (
            "sibling audio shortened the retry's durable claim"
        )
        assert self.reply_id not in self.begun
        assert not self._published(self.reply_id)
        self.release()
        await self._wait(lambda: self._published(self.reply_id), "the original canonical retry did not publish")
        assert [entry for entry in self.publications if entry[1] == self.reply_id] == [
            (self.session, self.reply_id, retry.claim_token, True)
        ], "the original canonical retry did not publish exactly once"
        assert self.ingress == [retry]
        await self._wait(
            lambda: self._owned(self.speech).status == "unheard",
            "the separate VAD turn did not settle its completed no-words verdict",
        )
        self._assert_separate_recording()

    def _assert_separate_recording(self) -> None:
        assert len(self.speech_pcm) == 1, "the real STT handler did not hand over one recording"
        [samples] = self.speech_pcm
        speech_bytes = b"".join(
            sample for offset in range(0, len(samples), 2)
            if (sample := samples[offset:offset + 2]) != b"\x00\x00"
        )
        assert speech_bytes == _PCM, "the real STT handler did not forward the accepted waveform"
        assert self._owned(self.speech).assistant_turn_id is None

    async def _negative(self, retry: VoiceReplyRecovery) -> None:
        elapsed = _PRESTART + _PRESTART / 4
        if self.order == "expired":
            await self._check_pass(elapsed)
            assert not self.retirement
            elapsed += self.stop_s
        elif self.order == "fenced":
            speech = self._owned(self.speech)
            assert speech.claim_token is not None
            assert self.store.finish_voice_intake(self.speech, "failed", claim_token=speech.claim_token)
            await self._check_pass(self.elapsed)
            assert not self.retirement
        await self._check_pass(elapsed)
        assert self.retirement == ["voice_never_started"], "unrelated, expired or fenced speech shielded the retry"
        row = self._owned(self.turn)
        assert (row.claim_token, row.synthesis_attempts) == (None, retry.synthesis_attempts + 1)
        assert not self._published(self.reply_id)
        if self.order == "already-passed":
            assert self.ingress == [retry]

    def assert_final(self) -> None:
        """Check committed results after processing and teardown, not in a callback."""
        assert self.checked, "the driver ended before checking the retry"
        with closing(sqlite3.connect(f"{self.store.db_path.as_uri()}?mode=ro", uri=True)) as connection:
            answers = connection.execute(
                "SELECT session_id, id FROM turns WHERE answers_turn_id = ? OR (role = 'assistant' AND text = ?)",
                (self.question_id, f"Answer to {self.turn}."),
            ).fetchall()
            if self.departing:
                sibling_answers = connection.execute(
                    "SELECT session_id, id FROM turns WHERE answers_turn_id = ? OR (role = 'assistant' AND text = ?)",
                    (self.sibling_question_id, f"Answer to {self.sibling}."),
                ).fetchall()
                assert sibling_answers == [(self.session, self.sibling_id)], "A's original answer was duplicated or moved"
        assert answers == [(self.session, self.reply_id)], "the canonical retry duplicated or moved the original answer"
        if self.valid_wait:
            assert self.retirement == []
            assert self._owned(self.turn).synthesis_attempts == 2
            [execution] = [frame for frame in self.voices if frame.turn_id == self.reply_id]
            [retry] = [item for item in self.claims if item.assistant_turn_id == self.reply_id]
            assert execution.claim_token == retry.claim_token
            assert len([entry for entry in self.publications if entry[1] == self.reply_id]) == 1

    def release(self) -> None:
        """Release test-owned barriers even when an assertion aborts the driver."""
        self.speech_release.set()
        self.admit_speech.set()
        self.retry_gate.set()
        self.sibling_audio.set()
        self.claim_return.set()
        self.receipt_return.set()
        if self.late_join:
            self.sibling_steps.put_nowait(False)
