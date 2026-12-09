"""Real inference dispatch and client over an inert framed transport."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
import wave
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, closing
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.suites.integration.inference_decoder_fixture import WholeTurnDecoder
from tests.suites.integration.test_voice_turn_pipeline import (
    exercise_context_identity_ingress,
    exercise_generated_mixed_failure_trace,
    exercise_recognized_recovery_projection,
    exercise_recognized_recovery_recording_ownership,
    exercise_reconnect_answers_each_owed_row,
    exercise_reconnect_courtesy_speech_ownership,
    exercise_reconnect_courtesy_yields_to_fresh_admission,
    exercise_reconnect_migrates_legacy_answers,
    exercise_seeded_restore_real_ingress,
    exercise_unnamed_speech_identity,
    exercise_whole_turn_backend,
)
from therapy.inference import client as inference_client_module
from therapy.inference import service
from therapy.inference.client import InferenceClient, InferenceUnavailable
from therapy.inference.decode_progress import (
    WEDGED_NOTICE_S,
    decode_checkpoint,
    decode_request_budget_s,
)
from therapy.inference.protocol import (
    DECODE_ADMISSION_EXPIRED,
    Frame,
    read_frame_blocking,
)
from therapy.inference.service import (
    HangSettings,
    InferenceService,
    _Connection,  # pyright: ignore[reportPrivateUsage]
    _DecodeJob,  # pyright: ignore[reportPrivateUsage]
)
from therapy.inference.types import DecodedUtterance
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.dialogue_context import DialogueContext, DialogueRow
from therapy.integrations.pipecat.pipeline import MultilingualWhisperSTTService
from therapy.memory.store import VOICE_INTAKE_CLAIM_LEASE_S, MemoryStore
from therapy.voice.fence import own_session
from therapy.voice.recovery_policy import VOICE_RECOVERY_ATTEMPTS

_FIRST = b"\x10\x27"
_TARGET = b"\xf0\xd8"
_OTHER = b"\x20\x00"
# A short request's admission ends even before the incumbent's first suspect timer.
_ADMISSION = WEDGED_NOTICE_S
_CLIENT_END = decode_request_budget_s(_ADMISSION)
# The incumbent can outlive the second request within one genuine native interval.
_FIRST_BUDGET = HangSettings().decode_s
_GUARD = _FIRST_BUDGET + WEDGED_NOTICE_S


class _Wire:
    """One directional byte pipe, with failure injection below the real codec."""

    def __init__(self, peer: asyncio.StreamReader) -> None:
        self.peer = peer
        self.sent: list[Frame] = []
        self.mode: Literal["normal", "drop", "broken", "park"] = "normal"
        self.pending: bytes | None = None
        self.closed = False
        self.parked = asyncio.Event()
        self.release = asyncio.Event()

    def write(self, packet: bytes) -> None:
        if self.closed:
            raise BrokenPipeError("inert wire closed")
        frame = read_frame_blocking(BytesIO(packet).read)
        self.sent.append(frame)
        if self.mode == "broken":
            self.close()
            raise BrokenPipeError("inert wire failed")
        if self.mode == "park":
            self.pending = packet
        elif self.mode == "normal":
            self.peer.feed_data(packet)

    async def drain(self) -> None:
        if self.pending is not None:
            self.parked.set()
            await self.release.wait()
            packet, self.pending = self.pending, None
            if not self.is_closing():
                self.peer.feed_data(packet)

    def is_closing(self) -> bool:
        return self.closed

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.peer.feed_eof()

    async def wait_closed(self) -> None:
        pass


class _UnopenedListener:
    """Exercise run's real task shutdown without starting a server or loading models."""

    async def __aenter__(self) -> _UnopenedListener:
        return self

    async def __aexit__(self, *_args: object) -> None:
        pass

    async def serve_forever(self) -> None:
        await asyncio.Event().wait()


class _Rig:
    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, production_shutdown: bool,
        virtual_clock: bool,
    ) -> None:
        self.loop = asyncio.get_running_loop()
        self.now = 0.0
        self.watched_pcm = _TARGET
        self.release_first = threading.Event()
        self.first_progress = asyncio.Event()
        self.advance_first = threading.Event()
        self.second_progress = asyncio.Event()
        self.native: list[bytes] = []
        self.error: Exception | None = None
        self.invalid_result = False
        self.wakes: asyncio.Queue[float | None] = asyncio.Queue()
        self.outcomes: asyncio.Queue[tuple[object, object, object]] = asyncio.Queue()
        self.service = InferenceService(tmp_path / "unopened-socket")
        self.clients: list[InferenceClient] = []
        self.connections: list[asyncio.Task[None]] = []
        self.calls: list[asyncio.Task[DecodedUtterance]] = []
        self.wires: list[_Wire] = []
        self.dials: dict[str, tuple[asyncio.StreamReader, _Wire]] = {}
        self.service._model_states.update(stt="ready", tts="ready", recall="ready")  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(self.service, "_decoder", self.decode)
        if virtual_clock:
            monkeypatch.setattr(service, "time", SimpleNamespace(monotonic=lambda: self.now))
            monkeypatch.setattr(self.loop, "time", lambda: self.now)
        monkeypatch.setattr(asyncio, "open_unix_connection", self.dial)
        next_wake = self.service._next_wake  # pyright: ignore[reportPrivateUsage]

        def observe_wake(now: float) -> float | None:
            wait = next_wake(now)
            waiting = self.service._waiting  # pyright: ignore[reportPrivateUsage]
            if any(getattr(job, "payload", None) == self.watched_pcm for job in waiting.values()):
                self.wakes.put_nowait(None if wait is None else now + wait)
            return wait

        def observed(name: str, **fields: object) -> None:
            if name == "inference.request":
                self.outcomes.put_nowait((fields["outcome"], fields.get("reason"), fields.get("error_type")))

        monkeypatch.setattr(self.service, "_next_wake", observe_wake)
        monkeypatch.setattr(service, "emit_event", observed)
        if production_shutdown:
            async def no_listener(*_args: object, **_kwargs: object) -> _UnopenedListener:
                return _UnopenedListener()

            async def no_load() -> None:
                pass

            monkeypatch.setattr(asyncio, "start_unix_server", no_listener)
            monkeypatch.setattr(self.service, "_load", no_load)
            self.dispatcher = self.loop.create_task(self.service.run())
        else:
            self.dispatcher = self.loop.create_task(self.service._dispatch())  # pyright: ignore[reportPrivateUsage]

    async def dial(self, path: str) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        reader, writer = self.dials[path]
        return reader, cast(asyncio.StreamWriter, writer)

    def peer(self, deadline: float = _ADMISSION) -> tuple[InferenceClient, _Wire, _Wire]:
        client_reader, server_reader = asyncio.StreamReader(), asyncio.StreamReader()
        to_server, to_client = _Wire(server_reader), _Wire(client_reader)
        self.wires.extend((to_server, to_client))
        path = f"/unopened-{len(self.clients)}"
        self.dials[path] = client_reader, to_server
        client = InferenceClient(path, deadline_s=deadline)
        self.clients.append(client)
        stream = self.service._connection(server_reader, cast(asyncio.StreamWriter, to_client))  # pyright: ignore[reportPrivateUsage]
        self.connections.append(self.loop.create_task(stream))
        return client, to_server, to_client

    def decode(self, pcm: bytes, _threshold: float, _language: str | None) -> service.DecodeResult:
        self.native.append(pcm)
        if pcm == _FIRST:
            decode_checkpoint("encode")()
            self.loop.call_soon_threadsafe(self.first_progress.set)
            assert self.advance_first.wait(_GUARD), "incumbent never reached its second checkpoint"
            decode_checkpoint("segment")()
            self.loop.call_soon_threadsafe(self.second_progress.set)
            assert self.release_first.wait(_GUARD), "incumbent decoder was not joined"
        elif self.error is not None:
            raise self.error
        return {"text": "incomplete"} if self.invalid_result else DecodedUtterance("words", "en", 1.0, 1, 0, False)

    def call(self, client: InferenceClient, pcm: bytes) -> asyncio.Task[DecodedUtterance]:
        task = self.loop.create_task(client.transcribe(pcm, no_speech=0.6, priority="background"))
        self.calls.append(task)
        return task

    async def close(self) -> None:
        for wire in self.wires:
            wire.close()
            wire.release.set()
        self.advance_first.set()
        self.release_first.set()
        self.dispatcher.cancel()
        await asyncio.gather(self.dispatcher, return_exceptions=True)
        tasks = tuple(self.service._unit_tasks)  # pyright: ignore[reportPrivateUsage]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for call in self.calls:
            if not call.done():
                call.cancel()
        await asyncio.gather(*self.calls, return_exceptions=True)
        for connection in self.connections:
            connection.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)
        await asyncio.gather(*(client.close() for client in self.clients))


@asynccontextmanager
async def _exercise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, production_shutdown: bool = False,
    virtual_clock: bool = True,
) -> AsyncGenerator[_Rig]:
    # Construct STT's refund-policy adapter in delegated mode, without a local model.
    monkeypatch.setenv("THERAPY_TEST_MODE", "0")
    monkeypatch.setenv("THERAPY_INFERENCE_PROCESS", "0")
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(tmp_path / "unopened-refund-socket"))
    rig = _Rig(tmp_path, monkeypatch, production_shutdown=production_shutdown, virtual_clock=virtual_clock)
    owner = asyncio.current_task()
    assert owner is not None
    guard = threading.Timer(_GUARD, lambda: rig.loop.call_soon_threadsafe(owner.cancel))
    guard.start()
    try:
        yield rig
    except asyncio.CancelledError as exc:
        raise AssertionError("an in-process wire or dispatcher witness never arrived") from exc
    finally:
        guard.cancel()
        guard.join()
        await rig.close()


def _attempts_after_failure(tmp_path: Path, failure: InferenceUnavailable) -> int:
    """Forward STT's real evidence decision to the same bounded store refund writer."""
    store = MemoryStore(tmp_path)
    session = store.create_session()
    store.accept_voice_intake(session, "recording", _TARGET, 16_000)
    row = store.claim_voice_intake("recording", claimant="worker")
    assert row is not None
    token = row.claim_token
    assert token is not None

    def release(turn: str, claim: str | None, kind: str, uncounted: bool) -> bool:
        assert (turn, claim, kind) == ("recording", token, failure.kind)
        horizon = time.time() + VOICE_INTAKE_CLAIM_LEASE_S
        assert store.begin_voice_recovery_outage(turn, claim_token=token, deadline=horizon) == horizon
        return store.release_voice_intake(turn, claim_token=token, uncounted=uncounted)

    recognizer = MultilingualWhisperSTTService(on_outage=release)
    assert recognizer._deferred_for_outage(failure, "recording", token)  # pyright: ignore[reportPrivateUsage]
    retained = store.voice_intake("recording")
    assert retained is not None
    assert retained.pcm == _TARGET
    return retained.attempts


@pytest.mark.parametrize("timely", [False, True], ids=["no-slot", "timely"])
def test_a_busy_native_decoder_does_not_consume_an_unentered_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timely: bool,
) -> None:
    async def exercise() -> None:
        async with _exercise(tmp_path, monkeypatch) as rig:
            first, _, _ = rig.peer(_FIRST_BUDGET)
            target, sent, replied = rig.peer()
            other, _, _ = rig.peer()
            incumbent = rig.call(first, _FIRST)
            await rig.first_progress.wait()
            waiting = rig.call(target, _TARGET)
            wake = await rig.wakes.get()
            assert rig.native == [_FIRST], "the second native call entered while its model was occupied"
            rig.now = _ADMISSION / 2
            rig.advance_first.set()
            await rig.second_progress.wait()
            assert (await other.hello())["warm"] is True
            if timely:
                rig.release_first.set()
                assert (await waiting).text == "words"
                assert rig.native == [_FIRST, _TARGET]
            else:
                while not waiting.done():
                    if wake is None or wake >= _CLIENT_END:
                        rig.now = _CLIENT_END
                        break
                    rig.now = wake
                    next_wake = rig.loop.create_task(rig.wakes.get())
                    finished, _ = await asyncio.wait((waiting, next_wake), return_when=asyncio.FIRST_COMPLETED)
                    if next_wake not in finished:
                        next_wake.cancel()
                        await asyncio.gather(next_wake, return_exceptions=True)
                        break
                    wake = next_wake.result()
                with pytest.raises(InferenceUnavailable) as refused:
                    await waiting
                print(
                    f"admission={_ADMISSION} client_limit={_CLIENT_END} "
                    f"observed_at={rig.now} verdict={refused.value.kind}",
                )
                assert refused.value.kind == DECODE_ADMISSION_EXPIRED, "queued request reached client expiry without explicit refusal"
                assert rig.now < _CLIENT_END
                assert rig.native == [_FIRST], "refusal arrived after the second native entry"
                request = sent.sent[0].header["id"]
                assert [(frame.header["id"], frame.header["kind"]) for frame in replied.sent] == [
                    (request, DECODE_ADMISSION_EXPIRED),
                ]
                assert _attempts_after_failure(tmp_path, refused.value) == 0
                assert not incumbent.done(), "the positive native occupancy witness escaped"
                rig.release_first.set()
            assert (await incumbent).text == "words"

    asyncio.run(exercise())


@pytest.mark.parametrize("mode", ["native-io", "native-value", "broken", "lost", "native-io-broken", "invalid-result"])
def test_native_verdict_and_wire_failure_are_not_the_same_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    async def exercise() -> None:
        async with _exercise(tmp_path, monkeypatch) as rig:
            target, sent, replied = rig.peer()
            if mode in {"native-io", "native-io-broken"}:
                rig.error = OSError("model read failed")
            if mode == "native-value":
                rig.error = ValueError("model returned invalid data")
            elif mode == "invalid-result":
                rig.invalid_result = True
            elif mode == "lost":
                replied.mode = "drop"
            elif mode in {"broken", "native-io-broken"}:
                replied.mode = "broken"
            request = rig.call(target, _TARGET)
            delivered, verdict, primary = await rig.outcomes.get()
            assert rig.native == [_TARGET], "decoder never entered for the negative wire or verdict case"
            if mode == "lost" or not replied.sent:
                rig.now = _CLIENT_END
            with pytest.raises(InferenceUnavailable) as failed:
                await request
            print(f"case={mode} operation={verdict} wire={delivered} client={failed.value.kind} primary={primary}")
            if mode in {"native-io", "native-value", "invalid-result"}:
                assert failed.value.kind == "decode", "entered native exception produced no prompt decode verdict"
                assert [frame.header["type"] for frame in replied.sent] == ["error"]
                assert replied.sent[0].header["id"] == sent.sent[0].header["id"]
                assert rig.now < _CLIENT_END
            elif mode == "native-io-broken":
                assert failed.value.kind == "socket"
                assert [(frame.header["type"], frame.header["kind"]) for frame in replied.sent] == [("error", "decode")]
                assert (delivered, verdict, primary) == ("delivery_failed", "decode", "OSError"), (
                    "broken delivery masked the primary native failure"
                )
            else:
                assert failed.value.kind == ("deadline" if mode == "lost" else "socket")
                assert [frame.header["type"] for frame in replied.sent].count("transcript") == 1
                assert not any(frame.header["type"] == "error" for frame in replied.sent)
            assert _attempts_after_failure(tmp_path, failed.value) == 1
            rig.error = None
            rig.invalid_result = False
            fresh, _, _ = rig.peer()
            assert (await fresh.hello())["warm"] is True
            assert (await rig.call(fresh, _TARGET)).text == "words"

    asyncio.run(exercise())


@pytest.mark.parametrize("ending", ["peer-close", "shutdown"])
def test_parked_refusal_owns_one_result_but_does_not_own_the_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    async def exercise() -> None:
        async with _exercise(tmp_path, monkeypatch, production_shutdown=ending == "shutdown") as rig:
            busy, _, _ = rig.peer(_FIRST_BUDGET)
            target, sent, reply = rig.peer()
            healthy, _, _ = rig.peer()
            reply.mode = "park"
            running = rig.call(busy, _FIRST)
            await rig.first_progress.wait()
            pending = rig.call(target, _TARGET)
            assert await rig.wakes.get() == _ADMISSION
            rig.now = _ADMISSION / 2
            rig.advance_first.set()
            await rig.second_progress.wait()
            rig.now = _ADMISSION
            await reply.parked.wait()
            [request] = sent.sent
            request_id = request.header["id"]
            assert isinstance(request_id, str)
            [terminal] = reply.sent
            assert (terminal.header["id"], terminal.header["kind"]) == (request_id, DECODE_ADMISSION_EXPIRED)
            jobs = rig.service._jobs  # pyright: ignore[reportPrivateUsage]
            owned = jobs[request_id]
            assert isinstance(owned, _DecodeJob)
            delivery = owned.delivery
            assert delivery is not None, "parked terminal had no owned delivery task"
            assert owned.connection.request_ids == {request_id}

            cancel_heard, cancel_returned = asyncio.Event(), asyncio.Event()
            cancel = rig.service._cancel  # pyright: ignore[reportPrivateUsage]

            async def observed_cancel(identifier: str, connection: _Connection) -> None:
                cancel_heard.set()
                await cancel(identifier, connection)
                cancel_returned.set()

            monkeypatch.setattr(rig.service, "_cancel", observed_cancel)
            await target._send({"type": "cancel", "id": request_id})  # pyright: ignore[reportPrivateUsage]
            await cancel_heard.wait()
            assert cancel_returned.is_set(), "cancel tried to send a second terminal frame after verdict commit"

            rig.release_first.set()
            try:
                assert (await running).text == "words"
                assert (await rig.call(healthy, _OTHER)).text == "words"
            except asyncio.CancelledError as exc:
                raise AssertionError("parked refusal stopped dispatch for another peer") from exc
            assert rig.native == [_FIRST, _OTHER]
            assert not pending.done()
            assert reply.sent == [terminal]
            print(f"ending={ending} admission={_ADMISSION} parked_frames={len(reply.sent)} native_calls={len(rig.native)}")
            if ending == "shutdown":
                rig.dispatcher.cancel()
                await asyncio.gather(rig.dispatcher, return_exceptions=True)
                assert delivery.cancelled(), "service shutdown did not join the parked terminal delivery"
            else:
                await target.close()
                await rig.connections[1]
                assert delivery.cancelled(), "peer close did not join its parked terminal delivery"
            assert request_id not in jobs
            assert owned.connection.request_ids == set()

    asyncio.run(exercise())

_QUIET = b"quiet opening " * 200
_REMAINDER = b"plausible speech" * 200
_WHOLE_PCM = _QUIET + _REMAINDER
_OPENING_TEXT = "I remember"
_REMAINDER_TEXT = "what you said last week."
_WHOLE_TEXT = "I have been thinking about what you said last week."


@pytest.mark.parametrize("case", [
    "quiet-recovery", "clean-turn", "prior-words", "empty", "error", "deadline",
    "socket", "admission", "stale-before", "stale-after",
])
def test_assembled_turn_uses_the_active_inference_backend(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    remainder_kept = case in {"quiet-recovery", "clean-turn", "prior-words", "stale-before", "stale-after"}
    exhausted = case in {"error", "deadline", "socket"}
    success = case in {"quiet-recovery", "clean-turn", "prior-words"}
    async def exercise() -> None:
        async with _exercise(tmp_path, monkeypatch) as rig:
            client, request, reply = rig.peer()
            rig.watched_pcm = _WHOLE_PCM
            monkeypatch.setattr(inference_client_module, "inference_client", lambda: client)
            store = MemoryStore(tmp_path / "owner")
            session = store.create_session()
            turn = "segmented-recording"
            store.accept_voice_intake(session, turn, _WHOLE_PCM, 16_000)
            if exhausted:
                for _ in range(VOICE_RECOVERY_ATTEMPTS - 1):
                    assert store.claim_voice_intake(turn, claimant="earlier")
                    assert store.release_voice_intake_claims("earlier") == 1
            intake = store.claim_voice_intake(turn, claimant="whole-turn-test")
            assert intake is not None
            claim = intake.claim_token
            assert claim is not None
            calls: list[tuple[bytes, str | None]] = []
            markers: list[tuple[str | None, str | None]] = []
            failures: list[tuple[str, str | None, str, bool]] = []
            terminal: list[str] = []
            native = rig.decode

            def decode(pcm: bytes, threshold: float, language: str | None) -> service.DecodeResult:
                if pcm == _FIRST:
                    return native(pcm, threshold, language)
                calls.append((pcm, language))
                if pcm == _WHOLE_PCM and case in {"error", "prior-words"}:
                    raise ValueError("whole recording failed in native")
                text = {
                    _QUIET: _OPENING_TEXT if case == "clean-turn" else "",
                    _REMAINDER: _REMAINDER_TEXT if remainder_kept else "",
                    _WHOLE_PCM: "" if case == "empty" else _WHOLE_TEXT,
                }[pcm]
                rejected = pcm != _WHOLE_PCM and not text
                return DecodedUtterance(text, "en", 0.99, 1, int(rejected), rejected)

            def defer(turn_id: str, token: str | None, kind: str, refund: bool) -> bool:
                failures.append((turn_id, token, kind, refund))
                assert (turn_id, token) == (turn, claim)
                assert token is not None
                horizon = time.time() + VOICE_INTAKE_CLAIM_LEASE_S
                assert store.begin_voice_recovery_outage(turn_id, claim_token=token, deadline=horizon) == horizon
                if exhausted and not refund:
                    terminal.append("failed")
                    return store.finish_voice_intake(turn_id, "failed", claim_token=token)
                return store.release_voice_intake(turn_id, claim_token=token, uncounted=refund)

            def unheard(turn_id: str | None, token: str | None) -> None:
                terminal.append("unheard")
                assert (turn_id, token) == (turn, claim)
                assert store.finish_voice_intake(turn, "unheard", claim_token=claim)

            monkeypatch.setattr(rig.service, "_decoder", decode)
            buffer = pipeline.UserTurnBuffer()
            buffer.file_under(turn, claim)
            stt = MultilingualWhisperSTTService(
                turn_buffer=buffer,
                on_outage=defer,
                claim_is_current=lambda _turn, token: token in store.live_voice_intake_claims((token,)),
            )
            stt.current_language = "en"
            monkeypatch.setattr(stt, "push_frame", AsyncMock())

            def persist(
                pcm: bytes, text: str, language: str, turn_id: str | None, token: str | None,
            ) -> pipeline.PersistedVoiceTurn:
                assert replacement is None, "superseded recovery reached the persistence writer"
                assert (turn_id, token) == (turn, claim)
                assert pcm == _WHOLE_PCM
                result = store.add_turn_once(
                    session, "user", "voice", language, text, audio=pcm,
                    client_turn_id=turn_id, voice_intake_claim=token,
                )
                return pipeline.PersistedVoiceTurn(result.turn_id, session)

            assembler = pipeline.UserTurnAssembler(
                buffer, persist_client_turn=persist, redecode=stt.redecode_whole_turn, on_unheard=unheard,
                on_recognized=lambda turn_id, token: markers.append((turn_id, token)),
            )
            monkeypatch.setattr(assembler, "push_frame", AsyncMock())
            own_session(session)
            for part in (_QUIET, _REMAINDER):
                stt._recordings_awaiting_a_decode.append(  # pyright: ignore[reportPrivateUsage]
                    pipeline._HeardRecording(turn, "scheduler", claim)  # pyright: ignore[reportPrivateUsage]
                )
                async for fragment in stt.run_stt(part):
                    buffer.add_text(fragment.text, "en", fragment.client_turn_id)
            assert calls == [(_QUIET, None), (_REMAINDER, None)]
            assert not markers
            incumbent: asyncio.Task[DecodedUtterance] | None = None
            if case == "admission":
                occupied, _, _ = rig.peer(_FIRST_BUDGET)
                incumbent = rig.call(occupied, _FIRST)
                await rig.first_progress.wait()
            if case == "socket":
                request.mode = "broken"

            whole_reply = asyncio.Event()
            send_reply = reply.write

            def send(packet: bytes) -> None:
                frame = read_frame_blocking(BytesIO(packet).read)
                if frame.header["type"] != "transcript":
                    send_reply(packet)
                    return
                reply.mode = "park" if case == "stale-after" else "drop"
                try:
                    send_reply(packet)
                    whole_reply.set()
                finally:
                    reply.mode = "normal"

            if case in {"stale-after", "deadline"}:
                monkeypatch.setattr(reply, "write", send)

            def replace_claim() -> str:
                assert store.release_voice_intake_claims("whole-turn-test") == 1
                next_intake = store.claim_voice_intake(turn, claimant="replacement")
                assert next_intake is not None
                assert next_intake.claim_token is not None
                assert next_intake.claim_token != claim
                return next_intake.claim_token

            replacement = replace_claim() if case == "stale-before" else None
            boundary: list[str] = []
            claims: dict[str, str | None] = {}
            drain = asyncio.create_task(
                assembler._drain_the_turn(boundary, claims),  # pyright: ignore[reportPrivateUsage]
            )
            if case == "admission":
                assert await rig.wakes.get() is not None
                rig.now = _ADMISSION
                rig.service._slot_changed.set()  # pyright: ignore[reportPrivateUsage]
            elif case == "deadline":
                await whole_reply.wait()
                rig.now = _CLIENT_END
            elif case == "stale-after":
                await reply.parked.wait()
                assert whole_reply.is_set()
                released_markers = markers.copy()
                released_words = store.stored_client_turn(turn)
                replacement = replace_claim()
                reply.release.set()
                await drain
                assert released_markers == [], "final recognition escaped before whole-turn decode finished"
                assert released_words is None
            assert await drain == ("success" if success else "rejected"), "whole-turn outcome discarded usable earlier words"
            if incumbent is not None:
                assert not incumbent.done()
                rig.advance_first.set()
                rig.release_first.set()
                await incumbent

            assert calls[:2] == [(_QUIET, None), (_REMAINDER, None)]
            dispatched_whole = case not in {"clean-turn", "stale-before", "admission", "socket"}
            if dispatched_whole:
                assert calls[2:] == [(_WHOLE_PCM, "en")], "the active backend missed the exact whole-turn request"
            else:
                assert len(calls) == 2, "native received an ineligible whole-turn request"
            requests = [frame for frame in request.sent if frame.header["type"] == "transcribe"]
            assert len(requests) == (2 if case in {"clean-turn", "stale-before"} else 3)
            assert [frame.header.get("session_id") for frame in requests] == [session] * len(requests)
            expected_failure = {
                "error": "decode", "deadline": "deadline", "socket": "socket",
                "admission": DECODE_ADMISSION_EXPIRED,
            }.get(case)
            if expected_failure is None:
                assert failures == []
            else:
                assert failures == [(turn, claim, expected_failure, False)], "whole-turn failure lost or refunded its original claim"
            stored = store.voice_intake(turn)
            assert stored is not None
            if not success:
                assert not markers
                assert store.stored_client_turn(turn) is None
                if replacement is not None:
                    assert stored.state == "transcribing"
                    assert stored.claim_token == replacement
                    assert stored.pcm == _WHOLE_PCM
                    assert terminal == []
                    assert claims == {turn: claim}
                elif exhausted:
                    assert terminal == ["failed"], "failed required recovery settled as unheard"
                    assert stored.state == "failed"
                    assert stored.pcm == _WHOLE_PCM
                    assert stored.attempts == VOICE_RECOVERY_ATTEMPTS
                    assert store.retry_failed_voice_intake(session, turn, revision=stored.revision - 1) == "conflict"
                    assert store.retry_failed_voice_intake(session, turn, revision=stored.revision) == "queued"
                    retried = store.claim_voice_intake(turn, claimant="retry")
                    assert retried is not None
                    assert retried.pcm == _WHOLE_PCM
                    assert retried.attempts == 1
                elif case == "empty":
                    assert terminal == ["unheard"], "successful empty recovery did not reach unheard"
                    assert stored.state == "unheard"
                    assert not stored.pcm
                else:
                    assert terminal == []
                    assert stored.state == "pending_transcription"
                    assert stored.pcm == _WHOLE_PCM
                    assert stored.attempts == 1
                return

            assert terminal == []
            assert markers == [(turn, claim)]
            expected = {
                "quiet-recovery": _WHOLE_TEXT,
                "clean-turn": f"{_OPENING_TEXT} {_REMAINDER_TEXT}",
                "prior-words": _REMAINDER_TEXT,
            }[case]
            with closing(sqlite3.connect(store.db_path)) as db:
                rows = db.execute(
                    "SELECT id, text FROM turns WHERE client_turn_id = ?", (turn,),
                ).fetchall()
            [row] = rows
            turn_db_id, text = row
            assert isinstance(turn_db_id, int)
            assert text == expected
            assert stored.state == "transcribed"
            assert stored.claim_token == claim
            archive = store.turn_audio_path(session, turn_db_id)
            assert archive is not None
            with wave.open(str(archive), "rb") as wav:
                assert wav.readframes(wav.getnframes()) == _WHOLE_PCM

    asyncio.run(exercise())

@pytest.mark.parametrize(
    ("exhausted", "reconcile_fails", "variant"),
    [
        (False, False, "recovery"), (True, False, "recovery"), (True, True, "recovery"),
        (False, False, "clean"), (False, False, "empty"),
    ],
    ids=["recovered", "exhausted-then-retry", "postwrite-read-exhausted", "clean", "empty"],
)
def test_run_bot_uses_the_whole_turn_backend_and_existing_retry(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, exhausted: bool, reconcile_fails: bool,
    variant: Literal["recovery", "clean", "empty"],
) -> None:
    @asynccontextmanager
    async def backend(_socket: Path) -> AsyncGenerator[None]:
        async with _exercise(data_dir, monkeypatch, virtual_clock=False) as rig:
            client, _, _ = rig.peer()
            monkeypatch.setattr(rig.service, "_decoder", WholeTurnDecoder())
            monkeypatch.setattr(inference_client_module, "inference_client", lambda: client)
            yield

    exercise_whole_turn_backend(
        monkeypatch, exhausted, backend, reconcile_fails=reconcile_fails, variant=variant,
    )


@pytest.mark.parametrize("case", ["missing-model", "local-timeout", "local-fallback"])
def test_required_local_recovery_failure_is_not_a_silence_result(
    monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    monkeypatch.delenv("THERAPY_INFERENCE_SOCKET", raising=False)
    model = None if case == "missing-model" else object()
    native_threads: list[int] = []
    transitions: list[tuple[str, str | None, str | None]] = []
    stored: list[tuple[bytes, str, str]] = []
    owner = threading.get_ident()

    def load(stt: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(stt, "_model", model)

    def time_out(*_args: object) -> DecodedUtterance:
        native_threads.append(threading.get_ident())
        raise TimeoutError("the local decoder exceeded its budget")

    def persist(pcm: bytes, text: str, language: str) -> pipeline.PersistedVoiceTurn:
        stored.append((pcm, text, language))
        return pipeline.PersistedVoiceTurn(1, "session")

    def failed(turn: str | None, claim: str | None) -> None:
        transitions.append(("failed", turn, claim))

    def unheard(turn: str | None, claim: str | None) -> None:
        transitions.append(("unheard", turn, claim))

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", load)
    monkeypatch.setattr(pipeline, "_transcribe_utterance", time_out)
    buffer = pipeline.UserTurnBuffer()
    buffer.file_under("local-recording", "local-claim")
    buffer.add_audio(_WHOLE_PCM, "local-recording")
    buffer.note_rejection("local-recording")
    if case == "local-fallback":
        buffer.add_text(_REMAINDER_TEXT, "en", "local-recording")
    stt = MultilingualWhisperSTTService()
    assembler = pipeline.UserTurnAssembler(
        buffer, persist=persist, redecode=stt.redecode_whole_turn, on_failed=failed, on_unheard=unheard,
    )
    monkeypatch.setattr(assembler, "push_frame", AsyncMock())

    async def exercise() -> None:
        outcome = await assembler._drain_the_turn([], {})  # pyright: ignore[reportPrivateUsage]
        if case == "local-fallback":
            assert stored == [(_WHOLE_PCM, _REMAINDER_TEXT, "en")]
            assert transitions == []
            assert outcome == "success"
        else:
            assert transitions == [("failed", "local-recording", "local-claim")], "missing local result settled as silence"
            assert stored == []
            assert outcome == "rejected"

    asyncio.run(exercise())
    if model is None:
        assert native_threads == []
    else:
        [native_thread] = native_threads
        assert native_thread != owner

def test_named_voice_request_freezes_committed_payload_across_adjacent_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = "The same words can belong to different turns."
    context = LLMContext(messages=[{"role": "user", "content": history}])
    buffer = pipeline.UserTurnBuffer()
    writes: list[tuple[str | None, str | None, str]] = []
    requests: list[LLMContextFrame] = []
    registered: list[tuple[str, ...]] = []

    def persist(
        _pcm: bytes, text: str, _language: str, turn: str | None, token: str | None,
    ) -> pipeline.PersistedVoiceTurn | None:
        writes.append((turn, token, text))
        if turn == "declined":
            return None
        return pipeline.PersistedVoiceTurn(len(writes), "session", text=text)

    async def register(
        names: Sequence[str], _carried: int | None, _answer: int | None, _claims: Mapping[str, str | None],
    ) -> int:
        registered.append(tuple(names))
        return len(registered)

    async def capture(frame: object, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, LLMContextFrame):
            requests.append(frame)

    assembler = pipeline.UserTurnAssembler(buffer, persist_client_turn=persist, on_reply_boundary=register)
    monkeypatch.setattr(assembler, "push_frame", capture)

    async def exercise() -> None:
        for name, claim, text in (("first", "A", history), ("next", "B", "Second recording."),
                                  ("declined", "C", "Never committed.")):
            buffer.file_under(name, claim)
            buffer.add_text(text, "en", name)
        for name, claim in (("first", "superseded"), ("first", "A"), ("next", "B"), ("declined", "C")):
            frame = pipeline._NamedVoiceContextFrame(context, ((name, claim),))  # pyright: ignore[reportPrivateUsage]
            await assembler.process_frame(frame, FrameDirection.DOWNSTREAM)
            if claim == "superseded":
                assert not writes, "a superseded named boundary admitted a replacement writer"

    asyncio.run(exercise())
    assert writes == [
        ("first", "A", history), ("next", "B", "Second recording."), ("declined", "C", "Never committed."),
    ], "a named frame wrote outside its captured recording"
    assert registered == [("first",), ("next",)], "declined work reached reply registration"
    assert [frame.metadata.get("therapy.client_turn_ids") for frame in requests] == registered

    def words(snapshot: LLMContext) -> list[object]:
        return [item.get("content") for item in snapshot.get_messages() if isinstance(item, dict)]

    assert [words(frame.context) for frame in requests] == [
        [history, history], [history, history, "Second recording."],
    ], "a later recording changed an already assembled request"


def test_canonical_voice_publication_keeps_the_winning_row_language(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """Observe a real competing insert through publication and worker drain."""
    from tests.suites.integration.test_voice_turn_pipeline import (
        test_atomic_turn_loser_repairs_observation_from_the_stored_winner as exercise,
    )

    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    exercise(monkeypatch, data_dir)


@pytest.mark.parametrize("case", [
    "merge-first", "install-first", "typed-first", "typed-read-failure", "typed-declined",
    "prior-read-failure", "voice-first", "duplicate-merged", "duplicate-absent",
])
def test_context_identity_through_real_worker_ingress(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, case: str,
) -> None:
    exercise_context_identity_ingress(monkeypatch, case)


@pytest.mark.parametrize("declined", [None, "first", "second"], ids=["both", "first-declined", "second-declined"])
def test_grouped_provider_history_tracks_accepted_rows_and_intervening_dialogue(
    monkeypatch: pytest.MonkeyPatch, declined: str | None,
) -> None:
    note = "A note for the recordings."
    shared = DialogueContext(LLMContext(messages=[
        {"role": "system", "content": "System header."},
        {"role": "user", "content": "Existing user."},
    ]))
    shared.identify_tail([10])
    shared.add_message({"role": "system", "content": note})
    buffer = pipeline.UserTurnBuffer()
    names = ("first", "second")
    words = "The same words, two rows."
    for name in names:
        buffer.file_under(name, "common-claim")
        buffer.add_text(words, "en", name)
    requests: list[pipeline._ReplyRequestFrame] = []  # pyright: ignore[reportPrivateUsage]
    ledger = pipeline._ReplyLedger()  # pyright: ignore[reportPrivateUsage]
    actual_targets: list[pipeline.ReplyTarget] = []

    def write(
        _pcm: bytes, text: str, _language: str, name: str | None, _claim: str | None,
    ) -> pipeline.PersistedVoiceTurn | None:
        if name == declined:
            return None
        return pipeline.PersistedVoiceTurn(30 if name == "first" else 50, "session", text=text)

    async def register(
        members: Sequence[str], _carried: int | None, _answered: int | None, claims: Mapping[str, str | None],
    ) -> int:
        owned: list[tuple[str, str]] = []
        for name in members:
            claim = claims[name]
            assert claim is not None
            owned.append((name, claim))
        target = pipeline.ReplyTarget(claims=tuple(owned))
        generation = ledger.register(target)
        actual_targets.append(target)
        return generation

    async def capture(frame: object, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, pipeline._ReplyRequestFrame):  # pyright: ignore[reportPrivateUsage]
            requests.append(frame)

    assembler = pipeline.UserTurnAssembler(buffer, persist_client_turn=write, on_reply_boundary=register)
    monkeypatch.setattr(assembler, "push_frame", capture)
    original = pipeline._NamedVoiceContextFrame(  # pyright: ignore[reportPrivateUsage]
        shared, tuple((name, "common-claim") for name in names),
    )
    asyncio.run(assembler.process_frame(original, FrameDirection.DOWNSTREAM))

    [target] = actual_targets
    expected_names = tuple(name for name in names if name != declined)
    assert target.client_turn_ids == expected_names, "a declined group member entered the reply target"
    [request] = requests
    assert request.metadata.get("therapy.client_turn_ids") == expected_names
    assert isinstance(request.context, DialogueContext)
    history = [
        DialogueRow(20, "assistant", "Older external answer."),
        DialogueRow(40, "assistant", "An answer between the recordings."),
        DialogueRow(60, "user", "A future row."),
    ]
    shared.merge(history)
    request.context.merge(history, through=request.history_through_row)
    expected = [
        ("system", "System header."),
        ("user", "Existing user."),
        ("assistant", "Older external answer."),
    ]
    if declined != "first":
        expected.extend([("system", note), ("user", words)])
    if declined != "second":
        expected.append(("assistant", "An answer between the recordings."))
        if declined == "first":
            expected.append(("system", note))
        expected.append(("user", words))
    assert [(message.get("role"), message.get("content"))
            for message in request.context.get_messages() if isinstance(message, dict)] == expected, (
        "group projection lost durable order, notes, or an intervening row"
    )


@pytest.mark.parametrize("timing", [
    "before-rebuild", "after-admission", "capped", "capped-exhausted",
    "missing-recognition", "wrong-session", "user-quotes-memory-marker",
    "continuity-healthy", "continuity-exhausted", "continuity-nameless", "continuity-older",
])
def test_recognized_recovery_projection_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, timing: str,
) -> None:
    exercise_recognized_recovery_projection(monkeypatch, timing)


@pytest.mark.parametrize("recovery_first", [True, False], ids=["recovery-first", "recording-first"])
def test_recognized_recovery_recording_ownership_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, recovery_first: bool,
) -> None:
    exercise_recognized_recovery_recording_ownership(monkeypatch, recovery_first)


@pytest.mark.parametrize("case", ["healthy", "exhausted", "current", "recovery", "typed-first", "external-unnamed"])
def test_unnamed_speech_identity_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, case: str,
) -> None:
    exercise_unnamed_speech_identity(monkeypatch, case)


@pytest.mark.parametrize("case", ["held-unnamed", "quiet", "superseded", "late-history", "queued-voice"])
def test_reconnect_courtesy_speech_ownership_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, case: str,
) -> None:
    exercise_reconnect_courtesy_speech_ownership(monkeypatch, case)


@pytest.mark.parametrize("case", ["before-response", "response-started", "queued-before-begin"])
def test_reconnect_courtesy_yields_to_fresh_admission_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, case: str,
) -> None:
    exercise_reconnect_courtesy_yields_to_fresh_admission(monkeypatch, case)


@pytest.mark.parametrize("generated", [False, True], ids=["closed-tail", "interleaved"])
def test_reconnect_answers_each_owed_row_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, generated: bool,
) -> None:
    exercise_reconnect_answers_each_owed_row(monkeypatch, generated)


def test_reconnect_migrates_legacy_answers_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    exercise_reconnect_migrates_legacy_answers(monkeypatch, data_dir)


@pytest.mark.parametrize("release", [False, True], ids=["current", "released"])
def test_reply_admission_fences_provider_entry_after_reconciliation(
    monkeypatch: pytest.MonkeyPatch, release: bool,
) -> None:
    """Hold the real dispatch barrier after begin and release its admitted request."""

    async def exercise() -> None:
        entered = asyncio.Event()
        resume = asyncio.Event()
        released: list[int] = []
        finalizer = pipeline._ForegroundReplyFinalizer(  # pyright: ignore[reportPrivateUsage]
            FrameProcessor(), lambda: "en", on_let_go=released.append,
        )

        async def reconcile(_request: LLMContextFrame) -> None:
            entered.set()
            await resume.wait()

        barrier = pipeline._ForegroundReplyDeadline(  # pyright: ignore[reportPrivateUsage]
            finalizer, reconcile=reconcile,
        )
        delivered = AsyncMock()
        monkeypatch.setattr(barrier, "push_frame", delivered)
        frame = pipeline._reply_request(  # pyright: ignore[reportPrivateUsage]
            LLMContextFrame(context=LLMContext([{"role": "user", "content": "My question."}])), 17,
        )
        task = asyncio.create_task(barrier.process_frame(frame, FrameDirection.DOWNSTREAM))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            assert finalizer.reply_in_flight
            if release:
                await finalizer.close()
                assert released == [17]
            resume.set()
            await asyncio.wait_for(task, timeout=2)
            assert delivered.await_count == int(not release), (
                "a released reply reached the provider after reconciliation"
            )
        finally:
            resume.set()
            await finalizer.close()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


def test_reconnect_exhausted_question_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_reconnect_exhausted_question_does_not_starve_the_next,
    )

    exercise_reconnect_exhausted_question_does_not_starve_the_next(monkeypatch, data_dir)


def test_typed_takeover_retires_courtesy_attempt_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_typed_takeover_retires_courtesy_attempt,
    )

    exercise_typed_takeover_retires_courtesy_attempt(monkeypatch, data_dir)


def test_courtesy_closed_before_dispatch_refunds_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_courtesy_closed_before_dispatch_refunds,
    )

    exercise_courtesy_closed_before_dispatch_refunds(monkeypatch, data_dir)


def test_reconnect_retry_progresses_without_another_ready_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_reconnect_exhausted_question_does_not_starve_the_next,
    )

    exercise_reconnect_exhausted_question_does_not_starve_the_next(
        monkeypatch, data_dir, same_connection=True,
    )


def test_shared_failed_member_preserves_healthy_singleton_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    exercise_unnamed_speech_identity(monkeypatch, "shared-write-failure")


def test_unnamed_takeover_keeps_its_own_answer_membership_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_typed_takeover_retires_courtesy_attempt,
    )

    exercise_typed_takeover_retires_courtesy_attempt(monkeypatch, data_dir, unnamed=True)


def test_manual_reply_retry_accepts_one_current_failed_revision_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_reconnect_exhausted_question_does_not_starve_the_next,
    )

    exercise_reconnect_exhausted_question_does_not_starve_the_next(
        monkeypatch, data_dir, same_connection=True, manual_retry=True,
    )


def test_unattributed_shared_failure_still_drains_each_member_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    exercise_unnamed_speech_identity(monkeypatch, "unattributed-shared-failure")


def test_unattributed_mixed_group_drains_both_members_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_unattributed_mixed_group_drains_both_members,
    )

    exercise_unattributed_mixed_group_drains_both_members(monkeypatch, data_dir)


@pytest.mark.parametrize("case", ["legacy", "receipt", "expiry"])
def test_delayed_relay_and_newer_typed_response_through_worker(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, case: str,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_delayed_relay_and_newer_typed_response,
    )

    exercise_delayed_relay_and_newer_typed_response(monkeypatch, data_dir, case)


@pytest.mark.parametrize(("seed", "version"), [(1, 2), (1703, 2), (4139, 2), (9803, 2), (1, 1)])
def test_generated_restore_replays_real_serial_ingress_through_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seed: int, version: int,
) -> None:
    exercise_seeded_restore_real_ingress(monkeypatch, tmp_path, seed, version)


@pytest.mark.parametrize("seed", [73, 104])
def test_generated_mixed_failure_through_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seed: int,
) -> None:
    exercise_generated_mixed_failure_trace(monkeypatch, tmp_path, seed)


@pytest.mark.parametrize("seed", [41, 82, 193])
def test_generated_unnamed_takeover_at_history_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seed: int,
) -> None:
    from random import Random
    from traceback import extract_tb

    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_typed_takeover_retires_courtesy_attempt,
    )

    settled = Random(seed).choice([21, 22, 23])

    def replay(directory: Path, history: int) -> None:
        with monkeypatch.context() as patch:
            patch.setenv("THERAPY_DATA_DIR", str(directory))
            exercise_typed_takeover_retires_courtesy_attempt(
                patch, directory, unnamed=True, settled_pairs=history,
            )

    try:
        replay(tmp_path / "original", settled)
    except AssertionError as failure:
        site = extract_tb(failure.__traceback__)[-1]
        minimal = settled
        for candidate in sorted({0, settled // 2, 20, settled - 1}):
            if candidate >= minimal:
                continue
            try:
                replay(tmp_path / f"shrink-{candidate}", candidate)
            except AssertionError as shrunk:
                if extract_tb(shrunk.__traceback__)[-1] == site:
                    minimal = candidate
        failure.add_note(
            f"seed={seed}, settled_pairs={settled}, "
            f"shrunk_trace=('owed typed row', {minimal} settled pairs, "
            "'courtesy enters provider', 'unnamed speech takes over')"
        )
        raise


def test_older_typed_question_precedes_recognized_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_older_typed_question_precedes_recognized_recovery,
    )

    with monkeypatch.context() as patch:
        try:
            exercise_older_typed_question_precedes_recognized_recovery(
                patch, tmp_path / "original", include_history=True,
            )
        except AssertionError as failure:
            if "younger recognized input overtook" not in str(failure):
                raise
            with monkeypatch.context() as shrink:
                try:
                    exercise_older_typed_question_precedes_recognized_recovery(
                        shrink, tmp_path / "shrunk", include_history=False,
                    )
                except AssertionError as reduced:
                    if "younger recognized input overtook" not in str(reduced):
                        raise
                    failure.add_note(
                        "Shrunk trace: file an older typed question, file and release a younger "
                        "recognized intake, reconnect, observe first provider input and committed reply. "
                        + str(reduced)
                    )
            raise


def test_foreground_typed_takeover_settles_both_rows(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        exercise_foreground_typed_takeover_settles_both_rows,
    )

    exercise_foreground_typed_takeover_settles_both_rows(monkeypatch, data_dir)
