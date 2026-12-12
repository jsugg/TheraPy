"""Integration coverage for streamed synthesis: scheduling, cancellation, client."""

from __future__ import annotations

import asyncio
import fcntl
import itertools
import json
import os
import socket
import struct
import sys
import termios
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
import pytest

from tests.suites.integration.inference_dispatch_gap_fixture import (
    GAP_ARM,
    GAP_DONE,
    GAP_HELD,
    GAP_RELEASE,
)
from tests.suites.integration.inference_synthesizer_fixture import (
    LOAD_HOLD_ENV,
    UNSAYABLE,
    bind_log_path,
    read_markers,
)
from tests.utils.inference_warm import started, warm_hello
from therapy.inference.client import (
    InferenceClient,
    InferenceUnavailable,
    SynthesisBatch,
    SynthesisStream,
)
from therapy.inference.protocol import (
    ProtocolError,
    encode_frame,
    read_frame,
    write_frame,
)

if TYPE_CHECKING:
    from pipecat.pipeline.worker import PipelineWorker

    from therapy.integrations.pipecat.pipeline import (
        _SharedVoiceKokoroTTSService,  # pyright: ignore[reportPrivateUsage]
    )

_FIXTURE = "tests.suites.integration.inference_synthesizer_fixture"


class _VoiceOptions(TypedDict):
    language: str
    voice: str


_VOICE: _VoiceOptions = {"language": "en-us", "voice": "af_heart"}


def _pcm(marker: str) -> bytes:
    encoded = marker.encode("ascii")
    return encoded if len(encoded) % 2 == 0 else encoded + b"\0"


async def _waited_for(predicate: Callable[[], bool], timeout: float) -> float | None:
    """Seconds until `predicate` held, polled every 10 ms; None if not within `timeout`."""
    started = time.monotonic()
    while True:
        if predicate():
            return time.monotonic() - started
        if time.monotonic() - started >= timeout:
            return None
        await asyncio.sleep(0.01)


async def _wait_for(
    predicate: Callable[[], bool], message: str, timeout: float = 5.0
) -> None:
    if await _waited_for(predicate, timeout) is None:
        raise AssertionError(message)


@dataclass(frozen=True, slots=True)
class _Service:
    socket_path: Path
    log_path: Path
    releases: Path
    output: list[str]
    process: asyncio.subprocess.Process

    def release(self, marker: str) -> None:
        (self.releases / marker).touch()

    def markers(self) -> list[str]:
        return read_markers(self.log_path)

    def client(self) -> InferenceClient:
        return InferenceClient(self.socket_path, deadline_s=5.0)


async def _drain(stream: asyncio.StreamReader, lines: list[str]) -> None:
    while line := await stream.readline():
        lines.append(line.decode("utf-8", errors="replace"))


@asynccontextmanager
async def _service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    module: str = "therapy.inference",
    synthesizer: str = "create_synthesizer",
) -> AsyncGenerator[_Service]:
    """The service process (`python -m <module>`), warm, with stand-in models;
    its synthesizer the fixture's factory named `synthesizer`."""
    socket_path = Path("/tmp") / f"therapy-synthesis-{uuid.uuid4().hex}.sock"
    releases = tmp_path / "releases"
    releases.mkdir()
    log_path = tmp_path / "inference.log"
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv(
        "THERAPY_INFERENCE_DECODER_FACTORY", f"{_FIXTURE}:create_decoder"
    )
    monkeypatch.setenv(
        "THERAPY_INFERENCE_SYNTHESIZER_FACTORY", f"{_FIXTURE}:{synthesizer}"
    )
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_LOG_PATH", str(log_path))
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_RELEASE_DIR", str(releases))
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        module,
        "--socket",
        str(socket_path),
        stdout=asyncio.subprocess.PIPE,
    )
    assert process.stdout is not None
    service = _Service(socket_path, log_path, releases, [], process)
    drain = asyncio.create_task(_drain(process.stdout, service.output))
    probe = InferenceClient(socket_path, deadline_s=2.0)
    try:
        await started(socket_path.exists, "service socket was not created")
        hello = await warm_hello(probe)
        assert hello["models"] == {"stt": "ready", "tts": "ready", "recall": "ready"}
        yield service
    finally:
        await probe.close()
        if process.returncode is None:
            process.terminate()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), 3.0)
        if process.returncode is None:
            process.kill()
            await process.wait()
        with suppress(TimeoutError):
            await asyncio.wait_for(drain, 3.0)


async def _collect(stream: SynthesisStream) -> list[SynthesisBatch]:
    return [batch async for batch in stream]


async def _first(stream: SynthesisStream) -> SynthesisBatch:
    return await anext(stream)


def _events(output: list[str], name: str) -> list[dict[str, object]]:
    """The service's structured events called `name`, in the order written."""
    events: list[dict[str, object]] = []
    for line in output:
        with suppress(json.JSONDecodeError):
            record = json.loads(line)
            if not isinstance(record, dict):
                continue
            event = cast("dict[str, object]", record)
            if event.get("event.name") == name:
                events.append(event)
    return events


async def _queued[T](
    client: InferenceClient, request: Callable[[], Coroutine[object, object, T]]
) -> asyncio.Task[T]:
    """Start a request on a connected client and return once the service has it.

    A hello is a round trip on the same connection, whose frames the service
    handles in order: once it answers, the request sent ahead of it is queued.
    """
    await client.hello(deadline_s=2.0)
    task = asyncio.create_task(request())
    await asyncio.sleep(0)
    await client.hello(deadline_s=2.0)
    return task


#: The window the fixtures gave a fresh service to warm in, before it was a hang guard.
_OLD_WARM_WINDOW_S = 5.0


def test_a_service_slower_to_load_than_the_old_window_is_still_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fixtures wait for a service as its callers do, to the product's own warm-up
    horizon, and time nothing by it (gate 2026-11-19: 16 nodes red at a 5 s window on a
    starved host). The stand-in's load is held until a `hello` has answered "not warm"
    at least the old window after the first one, which is past where the old loop set
    its deadline, and only then let go. RED at HEAD: "service did not become warm".
    Mutation: the guard back at the old window -> RED.

    Observation window: from the first `hello` to the warm one; the reddening value is
    the fixture's own failure."""
    monkeypatch.setenv(LOAD_HOLD_ENV, "hold-load")
    not_warm: list[float] = []
    real_hello = InferenceClient.hello

    async def hello_seen(
        client: InferenceClient, *, deadline_s: float = 2.0
    ) -> dict[str, object]:
        hello = await real_hello(client, deadline_s=deadline_s)
        if hello["warm"] is not True:
            not_warm.append(time.monotonic())
            if not_warm[-1] - not_warm[0] >= _OLD_WARM_WINDOW_S:
                (tmp_path / "releases" / "hold-load").touch()
        return hello

    monkeypatch.setattr(InferenceClient, "hello", hello_seen)

    async def exercise() -> list[str]:
        async with _service(tmp_path, monkeypatch) as service:
            return read_markers(service.log_path)

    markers = asyncio.run(exercise())

    held_for = not_warm[-1] - not_warm[0] if not_warm else 0.0
    print(
        f"[slow_load] not_warm_hellos={len(not_warm)} held_for={held_for:.3f}s "
        f"old_window={_OLD_WARM_WINDOW_S}s markers={markers}"
    )
    assert "load:hold-load" in markers, "the load was never held"
    assert held_for >= _OLD_WARM_WINDOW_S, "the load was let go inside the old window"


def test_a_running_live_decode_holds_synthesis_at_the_next_batch_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            speech, voice = service.client(), service.client()
            try:
                stream = voice.synthesize(
                    "hold-tts-first|tts-second", priority="departing", **_VOICE
                )
                first = asyncio.create_task(_first(stream))
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-tts-first"],
                    "first synthesis batch did not start",
                )
                recognition = await _queued(
                    speech,
                    lambda: speech.transcribe(
                        _pcm("hold-stt"), no_speech=0.6, priority="live_stt"
                    ),
                )
                # One slot (D1): the decode waits for the running batch. Window:
                # 0.3 s with the decode queued; reddening value: its marker.
                await asyncio.sleep(0.3)
                assert service.markers() == ["batch:hold-tts-first"], (
                    "a decode started beside a batch short of its suspect time"
                )
                service.release("hold-tts-first")
                await asyncio.wait_for(first, 2.0)
                await _wait_for(
                    lambda: "decode:hold-stt" in service.markers(),
                    "the live decode did not start once the batch returned",
                )
                await asyncio.sleep(0.3)
                assert "batch:tts-second" not in service.markers(), (
                    "synthesis started a batch while a live decode was running"
                )
                service.release("hold-stt")
                await asyncio.wait_for(recognition, 2.0)
                remaining = await asyncio.wait_for(_collect(stream), 2.0)
                assert len(remaining) == 1
                assert service.markers() == [
                    "batch:hold-tts-first",
                    "decode:hold-stt",
                    "batch:tts-second",
                ]
            finally:
                await asyncio.gather(speech.close(), voice.close())

    asyncio.run(exercise())


def test_a_queued_live_decode_holds_synthesis_at_the_next_batch_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another conversation's live batch holds the one slot (D1); behind it wait a
    live reply and its own conversation's newer live decode. Neither starts
    beside the batch; at its boundary the decode goes first, then the reply."""
    from therapy.voice.fence import own_session

    other, conversation = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            blocking, voice, live = (service.client() for _ in range(3))

            async def as_conversation[T](
                session_id: str, request: Callable[[], Coroutine[object, object, T]]
            ) -> T:
                own_session(session_id)
                return await request()

            try:
                busy = asyncio.create_task(
                    as_conversation(
                        other,
                        lambda: _collect(
                            blocking.synthesize(
                                "hold-blocker", priority="live_tts", **_VOICE
                            )
                        ),
                    )
                )
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-blocker"],
                    "the other conversation's batch did not start",
                )
                spoken = await _queued(
                    voice,
                    lambda: as_conversation(
                        conversation,
                        lambda: _collect(
                            voice.synthesize(
                                "tts-first|tts-second", priority="live_tts", **_VOICE
                            )
                        ),
                    ),
                )
                waiting = await _queued(
                    live,
                    lambda: as_conversation(
                        conversation,
                        lambda: live.transcribe(
                            _pcm("live-stt"), no_speech=0.6, priority="live_stt"
                        ),
                    ),
                )
                # No preemption. Window: 0.3 s with both queued; reddening value:
                # either one's marker beside the running batch.
                await asyncio.sleep(0.3)
                assert service.markers() == ["batch:hold-blocker"], (
                    "work started beside a batch short of its suspect time"
                )
                service.release("hold-blocker")
                await asyncio.wait_for(asyncio.gather(busy, spoken, waiting), 2.0)
                assert service.markers() == [
                    "batch:hold-blocker",
                    "decode:live-stt",
                    "batch:tts-first",
                    "batch:tts-second",
                ]
            finally:
                await asyncio.gather(blocking.close(), voice.close(), live.close())

    asyncio.run(exercise())


def test_live_synthesis_is_served_before_departing_synthesis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            blocker, departing, live = (service.client() for _ in range(3))
            try:
                running = asyncio.create_task(
                    _collect(
                        blocker.synthesize(
                            "hold-blocker", priority="background", **_VOICE
                        )
                    )
                )
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-blocker"],
                    "blocking batch did not start",
                )
                old = await _queued(
                    departing,
                    lambda: _collect(
                        departing.synthesize(
                            "departing", priority="departing", **_VOICE
                        )
                    ),
                )
                newest = await _queued(
                    live,
                    lambda: _collect(
                        live.synthesize("live", priority="live_tts", **_VOICE)
                    ),
                )
                service.release("hold-blocker")
                await asyncio.wait_for(
                    asyncio.gather(running, old, newest),
                    3.0,
                )
                assert service.markers() == [
                    "batch:hold-blocker",
                    "batch:live",
                    "batch:departing",
                ]
            finally:
                await asyncio.gather(blocker.close(), departing.close(), live.close())

    asyncio.run(exercise())


def test_a_reply_keeps_its_place_among_replies_of_the_same_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-queued between batches, a reply is not overtaken by a later equal one."""

    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            earlier, later = service.client(), service.client()
            try:
                first = asyncio.create_task(
                    _collect(
                        earlier.synthesize(
                            "hold-a-one|a-two|a-three", priority="departing", **_VOICE
                        )
                    )
                )
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-a-one"],
                    "first reply did not start",
                )
                second = await _queued(
                    later,
                    lambda: _collect(
                        later.synthesize("b-one", priority="departing", **_VOICE)
                    ),
                )
                service.release("hold-a-one")
                await asyncio.wait_for(asyncio.gather(first, second), 3.0)
                assert service.markers() == [
                    "batch:hold-a-one",
                    "batch:a-two",
                    "batch:a-three",
                    "batch:b-one",
                ]
            finally:
                await asyncio.gather(earlier.close(), later.close())

    asyncio.run(exercise())


def test_cancelling_synthesis_reports_whether_a_batch_was_executing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            reader, writer = await asyncio.open_unix_connection(service.socket_path)
            try:
                for request_id, text in (
                    ("running", "hold-running|must-not-run"),
                    ("queued", "must-not-queue"),
                ):
                    await write_frame(
                        writer,
                        {
                            "type": "synthesize",
                            "id": request_id,
                            "account_id": "default",
                            "priority": "background",
                            "text": text,
                            "deadline_s": 5.0,
                            **_VOICE,
                        },
                    )
                    if request_id == "running":
                        await _wait_for(
                            lambda: service.markers() == ["batch:hold-running"],
                            "running batch did not start",
                        )
                await write_frame(writer, {"type": "cancel", "id": "queued"})
                queued = await asyncio.wait_for(read_frame(reader), 1.0)
                await write_frame(writer, {"type": "cancel", "id": "running"})
                running = await asyncio.wait_for(read_frame(reader), 1.0)
                service.release("hold-running")
                terminal = await asyncio.wait_for(read_frame(reader), 2.0)
            finally:
                writer.close()
                await writer.wait_closed()

            assert queued.header == {
                "type": "cancelled",
                "id": "queued",
                "released": True,
                "payload_bytes": 0,
            }
            assert running.header == {
                "type": "cancelled",
                "id": "running",
                "released": False,
                "payload_bytes": 0,
            }
            # The executing batch finished; its audio and the rest were dropped.
            assert terminal.header == {
                "type": "done",
                "id": "running",
                "payload_bytes": 0,
            }
            assert service.markers() == ["batch:hold-running"]

    asyncio.run(exercise())


def test_a_stream_cancelled_mid_batch_stays_unreleased_until_the_batch_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()
            try:
                stream = client.synthesize(
                    "hold-executing|never", priority="live_tts", **_VOICE
                )
                assert stream.released, "a request never sent holds nothing"
                receiving = asyncio.create_task(_first(stream))
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-executing"],
                    "batch did not start",
                )
                assert not stream.released
                receiving.cancel()
                with suppress(asyncio.CancelledError):
                    await receiving
                assert not await stream.settle(1.0), (
                    "a batch still executing in the service was reported released"
                )
                service.release("hold-executing")
                await _wait_for(
                    lambda: stream.released, "the returned batch never released"
                )
                assert service.markers() == ["batch:hold-executing"]
            finally:
                await client.close()

    asyncio.run(exercise())


def test_only_the_service_lets_go_of_a_batch_cancelled_mid_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`let_go` completes when the cancelled batch returns, and never because
    the client itself gave up on a cancel the service had not answered."""

    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            patient = service.client()
            # Gives up on a cancel the service has not answered 3 s after sending it.
            impatient = InferenceClient(service.socket_path, deadline_s=3.0)
            try:
                answered = patient.synthesize(
                    "hold-answered|never", priority="live_tts", **_VOICE
                )
                receiving = asyncio.create_task(_first(answered))
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-answered"],
                    "batch did not start",
                )
                receiving.cancel()
                with suppress(asyncio.CancelledError):
                    await receiving
                answered_let_go = answered.let_go()
                assert not await answered.settle(1.0), "precondition: batch executing"
                assert not answered_let_go.done(), "let go while the batch executes"
                service.release("hold-answered")
                await asyncio.wait_for(answered_let_go, 2.0)

                expired = impatient.synthesize(
                    "hold-expired|never", priority="live_tts", **_VOICE
                )
                gave_up = asyncio.Event()
                expired.add_release_callback(gave_up.set)
                receiving = asyncio.create_task(_first(expired))
                await _wait_for(
                    lambda: (
                        service.markers()
                        == ["batch:hold-answered", "batch:hold-expired"]
                    ),
                    "the second batch did not start",
                )
                receiving.cancel()
                with suppress(asyncio.CancelledError):
                    await receiving
                expired_let_go = expired.let_go()
                await asyncio.wait_for(gave_up.wait(), 5.0)
                assert expired.abandoned, "the client never gave up, unanswered"
                assert not expired.released, "an abandoned request claimed release"
                assert not expired_let_go.done(), (
                    "the client's own expiry was taken for the service letting go"
                )
                service.release("hold-expired")
                await _wait_for(
                    lambda: len(_events(service.output, "inference.request")) == 2,
                    "the service never ended the expired request",
                )
                # Same connection, in order: its terminal frame is read before this.
                await impatient.hello(deadline_s=2.0)
                assert not expired_let_go.done(), (
                    "a request the client gave up on was let go after all"
                )
            finally:
                await patient.close()
                await impatient.close()

    asyncio.run(exercise())


def test_a_caller_that_stops_waiting_for_a_let_go_breaks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One caller cancelling its own `let_go` wait is its own business: the
    batch returning afterwards still lets the request go, the connection's
    reader keeps running, and the next request on it completes."""

    async def exercise() -> list[SynthesisBatch]:
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()
            try:
                held = client.synthesize(
                    "hold-shared|never", priority="live_tts", **_VOICE
                )
                receiving = asyncio.create_task(_first(held))
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-shared"],
                    "batch did not start",
                )
                receiving.cancel()
                with suppress(asyncio.CancelledError):
                    await receiving
                assert not await held.settle(1.0), "precondition: batch executing"
                given_up = held.let_go()
                kept = held.let_go()
                given_up.cancel()
                queued = asyncio.create_task(
                    _collect(client.synthesize("queued", priority="live_tts", **_VOICE))
                )
                # Same connection, in order: the queued request is in the service.
                await client.hello(deadline_s=2.0)
                reader = client._reader_task  # pyright: ignore[reportPrivateUsage]
                service.release("hold-shared")
                try:
                    batches = await asyncio.wait_for(queued, 2.0)
                except InferenceUnavailable as failure:
                    raise AssertionError(
                        f"another request on the connection failed: {failure.kind}"
                    ) from failure
                await asyncio.wait_for(kept, 2.0)
                assert held.released, "the returned batch never let the request go"
                assert reader is not None
                assert not reader.done(), "the connection's reader stopped"
                return batches
            finally:
                await client.close()

    batches = asyncio.run(exercise())

    assert [float(sample) for samples, _ in batches for sample in samples] == [
        float(np.float32(len("queued") / 100.0))
    ]


async def _arm_synthesis_stall(
    socket_path: Path,
    session_id: str,
    seconds: float,
    queued_behind_s: float | None = None,
) -> dict[str, object]:
    """Ask the service, on a connection of its own, to slow one conversation's batch."""
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    try:
        await write_frame(
            writer,
            {
                "type": "synthesis_stall",
                "id": uuid.uuid4().hex,
                "session_id": session_id,
                "seconds": seconds,
                **({} if queued_behind_s is None else {"queued_behind_s": queued_behind_s}),
            },
        )
        return (await read_frame(reader)).header
    finally:
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()


def _stall_witnesses(output: list[str]) -> list[tuple[object, object]]:
    return [
        (event.get("outcome"), event.get("session_id"))
        for event in _events(output, "inference.synthesis_stall")
    ]


def test_the_synthesis_stall_is_refused_unless_switched_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No shipped service slows a reply on request."""
    monkeypatch.delenv("THERAPY_E2E_STALL_FAULT", raising=False)
    session_id = uuid.uuid4().hex

    async def exercise() -> tuple[dict[str, object], list[str]]:
        from therapy.voice.fence import own_session

        async with _service(tmp_path, monkeypatch) as service:
            answer = await _arm_synthesis_stall(service.socket_path, session_id, 0.4)
            client = service.client()

            async def speak() -> None:
                own_session(session_id)
                await _collect(
                    client.synthesize("spoken", priority="live_tts", **_VOICE)
                )

            try:
                await asyncio.wait_for(asyncio.create_task(speak()), 2.0)
            finally:
                await client.close()
            return answer, list(service.output)

    answer, output = asyncio.run(exercise())

    assert (answer.get("type"), answer.get("kind")) == ("error", "unsupported")
    assert _stall_witnesses(output) == []


def test_a_held_batch_returns_no_sooner_than_asked_after_another_conversation_queued_behind_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4ft6d item 6: how long a reply queues behind a held batch is the hold's own.

    Armed with `queued_behind_s`, the held batch outlives its cancel and its
    `after_cancel_s` until another conversation's request has queued behind it,
    and returns that long after: the order is the service's own witnesses (events,
    no sleeps here), under the rig's hang guards.

    Window: from the arm to the other conversation's `inference.request`.
    Reddening values: `ended` before `queued_behind`, or less than
    `queued_behind_s` after it (the slow-voice carrier's c3r4ft6c run: a reply
    that arrived 39 s into a 53 s hold queued 18.9 s, under its 19 s floor); the
    other reply's `queue_ms` under `queued_behind_s`. Mutation: the hold ignores
    the barrier.
    """
    monkeypatch.setenv("THERAPY_E2E_STALL_FAULT", "1")
    held, other = uuid.uuid4().hex, uuid.uuid4().hex
    after_cancel_s, queued_behind_s = 0.05, 0.6

    async def exercise() -> tuple[dict[str, object], list[str]]:
        from therapy.voice.fence import own_session

        async with _service(tmp_path, monkeypatch) as service:
            answer = await _arm_synthesis_stall(
                service.socket_path, held, after_cancel_s, queued_behind_s
            )
            client = service.client()
            streams: list[SynthesisStream] = []

            async def be_held() -> None:
                own_session(held)
                stream = client.synthesize(
                    "first|second", priority="live_tts", **_VOICE
                )
                streams.append(stream)
                await _first(stream)

            async def queue_behind() -> None:
                own_session(other)
                await _collect(client.synthesize("other", priority="live_tts", **_VOICE))

            try:
                receiving = asyncio.create_task(be_held())
                await _wait_for(
                    lambda: _stall_witnesses(service.output) == [("started", held)],
                    "the armed batch was never held",
                )
                receiving.cancel()
                with suppress(asyncio.CancelledError):
                    await receiving
                await _wait_for(
                    lambda: ("cancelled", held) in _stall_witnesses(service.output),
                    "the held batch never heard its cancel",
                )
                await asyncio.wait_for(
                    asyncio.create_task(queue_behind()), queued_behind_s + 5.0
                )
                [stream] = streams
                await asyncio.wait_for(stream.let_go(), 5.0)
            finally:
                await client.close()
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 2,
                "the service did not report both requests",
            )
            return answer, list(service.output)

    answer, output = asyncio.run(exercise())

    assert answer.get("type") == "synthesis_stall_armed", answer
    stall = _events(output, "inference.synthesis_stall")
    at = {str(event["outcome"]): int(cast("int", event["monotonic_ns"])) for event in stall}
    (queued,) = [
        event
        for event in _events(output, "inference.request")
        if event.get("session_id") == other
    ]
    measured = {
        "witnesses": _stall_witnesses(output),
        "ended_after_queued_behind_s": (at.get("ended", 0) - at.get("queued_behind", 0)) / 1e9,
        "other_queue_ms": queued.get("queue_ms"),
        "other_outcome": queued.get("outcome"),
        "queued_behind_s": queued_behind_s,
    }
    print(f"[R4ft6d item 6 barrier] {json.dumps(measured)}")
    assert _stall_witnesses(output) == [
        ("started", held),
        ("cancelled", held),
        ("queued_behind", held),
        ("ended", held),
    ], measured
    assert at["ended"] - at["queued_behind"] >= queued_behind_s * 1e9, measured
    assert queued.get("outcome") == "success", measured
    assert float(cast("float", queued["queue_ms"])) >= queued_behind_s * 1000, measured


def test_a_switched_on_synthesis_stall_holds_one_conversations_next_live_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Armed for one conversation, only its next live batch is held, once: past
    its own synthesis until the cancel for it arrives, then `after_cancel_s`
    longer, so the cancel always finds it executing."""
    monkeypatch.setenv("THERAPY_E2E_STALL_FAULT", "1")
    held, other = uuid.uuid4().hex, uuid.uuid4().hex
    after_cancel_s = 0.4

    async def exercise() -> tuple[dict[str, object], list[list[float]], list[str]]:
        from therapy.voice.fence import own_session

        async with _service(tmp_path, monkeypatch) as service:
            answer = await _arm_synthesis_stall(
                service.socket_path, held, after_cancel_s
            )
            client = service.client()

            async def speak(session_id: str, text: str, priority: str) -> list[float]:
                own_session(session_id)
                batches = await _collect(
                    client.synthesize(text, priority=priority, **_VOICE)
                )
                return [float(sample) for samples, _ in batches for sample in samples]

            async def speak_and_wait(session_id: str, text: str, priority: str) -> None:
                spoken.append(
                    await asyncio.wait_for(
                        asyncio.create_task(speak(session_id, text, priority)), 2.0
                    )
                )

            streams: list[SynthesisStream] = []

            async def be_held() -> None:
                own_session(held)
                stream = client.synthesize(
                    "first|second", priority="live_tts", **_VOICE
                )
                streams.append(stream)
                await _first(stream)

            spoken: list[list[float]] = []
            try:
                await speak_and_wait(other, "other", "live_tts")
                await speak_and_wait(held, "departing", "departing")
                receiving = asyncio.create_task(be_held())
                await _wait_for(
                    lambda: _stall_witnesses(service.output) == [("started", held)],
                    "the armed batch was never held",
                )
                receiving.cancel()
                with suppress(asyncio.CancelledError):
                    await receiving
                [stream] = streams
                await asyncio.wait_for(stream.let_go(), after_cancel_s + 2.0)
                await speak_and_wait(held, "again", "live_tts")
            finally:
                await client.close()
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 4,
                "the service did not report every request",
            )
            return answer, spoken, list(service.output)

    answer, spoken, output = asyncio.run(exercise())

    assert answer.get("type") == "synthesis_stall_armed", answer
    assert _stall_witnesses(output) == [
        ("started", held),
        ("cancelled", held),
        ("ended", held),
    ]
    started, cancelled, ended = (
        int(cast("int", event["monotonic_ns"]))
        for event in _events(output, "inference.synthesis_stall")
    )
    assert started < cancelled < ended
    assert ended - cancelled >= after_cancel_s * 1e9, (
        f"returned {(ended - cancelled) / 1e9:.3f} s after its cancel, "
        f"not {after_cancel_s} s"
    )
    held_outcomes = [
        event.get("outcome")
        for event in _events(output, "inference.request")
        if event.get("session_id") == held and event.get("priority") == "live_tts"
    ]
    assert held_outcomes == ["cancelled", "success"], held_outcomes
    texts = ("other", "departing", "again")
    # The fixture's audio, exactly as the float32 wire carries it.
    expected = [
        [float(np.float32(len(batch) / 100.0)) for batch in text.split("|")]
        for text in texts
    ]
    assert spoken == expected, "an unarmed batch lost its real audio"


def test_the_client_yields_each_batch_as_it_arrives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()
            try:
                stream = client.synthesize(
                    "first|hold-last", priority="live_tts", **_VOICE
                )
                samples, sample_rate = await asyncio.wait_for(anext(stream), 2.0)
                assert sample_rate == 24_000
                assert samples.dtype == np.float32
                assert np.array_equal(samples, np.asarray([0.05], dtype=np.float32))
                # In hand while the next batch is still being made, and held.
                await _wait_for(
                    lambda: service.markers() == ["batch:first", "batch:hold-last"],
                    "last batch did not start",
                )
                service.release("hold-last")
                remaining = await asyncio.wait_for(_collect(stream), 2.0)
                assert [batch[1] for batch in remaining] == [24_000]
                assert stream.released
            finally:
                await client.close()

    asyncio.run(exercise())


def test_a_caller_that_gives_up_frees_its_queued_synthesis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One batch runs at a time, so an abandoned reply must not hold the line."""

    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service:
            first, second, third = (service.client() for _ in range(3))
            try:
                running = asyncio.create_task(
                    _collect(
                        first.synthesize("hold-first", priority="live_tts", **_VOICE)
                    )
                )
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-first"],
                    "first synthesis did not start",
                )
                abandoned_stream = second.synthesize(
                    "abandoned", priority="live_tts", **_VOICE
                )
                abandoned = await _queued(second, lambda: _first(abandoned_stream))
                abandoned.cancel()
                with suppress(asyncio.CancelledError):
                    await abandoned
                # The cancellation the client sends on the caller's behalf, then a
                # round trip on the same connection: frames on one connection are
                # handled in order, so the service has acted on it before release.
                await asyncio.gather(*second._cancels)  # pyright: ignore[reportPrivateUsage]
                await second.hello(deadline_s=2.0)
                live = asyncio.create_task(
                    _collect(third.synthesize("live", priority="live_tts", **_VOICE))
                )
                service.release("hold-first")
                await asyncio.wait_for(asyncio.gather(running, live), 3.0)
            finally:
                await asyncio.gather(first.close(), second.close(), third.close())
            markers = service.markers()
            assert markers == ["batch:hold-first", "batch:live"], (
                f"a synthesis nobody waited for still ran: {markers}"
            )

    asyncio.run(exercise())


def test_each_synthesis_is_reported_with_its_priority_and_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> list[str]:
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()
            try:
                await asyncio.wait_for(
                    _collect(
                        client.synthesize("one|two", priority="live_tts", **_VOICE)
                    ),
                    2.0,
                )
            finally:
                await client.close()
            await _wait_for(
                lambda: any("inference.request" in line for line in service.output),
                "no inference.request event was written",
            )
            return list(service.output)

    output = asyncio.run(exercise())

    events: list[dict[str, object]] = []
    for line in output:
        with suppress(json.JSONDecodeError):
            record = json.loads(line)
            if isinstance(record, dict):
                events.append(cast("dict[str, object]", record))
    [event] = [e for e in events if e.get("event.name") == "inference.request"]
    assert event["operation"] == "synthesize"
    assert event["priority"] == "live_tts"
    assert event["outcome"] == "success"
    assert isinstance(event["duration_ms"], int | float)
    assert isinstance(event["queue_ms"], int | float)


def test_each_request_is_reported_with_the_conversation_it_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which conversation a decode or a reply was for is on its own report."""
    from therapy.voice.fence import own_session

    heard, spoken = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> list[str]:
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()

            async def recognise() -> None:
                own_session(heard)
                await client.transcribe(
                    _pcm("heard"), no_speech=0.6, priority="live_stt"
                )

            async def speak() -> None:
                own_session(spoken)
                await _collect(
                    client.synthesize("spoken", priority="live_tts", **_VOICE)
                )

            try:
                await asyncio.wait_for(asyncio.create_task(recognise()), 2.0)
                await asyncio.wait_for(asyncio.create_task(speak()), 2.0)
            finally:
                await client.close()
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 2,
                "both requests were not reported",
            )
            return list(service.output)

    output = asyncio.run(exercise())

    assert {
        (event.get("operation"), event.get("session_id"))
        for event in _events(output, "inference.request")
    } == {("transcribe", heard), ("synthesize", spoken)}


def test_each_conversation_binds_its_voice_once_and_reports_the_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-14's witness, where the build now happens (owner ruling 2026-11-04).

    A conversation's first reply in a voice binds that voice, and the binding
    is reported as the allowlisted request-path build with its own measurement.
    Later replies in that conversation and voice reuse it and report nothing.
    One report per real binding: never a report without the work.
    """
    from therapy.voice.fence import own_session

    first, second = uuid.uuid4().hex, uuid.uuid4().hex
    replies = [
        (first, "af_heart"),
        (first, "af_heart"),
        (second, "af_heart"),
        (first, "ef_dora"),
    ]

    async def exercise() -> list[str]:
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()

            async def reply(session_id: str, voice: str) -> None:
                own_session(session_id)
                await _collect(
                    client.synthesize(
                        "reply", priority="live_tts", language="en-us", voice=voice
                    )
                )

            try:
                for session_id, voice in replies:
                    await asyncio.wait_for(
                        asyncio.create_task(reply(session_id, voice)), 2.0
                    )
            finally:
                await client.close()
            await _wait_for(
                lambda: (
                    len(_events(service.output, "inference.request")) == len(replies)
                ),
                "not every reply was reported",
            )
            return list(service.output)

    output = asyncio.run(exercise())

    loads = _events(output, "tts.voice.load")
    assert [
        (
            load.get("session_id"),
            load.get("component"),
            load.get("operation"),
            load.get("outcome"),
            load.get("artifact"),
        )
        for load in loads
    ] == [
        (first, "inference", "connection", "success", "fixture-voices"),
        (second, "inference", "connection", "success", "fixture-voices"),
        (first, "inference", "connection", "success", "fixture-voices"),
    ]
    for load in loads:
        for measure in ("duration_ms", "cpu_ms"):
            value = load.get(measure)
            assert isinstance(value, int | float), load
            assert value >= 0, load
    assert read_markers(bind_log_path()) == [
        "bind:af_heart",
        "bind:af_heart",
        "bind:ef_dora",
    ], "a binding was reported without being made, or made without a report"


def test_a_model_built_once_the_service_is_warm_is_a_request_path_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-14 sees model builds in the inference process too.

    Every session build there is observed from before the first load: one during
    start-up reads ``startup``, one while a reply waits reads ``connection`` —
    the label the request-path matcher counts in the server's log.
    """
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_BUILDS", "1")

    async def exercise() -> list[str]:
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()
            try:
                await asyncio.wait_for(
                    _collect(client.synthesize("reply", priority="live_tts", **_VOICE)),
                    2.0,
                )
            finally:
                await client.close()
            await _wait_for(
                lambda: len(_events(service.output, "inference.session.load")) == 2,
                "the service did not report both of its model builds",
            )
            return list(service.output)

    output = asyncio.run(exercise())

    assert [
        (load.get("operation"), load.get("artifact"), load.get("outcome"))
        for load in _events(output, "inference.session.load")
    ] == [
        ("startup", "load-build.onnx", "error"),
        ("connection", "reply-build.onnx", "error"),
    ]


def test_a_stand_in_synthesizer_is_refused_outside_a_test_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured fixture cannot replace the deployed synthesis model."""
    from therapy.inference import service
    from therapy.integrations.pipecat import pipeline

    real = object()
    monkeypatch.setenv(
        "THERAPY_INFERENCE_SYNTHESIZER_FACTORY", f"{_FIXTURE}:create_synthesizer"
    )
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "development")
    monkeypatch.setattr(pipeline, "load_tts_synthesizer", lambda: real)

    assert service._load_synthesizer() is real  # pyright: ignore[reportPrivateUsage]


#: One job-state report as the wire carries it: (state, unit, reason).
type _Report = tuple[object, object, object]


class _Wire:
    """A raw connection to the service whose every frame is kept, in arrival order."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.writer = writer
        self.frames: list[dict[str, object]] = []
        #: When each frame was read, on the loop clock.
        self.arrived: list[float] = []
        self._reading = asyncio.create_task(self._read(reader))

    async def _read(self, reader: asyncio.StreamReader) -> None:
        loop = asyncio.get_running_loop()
        with suppress(ProtocolError, OSError):
            while True:
                self.frames.append((await read_frame(reader)).header)
                self.arrived.append(loop.time())

    def of(self, request_id: str) -> list[dict[str, object]]:
        return [frame for frame in self.frames if frame.get("id") == request_id]

    def reports(self, request_id: str) -> list[_Report]:
        return [
            (frame["state"], frame["unit"], frame["reason"])
            for frame in self.of(request_id)
            if frame["type"] == "state"
        ]

    def timeline(self, request_id: str) -> list[object]:
        """Each frame's type, with a state frame spelled as its report."""
        return [
            (frame["state"], frame["unit"], frame["reason"])
            if frame["type"] == "state"
            else frame["type"]
            for frame in self.of(request_id)
        ]

    async def close(self) -> None:
        self.writer.close()
        with suppress(OSError):
            await self.writer.wait_closed()
        await self._reading


@asynccontextmanager
async def _wire(service: _Service) -> AsyncGenerator[_Wire]:
    reader, writer = await asyncio.open_unix_connection(service.socket_path)
    wire = _Wire(reader, writer)
    try:
        yield wire
    finally:
        await wire.close()


async def _round_trip(wire: _Wire) -> None:
    """A hello answered on `wire`: every frame the service sent it before is read,
    and every frame sent on it before has been handled."""
    hellos = sum(1 for frame in wire.frames if frame["type"] == "hello")
    await write_frame(wire.writer, {"type": "hello"})
    await _wait_for(
        lambda: sum(1 for frame in wire.frames if frame["type"] == "hello") > hellos,
        "the connection stopped answering",
    )


def _transcribe_header(
    request_id: str,
    *,
    priority: str,
    session_id: str | None = None,
    deadline_s: float = 5.0,
) -> dict[str, object]:
    return {
        "type": "transcribe",
        "id": request_id,
        "account_id": "default",
        "priority": priority,
        "no_speech": 0.6,
        "sample_rate": 16_000,
        "deadline_s": deadline_s,
        **({} if session_id is None else {"session_id": session_id}),
    }


def _synthesize_header(
    request_id: str,
    text: str,
    *,
    report_state: bool | None,
    priority: str = "departing",
    session_id: str | None = None,
    deadline_s: float = 5.0,
) -> dict[str, object]:
    return {
        "type": "synthesize",
        "id": request_id,
        "account_id": "default",
        "priority": priority,
        "text": text,
        "deadline_s": deadline_s,
        **_VOICE,
        **({} if report_state is None else {"report_state": report_state}),
        **({} if session_id is None else {"session_id": session_id}),
    }


def test_each_state_change_reaches_a_request_that_asks_and_none_one_that_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queued behind another reply, prepared, then batch by batch: each change of
    state, unit or reason is reported once, in order, and only to the asker."""

    # Change-only reports: no heartbeat repeats inside this test's span.
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")

    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as service, _wire(service) as wire:
            await write_frame(
                wire.writer,
                _synthesize_header("silent", "hold-silent", report_state=None),
            )
            await _wait_for(
                lambda: service.markers() == ["batch:hold-silent"],
                "the blocking reply did not start",
            )
            await write_frame(
                wire.writer,
                _synthesize_header("asks", "hold-asks-one|asks-two", report_state=True),
            )
            await _wait_for(
                lambda: wire.reports("asks") == [("queued", 0, None)],
                f"the queued request was not told so: {wire.timeline('asks')}",
            )
            service.release("hold-silent")
            await _wait_for(
                lambda: (
                    service.markers() == ["batch:hold-silent", "batch:hold-asks-one"]
                ),
                "the asking request's first batch did not start",
            )
            service.release("hold-asks-one")
            await _wait_for(
                lambda: [frame["type"] for frame in wire.of("asks")][-1:] == ["done"],
                f"the asking request did not end: {wire.timeline('asks')}",
            )
            await _wait_for(
                lambda: [frame["type"] for frame in wire.of("silent")][-1:] == ["done"],
                f"the silent request did not end: {wire.of('silent')}",
            )

            # Reddening values: any state frame for "silent"; for "asks", a report
            # out of order, one that never happened, or none while it queued.
            assert [frame["type"] for frame in wire.of("silent")] == ["audio", "done"]
            reports = wire.reports("asks")
            assert reports[0] == ("queued", 0, None), reports
            assert _in_order_within(reports, _TWO_BATCH_REPORTS), reports
            assert [
                frame["type"] for frame in wire.of("asks") if frame["type"] != "state"
            ] == ["audio", "audio", "done"]
            requests = {
                event.get("outcome"): event
                for event in _events(service.output, "inference.request")
            }
            assert set(requests) == {"success"}, requests

    asyncio.run(exercise())


async def _held_between_batches(
    service: _Service,
    wire: _Wire,
    hold: Callable[[], Coroutine[object, object, None]],
    session_id: str,
) -> tuple[list[_Report], list[object], float, float]:
    """Run a two-batch live reply of `session_id` that `hold` blocks at its
    batch boundary.

    `hold` queues work that holds the reply out of its turn and returns once the
    service has it; its marker is `hold-blocker`. Returns the reply's reports,
    its frame types, and when the test saw it held and released the blocker.
    """
    loop = asyncio.get_running_loop()
    await write_frame(
        wire.writer,
        _synthesize_header(
            "voice",
            "hold-voice-first|voice-second",
            report_state=True,
            priority="live_tts",
            session_id=session_id,
        ),
    )
    await _wait_for(
        lambda: "batch:hold-voice-first" in service.markers(),
        "the reply's first batch did not start",
    )
    await hold()
    service.release("hold-voice-first")
    await _wait_for(
        lambda: any(report[0] == "held" for report in wire.reports("voice")),
        f"the reply was never reported held: {wire.timeline('voice')}",
    )
    held_seen = loop.time()
    # Positive witness for the hold: the next batch has not started.
    assert "batch:voice-second" not in service.markers()
    # One round trip on the held connection: the lane is still held after it.
    await write_frame(wire.writer, {"type": "hello"})
    await _wait_for(
        lambda: any(frame["type"] == "hello" for frame in wire.frames),
        "the held service stopped answering",
    )
    assert "batch:voice-second" not in service.markers()
    released = loop.time()
    service.release("hold-blocker")
    await _wait_for(
        lambda: [frame["type"] for frame in wire.of("voice")][-1:] == ["done"],
        f"the held reply did not end: {wire.timeline('voice')}",
    )
    return (
        wire.reports("voice"),
        [frame["type"] for frame in wire.of("voice")],
        held_seen,
        released,
    )


#: Every state a two-batch reply goes through, in order: queued, prepared,
#: queued for its first batch, run; queued for its second, run.
_TWO_BATCH_REPORTS: list[_Report] = [
    ("queued", 0, None),
    ("running", 0, None),
    ("queued", 0, None),
    ("running", 0, None),
    ("queued", 1, None),
    ("running", 1, None),
]


def _held_reply_reports(reason: str) -> list[_Report]:
    """The two-batch reply's states, held at its second batch's boundary."""
    return [*_TWO_BATCH_REPORTS[:5], ("held", 1, reason), _TWO_BATCH_REPORTS[5]]


def _in_order_within(reports: list[_Report], changes: list[_Report]) -> bool:
    """Whether `reports`, repeats collapsed, is an in-order subsequence of `changes`.

    States go out on their connection's own writer, the latest per request
    winning: one superseded before it is written is never sent, and the next
    reads as a repeat. Order is all a caller may rely on.
    """
    remaining = iter(changes)
    collapsed = [
        report
        for index, report in enumerate(reports)
        if index == 0 or report != reports[index - 1]
    ]
    return all(report in remaining for report in collapsed)


def _assert_held_reply(
    wire_reports: list[_Report], types: list[object], reason: str
) -> None:
    """A held two-batch reply: told it was held, then that it ran, in order."""
    held = ("held", 1, reason)
    assert _in_order_within(wire_reports, _held_reply_reports(reason)), wire_reports
    assert held in wire_reports, wire_reports
    assert ("running", 1, None) in wire_reports[wire_reports.index(held) :], (
        wire_reports
    )
    assert [kind for kind in types if kind != "state"] == ["audio", "audio", "done"]


def _policy_hold_ms(output: list[str], operation: str) -> list[tuple[float, float]]:
    """Each finished request's `(policy_hold_ms, queue_ms)`, from the log line itself."""
    return [
        (
            float(cast("float", event["policy_hold_ms"])),
            float(cast("float", event["queue_ms"])),
        )
        for event in _events(output, "inference.request")
        if event.get("operation") == operation
    ]


def test_a_reply_held_by_a_live_decode_is_told_so_then_told_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At its batch boundary the reply waits out its own conversation's newer
    live decode (D2's same-session rule): `held` for `live_speech` while it is
    pending, `running` once it ends. The time the rule held it is reported apart
    from the rest of its wait."""

    # Change-only reports: no heartbeat repeats inside this test's span.
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    conversation = uuid.uuid4().hex

    async def exercise() -> tuple[list[_Report], list[object], float, list[str]]:
        async with _service(tmp_path, monkeypatch) as service, _wire(service) as wire:
            speech = service.client()
            decoding: list[asyncio.Task[object]] = []

            async def decode() -> None:
                decoding.append(
                    await _queued(
                        speech,
                        lambda: _in_session(
                            conversation,
                            lambda: speech.transcribe(
                                _pcm("hold-blocker"),
                                no_speech=0.6,
                                priority="live_stt",
                            ),
                        ),
                    )
                )

            try:
                reports, types, held_seen, released = await _held_between_batches(
                    service, wire, decode, conversation
                )
                await asyncio.wait_for(decoding[0], 2.0)
            finally:
                await speech.close()
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 2,
                "the service did not report both requests",
            )
            return reports, types, released - held_seen, list(service.output)

    reports, types, held_for_s, output = asyncio.run(exercise())

    _assert_held_reply(reports, types, "live_speech")
    [(held_ms, queue_ms)] = _policy_hold_ms(output, "synthesize")
    # Reddening values: absent from the record, zero, or more than the whole wait.
    assert held_for_s * 1000 <= held_ms <= queue_ms, (held_ms, queue_ms, held_for_s)
    assert [held for held, _ in _policy_hold_ms(output, "transcribe")] == [0.0], (
        "a decode no rule held reported a policy hold"
    )


def test_a_departing_reply_waits_queued_while_a_live_recall_goes_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A departing reply lets a live recall go first: by D2's order (live work
    before departing), not by a rule holding it, so it is told `queued`, never
    `held`, and no policy hold is charged to it."""

    # Change-only reports: no heartbeat repeats inside this test's span.
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.setenv(_RECALL_LOG_ENV, str(tmp_path / "inference.log"))

    async def exercise() -> tuple[list[_Report], list[object], list[str], list[str]]:
        async with (
            _service(tmp_path, monkeypatch) as service,
            _wire(service) as wire,
            _wire(service) as recall,
        ):
            await write_frame(
                wire.writer,
                _synthesize_header(
                    "voice", "hold-voice-first|voice-second", report_state=True
                ),
            )
            await _wait_for(
                lambda: "batch:hold-voice-first" in service.markers(),
                "the reply's first batch did not start",
            )
            await _queued_recall(recall, "recall", "hold-blocker", "live_recall")
            service.release("hold-voice-first")
            await _wait_for(
                lambda: any(
                    marker.endswith(":hold-blocker") for marker in _units(service)
                ),
                f"the live recall did not go first: {_units(service)}",
            )
            # Positive witness for the order: the next batch has not started.
            assert "batch:voice-second" not in service.markers()
            service.release("hold-blocker")
            await _wait_for(
                lambda: [frame["type"] for frame in wire.of("voice")][-1:] == ["done"],
                f"the reply did not end: {wire.timeline('voice')}",
            )
            await _wait_for(
                lambda: (
                    [frame["type"] for frame in recall.of("recall")] == ["embedding"]
                ),
                f"the recall was never answered: {recall.timeline('recall')}",
            )
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 2,
                "the service did not report both requests",
            )
            return (
                wire.reports("voice"),
                [frame["type"] for frame in wire.of("voice")],
                _units(service),
                list(service.output),
            )

    reports, types, units, output = asyncio.run(exercise())

    print(f"[sw2-r3 departing reply] reports={reports} units={units}")
    # Reddening values: a `held` report, reports out of order, the recall after
    # the reply's second batch, or a policy hold charged to the reply.
    assert all(report[0] != "held" for report in reports), reports
    assert _in_order_within(reports, _TWO_BATCH_REPORTS), reports
    assert ("queued", 1, None) in reports, reports
    assert [kind for kind in types if kind != "state"] == ["audio", "audio", "done"]
    assert [unit.split(":")[0] for unit in units] == ["batch", "embed", "batch"], units
    assert units[1].endswith(":hold-blocker"), units
    [(held_ms, queue_ms)] = _policy_hold_ms(output, "synthesize")
    assert held_ms == 0.0, (held_ms, queue_ms)
    assert queue_ms > 0.0, (held_ms, queue_ms)


_HEARTBEAT_ENV = "THERAPY_INFERENCE_STATE_HEARTBEAT_S"


def test_a_held_reply_hears_its_state_again_every_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D3a: a reply waiting in the lane is told its state again every heartbeat,
    unchanged or not, so the worker's context outlives any hold (and the service
    is seen alive for it)."""
    heartbeat_s = 0.2
    monkeypatch.setenv(_HEARTBEAT_ENV, str(heartbeat_s))
    conversation = uuid.uuid4().hex

    async def exercise() -> tuple[list[float], list[_Report], list[object]]:
        async with _service(tmp_path, monkeypatch) as service, _wire(service) as wire:
            speech = service.client()
            decoding: list[asyncio.Task[object]] = []

            async def decode() -> None:
                # Its own conversation's newer utterance, queued behind the batch.
                decoding.append(
                    await _queued(
                        speech,
                        lambda: _in_session(
                            conversation,
                            lambda: speech.transcribe(
                                _pcm("hold-blocker"),
                                no_speech=0.6,
                                priority="live_stt",
                            ),
                        ),
                    )
                )

            def held_at() -> list[float]:
                return [
                    at
                    for frame, at in zip(wire.frames, wire.arrived, strict=True)
                    if frame.get("id") == "voice" and frame.get("state") == "held"
                ]

            try:
                await write_frame(
                    wire.writer,
                    _synthesize_header(
                        "voice",
                        "hold-voice-first|voice-second",
                        report_state=True,
                        priority="live_tts",
                        session_id=conversation,
                    ),
                )
                await _wait_for(
                    lambda: "batch:hold-voice-first" in service.markers(),
                    "the reply's first batch did not start",
                )
                await decode()
                service.release("hold-voice-first")
                # Window: ten heartbeats. Reddening value: one held report only.
                await _wait_for(
                    lambda: len(held_at()) >= 4,
                    f"a held reply was not told again: {wire.timeline('voice')}",
                    timeout=10 * heartbeat_s,
                )
                held = held_at()[:4]
                service.release("hold-blocker")
                await asyncio.wait_for(decoding[0], 2.0)
                await _wait_for(
                    lambda: (
                        [frame["type"] for frame in wire.of("voice")][-1:] == ["done"]
                    ),
                    f"the held reply did not end: {wire.timeline('voice')}",
                )
            finally:
                await speech.close()
            return (
                held,
                wire.reports("voice"),
                [frame["type"] for frame in wire.of("voice")],
            )

    held, reports, types = asyncio.run(exercise())

    gaps = [later - earlier for earlier, later in itertools.pairwise(held)]
    print(f"[sw2-r1 heartbeat] gaps_s={gaps}")
    # The first repeat follows the change within one service-wide beat; each
    # later one, a beat after the last. Reddening value: no repeat, or a gap
    # outside these bounds.
    assert gaps[0] <= 3 * heartbeat_s, gaps
    assert all(0.5 * heartbeat_s <= gap <= 3 * heartbeat_s for gap in gaps[1:]), gaps
    _assert_held_reply(reports, types, "live_speech")


def _unread_bytes(sock: socket.socket) -> int:
    """Bytes the kernel holds for a socket nobody has read."""
    raw = fcntl.ioctl(sock.fileno(), termios.FIONREAD, b"\0\0\0\0")
    return int(struct.unpack("i", raw)[0])


#: Enough queued reports to fill a stuck peer's socket (212 992 B here).
_STUCK_FLOOD = 1500


@asynccontextmanager
async def _a_peer_that_stopped_reading(
    service: _Service, *first: bytes
) -> AsyncGenerator[tuple[socket.socket, int]]:
    """A raw connection that sends the frames in `first`, then asks `_STUCK_FLOOD`
    departing replies to report their state, and never reads.

    Yields once its backlog has filled and stopped growing: the service can send
    it nothing more. Yields the socket and that backlog, in bytes.
    """
    loop = asyncio.get_running_loop()
    stuck = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stuck.setblocking(False)
    sending: asyncio.Task[None] | None = None
    try:
        await loop.sock_connect(stuck, str(service.socket_path))
        requests = b"".join(
            [
                *first,
                *(
                    encode_frame(
                        _synthesize_header(
                            f"stuck-{index:05d}-{'x' * 100}",
                            f"stuck-{index}",
                            report_state=True,
                        )
                    )
                    for index in range(_STUCK_FLOOD)
                ),
            ]
        )
        sending = asyncio.create_task(loop.sock_sendall(stuck, requests))
        # Precondition: the stuck peer's backlog filled and stopped growing: the
        # service can send it nothing more (the kernel caps it by buffer
        # overhead: ~33 kB of small frames here).
        readings: list[int] = []

        def backlog_settled() -> bool:
            readings.append(_unread_bytes(stuck))
            return (
                len(readings) >= 3
                and readings[-1] >= 16_000
                and len(set(readings[-3:])) == 1
            )

        deadline = loop.time() + 15.0
        while not backlog_settled():
            assert loop.time() < deadline, f"backlog never settled: {readings}"
            await asyncio.sleep(0.1)
        yield stuck, readings[-1]
    finally:
        if sending is not None:
            sending.cancel()
            with suppress(asyncio.CancelledError, OSError):
                await sending
        stuck.close()


def test_a_peer_that_stops_reading_delays_no_other_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D3d: state reports to a worker that stopped reading pile up for that
    worker alone: another connection's request is still taken, answered and
    served while the lane's rule reports flip that stuck worker's states."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")

    async def exercise() -> dict[str, float]:
        loop = asyncio.get_running_loop()
        async with (
            _service(tmp_path, monkeypatch) as service,
            _wire(service) as busy,
            _wire(service) as live,
            _wire(service) as recall,
        ):
            await write_frame(
                busy.writer,
                _synthesize_header("blocker", "hold-blocker", report_state=None),
            )
            await _wait_for(
                lambda: service.markers() == ["batch:hold-blocker"],
                "the lane's blocker did not start",
            )
            async with _a_peer_that_stopped_reading(service) as (_, backlog_bytes):
                # A live recall goes ahead of the departing stuck jobs at the
                # blocker's boundary; then they run, their state flips go to the
                # stuck peer and their audio sends pile up on it alone.
                await write_frame(
                    recall.writer,
                    {
                        "type": "embed",
                        "id": "recall",
                        "account_id": "default",
                        "priority": "live_recall",
                        "kind": "documents",
                        "count": 1,
                        "deadline_s": 5.0,
                    },
                    json.dumps(["recall"]).encode("utf-8"),
                )
                service.release("hold-blocker")
                await _wait_for(
                    lambda: (
                        [frame["type"] for frame in busy.of("blocker")][-1:] == ["done"]
                    ),
                    "the blocker never ended",
                )
                asked_at = loop.time()
                await write_frame(
                    live.writer,
                    _synthesize_header(
                        "live", "live-one", report_state=True, priority="live_tts"
                    ),
                )
                await write_frame(live.writer, {"type": "hello"})
                # Window: 2 s for the answer, 3 s for the live reply to be served.
                # Reddening value: either missing (a reader or the scheduler waits
                # on the stuck peer's write).
                await _wait_for(
                    lambda: any(frame["type"] == "hello" for frame in live.frames),
                    "another connection's hello waited on the stuck peer",
                    timeout=2.0,
                )
                answered = live.arrived[
                    next(
                        index
                        for index, frame in enumerate(live.frames)
                        if frame["type"] == "hello"
                    )
                ]
                await _wait_for(
                    lambda: (
                        [frame["type"] for frame in live.of("live")][-1:] == ["done"]
                    ),
                    f"the live reply was never served: {live.timeline('live')}",
                    timeout=3.0,
                )
                served = live.arrived[-1]
                reported = live.reports("live")
                assert reported, "the live reply heard no state"
                return {
                    "backlog_bytes": float(backlog_bytes),
                    "answered_s": answered - asked_at,
                    "served_s": served - asked_at,
                }

    measured = asyncio.run(exercise())

    print(f"[sw2-r1 stuck peer] {measured}")
    assert measured["answered_s"] < 2.0, measured


#: A deadline gone while the request waits behind the blocker: it is sent ahead
#: of the stuck peer's flood, whose backlog takes longer than this to settle.
_LATE_DEADLINE_S = 0.05
#: How soon after the blocker ends another conversation's unit must have started.
_SLOT_HANDOFF_S = 2.0


def _late_request(operation: str, session_id: str) -> bytes:
    """A live request of `session_id`'s, id `late`, past its deadline in the queue."""
    if operation == "transcribe":
        header = _transcribe_header(
            "late",
            priority="live_stt",
            session_id=session_id,
            deadline_s=_LATE_DEADLINE_S,
        )
        return encode_frame(header, _pcm("late"))
    if operation == "synthesize":
        return encode_frame(
            _synthesize_header(
                "late",
                "late",
                report_state=None,
                priority="live_tts",
                session_id=session_id,
                deadline_s=_LATE_DEADLINE_S,
            )
        )
    header = {
        **_embed_header("late", "live_recall", deadline_s=_LATE_DEADLINE_S),
        "session_id": session_id,
    }
    return encode_frame(header, json.dumps(["late"]).encode("utf-8"))


async def _frames_until(
    stuck: socket.socket,
    until: Callable[[dict[str, object]], bool],
    timeout: float,
) -> list[dict[str, object]]:
    """Read a raw socket's frames, in order, until one `until` accepts arrives;
    whatever arrived if none did within `timeout`."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()

    async def pump() -> None:
        while data := await loop.sock_recv(stuck, 65_536):
            reader.feed_data(data)
        reader.feed_eof()

    pumping = asyncio.create_task(pump())
    frames: list[dict[str, object]] = []
    try:
        with suppress(TimeoutError, ProtocolError, OSError):
            async with asyncio.timeout(timeout):
                while not frames or not until(frames[-1]):
                    frames.append((await read_frame(reader)).header)
    finally:
        pumping.cancel()
        with suppress(asyncio.CancelledError, OSError):
            await pumping
    return frames


@pytest.mark.parametrize("operation", ["transcribe", "synthesize", "embed"])
def test_a_deadline_answer_to_a_peer_that_stopped_reading_holds_no_slot(
    operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live request whose deadline passed while it queued reaches the slot and
    is answered `deadline` without its native call; a decode is answered
    `admission_deadline` from the waiting queue instead. Its peer has stopped reading,
    so that answer waits on the peer; the slot must not: another conversation's
    unit starts as soon as the blocker ends, and the peer still gets its answer
    once it reads again."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    late_session, other_session = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> dict[str, object]:
        async with (
            _service(tmp_path, monkeypatch) as service,
            _wire(service) as busy,
            _wire(service) as other,
        ):
            await write_frame(
                busy.writer,
                _synthesize_header("blocker", "hold-blocker", report_state=None),
            )
            await _wait_for(
                lambda: service.markers() == ["batch:hold-blocker"],
                "the blocker did not start",
            )
            async with _a_peer_that_stopped_reading(
                service, _late_request(operation, late_session)
            ) as (stuck, backlog_bytes):
                await write_frame(
                    other.writer,
                    _transcribe_header(
                        "other", priority="live_stt", session_id=other_session
                    ),
                    _pcm("other"),
                )
                await _round_trip(other)
                service.release("hold-blocker")
                await _wait_for(
                    lambda: (
                        [frame["type"] for frame in busy.of("blocker")][-1:] == ["done"]
                    ),
                    "the blocker never ended",
                )
                # Window: _SLOT_HANDOFF_S from the blocker's end. Reddening value
                # (HEAD): None, the other conversation's decode never starts while
                # the late answer waits on the stuck peer with the slot.
                handoff_s = await _waited_for(
                    lambda: "decode:other" in service.markers(), _SLOT_HANDOFF_S
                )
                # The marker is a file the service writes; its dispatch line comes
                # through the log pipe, drained by another task, and can trail it.
                logged_s = (
                    None
                    if handoff_s is None
                    else await _waited_for(
                        lambda: any(
                            session == other_session
                            for _, _, session, _ in _dispatches(service.output)
                        ),
                        2.0,
                    )
                )
                dispatched = [
                    (kind, session)
                    for kind, _, session, _ in _dispatches(service.output)
                    if session in (late_session, other_session)
                ]
                # The peer reads again: its answer arrives behind its backlog.
                stuck_frames = await _frames_until(
                    stuck, lambda frame: frame.get("id") == "late", timeout=10.0
                )
            return {
                "backlog_bytes": backlog_bytes,
                "handoff_s": handoff_s,
                "dispatch_logged_s": logged_s,
                "dispatched": dispatched,
                "late_answer": [
                    frame for frame in stuck_frames if frame.get("id") == "late"
                ],
                "stuck_frames": len(stuck_frames),
                "markers": service.markers(),
            }

    measured = asyncio.run(exercise())

    print(f"[sw2-r3-fix deadline holds no slot] {operation} {measured}")
    # A synthesis's first unit is its prepare.
    late_unit = "prepare" if operation == "synthesize" else operation
    dispatched = cast("list[tuple[object, object]]", measured["dispatched"])
    if operation == "transcribe":
        late_dispatched: list[tuple[object, object]] = []
        late_kind = "admission_deadline"
    else:
        # Precondition: the late request reached the slot first, after the blocker.
        assert dispatched[:1] == [(late_unit, late_session)], measured
        late_dispatched = [(late_unit, late_session)]
        late_kind = "deadline"
    # Answered without its native call (a recall stand-in records nothing here).
    assert not any(
        marker.endswith(":late") for marker in cast("list[str]", measured["markers"])
    ), measured
    assert measured["handoff_s"] is not None, (
        f"the slot waited on a peer that stopped reading: {measured}"
    )
    assert dispatched == [
        *late_dispatched,
        ("transcribe", other_session),
    ], measured
    assert measured["late_answer"] == [
        {"type": "error", "id": "late", "kind": late_kind, "payload_bytes": 0}
    ], measured


def test_a_decode_whose_peer_is_gone_before_its_deadline_answer_ends_quietly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live decode past its deadline is answered from the waiting queue after its
    peer stopped taking frames, so its `admission_deadline` answer cannot be
    written. A lost peer is the peer's business, as on every other send path: the
    request is reported (`inference.request` outcome `delivery_failed`), no unit
    failure is logged, and the next unit runs."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    late_session, other_session = uuid.uuid4().hex, uuid.uuid4().hex

    def late_ended(output: list[str]) -> bool:
        return bool(_events(output, "inference.unit_failed")) or any(
            event.get("session_id") == late_session
            for event in _events(output, "inference.request")
        )

    async def exercise() -> dict[str, object]:
        loop = asyncio.get_running_loop()
        async with (
            _service(tmp_path, monkeypatch) as service,
            _wire(service) as busy,
            _wire(service) as other,
        ):
            await write_frame(
                busy.writer,
                _synthesize_header("blocker", "hold-blocker", report_state=None),
            )
            await _wait_for(
                lambda: service.markers() == ["batch:hold-blocker"],
                "the blocker did not start",
            )
            gone = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            gone.setblocking(False)
            try:
                await loop.sock_connect(gone, str(service.socket_path))
                sent_at = loop.time()
                await loop.sock_sendall(
                    gone,
                    _late_request("transcribe", late_session)
                    + encode_frame({"type": "hello"}),
                )
                # Frames are handled in order: the hello's answer says the late
                # decode is queued.
                answered = await _frames_until(
                    gone, lambda frame: frame["type"] == "hello", timeout=2.0
                )
                assert [frame["type"] for frame in answered] == ["hello"], answered
                # The peer takes no more frames: a write to it fails (EPIPE).
                gone.shutdown(socket.SHUT_RD)
                # Precondition: the late decode's deadline is gone before it can
                # reach the slot (the deadline is a time, so this waits on time).
                await _wait_for(
                    lambda: loop.time() >= sent_at + _LATE_DEADLINE_S,
                    "the late decode's deadline never passed",
                )
                await write_frame(
                    other.writer,
                    _transcribe_header(
                        "other", priority="live_stt", session_id=other_session
                    ),
                    _pcm("other"),
                )
                await _round_trip(other)
                service.release("hold-blocker")
                # Window: _SLOT_HANDOFF_S from the release for the late decode to
                # end and the next to be answered. Reddening values (base): an
                # `inference.unit_failed`, and no request reported for it.
                ended_s = await _waited_for(
                    lambda: late_ended(service.output), _SLOT_HANDOFF_S
                )
                served_s = await _waited_for(
                    lambda: "transcript" in [f["type"] for f in other.of("other")],
                    _SLOT_HANDOFF_S,
                )
            finally:
                gone.close()
            output = list(service.output)
        return {
            "ended_s": ended_s,
            "served_s": served_s,
            "dispatched": [
                (kind, session)
                for kind, _, session, _ in _dispatches(output)
                if session in (late_session, other_session)
            ],
            "markers": service.markers(),
            "unit_failed": [
                event.get("error.type")
                for event in _events(output, "inference.unit_failed")
            ],
            "late_outcomes": [
                event.get("outcome")
                for event in _events(output, "inference.request")
                if event.get("session_id") == late_session
            ],
        }

    measured = asyncio.run(exercise())

    print(f"[sw2-r3-fix lost peer] {measured}")
    dispatched = cast("list[tuple[object, object]]", measured["dispatched"])
    assert dispatched[:1] == [("transcribe", other_session)], measured
    assert measured["ended_s"] is not None, measured
    # Answered `admission_deadline` without its native call.
    assert "decode:late" not in cast("list[str]", measured["markers"]), measured
    assert measured["unit_failed"] == [], (
        f"a lost peer was logged as a unit failure: {measured}"
    )
    assert measured["late_outcomes"] == ["delivery_failed"], measured
    assert measured["served_s"] is not None, measured


# --- the service's own hang detection (SW2 R2, D4) ------------------------------

#: The bounds a native call may take before the service declares itself wedged,
#: spelled here rather than imported from what they judge.
_HANG_SYNTHESIS_ENV = "THERAPY_INFERENCE_HANG_SYNTHESIS_S"
_HANG_DECODE_ENV = "THERAPY_INFERENCE_HANG_DECODE_S"
_HANG_DECODE_PER_AUDIO_ENV = "THERAPY_INFERENCE_HANG_DECODE_PER_AUDIO_S"
#: How a wedged service ends: the supervisor reads this status as "replace it".
_WEDGED_EXIT_STATUS = os.EX_SOFTWARE
#: Scheduling slack past a bound before a verdict it owes counts as missing.
_VERDICT_SLACK_S = 3.0
#: The longest a verdict may hold the process up telling a peer that stopped
#: reading, plus flushing its log.
_VERDICT_NOTICE_S = 2.0


async def _failure_of(request: asyncio.Task[object]) -> str:
    """The kind a request failed with; a request that answered is a red."""
    try:
        answered = await request
    except InferenceUnavailable as failure:
        return failure.kind
    raise AssertionError(f"a request on a wedged service answered: {answered!r}")


async def _exit_status(service: _Service, within_s: float) -> int | None:
    with suppress(TimeoutError):
        return await asyncio.wait_for(service.process.wait(), within_s)
    return None


async def _all_output(service: _Service, name: str) -> list[dict[str, object]]:
    """Every `name` record the service wrote by its exit; none while it runs."""
    if service.process.returncode is None:
        return []
    deadline = time.monotonic() + 3.0
    while not _events(service.output, name) and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    return _events(service.output, name)


def test_a_hung_batch_fails_every_job_on_every_connection_and_ends_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D4: a synthesis batch past its bound is a hang. Every job on every
    connection — the hung batch, a reply queued behind it, a decode running on
    another lane — fails `wedged`, the verdict is reported with what hung, and
    the process ends with the status its supervisor replaces."""
    bound_s = 0.5
    monkeypatch.setenv(_HANG_SYNTHESIS_ENV, str(bound_s))
    monkeypatch.setenv(_HANG_DECODE_ENV, "30")
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")

    async def exercise() -> tuple[list[str], int | None, list[dict[str, object]], int]:
        async with _service(tmp_path, monkeypatch) as service:
            pid = service.process.pid
            first, second = service.client(), service.client()
            try:
                hung = asyncio.create_task(
                    _collect(first.synthesize("hold-a", priority="live_tts", **_VOICE))
                )
                await _wait_for(
                    lambda: "batch:hold-a" in service.markers(),
                    "the hung batch never started",
                )
                decoding = asyncio.create_task(
                    second.transcribe(
                        _pcm("hold-c"), no_speech=0.6, priority="live_stt"
                    )
                )
                await _wait_for(
                    lambda: "decode:hold-c" in service.markers(),
                    "the other lane's decode never started",
                )
                queued = await _queued(
                    second,
                    lambda: _collect(
                        second.synthesize("queued-b", priority="live_tts", **_VOICE)
                    ),
                )
                # Window: the bound plus slack from the batch's start, and the
                # notices' own bound. Reddening value: any request answered, or
                # failing any other way (HEAD: the fixture's 10 s release
                # timeout fails the batch `synthesize`).
                kinds = [
                    await asyncio.wait_for(
                        _failure_of(cast("asyncio.Task[object]", request)),
                        bound_s + _VERDICT_SLACK_S + _VERDICT_NOTICE_S,
                    )
                    for request in (hung, decoding, queued)
                ]
                status = await _exit_status(
                    service, _VERDICT_NOTICE_S + _VERDICT_SLACK_S
                )
                return (
                    kinds,
                    status,
                    await _all_output(service, "inference.wedged"),
                    pid,
                )
            finally:
                service.release("hold-c")
                await first.close()
                await second.close()

    kinds, status, wedged, pid = asyncio.run(exercise())

    print(f"[sw2-r2 verdict] kinds={kinds} status={status} wedged={wedged}")
    assert kinds == ["wedged", "wedged", "wedged"], kinds
    assert status == _WEDGED_EXIT_STATUS, f"the wedged service exited {status}"
    [verdict] = wedged
    assert verdict["severity"] == "ERROR", verdict
    assert verdict["operation"] == "synthesize", verdict
    assert verdict["outcome"] == "wedged", verdict
    # Read from the formatted line: each field must be allow-listed to be here.
    assert verdict["pid"] == pid, verdict
    assert verdict["input_size"] == len("hold-a"), verdict
    elapsed_ms = cast(float, verdict["duration_ms"])
    assert bound_s * 1000 <= elapsed_ms < (bound_s + _VERDICT_SLACK_S) * 1000, verdict


def test_a_slow_batch_inside_its_bound_is_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D4: slow is not hung. A batch that returns inside its bound is served,
    and the bound it armed is let go: no verdict then or later."""
    bound_s, held_s = 1.5, 0.8
    monkeypatch.setenv(_HANG_SYNTHESIS_ENV, str(bound_s))
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")

    async def exercise() -> tuple[int, dict[str, object], int | None, int]:
        loop = asyncio.get_running_loop()
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()
            try:
                slow = asyncio.create_task(
                    _collect(
                        client.synthesize("hold-slow", priority="live_tts", **_VOICE)
                    )
                )
                await _wait_for(
                    lambda: "batch:hold-slow" in service.markers(),
                    "the slow batch never started",
                )
                started = loop.time()
                await asyncio.sleep(held_s)
                service.release("hold-slow")
                batches = await asyncio.wait_for(slow, 3.0)
                # Window: twice the bound from the batch's start, so a timer left
                # armed would have fired. Reddening value: a verdict in it.
                await asyncio.sleep(max(0.0, started + 2 * bound_s - loop.time()))
                hello = await client.hello(deadline_s=2.0)
                return (
                    len(batches),
                    hello,
                    service.process.returncode,
                    len(_events(service.output, "inference.wedged")),
                )
            finally:
                await client.close()

    batches, hello, status, verdicts = asyncio.run(exercise())

    print(f"[sw2-r2 slow] batches={batches} hello={hello} status={status}")
    assert batches == 1
    # Positive witness for the absences: the same service answers, warm.
    assert hello["warm"] is True, hello
    assert status is None, f"a slow batch ended the service: {status}"
    assert verdicts == 0


def test_the_decode_bound_grows_with_the_audio_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D4: a decode's bound is its base plus seconds per second of audio. Half a
    second of audio held a second is inside its bound; a few samples held as
    long are past theirs."""
    base_s, per_audio_s, held_s = 0.5, 2.0, 1.0
    monkeypatch.setenv(_HANG_DECODE_ENV, str(base_s))
    monkeypatch.setenv(_HANG_DECODE_PER_AUDIO_ENV, str(per_audio_s))
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    #: Half a second at 16 kHz int16; the fixture reads its marker before the pad.
    long_audio = _pcm("hold-long").ljust(16_000, b"\0")
    short_audio = _pcm("hold-short")

    async def exercise() -> tuple[str, str, int | None, list[dict[str, object]]]:
        async with _service(tmp_path, monkeypatch) as service:
            client = service.client()
            try:
                long_decode = asyncio.create_task(
                    client.transcribe(long_audio, no_speech=0.6, priority="live_stt")
                )
                await _wait_for(
                    lambda: "decode:hold-long" in service.markers(),
                    "the long decode never started",
                )
                await asyncio.sleep(held_s)
                service.release("hold-long")
                heard = (await asyncio.wait_for(long_decode, 3.0)).text
                short_decode = asyncio.create_task(
                    client.transcribe(short_audio, no_speech=0.6, priority="live_stt")
                )
                # Window: its own bound plus slack; reddening value (HEAD): the
                # fixture's 10 s timeout fails it `decode`, never `wedged`.
                kind = await asyncio.wait_for(
                    _failure_of(cast("asyncio.Task[object]", short_decode)),
                    base_s + _VERDICT_SLACK_S + _VERDICT_NOTICE_S,
                )
                status = await _exit_status(
                    service, _VERDICT_NOTICE_S + _VERDICT_SLACK_S
                )
                return (
                    heard,
                    kind,
                    status,
                    await _all_output(service, "inference.wedged"),
                )
            finally:
                service.release("hold-short")
                await client.close()

    heard, kind, status, wedged = asyncio.run(exercise())

    print(f"[sw2-r2 decode bound] heard={heard!r} kind={kind} status={status} {wedged}")
    assert heard == "hold-long", "half a second of audio was judged by the base bound"
    assert kind == "wedged"
    assert status == _WEDGED_EXIT_STATUS
    [verdict] = wedged
    assert verdict["operation"] == "transcribe", verdict
    assert verdict["input_size"] == len(short_audio) // 2, verdict
    elapsed_ms = cast(float, verdict["duration_ms"])
    assert base_s * 1000 <= elapsed_ms < held_s * 1000 + _VERDICT_SLACK_S * 1000, (
        verdict
    )


def test_a_wedged_service_refuses_what_arrives_after_its_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D4: between its verdict and its exit the service takes nothing new: a
    request is refused `wedged` and a `hello` says it is not warm. The window is
    held open by a peer that stopped reading, whose notices the verdict waits
    out for a bounded time only."""
    bound_s = 6.0
    monkeypatch.setenv(_HANG_SYNTHESIS_ENV, str(bound_s))
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    #: Enough queued reports to fill the stuck peer's socket (as the D3d test).
    flood = 1500

    async def exercise() -> tuple[list[object], dict[str, object], int | None, float]:
        loop = asyncio.get_running_loop()
        async with (
            _service(tmp_path, monkeypatch) as service,
            _wire(service) as busy,
            _wire(service) as late,
        ):
            stuck = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            stuck.setblocking(False)
            sending: asyncio.Task[None] | None = None
            try:
                await write_frame(
                    busy.writer,
                    _synthesize_header("hung", "hold-hung", report_state=None),
                )
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-hung"],
                    "the hung batch did not start",
                )
                started = loop.time()
                await loop.sock_connect(stuck, str(service.socket_path))
                requests = b"".join(
                    encode_frame(
                        _synthesize_header(
                            f"stuck-{index:05d}-{'x' * 100}",
                            f"stuck-{index}",
                            report_state=True,
                        )
                    )
                    for index in range(flood)
                )
                sending = asyncio.create_task(loop.sock_sendall(stuck, requests))
                readings: list[int] = []

                def backlog_settled() -> bool:
                    readings.append(_unread_bytes(stuck))
                    return (
                        len(readings) >= 3
                        and readings[-1] >= 16_000
                        and len(set(readings[-3:])) == 1
                    )

                while not backlog_settled():
                    assert loop.time() < started + bound_s - 1.0, (
                        f"precondition: the stuck peer's backlog never settled "
                        f"inside the bound: {readings}"
                    )
                    await asyncio.sleep(0.1)
                # Window: the bound plus slack from the batch's start. Reddening
                # value (HEAD): no verdict; the batch fails `synthesize` at 10 s.
                await _wait_for(
                    lambda: (
                        [frame["type"] for frame in busy.of("hung")][-1:] == ["error"]
                    ),
                    f"the hung batch was never failed: {busy.timeline('hung')}",
                    timeout=bound_s + _VERDICT_SLACK_S,
                )
                failed_at = loop.time()
                await write_frame(
                    late.writer,
                    _synthesize_header(
                        "late", "late-one", report_state=True, priority="live_tts"
                    ),
                )
                await write_frame(late.writer, {"type": "hello"})
                await _wait_for(
                    lambda: any(frame["type"] == "hello" for frame in late.frames),
                    f"nothing answered after the verdict: {late.frames}",
                    timeout=_VERDICT_NOTICE_S,
                )
                hello = next(frame for frame in late.frames if frame["type"] == "hello")
                status = await _exit_status(
                    service, _VERDICT_NOTICE_S + _VERDICT_SLACK_S
                )
                return (
                    [busy.of("hung")[-1].get("kind"), *late.of("late")],
                    hello,
                    status,
                    failed_at - started,
                )
            finally:
                if sending is not None:
                    sending.cancel()
                    with suppress(asyncio.CancelledError, OSError):
                        await sending
                stuck.close()

    seen, hello, status, verdict_s = asyncio.run(exercise())

    print(
        f"[sw2-r2 refusal] seen={seen} hello={hello} status={status} at={verdict_s:.3f}"
    )
    hung_kind, *late = seen
    assert hung_kind == "wedged", seen
    assert verdict_s >= bound_s, f"declared {verdict_s:.3f} s in, inside its bound"
    assert late == [
        {"type": "error", "id": "late", "kind": "wedged", "payload_bytes": 0}
    ], f"a request after the verdict was not refused `wedged`: {late}"
    assert hello["warm"] is False, f"a wedged service said it was warm: {hello}"
    assert status == _WEDGED_EXIT_STATUS


# --- one speech slot and due-time order (SW2 R3, D1 + D2) -------------------------

#: The scheduling settings (D8), spelled here rather than imported from what
#: they judge.
_WAIT_LIVE_ENV = "THERAPY_INFERENCE_WAIT_LIVE_S"
_WAIT_DEPARTING_ENV = "THERAPY_INFERENCE_WAIT_DEPARTING_S"
_SUSPECT_SYNTHESIS_ENV = "THERAPY_INFERENCE_SUSPECT_SYNTHESIS_S"
_RECALL_LOG_ENV = "THERAPY_INFERENCE_FIXTURE_RECALL_LOG_PATH"
#: How long an absence is watched for while every competitor is queued: the
#: file's own idiom, far beyond a dispatch decision (sub-millisecond here).
_OBSERVE_S = 0.3


def _units(service: _Service) -> list[str]:
    """The units the stand-in models ran, in order; a recall model's build aside."""
    return [marker for marker in service.markers() if not marker.startswith("build:")]


async def _in_session[T](
    session_id: str | None, request: Callable[[], Coroutine[object, object, T]]
) -> T:
    """Run `request` as `session_id`'s conversation's work (None: nobody named)."""
    from therapy.voice.fence import own_session

    if session_id is not None:
        own_session(session_id)
    return await request()


def _dispatches(output: list[str]) -> list[tuple[object, object, object, object]]:
    """Each unit the slot started, in order: (operation, rule, session, priority)."""
    return [
        (
            event.get("operation"),
            event.get("rule"),
            event.get("session_id"),
            event.get("priority"),
        )
        for event in _events(output, "inference.dispatch")
    ]


def _requests_by_session(output: list[str]) -> dict[object, dict[str, object]]:
    return {
        event.get("session_id"): event for event in _events(output, "inference.request")
    }


async def _blocking_batch(
    service: _Service, client: InferenceClient, session_id: str
) -> asyncio.Task[list[SynthesisBatch]]:
    """Another conversation's live batch, `hold-blocker`, running in the slot."""
    blocker = asyncio.create_task(
        _in_session(
            session_id,
            lambda: _collect(
                client.synthesize("hold-blocker", priority="live_tts", **_VOICE)
            ),
        )
    )
    await _wait_for(
        lambda: _units(service) == ["batch:hold-blocker"],
        "the blocking batch did not start",
    )
    return blocker


def _embed_header(
    request_id: str, priority: str, *, deadline_s: float = 5.0
) -> dict[str, object]:
    return {
        "type": "embed",
        "id": request_id,
        "account_id": "default",
        "priority": priority,
        "kind": "documents",
        "count": 1,
        "deadline_s": deadline_s,
    }


async def _queued_recall(
    wire: _Wire, request_id: str, text: str, priority: str
) -> None:
    """Send a recall and return once the service has it (a hello round trip)."""
    await write_frame(
        wire.writer,
        _embed_header(request_id, priority),
        json.dumps([text]).encode("utf-8"),
    )
    await _round_trip(wire)


def test_one_slot_runs_no_two_native_calls_at_once_before_suspect_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D1: decodes, prepares, batches and recall chunks share one slot. A live
    decode and a live recall that arrive while a live batch runs, short of its
    suspect time, wait for it and then run one at a time; nothing is lent."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.setenv(_RECALL_LOG_ENV, str(tmp_path / "inference.log"))
    batch_session, decode_session = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> tuple[list[str], list[str], list[str], int]:
        async with _service(tmp_path, monkeypatch) as service, _wire(service) as recall:
            voice, speech = service.client(), service.client()
            try:
                blocker = await _blocking_batch(service, voice, batch_session)
                decode = await _queued(
                    speech,
                    lambda: _in_session(
                        decode_session,
                        lambda: speech.transcribe(
                            _pcm("live-decode"), no_speech=0.6, priority="live_stt"
                        ),
                    ),
                )
                await _queued_recall(recall, "recall", "live-recall", "live_recall")
                # Window: _OBSERVE_S with both queued. Reddening value (HEAD): the
                # decode or the recall starts beside the running batch.
                await asyncio.sleep(_OBSERVE_S)
                during = _units(service)
                service.release("hold-blocker")
                await asyncio.wait_for(asyncio.gather(blocker, decode), 3.0)
                await _wait_for(
                    lambda: (
                        [frame["type"] for frame in recall.of("recall")]
                        == ["embedding"]
                    ),
                    f"the recall was never answered: {recall.timeline('recall')}",
                )
            finally:
                await asyncio.gather(voice.close(), speech.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 3,
                "the service did not report every request",
            )
            return during, _units(service), list(service.output), service.process.pid

    during, markers, output, pid = asyncio.run(exercise())

    requests = _events(output, "inference.request")
    print(f"[sw2-r3 one slot] during={during} markers={markers}")
    print(f"[sw2-r3 one slot] dispatches={_dispatches(output)}")
    assert during == ["batch:hold-blocker"], (
        f"a native call started beside a batch short of its suspect time: {during}"
    )
    assert markers == [
        "batch:hold-blocker",
        "decode:live-decode",
        f"embed:{pid}:live-recall",
    ], markers
    # Positive witness for the overlap absences: every unit was dispatched.
    assert [
        (operation, session) for operation, _, session, _ in _dispatches(output)
    ] == [
        ("prepare", batch_session),
        ("synthesize", batch_session),
        ("transcribe", decode_session),
        ("embed", None),
    ]
    assert [request.get("overlap_ms") for request in requests] == [0.0, 0.0, 0.0], (
        requests
    )
    assert _events(output, "inference.slot_lent") == []


def test_a_second_slot_is_lent_past_suspect_time_and_never_to_the_same_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D1: once the running batch has passed its suspect time S, one unit on
    another model may run beside it (`inference.slot_lent`); another batch,
    on the same model, never does."""
    suspect_s = 1.0
    monkeypatch.setenv(_SUSPECT_SYNTHESIS_ENV, str(suspect_s))
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    slow, other, heard = (uuid.uuid4().hex for _ in range(3))

    async def exercise() -> tuple[list[str], list[str], list[str], list[str]]:
        loop = asyncio.get_running_loop()
        async with _service(tmp_path, monkeypatch) as service:
            first, second, speech = (service.client() for _ in range(3))
            try:
                running = asyncio.create_task(
                    _in_session(
                        slow,
                        lambda: _collect(
                            first.synthesize("hold-slow", priority="live_tts", **_VOICE)
                        ),
                    )
                )
                await _wait_for(
                    lambda: _units(service) == ["batch:hold-slow"],
                    "the slow batch did not start",
                )
                started = loop.time()
                queued = await _queued(
                    second,
                    lambda: _in_session(
                        other,
                        lambda: _collect(
                            second.synthesize("other", priority="live_tts", **_VOICE)
                        ),
                    ),
                )
                lent = await _queued(
                    speech,
                    lambda: _in_session(
                        heard,
                        lambda: speech.transcribe(
                            _pcm("hold-lent"), no_speech=0.6, priority="live_stt"
                        ),
                    ),
                )
                # Window: up to half of S from the batch's start. Reddening value
                # (HEAD): the decode starts at once, beside the batch.
                await asyncio.sleep(max(0.0, started + suspect_s / 2 - loop.time()))
                before_suspect = _units(service)
                await _wait_for(
                    lambda: "decode:hold-lent" in _units(service),
                    "no slot was lent past the batch's suspect time",
                    timeout=suspect_s + 2.0,
                )
                service.release("hold-lent")
                await asyncio.wait_for(lent, 2.0)
                # Window: _OBSERVE_S with the lent decode done and the slow batch
                # still past S. Reddening value: the same-model batch starts.
                await asyncio.sleep(_OBSERVE_S)
                beside_same_model = _units(service)
                service.release("hold-slow")
                await asyncio.wait_for(asyncio.gather(running, queued), 3.0)
            finally:
                await asyncio.gather(first.close(), second.close(), speech.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 3,
                "the service did not report every request",
            )
            return (
                before_suspect,
                beside_same_model,
                _units(service),
                list(service.output),
            )

    before_suspect, beside_same_model, markers, output = asyncio.run(exercise())

    lent_events = _events(output, "inference.slot_lent")
    requests = _requests_by_session(output)
    print(f"[sw2-r3 lent] before_suspect={before_suspect} lent={lent_events}")
    assert before_suspect == ["batch:hold-slow"], before_suspect
    assert beside_same_model == ["batch:hold-slow", "decode:hold-lent"], (
        f"a second call on the busy model was lent a slot: {beside_same_model}"
    )
    assert markers == ["batch:hold-slow", "decode:hold-lent", "batch:other"], markers
    [lent_event] = lent_events
    assert lent_event.get("operation") == "transcribe", lent_event
    assert lent_event.get("suspect_operation") == "synthesize", lent_event
    assert lent_event.get("session_id") == heard, lent_event
    assert float(cast("float", lent_event["duration_ms"])) >= suspect_s * 1000, (
        lent_event
    )
    assert float(cast("float", requests[heard]["overlap_ms"])) > 0.0, requests[heard]
    assert float(cast("float", requests[slow]["overlap_ms"])) > 0.0, requests[slow]
    assert requests[other]["overlap_ms"] == 0.0, requests[other]


@pytest.mark.parametrize("told", ["expedite", "shown_ms_ago"])
def test_a_reply_whose_words_show_goes_ahead_of_everything(
    told: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2 tier 0: synthesis whose words are on screen goes first, ahead of a
    decode due long before it; the worker says so with an `expedite` for a
    queued request, or with `shown_ms_ago` on one it asks for again."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    blocking, reply, heard = (uuid.uuid4().hex for _ in range(3))

    async def exercise() -> tuple[list[str], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice, speech, shown = (service.client() for _ in range(3))
            try:
                blocker = await _blocking_batch(service, voice, blocking)
                decode = await _queued(
                    speech,
                    lambda: _in_session(
                        heard,
                        lambda: speech.transcribe(
                            _pcm("long-ago"),
                            no_speech=0.6,
                            priority="live_stt",
                            ended_ms_ago=10_000,
                        ),
                    ),
                )
                streams: list[SynthesisStream] = []

                async def speak() -> list[SynthesisBatch]:
                    stream = shown.synthesize("a-reply", priority="live_tts", **_VOICE)
                    if told == "shown_ms_ago":
                        # Words already shown before the request is sent: it
                        # says so in the request itself.
                        stream.expedite(shown_at=time.monotonic() - 1.0)
                    streams.append(stream)
                    return await _collect(stream)

                spoken = await _queued(shown, lambda: _in_session(reply, speak))
                if told == "expedite":
                    [stream] = streams
                    stream.expedite(shown_at=time.monotonic() - 1.0)
                    # Same connection, in order: the service has the expedite.
                    await shown.hello(deadline_s=2.0)
                service.release("hold-blocker")
                await asyncio.wait_for(asyncio.gather(blocker, decode, spoken), 3.0)
            finally:
                await asyncio.gather(voice.close(), speech.close(), shown.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 3,
                "the service did not report every request",
            )
            return _units(service), list(service.output)

    markers, output = asyncio.run(exercise())

    print(f"[sw2-r3 shown:{told}] markers={markers} dispatches={_dispatches(output)}")
    assert markers == ["batch:hold-blocker", "batch:a-reply", "decode:long-ago"], (
        markers
    )
    assert [
        (operation, rule)
        for operation, rule, session, _ in _dispatches(output)
        if session != blocking
    ] == [("prepare", "shown"), ("synthesize", "shown"), ("transcribe", "due_time")]


def test_a_live_unit_that_waited_w_goes_ahead_of_one_due_earlier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2 tier 1: a live unit that has waited W goes ahead of live work due
    earlier, and a reply's wait carries over its prepare into its first batch."""
    wait_s = 0.6
    monkeypatch.setenv(_WAIT_LIVE_ENV, str(wait_s))
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    blocking, reply, heard = (uuid.uuid4().hex for _ in range(3))

    async def exercise() -> tuple[list[str], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice, speaker, speech = (service.client() for _ in range(3))
            try:
                blocker = await _blocking_batch(service, voice, blocking)
                spoken = await _queued(
                    speaker,
                    lambda: _in_session(
                        reply,
                        lambda: _collect(
                            speaker.synthesize("a-reply", priority="live_tts", **_VOICE)
                        ),
                    ),
                )
                # The stimulus: the reply ages past W in the queue.
                await asyncio.sleep(wait_s + 0.2)
                decode = await _queued(
                    speech,
                    lambda: _in_session(
                        heard,
                        lambda: speech.transcribe(
                            _pcm("due-earlier"),
                            no_speech=0.6,
                            priority="live_stt",
                            ended_ms_ago=30_000,
                        ),
                    ),
                )
                service.release("hold-blocker")
                await asyncio.wait_for(asyncio.gather(blocker, spoken, decode), 3.0)
            finally:
                await asyncio.gather(voice.close(), speaker.close(), speech.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 3,
                "the service did not report every request",
            )
            return _units(service), list(service.output)

    markers, output = asyncio.run(exercise())

    dispatches = [
        (operation, rule, session)
        for operation, rule, session, _ in _dispatches(output)
        if session != blocking
    ]
    print(f"[sw2-r3 waited W] markers={markers} dispatches={dispatches}")
    assert markers == ["batch:hold-blocker", "batch:a-reply", "decode:due-earlier"], (
        markers
    )
    assert dispatches == [
        ("prepare", "waited_w", reply),
        ("synthesize", "waited_w", reply),
        ("transcribe", "due_time", heard),
    ]
    reply_request = _requests_by_session(output)[reply]
    assert float(cast("float", reply_request["slot_wait_ms"])) >= wait_s * 1000, (
        reply_request
    )
    assert reply_request["count"] == 2, reply_request


def test_departing_work_that_waited_w_dep_goes_ahead_of_live_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2 tier 2: departing work that has waited W_dep goes ahead of live work
    by due time; short of it, live goes first (tier 3 before tier 4)."""
    departing_wait_s = 0.6
    monkeypatch.setenv(_WAIT_DEPARTING_ENV, str(departing_wait_s))
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    blocking, leaving, heard = (uuid.uuid4().hex for _ in range(3))

    async def exercise() -> tuple[list[str], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice, speaker, speech = (service.client() for _ in range(3))
            try:
                blocker = await _blocking_batch(service, voice, blocking)
                spoken = await _queued(
                    speaker,
                    lambda: _in_session(
                        leaving,
                        lambda: _collect(
                            speaker.synthesize(
                                "dep-reply", priority="departing", **_VOICE
                            )
                        ),
                    ),
                )
                # The stimulus: the departing reply ages past W_dep.
                await asyncio.sleep(departing_wait_s + 0.2)
                decode = await _queued(
                    speech,
                    lambda: _in_session(
                        heard,
                        lambda: speech.transcribe(
                            _pcm("live-decode"),
                            no_speech=0.6,
                            priority="live_stt",
                            ended_ms_ago=30_000,
                        ),
                    ),
                )
                service.release("hold-blocker")
                await asyncio.wait_for(asyncio.gather(blocker, spoken, decode), 3.0)
            finally:
                await asyncio.gather(voice.close(), speaker.close(), speech.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 3,
                "the service did not report every request",
            )
            return _units(service), list(service.output)

    markers, output = asyncio.run(exercise())

    dispatches = [
        (operation, rule, session)
        for operation, rule, session, _ in _dispatches(output)
        if session != blocking
    ]
    print(f"[sw2-r3 waited W_dep] markers={markers} dispatches={dispatches}")
    assert markers == ["batch:hold-blocker", "batch:dep-reply", "decode:live-decode"], (
        markers
    )
    assert dispatches == [
        ("prepare", "waited_w_dep", leaving),
        ("synthesize", "waited_w_dep", leaving),
        ("transcribe", "due_time", heard),
    ]


def test_live_units_are_served_by_when_they_are_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2 tier 3: live work goes by due time, not by job type or arrival. A
    decode is due when its speaker stopped; a reply at arrival + `due_in_ms`."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    blocking, later, now_due, earlier = (uuid.uuid4().hex for _ in range(4))

    async def exercise() -> tuple[list[str], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice, speaker, first, second = (service.client() for _ in range(4))

            async def speak_later() -> list[SynthesisBatch]:
                stream = speaker.synthesize("a-later", priority="live_tts", **_VOICE)
                stream.due_in(4_000)
                return await _collect(stream)

            try:
                blocker = await _blocking_batch(service, voice, blocking)
                spoken = await _queued(speaker, lambda: _in_session(later, speak_later))
                heard_now = await _queued(
                    first,
                    lambda: _in_session(
                        now_due,
                        lambda: first.transcribe(
                            _pcm("c-now"),
                            no_speech=0.6,
                            priority="live_stt",
                            ended_ms_ago=0,
                        ),
                    ),
                )
                heard_earlier = await _queued(
                    second,
                    lambda: _in_session(
                        earlier,
                        lambda: second.transcribe(
                            _pcm("d-earlier"),
                            no_speech=0.6,
                            priority="live_stt",
                            ended_ms_ago=2_000,
                        ),
                    ),
                )
                service.release("hold-blocker")
                await asyncio.wait_for(
                    asyncio.gather(blocker, spoken, heard_now, heard_earlier), 3.0
                )
            finally:
                await asyncio.gather(
                    voice.close(), speaker.close(), first.close(), second.close()
                )
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 4,
                "the service did not report every request",
            )
            return _units(service), list(service.output)

    markers, output = asyncio.run(exercise())

    dispatches = [
        (operation, rule, session)
        for operation, rule, session, _ in _dispatches(output)
        if session != blocking
    ]
    print(f"[sw2-r3 due time] markers={markers} dispatches={dispatches}")
    assert markers == [
        "batch:hold-blocker",
        "decode:d-earlier",
        "decode:c-now",
        "batch:a-later",
    ], markers
    assert {rule for _, rule, _ in dispatches} == {"due_time"}, dispatches


def test_a_reply_waits_for_its_own_conversations_newer_utterance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2 same-session rule: a live reply is held while a newer live decode of
    its own conversation is pending, though the reply is due first; held, it
    is told so (`live_speech`), and the hold is reported apart from its wait."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    blocking, conversation = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> tuple[list[str], list[str], list[object], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice, speaker, speech = (service.client() for _ in range(3))
            phases: list[object] = []
            try:
                blocker = await _blocking_batch(service, voice, blocking)

                async def speak() -> list[SynthesisBatch]:
                    stream = speaker.synthesize(
                        "a-reply", priority="live_tts", **_VOICE
                    )
                    stream.add_phase_callback(phases.append)
                    return await _collect(stream)

                spoken = await _queued(
                    speaker, lambda: _in_session(conversation, speak)
                )
                decode = await _queued(
                    speech,
                    lambda: _in_session(
                        conversation,
                        lambda: speech.transcribe(
                            _pcm("a-newer"), no_speech=0.6, priority="live_stt"
                        ),
                    ),
                )
                await _wait_for(
                    lambda: phases[-1:] == ["held"],
                    f"the reply was never told it is held: {phases}",
                )
                # Window: _OBSERVE_S, both queued. Reddening value (HEAD): the
                # decode starts beside the blocker in a lane of its own.
                await asyncio.sleep(_OBSERVE_S)
                during = _units(service)
                service.release("hold-blocker")
                await asyncio.wait_for(asyncio.gather(blocker, spoken, decode), 3.0)
            finally:
                await asyncio.gather(voice.close(), speaker.close(), speech.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 3,
                "the service did not report every request",
            )
            return during, _units(service), phases, list(service.output)

    during, markers, phases, output = asyncio.run(exercise())

    dispatches = [
        (operation, rule)
        for operation, rule, session, _ in _dispatches(output)
        if session != blocking
    ]
    print(f"[sw2-r3 same session] markers={markers} phases={phases} {dispatches}")
    assert during == ["batch:hold-blocker"], during
    assert markers == ["batch:hold-blocker", "decode:a-newer", "batch:a-reply"], markers
    assert dispatches == [
        ("transcribe", "due_time"),
        ("prepare", "due_time"),
        ("synthesize", "due_time"),
    ]
    [reply_request] = [
        event
        for event in _events(output, "inference.request")
        if event.get("session_id") == conversation
        and event.get("operation") == "synthesize"
    ]
    held_ms = float(cast("float", reply_request["policy_hold_ms"]))
    queue_ms = float(cast("float", reply_request["queue_ms"]))
    # Reddening values: no hold reported, or more than the whole wait.
    assert 0.0 < held_ms <= queue_ms, reply_request


def test_a_held_reply_that_waited_w_goes_ahead_of_its_conversations_newer_utterance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2: the same-session hold ends once the reply has waited W; then it goes
    first (`waited_w`), and it is told it is queued, no longer held. The newer
    decode arrives half a W later, so it has not waited W itself by then."""
    wait_s = 1.0
    monkeypatch.setenv(_WAIT_LIVE_ENV, str(wait_s))
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    blocking, conversation = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> tuple[list[str], list[object], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice, speaker, speech = (service.client() for _ in range(3))
            phases: list[object] = []
            try:
                blocker = await _blocking_batch(service, voice, blocking)

                async def speak() -> list[SynthesisBatch]:
                    stream = speaker.synthesize(
                        "a-reply", priority="live_tts", **_VOICE
                    )
                    stream.add_phase_callback(phases.append)
                    return await _collect(stream)

                spoken = await _queued(
                    speaker, lambda: _in_session(conversation, speak)
                )
                # The stimulus: the reply has waited half a W when the newer
                # utterance arrives.
                await asyncio.sleep(wait_s / 2)
                decode = await _queued(
                    speech,
                    lambda: _in_session(
                        conversation,
                        lambda: speech.transcribe(
                            _pcm("a-newer"), no_speech=0.6, priority="live_stt"
                        ),
                    ),
                )
                await _wait_for(
                    lambda: "held" in phases,
                    f"the reply was never told it is held: {phases}",
                )
                # Window: W plus a second. Reddening value: still held.
                await _wait_for(
                    lambda: phases[-1:] == ["queued"] and "held" in phases,
                    f"the hold did not end at W: {phases}",
                    timeout=wait_s + 1.0,
                )
                service.release("hold-blocker")
                await asyncio.wait_for(asyncio.gather(blocker, spoken, decode), 3.0)
            finally:
                await asyncio.gather(voice.close(), speaker.close(), speech.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 3,
                "the service did not report every request",
            )
            return _units(service), phases, list(service.output)

    markers, phases, output = asyncio.run(exercise())

    dispatches = [
        (operation, rule)
        for operation, rule, session, _ in _dispatches(output)
        if session != blocking
    ]
    print(f"[sw2-r3 W escape] markers={markers} phases={phases} {dispatches}")
    assert markers == ["batch:hold-blocker", "batch:a-reply", "decode:a-newer"], markers
    assert dispatches == [
        ("prepare", "waited_w"),
        ("synthesize", "waited_w"),
        ("transcribe", "due_time"),
    ]


@pytest.mark.parametrize("named", ["unnamed", "another_conversation"])
def test_only_its_own_conversations_newer_utterance_holds_a_reply(
    named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2: a decode of another conversation, or of no named one, never holds a
    reply; and a reply of no named conversation is never held. Each goes by
    due time: the reply, due first, runs first."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    blocking = uuid.uuid4().hex
    reply_session, decode_session = (
        (None, None) if named == "unnamed" else (uuid.uuid4().hex, uuid.uuid4().hex)
    )

    async def exercise() -> tuple[list[str], list[object], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice, speaker, speech = (service.client() for _ in range(3))
            phases: list[object] = []
            try:
                blocker = await _blocking_batch(service, voice, blocking)

                async def speak() -> list[SynthesisBatch]:
                    stream = speaker.synthesize(
                        "a-reply", priority="live_tts", **_VOICE
                    )
                    stream.add_phase_callback(phases.append)
                    return await _collect(stream)

                spoken = await _queued(
                    speaker, lambda: _in_session(reply_session, speak)
                )
                decode = await _queued(
                    speech,
                    lambda: _in_session(
                        decode_session,
                        lambda: speech.transcribe(
                            _pcm("newer"), no_speech=0.6, priority="live_stt"
                        ),
                    ),
                )
                service.release("hold-blocker")
                await asyncio.wait_for(asyncio.gather(blocker, spoken, decode), 3.0)
            finally:
                await asyncio.gather(voice.close(), speaker.close(), speech.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 3,
                "the service did not report every request",
            )
            return _units(service), phases, list(service.output)

    markers, phases, output = asyncio.run(exercise())

    print(f"[sw2-r3 {named}] markers={markers} phases={phases}")
    assert "held" not in phases, phases
    # Positive witness for the absence: the reply was told it waited.
    assert "queued" in phases, phases
    assert markers == ["batch:hold-blocker", "batch:a-reply", "decode:newer"], markers
    assert [
        rule for _, rule, session, _ in _dispatches(output) if session != blocking
    ] == [
        "due_time",
        "due_time",
        "due_time",
    ]


def test_requests_without_due_times_keep_arrival_order_and_each_dispatch_names_its_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2: with none of the new fields every unit is due at arrival, so live work
    keeps arrival order whatever its kind (today's order within a priority),
    then departing, then background. One `inference.dispatch` per unit names
    the rule that picked it, with the unit, its wait and its due miss."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.setenv(_RECALL_LOG_ENV, str(tmp_path / "inference.log"))
    blocking, idle, leaving, first, second = (uuid.uuid4().hex for _ in range(5))

    async def exercise() -> tuple[list[str], list[str], int]:
        async with _service(tmp_path, monkeypatch) as service, _wire(service) as recall:
            voice, quiet, away, speaker, speech = (service.client() for _ in range(5))
            try:
                blocker = await _blocking_batch(service, voice, blocking)
                background = await _queued(
                    quiet,
                    lambda: _in_session(
                        idle,
                        lambda: quiet.transcribe(
                            _pcm("v-background"), no_speech=0.6, priority="background"
                        ),
                    ),
                )
                departing = await _queued(
                    away,
                    lambda: _in_session(
                        leaving,
                        lambda: _collect(
                            away.synthesize(
                                "w-departing", priority="departing", **_VOICE
                            )
                        ),
                    ),
                )
                spoken = await _queued(
                    speaker,
                    lambda: _in_session(
                        first,
                        lambda: _collect(
                            speaker.synthesize("x-reply", priority="live_tts", **_VOICE)
                        ),
                    ),
                )
                heard = await _queued(
                    speech,
                    lambda: _in_session(
                        second,
                        lambda: speech.transcribe(
                            _pcm("y-decode"), no_speech=0.6, priority="live_stt"
                        ),
                    ),
                )
                await _queued_recall(recall, "recall", "z-recall", "live_recall")
                service.release("hold-blocker")
                await asyncio.wait_for(
                    asyncio.gather(blocker, background, departing, spoken, heard), 3.0
                )
                await _wait_for(
                    lambda: (
                        [frame["type"] for frame in recall.of("recall")]
                        == ["embedding"]
                    ),
                    f"the recall was never answered: {recall.timeline('recall')}",
                )
            finally:
                await asyncio.gather(
                    voice.close(),
                    quiet.close(),
                    away.close(),
                    speaker.close(),
                    speech.close(),
                )
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 6,
                "the service did not report every request",
            )
            return _units(service), list(service.output), service.process.pid

    markers, output, pid = asyncio.run(exercise())

    dispatched = _events(output, "inference.dispatch")
    print(f"[sw2-r3 arrival order] markers={markers}")
    print(f"[sw2-r3 arrival order] dispatches={_dispatches(output)}")
    assert markers == [
        "batch:hold-blocker",
        "batch:x-reply",
        "decode:y-decode",
        f"embed:{pid}:z-recall",
        "batch:w-departing",
        "decode:v-background",
    ], markers
    assert [
        (operation, rule, session)
        for operation, rule, session, _ in _dispatches(output)
        if session != blocking
    ] == [
        ("prepare", "due_time", first),
        ("synthesize", "due_time", first),
        ("transcribe", "due_time", second),
        ("embed", "due_time", None),
        ("prepare", "departing", leaving),
        ("synthesize", "departing", leaving),
        ("transcribe", "background", idle),
    ]
    for event in dispatched:
        assert isinstance(event.get("unit"), int), event
        for measure in ("slot_wait_ms", "due_miss_ms"):
            value = event.get(measure)
            assert isinstance(value, int | float), event
            assert value >= 0, event
    units = {
        (event.get("session_id"), event.get("operation")): event.get("count")
        for event in _events(output, "inference.request")
    }
    assert units == {
        (blocking, "synthesize"): 2,
        (idle, "transcribe"): 1,
        (leaving, "synthesize"): 2,
        (first, "synthesize"): 2,
        (second, "transcribe"): 1,
        (None, "embed"): 1,
    }, units
    assert len(dispatched) == sum(cast("int", count) for count in units.values())


#: The reply turn, and its synthesis execution, `_WiredVoice` speaks and shows.
_WIRED_TURN = 7
_WIRED_EXECUTION = "execution-7"


@dataclass(frozen=True, slots=True)
class _WiredVoice:
    """A conversation's voice wired as its pipeline wires it: the voice through the
    service, the archiver with that voice's words-shown hook, then a sink keeping
    each reply message that reaches the end of the pipeline."""

    tts: _SharedVoiceKokoroTTSService
    worker: PipelineWorker
    messages: list[dict[str, object]]
    #: What the voice pushed on: when, the frame's kind, and its context.
    heard: list[tuple[float, str, str | None]]

    async def reply(self, text: str, *, turn_id: int, execution_id: str) -> None:
        """Have the voice speak `text` as a reply turn reaches it in production:
        its execution, then the response with its text in one frame."""
        from pipecat.frames.frames import (
            LLMFullResponseEndFrame,
            LLMFullResponseStartFrame,
            LLMTextFrame,
        )

        from therapy.integrations.pipecat import pipeline

        await self.worker.queue_frames(
            [
                pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                    turn_id=turn_id, claim_token=None, execution_id=execution_id
                ),
                LLMFullResponseStartFrame(),
                LLMTextFrame(text=text),
                LLMFullResponseEndFrame(),
            ]
        )

    async def speak(self, text: str) -> None:
        """Have the voice speak `text` as the wired reply turn's execution."""
        from pipecat.frames.frames import (
            LLMFullResponseEndFrame,
            LLMFullResponseStartFrame,
            LLMTextFrame,
        )

        from therapy.integrations.pipecat import pipeline

        await self.worker.queue_frames(
            [
                pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                    turn_id=_WIRED_TURN,
                    claim_token=None,
                    execution_id=_WIRED_EXECUTION,
                ),
                LLMFullResponseStartFrame(),
                LLMTextFrame(text),
                LLMFullResponseEndFrame(),
            ]
        )

    async def show_words(self, text: str) -> None:
        """Hand the archiver the reply's words, its voice still pending."""
        from pipecat.frames.frames import OutputTransportMessageUrgentFrame

        await self.worker.queue_frame(
            OutputTransportMessageUrgentFrame(
                message={
                    "type": "transcript",
                    "role": "assistant",
                    "text": text,
                    "language": "en",
                    "id": _WIRED_TURN,
                    "session_id": "session-7",
                    "audio_pending": True,
                    "_synthesis_id": _WIRED_EXECUTION,
                }
            )
        )

    def words_shown(self) -> bool:
        """Whether the reply's words reached the end of the pipeline."""
        return any(message.get("type") == "transcript" for message in self.messages)

    def requests(self) -> list[SynthesisStream]:
        """The voice's requests the service still holds, of every context."""
        remote = self.tts._context_remote_work  # pyright: ignore[reportPrivateUsage]
        return [stream for streams in remote.values() for stream in streams]


@asynccontextmanager
async def _a_wired_voice(
    service: _Service,
    monkeypatch: pytest.MonkeyPatch,
    *,
    text_hold_s: float,
    persist: Callable[[int, object, bytes, int], bool] | None = None,
) -> AsyncGenerator[_WiredVoice]:
    """Run a `_WiredVoice` against `service`, its text hold `text_hold_s`."""
    from pipecat.frames.frames import (
        CancelFrame,
        Frame,
        OutputTransportMessageUrgentFrame,
        TTSAudioRawFrame,
        TTSStartedFrame,
        TTSStoppedFrame,
    )
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import WorkerRunner
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from therapy.integrations.pipecat import pipeline

    class _Shown(FrameProcessor):
        """Keep each reply message that reaches the end of the pipeline."""

        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.messages: list[dict[str, object]] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, OutputTransportMessageUrgentFrame):
                self.messages.append(dict(frame.message))
            await self.push_frame(frame, direction)

    class _Heard(FrameProcessor):
        """Note each start, audio and stop the voice pushes on."""

        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.heard: list[tuple[float, str, str | None]] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSStartedFrame | TTSAudioRawFrame | TTSStoppedFrame):
                self.heard.append(
                    (time.monotonic(), type(frame).__name__, frame.context_id)
                )
            await self.push_frame(frame, direction)

    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(service.socket_path))
    tts = pipeline._bind_connection_voice(  # pyright: ignore[reportPrivateUsage]
        KokoroTTSSettings(voice="af_heart", language=Language.EN)
    )
    archiver = pipeline.AssistantVoiceArchiver(
        persist=persist or (lambda _turn_id, _claim, _audio, _rate: True),
        text_hold_s=text_hold_s,
        words_shown=pipeline._words_shown_by(tts),  # pyright: ignore[reportPrivateUsage]
    )
    shown = _Shown()
    heard = _Heard()
    worker = PipelineWorker(Pipeline([tts, heard, archiver, shown]), enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        yield _WiredVoice(tts, worker, shown.messages, heard.heard)
    finally:
        await worker.queue_frame(CancelFrame())
        await asyncio.wait_for(running, 5.0)


def test_words_shown_alone_expedite_the_voice_still_waiting_for_the_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2 tier 0, wired as a conversation's pipeline wires it: the reply's voice
    waits for the slot behind another conversation's batch; its text hold runs
    out and the archiver shows its words alone; the voice the pipeline handed the
    archiver (`_words_shown_by`) expedites that waiting request, and the service
    starts it first, as words on screen (`rule=shown`)."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_INFERENCE_PROCESS", raising=False)
    blocking = uuid.uuid4().hex
    #: The text hold, short so the words show alone while the voice waits.
    text_hold_s = 0.3

    async def exercise() -> tuple[list[dict[str, object]], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice = service.client()
            try:
                blocker = await _blocking_batch(service, voice, blocking)
                async with _a_wired_voice(
                    service, monkeypatch, text_hold_s=text_hold_s
                ) as wired:
                    await wired.speak("a-reply")
                    await wired.show_words("a-reply")
                    # Window: the hold plus two seconds. Reddening value: no preview.
                    await _wait_for(
                        wired.words_shown,
                        f"the words never showed alone: {wired.messages}",
                        timeout=text_hold_s + 2.0,
                    )
                    # The expedite goes out on the voice's own connection: a hello
                    # on it, answered, says the service has read it.
                    from therapy.inference.client import inference_client

                    await inference_client().hello(deadline_s=2.0)
                    service.release("hold-blocker")
                    await asyncio.wait_for(blocker, 3.0)
                    await _wait_for(
                        lambda: any(
                            event.get("operation") == "synthesize"
                            and event.get("session_id") is None
                            for event in _events(service.output, "inference.dispatch")
                        ),
                        f"the reply's voice never ran: {_dispatches(service.output)}",
                    )
                    messages = list(wired.messages)
            finally:
                await voice.close()
            return messages, list(service.output)

    messages, output = asyncio.run(exercise())

    reply = [
        (operation, rule)
        for operation, rule, session, _ in _dispatches(output)
        if session != blocking
    ]
    print(f"[sw2-r3 wired] messages={messages} reply_dispatches={reply}")
    # Positive witness: the words went out alone, before any voice.
    assert [message.get("type") for message in messages][:1] == ["transcript"]
    assert "has_audio" not in messages[0], messages[0]
    # Reddening value: the waiting voice started by due time, not as shown.
    assert reply[:2] == [("prepare", "shown"), ("synthesize", "shown")], reply


def test_words_shown_while_a_batch_runs_expedite_the_reply_s_later_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2 clarification: `expedite` applies whatever the request's phase. The
    reply's first batch is running when its text hold runs out and its words show
    alone; the voice still tells the service (`shown_ms_ago`), and the reply's next
    batch starts as words on screen (`rule=shown`)."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_INFERENCE_PROCESS", raising=False)
    #: The text hold, short so the words show alone while the first batch runs.
    text_hold_s = 0.3
    text = "hold-running|after"

    async def exercise() -> dict[str, object]:
        async with (
            _service(tmp_path, monkeypatch) as service,
            _a_wired_voice(service, monkeypatch, text_hold_s=text_hold_s) as wired,
        ):
            await wired.speak(text)
            await _wait_for(
                lambda: (
                    service.markers() == ["batch:hold-running"]
                    and [request.phase for request in wired.requests()] == ["running"]
                ),
                f"the reply's first batch never ran: {service.markers()}",
            )
            [request] = wired.requests()
            await wired.show_words(text)
            # Window: the hold plus two seconds. Reddening value: no preview.
            await _wait_for(
                wired.words_shown,
                f"the words never showed alone: {wired.messages}",
                timeout=text_hold_s + 2.0,
            )
            phase_when_shown = request.phase
            shown_ms_ago = request.shown_ms_ago
            # An expedite goes out on the voice's own connection: a hello on it,
            # answered, says the service has read it.
            from therapy.inference.client import inference_client

            await inference_client().hello(deadline_s=2.0)
            service.release("hold-running")
            # Its dispatch is logged before its native call writes its marker.
            await _wait_for(
                lambda: (
                    len(_reply_batches(service.output)) == 2
                    and "batch:after" in service.markers()
                ),
                f"the reply's next batch never ran: {_dispatches(service.output)}",
            )
            return {
                "phase_when_shown": phase_when_shown,
                "shown_ms_ago": shown_ms_ago,
                "batches": _reply_batches(service.output),
                "markers": service.markers(),
                "messages": list(wired.messages),
            }

    measured = asyncio.run(exercise())

    print(f"[sw2-r3-fix expedite running] {measured}")
    # Precondition: the words showed while the first batch ran.
    assert measured["phase_when_shown"] == "running", measured
    assert measured["markers"] == ["batch:hold-running", "batch:after"], measured
    assert measured["shown_ms_ago"] is not None, (
        f"the running request was never told its words show: {measured}"
    )
    # Reddening value (HEAD): the next batch starts by due time.
    assert measured["batches"] == [(0, "due_time"), (1, "shown")], measured


# --- a reply whose last fragment yields no audio (Round 3 item 3) ------------------


@pytest.mark.parametrize(
    ("synthesizer", "first_reply", "first_has_audio"),
    [
        # The aggregator splits after "sense." and flushes "-" last; Kokoro's
        # tokenizer gives "-" no phonemes, so no batch.
        ("create_kokoro_synthesizer", "That makes sense. -", True),
        ("create_kokoro_synthesizer", "-", False),
        # The stand-in fails the last fragment's `prepare`; `run_tts` ends on an
        # ErrorFrame.
        (
            "create_kokoro_synthesizer_failing_on_a_word",
            "That makes sense. Unsayable.",
            True,
        ),
    ],
    ids=["last_fragment_silent", "whole_reply_silent", "last_fragment_fails"],
)
def test_a_reply_ending_without_audio_does_not_hold_the_next_reply_s_voice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthesizer: str,
    first_reply: str,
    first_has_audio: bool,
) -> None:
    """Round 3 item 3, wired as a conversation's pipeline wires it, on the
    production synthesizer (Kokoro's tokenizer and model; for the failing case a
    wrapper whose `prepare` raises stands in for a synthesis the service cannot
    carry out). A reply's turn closes its audio context at once only when its last
    `run_tts` yielded audio; one ending on a fragment with no audio, or on an
    error, was left open until the idle timeout (`_SYNTHESIS_GAP_S`), and the
    contexts are served one at a time, so the next reply's voice waited behind
    it."""
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_INFERENCE_PROCESS", raising=False)
    assert (UNSAYABLE in first_reply) == synthesizer.endswith("_failing_on_a_word")
    gap_s = pipeline._SYNTHESIS_GAP_S  # pyright: ignore[reportPrivateUsage]

    async def exercise() -> dict[str, object]:
        async with (
            _service(tmp_path, monkeypatch, synthesizer=synthesizer) as service,
            _a_wired_voice(service, monkeypatch, text_hold_s=1.0) as wired,
        ):
            await wired.reply(first_reply, turn_id=_WIRED_TURN, execution_id="first")
            await _wait_for(
                lambda: any(kind == "TTSStartedFrame" for _, kind, _ in wired.heard),
                f"the first reply's voice never started: {wired.heard}",
            )
            first = {context for _, _, context in wired.heard}
            queued = time.monotonic()
            await wired.reply(
                "Thank you.", turn_id=_WIRED_TURN + 1, execution_id="second"
            )

            def second_audio() -> list[float]:
                return [
                    at
                    for at, kind, context in wired.heard
                    if kind == "TTSAudioRawFrame" and context not in first
                ]

            # Hang guard, times nothing: past the idle timeout the context waits on.
            await _wait_for(
                lambda: bool(second_audio()),
                f"the second reply was never voiced: {wired.heard}",
                timeout=gap_s + 15.0,
            )
            return {
                "first": first,
                "heard": [
                    (round(at - queued, 3), kind, ctx) for at, kind, ctx in wired.heard
                ],
                "waited_s": second_audio()[0] - queued,
            }

    measured = asyncio.run(exercise())

    print(f"[r3-3 silent tail {synthesizer} {first_reply!r}] {measured}")
    heard = cast(list[tuple[float, str, str | None]], measured["heard"])
    first = cast(set[str | None], measured["first"])
    # Precondition: the first reply spoke what it could, and only that.
    first_audio = [
        kind for _, kind, ctx in heard if ctx in first and kind == "TTSAudioRawFrame"
    ]
    assert bool(first_audio) == first_has_audio, heard
    # Positive witness: the first reply's voice stopped before the second's started.
    kinds = [(kind, ctx in first) for _, kind, ctx in heard]
    assert kinds.index(("TTSStoppedFrame", True)) < kinds.index(
        ("TTSStartedFrame", False)
    ), heard
    # Reddening value (HEAD): the second reply's voice waits out the idle timeout.
    assert cast(float, measured["waited_s"]) < gap_s, measured


def test_an_interruption_after_a_silent_tail_s_stop_keeps_the_archive_begun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R45 branch 1, the interleaving aa5f0e85 opens: a reply ending on a fragment
    with no audio now stops at its turn's end, so the archiver starts storing its
    voice at once, where before an interruption inside the 30 s idle wait found the
    audio unflushed and discarded it. Here the owner barges in (`InterruptionFrame`)
    after the stop, while the archive write is held. The archive begun is kept: the
    voiced sentence is stored once, and the reply's words are published once, with
    their audio.

    Observation window: from the reply's queueing until its transcript reaches the end
    of the pipeline after the write is let go, bounded at 10 s. Precondition: the
    interruption reached the archiver while the write was held. Reddening values: a
    second write, a write of other bytes than the first sentence's, or the words
    published twice or without their audio."""
    from pipecat.frames.frames import (
        Frame,
        InterruptionFrame,
        TTSAudioRawFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection

    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_INFERENCE_PROCESS", raising=False)
    text = "That makes sense. -"
    writes: list[tuple[int, int]] = []
    write_entered = threading.Event()
    write_allowed = threading.Event()
    interrupted_while_held: list[bool] = []
    audio_bytes: list[int] = []
    archiver = pipeline.AssistantVoiceArchiver
    real_archive_frame = archiver.process_frame

    async def archive_frame(
        self: pipeline.AssistantVoiceArchiver, frame: Frame, direction: FrameDirection
    ) -> None:
        if isinstance(frame, TTSAudioRawFrame):
            audio_bytes.append(len(frame.audio))
        await real_archive_frame(self, frame, direction)
        if isinstance(frame, InterruptionFrame):
            interrupted_while_held.append(not write_allowed.is_set())

    monkeypatch.setattr(archiver, "process_frame", archive_frame)

    def persist(turn_id: int, _claim: object, audio: bytes, _rate: int) -> bool:
        writes.append((turn_id, len(audio)))
        write_entered.set()
        assert write_allowed.wait(10.0), "the held archive write was never let go"
        return True

    async def exercise() -> dict[str, object]:
        async with (
            _service(tmp_path, monkeypatch, synthesizer="create_kokoro_synthesizer")
            as service,
            _a_wired_voice(
                service, monkeypatch, text_hold_s=10.0, persist=persist
            ) as wired,
        ):
            await wired.reply(text, turn_id=_WIRED_TURN, execution_id=_WIRED_EXECUTION)
            await wired.show_words(text)
            try:
                assert await asyncio.to_thread(write_entered.wait, 10.0), (
                    f"the reply's archive never began: {wired.heard}"
                )
                await wired.worker.queue_frame(InterruptionFrame())
                await _wait_for(
                    lambda: bool(interrupted_while_held),
                    "the interruption never reached the archiver",
                )
            finally:
                write_allowed.set()
            await _wait_for(
                wired.words_shown,
                f"the reply's words were never published: {wired.messages}",
                timeout=10.0,
            )
            return {
                "audio": sum(audio_bytes),
                "transcripts": [
                    message
                    for message in wired.messages
                    if message.get("type") == "transcript"
                ],
            }

    measured = asyncio.run(exercise())

    print(f"[interrupted after silent tail stop] writes={writes} {measured}")
    assert interrupted_while_held == [True], interrupted_while_held
    assert writes == [(_WIRED_TURN, measured["audio"])], (writes, measured)
    transcripts = cast(list[dict[str, object]], measured["transcripts"])
    assert len(transcripts) == 1, transcripts
    assert transcripts[0].get("has_audio") is True, transcripts


def _reply_batches(output: list[str]) -> list[tuple[object, object]]:
    """(unit, rule) of each batch the slot started for the unnamed reply."""
    return [
        (event.get("unit"), event.get("rule"))
        for event in _events(output, "inference.dispatch")
        if event.get("operation") == "synthesize" and event.get("session_id") is None
    ]


# --- a unit cancelled in the dispatch gap (SW2 R3 review #1) ---------------------

_GAP_FIXTURE = "tests.suites.integration.inference_dispatch_gap_fixture"
#: How soon, once the cancelled unit may take its first step, it must be over
#: and the next unit must have run.
_SLOT_FREE_S = 2.0


@pytest.mark.parametrize("ended_by", ["cancel", "close"])
def test_a_unit_cancelled_between_its_dispatch_and_its_first_step_never_runs(
    ended_by: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reply's second batch is handed the slot, and before that unit takes its
    first step the request is cancelled (or its connection closes): the service
    answers it released. The unit then does nothing: no native call, no audio or
    `done` after the release, one `inference.request` for the request, the slot
    free for the next unit at once, and the conversation's armed slow batch still
    armed for its next live batch."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.setenv("THERAPY_E2E_STALL_FAULT", "1")
    replying, waiting_session = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> dict[str, object]:
        async with (
            _service(tmp_path, monkeypatch, module=_GAP_FIXTURE) as service,
            _wire(service) as waiting,
            _wire(service) as later,
        ):
            reader, writer = await asyncio.open_unix_connection(service.socket_path)
            reply = _Wire(reader, writer)
            try:
                await write_frame(
                    reply.writer,
                    _synthesize_header(
                        "reply",
                        "hold-first|hold-second",
                        report_state=None,
                        priority="live_tts",
                        session_id=replying,
                        deadline_s=30.0,
                    ),
                )
                await _wait_for(
                    lambda: service.markers() == ["batch:hold-first"],
                    "the reply's first batch did not start",
                )
                armed = await _arm_synthesis_stall(service.socket_path, replying, 0.05)
                # Next in line once the slot is free: another conversation's decode.
                await write_frame(
                    waiting.writer,
                    _transcribe_header(
                        "next", priority="departing", session_id=waiting_session
                    ),
                    _pcm("next"),
                )
                await _round_trip(waiting)
                service.release(GAP_ARM)
                service.release("hold-first")
                await _wait_for(
                    lambda: GAP_HELD in service.markers(),
                    f"the reply's second batch never got the slot: "
                    f"{_dispatches(service.output)}",
                )
                if ended_by == "cancel":
                    await write_frame(reply.writer, {"type": "cancel", "id": "reply"})
                    await _wait_for(
                        lambda: "cancelled" in [f["type"] for f in reply.of("reply")],
                        "the cancel was never answered",
                    )
                else:
                    await reply.close()
                    await _wait_for(
                        lambda: any(
                            event.get("session_id") == replying
                            for event in _events(service.output, "inference.request")
                        ),
                        "the closed connection's reply was never ended",
                    )
                next_ran_before_its_start = "decode:next" in service.markers()
                service.release(GAP_RELEASE)
                # Window: _SLOT_FREE_S from when the cancelled unit may start.
                # Reddening value (HEAD): None; its batch runs `hold-second`, holding
                # the slot, so `gap:done` and `decode:next` never come.
                freed_s = await _waited_for(
                    lambda: {GAP_DONE, "decode:next"} <= set(service.markers()),
                    _SLOT_FREE_S,
                )
                if ended_by == "cancel":
                    await _round_trip(reply)
                # Positive witness for the request count: the next request, served
                # after it, is reported too.
                next_reported = await _waited_for(
                    lambda: any(
                        event.get("session_id") == waiting_session
                        for event in _events(service.output, "inference.request")
                    ),
                    _SLOT_FREE_S,
                )
                stall_before_next_batch = _stall_witnesses(service.output)
                ended = [
                    event.get("outcome")
                    for event in _events(service.output, "inference.request")
                    if event.get("session_id") == replying
                ]
                # Positive witness for the armed slow batch: the conversation's next
                # live batch is the one it holds.
                await write_frame(
                    later.writer,
                    _synthesize_header(
                        "again",
                        "again",
                        report_state=None,
                        priority="live_tts",
                        session_id=replying,
                    ),
                )
                next_batch_held = (
                    await _waited_for(
                        lambda: (
                            ("started", replying) in _stall_witnesses(service.output)
                        ),
                        _SLOT_FREE_S,
                    )
                    is not None
                )
                # Let a held batch go, so the service ends without waiting on it.
                await write_frame(later.writer, {"type": "cancel", "id": "again"})
                await _waited_for(
                    lambda: "done" in [frame["type"] for frame in later.of("again")],
                    _SLOT_FREE_S,
                )
            finally:
                await reply.close()
            timeline = reply.timeline("reply")
            released_at = (
                timeline.index("cancelled") if "cancelled" in timeline else None
            )
            return {
                "armed": armed.get("type"),
                "answer": next(
                    (
                        frame
                        for frame in reply.of("reply")
                        if frame["type"] == "cancelled"
                    ),
                    None,
                ),
                "timeline": timeline,
                "after_release": (
                    None if released_at is None else timeline[released_at + 1 :]
                ),
                "next_ran_before_its_start": next_ran_before_its_start,
                "freed_s": freed_s,
                "markers": service.markers(),
                "next_reported": next_reported is not None,
                "ended": ended,
                "stall_before_next_batch": stall_before_next_batch,
                "next_batch_held": next_batch_held,
            }

    measured = asyncio.run(exercise())

    print(f"[sw2-r3-fix dispatch gap] {ended_by} {measured}")
    assert measured["armed"] == "synthesis_stall_armed", measured
    if ended_by == "cancel":
        assert measured["answer"] == {
            "type": "cancelled",
            "id": "reply",
            "released": True,
            "payload_bytes": 0,
        }, measured
    markers = cast("list[str]", measured["markers"])
    # Positive witness: the fixture log is live and its first batch ran.
    assert "batch:hold-first" in markers, measured
    assert "batch:hold-second" not in markers, (
        f"the cancelled unit made its native call: {measured}"
    )
    assert measured["freed_s"] is not None, (
        f"the cancelled unit kept the slot from the next one: {measured}"
    )
    if ended_by == "cancel":
        assert measured["after_release"] == [], (
            f"the reply was sent more after its release: {measured}"
        )
    assert measured["next_reported"], measured
    assert measured["ended"] == ["cancelled"], (
        f"the request was not reported exactly once: {measured}"
    )
    assert measured["stall_before_next_batch"] == [], measured
    assert measured["next_batch_held"], (
        f"the cancelled unit used up its conversation's slow batch: {measured}"
    )


# Sol review of R3: playback after an underrun, one lent slot, a cancel that wakes.

_SUSPECT_DECODE_ENV = "THERAPY_INFERENCE_SUSPECT_DECODE_S"
_SUSPECT_DECODE_PER_AUDIO_ENV = "THERAPY_INFERENCE_SUSPECT_DECODE_PER_AUDIO_S"


def test_a_context_runway_counts_a_gap_in_delivery_as_silence() -> None:
    """D2: what a context delivered plays from when it arrived, after what came before
    it, never before: a gap between deliveries is silence, not audio played. 1 s at
    t=0, then 5 s at t=10, leaves 5 s to play at t=10. RED at HEAD: playback is
    anchored at the first audio, so 1 + 5 - 10 reads as none left. Mutation: anchor
    at the first audio -> RED."""
    from therapy.integrations.pipecat.pipeline import (
        _ContextRunway,  # pyright: ignore[reportPrivateUsage]
    )

    runway = _ContextRunway()
    runway.delivered(0.0, 1.0)
    runway.delivered(10.0, 5.0)
    after_gap = runway.remaining_ms(10.0)
    later = runway.remaining_ms(12.0)
    steady = _ContextRunway()
    steady.delivered(0.0, 1.0)
    steady.delivered(0.5, 2.0)

    print(
        f"[runway] after_gap={after_gap} later={later} steady={steady.remaining_ms(0.5)}"
    )
    assert after_gap == 5_000.0, "audio after a gap was counted as played"
    assert later == 3_000.0
    assert steady.remaining_ms(0.5) == 2_500.0, (
        "audio delivered while earlier audio still played did not queue behind it"
    )


def test_a_reply_whose_audio_ran_dry_is_due_by_what_it_still_has_to_play(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2 batch k >= 2: due when the audio delivered so far has played, less c_tts, and
    audio plays from its delivery on. X delivers 1 s at t0, runs dry for 4 s, then 5 s:
    it plays until about t0+9, so its third batch is due near t0+6.6, after Y's reply,
    due at t0+4.8. RED at HEAD: playback is anchored at X's first audio, so its third
    batch reads due near t0+3.6, overdue, and goes ahead of Y. Mutation: anchor the
    service's playback at the first audio -> RED."""
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.setenv(_WAIT_LIVE_ENV, "30")
    underrun_s = 4.0
    talking, other = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> tuple[list[str], list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            speaker, second = service.client(), service.client()

            async def speak_x() -> list[SynthesisBatch]:
                stream = speaker.synthesize(
                    "x1~1.0|hold-x2~5.0|x3", priority="live_tts", **_VOICE
                )
                stream.due_in(0)
                return await _collect(stream)

            async def speak_y() -> list[SynthesisBatch]:
                stream = second.synthesize("y", priority="live_tts", **_VOICE)
                stream.due_in(4_800)
                return await _collect(stream)

            try:
                spoken_x = asyncio.create_task(_in_session(talking, speak_x))
                await _wait_for(
                    lambda: "batch:hold-x2~5.0" in _units(service),
                    "X's second batch did not start",
                )
                spoken_y = await _queued(second, lambda: _in_session(other, speak_y))
                # The stimulus: X's first second of audio plays out, then silence.
                await asyncio.sleep(underrun_s)
                service.release("hold-x2")
                await asyncio.wait_for(asyncio.gather(spoken_x, spoken_y), 5.0)
            finally:
                await asyncio.gather(speaker.close(), second.close())
            await _wait_for(
                lambda: len(_events(service.output, "inference.request")) == 2,
                "the service did not report every request",
            )
            return _units(service), list(service.output)

    markers, output = asyncio.run(exercise())

    print(f"[sol runway] markers={markers} dispatches={_dispatches(output)}")
    assert markers[:2] == ["batch:x1~1.0", "batch:hold-x2~5.0"], markers
    assert markers[2:] == ["batch:y", "batch:x3"], (
        f"a reply that ran dry was ranked as if its silence had played: {markers}"
    )


def test_at_most_one_slot_is_lent_however_many_units_turn_suspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D1: one slot, and a second lent only beside a unit past its suspect time. A batch
    turns suspect and a decode is lent the second slot; the decode turns suspect too,
    and a recall waits until one of them returns. RED at HEAD: capacity is the slots
    plus every suspect unit, so the recall starts as a third call. Mutation: lend one
    slot per suspect unit -> RED."""
    monkeypatch.setenv(_SUSPECT_SYNTHESIS_ENV, "0.5")
    monkeypatch.setenv(_SUSPECT_DECODE_ENV, "0.5")
    monkeypatch.setenv(_SUSPECT_DECODE_PER_AUDIO_ENV, "0")
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    monkeypatch.setenv(_RECALL_LOG_ENV, str(tmp_path / "inference.log"))
    slow, lent = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> tuple[list[str], list[str], int]:
        async with _service(tmp_path, monkeypatch) as service, _wire(service) as recall:
            voice, speech = service.client(), service.client()
            try:
                batch = asyncio.create_task(
                    _in_session(
                        slow,
                        lambda: _collect(
                            voice.synthesize("hold-slow", priority="live_tts", **_VOICE)
                        ),
                    )
                )
                await _wait_for(
                    lambda: _units(service) == ["batch:hold-slow"],
                    "the slow batch did not start",
                )
                decode = await _queued(
                    speech,
                    lambda: _in_session(
                        lent,
                        lambda: speech.transcribe(
                            _pcm("hold-lent"), no_speech=0.6, priority="live_stt"
                        ),
                    ),
                )
                await _wait_for(
                    lambda: "decode:hold-lent" in _units(service),
                    "no slot was lent past the batch's suspect time",
                    timeout=3.0,
                )
                # The stimulus: the lent decode passes its own suspect time too.
                await asyncio.sleep(0.8)
                await _queued_recall(recall, "recall", "a-recall", "live_recall")
                # Window: _OBSERVE_S with both suspect. Reddening value (HEAD): the
                # recall starts as a third call beside them.
                await asyncio.sleep(_OBSERVE_S)
                during = _units(service)
                service.release("hold-lent")
                await asyncio.wait_for(decode, 3.0)
                await _wait_for(
                    lambda: (
                        [frame["type"] for frame in recall.of("recall")]
                        == ["embedding"]
                    ),
                    f"the recall was never answered: {recall.timeline('recall')}",
                )
                service.release("hold-slow")
                await asyncio.wait_for(batch, 3.0)
            finally:
                await asyncio.gather(voice.close(), speech.close())
            return during, _units(service), service.process.pid

    during, markers, pid = asyncio.run(exercise())

    print(f"[sol one lent slot] during={during} markers={markers}")
    assert during == ["batch:hold-slow", "decode:hold-lent"], (
        f"a third native call ran beside two suspect ones: {during}"
    )
    assert f"embed:{pid}:a-recall" in markers, markers


@pytest.mark.parametrize("ended_by", ["cancel", "close"])
def test_a_reply_held_behind_a_cancelled_decode_goes_at_once(
    ended_by: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2's same-session hold ends when the newer decode is cancelled, or its connection
    closes, even while that decode's native call still runs: R is held behind its
    conversation's decode D, D is past its suspect time so the lent slot is free, and D
    ends. R goes at once, in the lent slot, and D keeps its own. RED at HEAD: a cancel
    of a running unit never wakes the dispatcher, so R waits for W (30 s here).
    Mutation: no wake on a cancel that leaves the unit running -> RED."""
    monkeypatch.setenv(_SUSPECT_DECODE_ENV, "0.3")
    monkeypatch.setenv(_SUSPECT_DECODE_PER_AUDIO_ENV, "0")
    monkeypatch.setenv(_WAIT_LIVE_ENV, "30")
    monkeypatch.setenv(_HEARTBEAT_ENV, "300")
    blocking, talking = uuid.uuid4().hex, uuid.uuid4().hex

    async def exercise() -> tuple[bool, float | None, list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            voice, speaker = service.client(), service.client()
            reader, writer = await asyncio.open_unix_connection(service.socket_path)
            decoding = _Wire(reader, writer)
            try:
                blocker = await _blocking_batch(service, voice, blocking)
                spoken = await _queued(
                    speaker,
                    lambda: _in_session(
                        talking,
                        lambda: _collect(
                            speaker.synthesize("r-reply", priority="live_tts", **_VOICE)
                        ),
                    ),
                )
                await write_frame(
                    decoding.writer,
                    _transcribe_header("d", priority="live_stt", session_id=talking),
                    _pcm("hold-d"),
                )
                await _round_trip(decoding)
                service.release("hold-blocker")
                await _wait_for(
                    lambda: "decode:hold-d" in _units(service),
                    "the newer decode never started",
                )
                # The stimulus: D passes its suspect time, so the lent slot is free.
                await asyncio.sleep(0.6)
                held = "batch:r-reply" not in _units(service)
                if ended_by == "cancel":
                    await write_frame(decoding.writer, {"type": "cancel", "id": "d"})
                else:
                    await decoding.close()
                # Window: _SLOT_FREE_S from D's end. Reddening value (HEAD): None, R
                # waits for W.
                went_in = await _waited_for(
                    lambda: "batch:r-reply" in _units(service), _SLOT_FREE_S
                )
                service.release("hold-d")
                await asyncio.wait_for(asyncio.gather(blocker, spoken), 5.0)
            finally:
                await decoding.close()
                await asyncio.gather(voice.close(), speaker.close())
            return held, went_in, _units(service)

    held, went_in, markers = asyncio.run(exercise())

    print(
        f"[sol cancel wakes] {ended_by} held={held} went_in={went_in} markers={markers}"
    )
    assert held, f"R was not held behind its conversation's decode: {markers}"
    assert went_in is not None, (
        f"R still waits behind a decode its {ended_by} ended: {markers}"
    )
