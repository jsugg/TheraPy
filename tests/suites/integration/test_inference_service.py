"""Integration coverage for scheduling, cancellation, and supervision."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from tests.suites.integration.inference_decoder_fixture import read_markers
from tests.utils.inference_warm import started, warm_hello
from tests.utils.type_contracts import HttpTestClient
from therapy.inference.client import (
    InferenceClient,
    InferenceUnavailable,
    SynthesisBatch,
)
from therapy.inference.protocol import Frame, ProtocolError, read_frame, write_frame

_FACTORY = "tests.suites.integration.inference_decoder_fixture:create_decoder"
_SYNTH_FACTORY = "tests.suites.integration.inference_decoder_fixture:create_synthesizer"
#: The account raw-frame requests name; the server's default today.
_ACCOUNT = "default"


def _pcm(marker: str) -> bytes:
    encoded = marker.encode("ascii")
    return encoded if len(encoded) % 2 == 0 else encoded + b"\0"


def _raw_transcribe(request_id: str) -> dict[str, object]:
    return {
        "type": "transcribe",
        "id": request_id,
        "account_id": _ACCOUNT,
        "priority": "background",
        "no_speech": 0.6,
        "sample_rate": 16_000,
        "deadline_s": 5.0,
    }


async def _wait_for(
    predicate: Callable[[], bool], message: str, timeout: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(message)


@asynccontextmanager
async def _service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[tuple[asyncio.subprocess.Process, Path, Path, Path]]:
    socket_path = Path("/tmp") / f"therapy-inference-{uuid.uuid4().hex}.sock"
    log_path = tmp_path / "decodes.log"
    release_path = tmp_path / "release"
    monkeypatch.setenv("THERAPY_INFERENCE_DECODER_FACTORY", _FACTORY)
    monkeypatch.setenv("THERAPY_INFERENCE_SYNTHESIZER_FACTORY", _SYNTH_FACTORY)
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_LOG_PATH", str(log_path))
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_RELEASE_PATH", str(release_path))
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "therapy.inference",
        "--socket",
        str(socket_path),
    )
    client = InferenceClient(socket_path, deadline_s=2.0)
    try:
        await started(socket_path.exists, "service socket was not created")
        await _wait_for(
            lambda: process.returncode is None,
            "service exited during startup",
        )
        await warm_hello(client)
        yield process, socket_path, log_path, release_path
    finally:
        await client.close()
        if process.returncode is None:
            process.terminate()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), 3.0)
        if process.returncode is None:
            process.kill()
            await process.wait()


def test_live_work_overtakes_queued_background_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as (
            _,
            socket_path,
            log_path,
            release_path,
        ):
            first = InferenceClient(socket_path, deadline_s=5.0)
            second = InferenceClient(socket_path, deadline_s=5.0)
            third = InferenceClient(socket_path, deadline_s=5.0)
            try:
                running = asyncio.create_task(
                    first.transcribe(
                        _pcm("hold-first"),
                        no_speech=0.6,
                        priority="background",
                    )
                )
                await _wait_for(
                    lambda: read_markers(log_path) == ["hold-first"],
                    "first decode did not start",
                )
                background = asyncio.create_task(
                    second.transcribe(
                        _pcm("background-second"),
                        no_speech=0.6,
                        priority="background",
                    )
                )
                live = asyncio.create_task(
                    third.transcribe(
                        _pcm("live-third"), no_speech=0.6, priority="live_stt"
                    )
                )
                await asyncio.sleep(0.05)
                release_path.write_text("go")
                await asyncio.gather(running, background, live)
            finally:
                await asyncio.gather(first.close(), second.close(), third.close())
            assert read_markers(log_path) == [
                "hold-first",
                "live-third",
                "background-second",
            ]

    asyncio.run(exercise())


def test_the_language_hint_reaches_the_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unsupported-language retry decodes again in the conversation's language."""

    async def exercise() -> tuple[str | None, str | None]:
        async with _service(tmp_path, monkeypatch) as (_, socket_path, _log, _rel):
            client = InferenceClient(socket_path, deadline_s=5.0)
            try:
                hinted = await client.transcribe(
                    _pcm("hinted"), no_speech=0.6, priority="live_stt", language="es"
                )
                plain = await client.transcribe(
                    _pcm("plain"), no_speech=0.6, priority="live_stt"
                )
            finally:
                await client.close()
            return hinted.language, plain.language

    hinted, plain = asyncio.run(exercise())

    assert (hinted, plain) == ("es", "en")


def test_the_decode_wire_carries_confidence_and_accepts_older_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> tuple[str, str]:
        async with _service(tmp_path, monkeypatch) as (_, socket_path, _log, _rel):
            client = InferenceClient(socket_path, deadline_s=5.0)
            try:
                scored = await client.transcribe(_pcm("low-words"), no_speech=0.6, priority="live_stt")
                older = await client.transcribe(_pcm("plain"), no_speech=0.6, priority="live_stt")
            finally:
                await client.close()
            return scored.quality, older.quality

    assert asyncio.run(exercise()) == ("low", "unknown")


def test_a_caller_that_gives_up_frees_its_queued_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One decode runs at a time, so an abandoned one must not hold the line."""

    async def exercise() -> list[str]:
        async with _service(tmp_path, monkeypatch) as (
            _,
            socket_path,
            log_path,
            release_path,
        ):
            first = InferenceClient(socket_path, deadline_s=5.0)
            second = InferenceClient(socket_path, deadline_s=5.0)
            third = InferenceClient(socket_path, deadline_s=5.0)
            try:
                running = asyncio.create_task(
                    first.transcribe(
                        _pcm("hold-first"), no_speech=0.6, priority="live_stt"
                    )
                )
                await _wait_for(
                    lambda: read_markers(log_path) == ["hold-first"],
                    "first decode did not start",
                )
                # Each hello is a round trip on the same connection, whose frames
                # the service handles in order: connected; then the request queued.
                await second.hello(deadline_s=2.0)
                abandoned = asyncio.create_task(
                    second.transcribe(
                        _pcm("abandoned-second"), no_speech=0.6, priority="live_stt"
                    )
                )
                await asyncio.sleep(0)
                await second.hello(deadline_s=2.0)
                abandoned.cancel()
                with suppress(asyncio.CancelledError):
                    await abandoned
                # The cancellation the client sends on the caller's behalf, then a
                # round trip on the same connection: frames on one connection are
                # handled in order, so the service has acted on it before release.
                await asyncio.gather(*second._cancels)  # pyright: ignore[reportPrivateUsage]
                await second.hello(deadline_s=2.0)
                live = asyncio.create_task(
                    third.transcribe(
                        _pcm("live-third"), no_speech=0.6, priority="live_stt"
                    )
                )
                release_path.write_text("go")
                await asyncio.gather(running, live)
            finally:
                await asyncio.gather(first.close(), second.close(), third.close())
            return read_markers(log_path)

    markers = asyncio.run(exercise())

    assert markers == ["hold-first", "live-third"], (
        f"a decode nobody waited for still ran: {markers}"
    )


def test_a_stand_in_decoder_is_refused_outside_a_test_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decoder seam must never swap the real model out in production."""
    from therapy.inference import service
    from therapy.integrations.pipecat import pipeline

    real = object()
    monkeypatch.setenv("THERAPY_INFERENCE_DECODER_FACTORY", _FACTORY)
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "development")
    monkeypatch.setattr(pipeline, "load_stt_decoder", lambda: real)

    assert service._load_decoder() is real  # pyright: ignore[reportPrivateUsage]


def test_cancel_reports_whether_work_left_the_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exchange(
        socket_path: Path,
        request_id: str,
        audio: bytes,
        *,
        cancel_after_start: bool,
    ) -> dict[str, object]:
        reader, writer = await asyncio.open_unix_connection(socket_path)
        await write_frame(
            writer,
            _raw_transcribe(request_id),
            audio,
        )
        if cancel_after_start:
            await _wait_for(
                lambda: "hold-running" in read_markers(tmp_path / "decodes.log"),
                "running decode did not start",
            )
        await write_frame(writer, {"type": "cancel", "id": request_id})
        frame = await asyncio.wait_for(read_frame(reader), 1.0)
        writer.close()
        await writer.wait_closed()
        return frame.header

    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as (
            _,
            socket_path,
            log_path,
            release_path,
        ):
            running_task = asyncio.create_task(
                exchange(
                    socket_path,
                    "running",
                    _pcm("hold-running"),
                    cancel_after_start=True,
                )
            )
            await _wait_for(
                lambda: read_markers(log_path) == ["hold-running"],
                "running decode was not observed",
            )
            queued = await exchange(
                socket_path, "queued", _pcm("queued"), cancel_after_start=False
            )
            running = await running_task
            assert running == {
                "type": "cancelled",
                "id": "running",
                "released": False,
                "payload_bytes": 0,
            }
            assert queued == {
                "type": "cancelled",
                "id": "queued",
                "released": True,
                "payload_bytes": 0,
            }
            release_path.write_text("go")

    asyncio.run(exercise())


def test_a_connection_cannot_cancel_another_connections_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request belongs to the connection that sent it.

    Each conversation process holds its own connection, so a cancel naming
    another's request id must drop nothing: to the sender it is an unknown id.
    """

    async def exercise() -> tuple[dict[str, object], list[str], list[str]]:
        async with _service(tmp_path, monkeypatch) as (
            _,
            socket_path,
            log_path,
            release_path,
        ):
            owner_reader, owner = await asyncio.open_unix_connection(socket_path)
            other_reader, other = await asyncio.open_unix_connection(socket_path)
            try:
                await write_frame(
                    owner, _raw_transcribe("running"), _pcm("hold-running")
                )
                await _wait_for(
                    lambda: read_markers(log_path) == ["hold-running"],
                    "running decode did not start",
                )
                await write_frame(owner, _raw_transcribe("queued"), _pcm("queued"))
                # Frames on one connection are handled in order: a round trip
                # after the request means the service has queued it.
                await write_frame(owner, {"type": "hello"})
                await asyncio.wait_for(read_frame(owner_reader), 1.0)
                await write_frame(other, {"type": "cancel", "id": "queued"})
                refused = await asyncio.wait_for(read_frame(other_reader), 1.0)
                release_path.write_text("go")
                answers: list[Frame] = [
                    await asyncio.wait_for(read_frame(owner_reader), 2.0)
                    for _ in range(2)
                ]
            finally:
                for writer in (owner, other):
                    writer.close()
                    with suppress(OSError):
                        await writer.wait_closed()
            return (
                refused.header,
                [f"{frame.header['id']}:{frame.header['type']}" for frame in answers],
                read_markers(log_path),
            )

    refused, answers, markers = asyncio.run(exercise())

    assert refused == {
        "type": "cancelled",
        "id": "queued",
        "released": True,
        "payload_bytes": 0,
    }
    assert answers == ["running:transcript", "queued:transcript"], (
        f"another connection's cancel dropped this connection's request: {answers}"
    )
    assert markers == ["hold-running", "queued"]


def test_the_client_names_whose_conversation_each_request_serves() -> None:
    """The default account always; the session once the caller's task names it."""
    from therapy.voice.fence import DEFAULT_ACCOUNT_ID, own_session

    socket_path = Path("/tmp") / f"therapy-owner-{uuid.uuid4().hex}.sock"
    session_id = uuid.uuid4().hex

    async def exercise() -> list[dict[str, object]]:
        received: list[dict[str, object]] = []

        async def refuse_everything(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            with suppress(ProtocolError, OSError):
                while True:
                    frame = await read_frame(reader)
                    received.append(frame.header)
                    await write_frame(
                        writer,
                        {"type": "error", "id": frame.header["id"], "kind": "test"},
                    )
            writer.close()

        async def in_conversation(client: InferenceClient) -> None:
            own_session(session_id)
            with suppress(InferenceUnavailable):
                await client.transcribe(
                    _pcm("inside"), no_speech=0.6, priority="live_stt"
                )
            stream = client.synthesize(
                "Hello.", language="en-us", voice="af_heart", priority="live_tts"
            )
            with suppress(InferenceUnavailable):
                async for _ in stream:
                    pass

        server = await asyncio.start_unix_server(
            refuse_everything, path=str(socket_path)
        )
        client = InferenceClient(socket_path, deadline_s=2.0)
        try:
            with suppress(InferenceUnavailable):
                await client.transcribe(
                    _pcm("outside"), no_speech=0.6, priority="live_stt"
                )
            await asyncio.create_task(in_conversation(client))
        finally:
            await client.close()
            server.close()
            await server.wait_closed()
            socket_path.unlink(missing_ok=True)
        return received

    headers = asyncio.run(exercise())

    assert [
        (header["type"], header["account_id"], header.get("session_id"))
        for header in headers
    ] == [
        ("transcribe", DEFAULT_ACCOUNT_ID, None),
        ("transcribe", DEFAULT_ACCOUNT_ID, session_id),
        ("synthesize", DEFAULT_ACCOUNT_ID, session_id),
    ]


def _unchecked(header: Mapping[str, object], payload: bytes) -> None:
    """Write a frame as a service would, whatever this checkout's contract says."""
    del header, payload


def _state(request_id: object, state: str, unit: int) -> dict[str, object]:
    return {
        "type": "state",
        "id": request_id,
        "state": state,
        "unit": unit,
        "reason": None,
    }


def test_job_state_is_progress_never_an_answer() -> None:
    """A `state` frame never resolves a transcribe and never becomes a batch.

    The client resolves a pending request on the first frame with its id; a
    state report routed there would answer a decode with nothing, and one put
    among a stream's items would be spoken. `synthesize` asks for it; it reaches
    the stream as its phase. A report for an id nobody waits on is dropped.
    """
    socket_path = Path("/tmp") / f"therapy-state-{uuid.uuid4().hex}.sock"
    samples = np.asarray([0.25, -0.5], dtype="<f4")

    async def exercise() -> tuple[
        list[dict[str, object]], str, list[SynthesisBatch], list[str], str | None
    ]:
        received: list[dict[str, object]] = []

        async def report_then_answer(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            with suppress(ProtocolError, OSError):
                while True:
                    header = (await read_frame(reader)).header
                    received.append(header)
                    request_id = header["id"]
                    replies: list[tuple[dict[str, object], bytes]] = [
                        (_state("nobody-waits-on-this", "queued", 0), b""),
                        (_state(request_id, "queued", 0), b""),
                        (_state(request_id, "running", 0), b""),
                    ]
                    if header["type"] == "transcribe":
                        replies.append(
                            (
                                {
                                    "type": "transcript",
                                    "id": request_id,
                                    "text": "heard",
                                    "language": "en",
                                    "language_probability": 1.0,
                                    "segments": 1,
                                    "implausible": 0,
                                    "rejected": False,
                                    "rejected_by": [],
                                    "peak_no_speech_prob": 0.0,
                                    "lowest_avg_logprob": 0.0,
                                    "peak_compression_ratio": 0.0,
                                    "no_speech_threshold": 0.6,
                                },
                                b"",
                            )
                        )
                    else:
                        replies += [
                            (
                                {
                                    "type": "audio",
                                    "id": request_id,
                                    "seq": 0,
                                    "sample_rate": 24_000,
                                },
                                samples.tobytes(),
                            ),
                            (_state(request_id, "queued", 1), b""),
                            ({"type": "done", "id": request_id}, b""),
                        ]
                    for reply, payload in replies:
                        await write_frame(writer, reply, payload, validator=_unchecked)
            writer.close()

        server = await asyncio.start_unix_server(
            report_then_answer, path=str(socket_path)
        )
        client = InferenceClient(socket_path, deadline_s=2.0)
        phases: list[str] = []
        try:
            heard = await client.transcribe(
                _pcm("spoken"), no_speech=0.6, priority="live_stt"
            )
            stream = client.synthesize(
                "Hello.", language="en-us", voice="af_heart", priority="live_tts"
            )
            stream.add_phase_callback(phases.append)
            batches = [batch async for batch in stream]
        finally:
            await client.close()
            server.close()
            await server.wait_closed()
            socket_path.unlink(missing_ok=True)
        return received, heard.text, batches, phases, stream.phase

    received, heard, batches, phases, phase = asyncio.run(exercise())

    # Reddening values: the transcribe failing or answered with no words; a batch
    # that is a report; a phase missing, repeated or out of order.
    assert heard == "heard"
    assert [header["type"] for header in received] == ["transcribe", "synthesize"]
    assert "report_state" not in received[0], "a decode asked for its state"
    assert received[1].get("report_state") is True, "synthesis did not ask"
    assert [(list(batch), rate) for batch, rate in batches] == [([0.25, -0.5], 24_000)]
    assert phases == ["queued", "running", "queued"]
    assert phase == "queued"


def test_client_fails_within_deadline_when_service_dies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        async with _service(tmp_path, monkeypatch) as (
            process,
            socket_path,
            log_path,
            _,
        ):
            client = InferenceClient(socket_path, deadline_s=0.5)
            task = asyncio.create_task(
                client.transcribe(
                    _pcm("hold-killed"), no_speech=0.6, priority="live_stt"
                )
            )
            await _wait_for(
                lambda: read_markers(log_path) == ["hold-killed"],
                "decode did not start",
            )
            started = time.monotonic()
            process.send_signal(signal.SIGKILL)
            with pytest.raises(InferenceUnavailable):
                await task
            assert time.monotonic() - started < 0.5
            await client.close()

    asyncio.run(exercise())


def test_production_lifespan_waits_for_the_child_to_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del tmp_path
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod
    from therapy.voice.ports import VoiceGateway

    runtime_dir = Path("/tmp") / f"therapy-lifecycle-{uuid.uuid4().hex}"
    runtime_dir.mkdir()
    pid_path = runtime_dir / "child.pid"
    log_path = runtime_dir / "decodes.log"
    release_path = runtime_dir / "release"
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(runtime_dir))
    monkeypatch.setenv("THERAPY_INFERENCE_DECODER_FACTORY", _FACTORY)
    monkeypatch.setenv("THERAPY_INFERENCE_SYNTHESIZER_FACTORY", _SYNTH_FACTORY)
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_LOG_PATH", str(log_path))
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_RELEASE_PATH", str(release_path))
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_PID_PATH", str(pid_path))
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_WARM_DELAY_S", "0.4")
    monkeypatch.setattr(app_mod, "_prewarm_done", False)

    async def ready() -> bool:
        return True

    async def gateway_ready() -> None:
        app_mod._voice_gateway = cast(  # pyright: ignore[reportPrivateUsage]
            "VoiceGateway", object()
        )

    async def heap_ready() -> None:
        return None

    monkeypatch.setattr(app_mod, "_observe_model_builds", lambda: None)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    monkeypatch.setattr(app_mod, "_preload_the_language_detector", lambda: None)
    monkeypatch.setattr(app_mod, "_warm_the_sentence_splitter", lambda: None)
    monkeypatch.setattr(app_mod, "_freeze_the_startup_heap", heap_ready)
    for name in (
        "_prewarm_llm",
        "_prewarm_memory",
    ):
        monkeypatch.setattr(app_mod, name, ready)

    async def child_warm() -> None:
        # Startup imports precede the child's hello. Production allows 180s for
        # them; the 10s below measures readiness propagation after that hello.
        supervisor = app_mod._inference_supervisor  # pyright: ignore[reportPrivateUsage]
        assert supervisor is not None
        warm_within_s = float(os.environ.get("THERAPY_INFERENCE_WARM_TIMEOUT_S", "180"))
        async with asyncio.timeout(warm_within_s):
            await supervisor.wait_warm()

    with TestClient(app_mod.app) as started:
        client = cast(HttpTestClient, started)
        portal = started.portal
        assert portal is not None
        initial = cast("dict[str, object]", client.get("/ready").json())
        initial_checks = cast("dict[str, object]", initial["checks"])
        assert initial_checks["models"] == "warming"
        assert initial_checks["tts"] == "warming"
        portal.call(child_warm)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            current = cast("dict[str, object]", client.get("/ready").json())
            checks = cast("dict[str, object]", current["checks"])
            if checks["models"] == "ready":
                break
            time.sleep(0.02)
        else:
            raise AssertionError("readiness never observed a warm child")
        # The voice is synthesized in the child: it is warm when the child is.
        assert checks["tts"] == "ready"

        first_pid = int(pid_path.read_text())
        os.kill(first_pid, signal.SIGKILL)
        saw_unavailable = False
        saw_voice_warming = False
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            current = cast("dict[str, object]", client.get("/ready").json())
            checks = cast("dict[str, object]", current["checks"])
            saw_voice_warming |= checks["tts"] == "warming"
            if not saw_unavailable and checks["models"] == "unavailable":
                saw_unavailable = True
                portal.call(child_warm)
                deadline = time.monotonic() + 10.0
            replacement_pid = int(pid_path.read_text())
            if (
                saw_unavailable
                and replacement_pid != first_pid
                and checks["models"] == "ready"
            ):
                break
            time.sleep(0.02)
        else:
            raise AssertionError("readiness did not track child restart")
        assert saw_voice_warming, "the voice stayed ready while its process was down"
        assert checks["tts"] == "ready"

    assert int(pid_path.read_text()) != os.getpid()


def _asked_under(question: Frame) -> dict[str, object]:
    """The id a `hello` was asked under, as the service echoes it; none for a bare one."""
    return {"id": question.header["id"]} if "id" in question.header else {}


def test_a_late_answer_to_an_abandoned_hello_never_answers_the_next_one() -> None:
    """Addendum 1 item 8: a `hello` answer goes to the `hello` that asked.

    The real client against a socket that reads two questions and answers neither
    until both were read (events, no sleeps): the first question's 50 ms deadline
    gives up on it, the second is asked, and only then is the first answered, warm,
    as the service was before it wedged, and the second after it, not warm.

    Window: the second `hello`, from its question to its return, under a 10 s hang
    guard. Reddening value: `warm` True in what it returns (at e481663: the first
    question's answer completed the second's waiter). Mutation: the reader hands a
    `hello` answer to whoever waits, whatever its id.
    """
    guard_s = 10.0
    models = dict.fromkeys(("stt", "tts", "recall"), "ready")

    async def scenario() -> tuple[str, dict[str, object]]:
        socket_path = Path(tempfile.mkdtemp(prefix="therapy-w-", dir="/tmp")) / "s.sock"
        both_asked = asyncio.Event()
        answer_now = asyncio.Event()

        async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            with suppress(ProtocolError, OSError, asyncio.IncompleteReadError):
                abandoned = await read_frame(reader)
                current = await read_frame(reader)
                both_asked.set()
                await answer_now.wait()
                for question, warm in ((abandoned, True), (current, False)):
                    await write_frame(
                        writer,
                        {
                            "type": "hello",
                            **_asked_under(question),
                            "warm": warm,
                            "pid": os.getpid(),
                            "models": models,
                        },
                    )
                await reader.read()
            writer.close()

        server = await asyncio.start_unix_server(serve, path=str(socket_path))
        client = InferenceClient(socket_path)
        try:
            try:
                await client.hello(deadline_s=0.05)
            except InferenceUnavailable as given_up:
                first = given_up.kind
            else:
                first = "answered"
            second = asyncio.ensure_future(client.hello(deadline_s=guard_s))
            await asyncio.wait_for(both_asked.wait(), guard_s)
            answer_now.set()
            return first, await asyncio.wait_for(second, guard_s)
        finally:
            await client.close()
            server.close()
            await server.wait_closed()

    first, second = asyncio.run(scenario())
    print(f"[item 8] first={first} second={second} reddening=(second warm True)")
    assert first == "deadline", "the first hello was not given up on at its deadline"
    assert second == {"type": "hello", "payload_bytes": 0, "warm": False, "pid": os.getpid(), "models": models}, (
        "the second hello was answered with another question's answer"
    )


def test_the_service_answers_a_named_hello_under_its_name_and_a_bare_one_bare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real service echoes a question's id and adds none to a bare one's answer.

    Reddening values: a named answer without its id (the client would wait out its
    deadline on a healthy service), or a bare answer that carries one.
    """

    async def scenario() -> tuple[Frame, Frame]:
        async with _service(tmp_path, monkeypatch) as (_, socket_path, _log, _release):
            reader, writer = await asyncio.open_unix_connection(socket_path)
            try:
                await write_frame(writer, {"type": "hello", "id": "asked-1"})
                named = await asyncio.wait_for(read_frame(reader), 2.0)
                await write_frame(writer, {"type": "hello"})
                bare = await asyncio.wait_for(read_frame(reader), 2.0)
            finally:
                writer.close()
                with suppress(OSError):
                    await writer.wait_closed()
            return named, bare

    named, bare = asyncio.run(scenario())
    assert named.header["type"] == bare.header["type"] == "hello"
    assert named.header.get("id") == "asked-1", named.header
    assert "id" not in bare.header, bare.header
    assert {key: value for key, value in named.header.items() if key != "id"} == dict(
        bare.header
    )


@asynccontextmanager
async def _a_service_that(*, answers_warm: bool) -> AsyncGenerator[Path]:
    """A socket that takes every connection and reads its frames: each `hello` is
    answered warm, or nothing ever is (a service whose loop takes requests and
    never gets to them)."""
    # Short, so the path binds whatever the test is called.
    socket_path = Path(tempfile.mkdtemp(prefix="therapy-w-", dir="/tmp")) / "s.sock"

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with suppress(ProtocolError, OSError, asyncio.IncompleteReadError):
            while True:
                frame = await read_frame(reader)
                if answers_warm and frame.header["type"] == "hello":
                    await write_frame(
                        writer,
                        {
                            "type": "hello",
                            **_asked_under(frame),
                            "warm": True,
                            "pid": os.getpid(),
                            "models": dict.fromkeys(("stt", "tts", "recall"), "ready"),
                        },
                    )
        writer.close()

    server = await asyncio.start_unix_server(serve, path=str(socket_path))
    try:
        yield socket_path
    finally:
        server.close()
        await server.wait_closed()


def test_a_wait_for_warm_ends_at_its_horizon_however_many_wait_ahead_of_it() -> None:
    """R4ft6c item 9: the warm-up horizon bounds the whole wait. Each `hello` takes
    the client's one hello lock before its own deadline starts, so waits that queue
    on one client (several deferred recordings and replies of one worker) each paid
    for those ahead of them, and returned long past the horizon they were given.

    Observation window: six waits started together on one client whose service
    takes requests and answers none, each given 0.5 s; each one's return is timed
    from the start, under a 10 s hang guard. Positive witness: the same wait
    against a service that answers warm returns True. Reddening value: a wait
    returning more than `slack_s` (1 s) past its horizon (at the tree before this:
    the k-th at k x 0.5 s, the last at 3 s). Mutation: no bound around the wait."""
    horizon_s, waits, slack_s = 0.5, 6, 1.0

    async def scenario() -> tuple[bool, list[tuple[bool, float]]]:
        loop = asyncio.get_running_loop()
        async with _a_service_that(answers_warm=True) as socket_path:
            answering = InferenceClient(socket_path)
            try:
                witnessed = await answering.wait_warm(within_s=horizon_s)
            finally:
                await answering.close()
        async with _a_service_that(answers_warm=False) as socket_path:
            client = InferenceClient(socket_path)
            started = loop.time()

            async def one() -> tuple[bool, float]:
                warm = await client.wait_warm(within_s=horizon_s)
                return warm, loop.time() - started

            try:
                async with asyncio.timeout(10.0):
                    return witnessed, list(
                        await asyncio.gather(*(one() for _ in range(waits)))
                    )
            finally:
                await client.close()

    witnessed, returned = asyncio.run(scenario())
    print(
        f"[R4ft6c item 9 queued] witness_warm={witnessed} horizon_s={horizon_s} "
        f"returned={[(warm, round(at, 2)) for warm, at in returned]} "
        "reddening=(a return past 1.5 s; before: 0.5, 1.0, ..., 3.0)"
    )
    assert witnessed is True, "a service that answers warm was not heard (witness)"
    assert [warm for warm, _ in returned] == [False] * waits
    assert all(horizon_s <= at <= horizon_s + slack_s for _, at in returned), returned


def test_a_wait_for_warm_ends_at_its_horizon_while_its_question_cannot_be_sent() -> (
    None
):
    """R4ft6c item 9: a `hello` writes its frame under the client's write lock before
    its own deadline starts, so a socket that stopped taking bytes (the write never
    drains) held a wait for warm for as long as it liked, past any horizon.

    Observation window: the client's write lock is held by the test (the barrier: a
    write that never drains), one wait is given 0.3 s, and its return is timed
    under a 5 s hang guard; the lock is let go only after. Reddening value: no
    return inside the guard (`returned=None`), as at the tree before this.
    Mutation: no bound around the wait."""
    horizon_s, guard_s = 0.3, 5.0

    async def scenario() -> tuple[bool, float] | None:
        loop = asyncio.get_running_loop()
        async with _a_service_that(answers_warm=True) as socket_path:
            client = InferenceClient(socket_path)
            await client._write_lock.acquire()  # pyright: ignore[reportPrivateUsage]
            started = loop.time()
            waiting = asyncio.ensure_future(client.wait_warm(within_s=horizon_s))
            try:
                done, _pending = await asyncio.wait({waiting}, timeout=guard_s)
                return (waiting.result(), loop.time() - started) if done else None
            finally:
                waiting.cancel()
                with suppress(asyncio.CancelledError):
                    await waiting
                client._write_lock.release()  # pyright: ignore[reportPrivateUsage]
                await client.close()

    returned = asyncio.run(scenario())
    print(
        f"[R4ft6c item 9 unsent] horizon_s={horizon_s} returned={returned} "
        "reddening=(returned=None)"
    )
    assert returned is not None, f"the wait outlived its horizon by {guard_s} s"
    warm, at = returned
    assert warm is False, "a question never sent was answered warm"
    assert horizon_s <= at <= horizon_s + 1.0, at
