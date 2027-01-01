"""A turn sent over the data channel and over the voice stream is stored once.

The data channel's real `audio_turn` handler (run_bot) and the WebSocket route share
one store. Whichever arrives first, the same turn_id with the same bytes is one row
and both channels get the durable ack; other bytes under that id are a conflict.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import ClassVar, cast

import pytest
from pipecat.frames.frames import EndFrame, Frame, OutputTransportMessageUrgentFrame
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.utils.pipecat_frames_harness import _AppMessageHandler, _FakeConnection
from tests.utils.voice_pipeline_scenario import finalizing_runner
from tests.utils.voice_stream_client import Client, frames, serve, sha256, speech
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.server import app as app_module
from therapy.voice import stream_ingest
from therapy.voice.stream_wire import CAPABILITY

pytestmark = pytest.mark.integration


class _Passthrough(FrameProcessor):
    def __init__(self) -> None:
        initializer: object = vars(FrameProcessor)["__init__"]
        assert callable(initializer)
        initializer(self)
        self.messages: list[dict[str, object]] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, OutputTransportMessageUrgentFrame):
            self.messages.append(cast(dict[str, object], frame.message))
        await self.push_frame(frame, direction)


class _Transport:
    current: ClassVar[_Transport | None] = None

    def __init__(self, *, webrtc_connection: object, params: object) -> None:
        del webrtc_connection, params
        self.handlers: dict[str, object] = {}
        self._input = _Passthrough()
        self.output_processor = _Passthrough()
        type(self).current = self

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self.output_processor

    def event_handler[T](self, event: str) -> object:
        def register(handler: T) -> T:
            self.handlers[event] = handler
            return handler

        return register

    def remove_event_handler(self, event: str, handler: object) -> None:
        if self.handlers.get(event) == handler:
            self.handlers.pop(event, None)


async def _message(kind: str, turn_id: str | None = None, timeout: float = 5.0) -> dict[str, object]:
    transport = _Transport.current
    assert transport is not None
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        for message in transport.output_processor.messages:
            if message.get("type") == kind and (turn_id is None or message.get("turn_id") == turn_id):
                transport.output_processor.messages.remove(message)
                return message
        assert asyncio.get_running_loop().time() < deadline, f"no {kind} for {turn_id}"
        await asyncio.sleep(0.01)


async def _over_channel(handler: _AppMessageHandler, transport: object, turn_id: str, pcm: bytes) -> None:
    for message in (
        {"type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000, "turn_id": turn_id},
        {"type": "audio_turn", "phase": "chunk", "seq": 1, "rate": 16_000, "turn_id": turn_id,
         "pcm": base64.b64encode(pcm).decode()},
        {"type": "audio_turn", "phase": "end", "seq": 2, "rate": 16_000, "turn_id": turn_id},
    ):
        await handler(transport, message, "test-client")


async def _over_stream(url: str, session_id: str, turn_id: str, pcm: bytes) -> dict[str, object]:
    client = await Client.open(url)
    await client.begin(turn_id, session_id)
    for start, chunk in frames(pcm):
        await client.frame(0, start, chunk)
    ack = await client.end(turn_id, 0, len(pcm) // 2, sha256(pcm))
    await client.ws.close()
    return dict(ack)


def test_the_same_turn_over_the_data_channel_and_the_stream_is_stored_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    monkeypatch.setattr(
        app_module,
        "voice_stream_hub",
        stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: MemoryStore(), lambda _: None)),
    )
    channel_first = speech(1600 * 3, seed=21)
    stream_first = speech(1600 * 3, seed=22)
    other = speech(1600 * 3, seed=23)
    seen: dict[str, object] = {}
    real_runner = WorkerRunner

    with serve(app_module.app) as server:

        class _DrivingRunner:
            def __init__(self, *, handle_sigint: bool) -> None:
                self._runner = real_runner(handle_sigint=handle_sigint)
                self._worker: PipelineWorker | None = None

            async def add_workers(self, worker: PipelineWorker) -> None:
                self._worker = worker
                await self._runner.add_workers(worker)

            async def run(self) -> None:
                worker = self._worker
                transport = _Transport.current
                assert worker is not None
                assert transport is not None
                drive = asyncio.create_task(self._drive(worker, transport))
                await self._runner.run()
                await drive

            async def _drive(self, worker: PipelineWorker, transport: _Transport) -> None:
                try:
                    await asyncio.sleep(0)
                    handler = cast(_AppMessageHandler, transport.handlers["on_app_message"])
                    await handler(
                        transport,
                        {"type": "client_ready", "capabilities": ["durable_voice_acceptance_v1"]},
                        "test-client",
                    )
                    session = await _message("session")
                    seen["capabilities"] = session.get("capabilities")
                    session_id = cast(str, session["session_id"])
                    seen["session_id"] = session_id

                    await _over_channel(handler, transport, "dc-first", channel_first)
                    seen["dc-first/channel"] = await _message("audio_turn_ack", "dc-first")
                    seen["dc-first/stream"] = await _over_stream(server.url, session_id, "dc-first", channel_first)
                    seen["dc-first/stream-other"] = await _over_stream(server.url, session_id, "dc-first", other)

                    seen["ws-first/stream"] = await _over_stream(server.url, session_id, "ws-first", stream_first)
                    await _over_channel(handler, transport, "ws-first", stream_first)
                    seen["ws-first/channel"] = await _message("audio_turn_ack", "ws-first")
                    try:
                        await _over_channel(handler, transport, "ws-first", other)
                    except ValueError as exc:
                        seen["ws-first/channel-other"] = str(exc)
                finally:
                    await worker.queue_frames([EndFrame()])

        monkeypatch.setattr(pipeline, "WorkerRunner", _DrivingRunner)
        with finalizing_runner(15.0) as runner:
            runner.run(pipeline.run_bot(cast(SmallWebRTCConnection, _FakeConnection()), new_session=True))

    session_id = seen["session_id"]
    durable = {"status": "accepted", "session_id": session_id, "acceptance": "durable_audio"}
    assert seen["capabilities"] == [
        CAPABILITY,
        "voice_stream_v2_meta",
        "voice_turn_upload_v1",
        "voice_segment_upload_v1",
    ]
    for key in ("dc-first/channel", "dc-first/stream", "ws-first/stream", "ws-first/channel"):
        ack = cast(dict[str, object], seen[key])
        assert {k: ack.get(k) for k in durable} == durable, (key, ack)
    other_ack = cast(dict[str, object], seen["dc-first/stream-other"])
    assert (other_ack["status"], other_ack["reason"]) == ("rejected", "conflict")
    assert "conflicts" in cast(str, seen["ws-first/channel-other"])

    store = MemoryStore()
    for turn_id, pcm in (("dc-first", channel_first), ("ws-first", stream_first)):
        intake = store.voice_intake(turn_id)
        assert intake is not None
        assert intake.pcm == pcm
        assert intake.sha256 == sha256(pcm)
    assert sorted(str(i["turn_id"]) for i in store.session_voice_intakes(cast(str, session_id))) == [
        "dc-first", "ws-first",
    ]
