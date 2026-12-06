from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Protocol, cast

import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import EndFrame, Frame, InputAudioRawFrame  # noqa: E402
from pipecat.pipeline.runner import WorkerRunner  # noqa: E402
from pipecat.pipeline.worker import PipelineWorker  # noqa: E402
from pipecat.processors.frame_processor import (  # noqa: E402
    FrameDirection,
    FrameProcessor,
)
from pipecat.transports.smallwebrtc.connection import (  # noqa: E402
    SmallWebRTCConnection,
)

from therapy.integrations.pipecat import pipeline  # noqa: E402


class _AppMessageHandler(Protocol):
    async def __call__(
        self, transport: object, message: object, sender: str
    ) -> None: ...


class _Passthrough(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _FakeTransport:
    """Minimal transport boundary retaining run_bot's real pipeline stages."""

    current: ClassVar[_FakeTransport | None] = None

    def __init__(self, *, webrtc_connection: object, params: object) -> None:
        del webrtc_connection, params
        self.handlers: dict[str, object] = {}
        self._input = _Passthrough()
        self._output = _Passthrough()
        type(self).current = self

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output

    def event_handler[T](self, event: str) -> Callable[[T], T]:
        def register(handler: T) -> T:
            self.handlers[event] = handler
            return handler

        return register


def test_run_bot_drives_typed_turn_without_raw_audio_reaching_llm(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)

    real_runner = WorkerRunner

    class _DrivingRunner:
        """Queue one app turn, microphone frame, and terminal frame."""

        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handler_value = transport.handlers["on_app_message"]
            assert callable(handler_value)
            handler = cast(_AppMessageHandler, handler_value)
            await handler(transport, {"type": "client_ready"}, "test-client")
            await handler(
                transport,
                {"type": "voice_replies", "enabled": False},
                "test-client",
            )
            await handler(
                transport,
                {"type": "reply_language", "language": "es"},
                "test-client",
            )
            await handler(
                transport,
                {"type": "user_text", "text": "Hoy me siento cansado y sin energía."},
                "test-client",
            )
            await worker.queue_frames(
                [
                    InputAudioRawFrame(
                        audio=b"\x00\x00", sample_rate=16_000, num_channels=1
                    ),
                    EndFrame(),
                ]
            )
            await self._runner.run()

    monkeypatch.setattr(pipeline, "WorkerRunner", _DrivingRunner)

    add_turn_calls: list[tuple[str, str, str]] = []
    real_add_turn = pipeline.MemoryStore.add_turn

    def add_turn_spy(
        store: pipeline.MemoryStore,
        session_id: str,
        role: str,
        modality: str,
        language: str,
        text: str,
        *,
        audio: bytes | None = None,
        sample_rate: int = 16_000,
    ) -> int:
        add_turn_calls.append((role, modality, language))
        return real_add_turn(
            store,
            session_id,
            role,
            modality,
            language,
            text,
            audio=audio,
            sample_rate=sample_rate,
        )

    monkeypatch.setattr(pipeline.MemoryStore, "add_turn", add_turn_spy)

    llm_frames: list[type[Frame]] = []
    real_process = pipeline.DeterministicTestLLM.process_frame

    async def process_spy(
        llm: pipeline.DeterministicTestLLM,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        llm_frames.append(type(frame))
        await real_process(llm, frame, direction)

    monkeypatch.setattr(pipeline.DeterministicTestLLM, "process_frame", process_spy)

    connection = cast(SmallWebRTCConnection, object())
    asyncio.run(pipeline.run_bot(connection, new_session=True))
    asyncio.run(pipeline.drain_session_finalizers(5.0))

    assert ("user", "text", "es") in add_turn_calls
    assert ("assistant", "text", "es") in add_turn_calls
    assert llm_frames
    assert InputAudioRawFrame not in llm_frames
