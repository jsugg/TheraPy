"""Terminable synthesis owner, ready for the Pipecat freeze-time integration.

Share one TTSWorker across connections and close it at application shutdown.
Consume synthesize() with contextlib.aclosing so early exits cancel production.
Only the child loads Kokoro, binds voices, phonemizes, and runs native batches.
"""

from __future__ import annotations

import asyncio
import importlib
import math
import os
import signal
import sys
from collections import deque
from collections.abc import AsyncGenerator, Mapping
from contextlib import redirect_stdout, suppress
from typing import Protocol, Self, cast

import numpy as np
from numpy.typing import NDArray

from therapy.inference import protocol
from therapy.inference.protocol import (
    Frame,
    ProtocolError,
    encode_frame,
    read_frame,
    read_frame_blocking,
    validate_message,
    write_frame,
)
from therapy.inference.tts_process import OwnedProcess, spawn_process
from therapy.supervision import die_with_parent

_PARENT_PID_ENV = "THERAPY_TTS_PARENT_PID"
_DEFAULT_FACTORY = "therapy.integrations.pipecat.pipeline:load_tts_synthesizer"
_MAX_BATCHES = 256
type Audio = tuple[NDArray[np.float32], int]


class _Synthesizer(Protocol):
    def bind(self, voice: str, /) -> object: ...

    def prepare(
        self, voice: object, text: str, language: str, /, *, speed: float = 1.0,
    ) -> list[object]: ...

    def synthesize(self, batch: object, /) -> Audio: ...


def _validate(header: Mapping[str, object], payload: bytes) -> None:
    kind = header.get("type")
    if kind == "synthesize":
        validate_message(header, payload)
        return
    if kind == "audio":
        rate = header.get("sample_rate")
        if type(rate) is int and 0 < rate <= 192_000 and len(payload) % 4 == 0:
            return
    elif not payload:
        if kind in ("ready", "next", "error"):
            return
        if kind == "prepared":
            count = header.get("count")
            if type(count) is int and 0 <= count <= _MAX_BATCHES:
                return
    raise ProtocolError("invalid_message", "invalid TTS worker message")


class TTSWorker:
    """One warm child, a bounded waiting lane, and one audio batch in flight.

    Admission includes the running stream. Excess callers fail immediately.
    Native operations each have timeout_s; loading has startup_timeout_s.
    A timeout, crash, cancelled operation, or closed partial stream reaps the
    child before releasing the lane. The next caller starts a fresh child.
    This adapter does not replace the inference service's priority scheduler.
    """

    def __init__(
        self,
        *,
        timeout_s: float = 20.0,
        startup_timeout_s: float = 120.0,
        terminate_grace_s: float = 1.0,
        max_pending: int = 8,
        factory: str = _DEFAULT_FACTORY,
    ) -> None:
        for value in (timeout_s, startup_timeout_s, terminate_grace_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("TTS time bounds must be finite and positive")
        if timeout_s > 300:
            raise ValueError("TTS operation deadline must not exceed 300 seconds")
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("TTS admission bound must be a positive integer")
        self._timeout = timeout_s
        self._startup_timeout = startup_timeout_s
        self._grace = terminate_grace_s
        self._limit = max_pending
        self._factory = factory
        self._pending = 0
        self._lock = asyncio.Lock()
        self._process: OwnedProcess | None = None
        self._spawning: asyncio.Task[OwnedProcess] | None = None
        self._ending: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def _current(self) -> OwnedProcess:
        assert self._process is not None
        return self._process

    async def __aenter__(self) -> Self:
        async with self._lock:
            try:
                await self._start()
            except BaseException:
                await self._stop()
                raise
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def _start(self) -> None:
        if self._closed:
            raise RuntimeError("TTS worker is closed")
        if self._process is not None:
            return
        environment = os.environ.copy()
        environment[_PARENT_PID_ENV] = str(os.getpid())
        environment["THERAPY_INFERENCE_PROCESS"] = "1"
        self._spawning = asyncio.create_task(
            spawn_process(
                sys.executable,
                "-m",
                "therapy.inference.tts_worker",
                self._factory,
                env=environment,
            )
        )
        if await self._claim_spawn():
            raise asyncio.CancelledError
        if self._closed:
            raise RuntimeError("TTS worker is closed")
        process = self._current
        async with asyncio.timeout(self._startup_timeout):
            async with process.read_lock:
                ready = await read_frame(process.stdout, validator=_validate)
            if ready.header["type"] != "ready":
                raise RuntimeError("TTS worker failed to start")

    async def _claim_spawn(self, *, propagate: bool = True) -> bool:
        spawning = self._spawning
        if spawning is None:
            return False
        cancelled = False
        while not spawning.done():
            try:
                await asyncio.wait({spawning})
            except asyncio.CancelledError:
                cancelled = True
        if self._spawning is spawning:
            self._spawning = None
            if not spawning.cancelled() and spawning.exception() is None:
                self._process = spawning.result()
        if propagate:
            spawning.result()
        return cancelled

    async def _exchange(self, header: Mapping[str, object], expected: str) -> Frame:
        process = self._current
        async with asyncio.timeout(self._timeout):
            await write_frame(process.stdin, header, validator=_validate)
            async with process.read_lock:
                frame = await read_frame(process.stdout, validator=_validate)
        if frame.header["type"] != expected:
            raise RuntimeError(
                f"TTS worker operation failed: {frame.header.get('error_type')}"
            )
        return frame

    async def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        account_id: str,
        session_id: str | None = None,
        speed: float = 1.0,
    ) -> AsyncGenerator[Audio, None]:
        """Yield float32 audio, pulling only the next requested batch."""
        header: dict[str, object] = {
            "type": "synthesize",
            "id": "tts",
            "account_id": account_id,
            "session_id": session_id,
            "priority": "live_tts",
            "text": text,
            "voice": voice,
            **({"speed": speed} if speed != 1.0 else {}),
            "language": language,
            "deadline_s": self._timeout,
        }
        _validate(header, b"")
        if self._closed:
            raise RuntimeError("TTS worker is closed")
        if self._pending >= self._limit:
            raise RuntimeError("TTS worker admission is full")
        self._pending += 1
        try:
            async with self._lock:
                completed = False
                try:
                    await self._start()
                    prepared = await self._exchange(header, "prepared")
                    for _ in range(cast(int, prepared.header["count"])):
                        frame = await self._exchange({"type": "next"}, "audio")
                        yield (
                            np.frombuffer(frame.payload, dtype="<f4"),
                            cast(int, frame.header["sample_rate"]),
                        )
                    completed = True
                finally:
                    if not completed:
                        await self._stop()
        finally:
            self._pending -= 1

    async def _end(self, process: OwnedProcess) -> None:
        async def drain() -> None:
            async with process.read_lock:
                while await process.stdout.read(64 * 1024):
                    pass

        draining = asyncio.create_task(drain())
        process.signal_group(signal.SIGTERM)
        with suppress(TimeoutError):
            async with asyncio.timeout(self._grace):
                while not process.exited():
                    await asyncio.sleep(0.005)
        # The unreaped leader reserves the group ID, including for surviving helpers.
        process.signal_group(signal.SIGKILL)
        await process.wait()
        await draining
        process.stdin.close()
        with suppress(BrokenPipeError, ConnectionResetError):
            await process.stdin.wait_closed()

    async def _stop(self) -> None:
        cancelled = await self._claim_spawn(propagate=False)
        process, self._process = self._process, None
        if process is not None:
            self._ending = asyncio.create_task(self._end(process))
        ending = self._ending
        if ending is not None:
            while not ending.done():
                try:
                    await asyncio.shield(ending)
                except asyncio.CancelledError:
                    cancelled = True
            ending.result()
        if cancelled:
            raise asyncio.CancelledError

    async def close(self) -> None:
        """Forbid new work, terminate native work, and reap the child."""
        self._closed = True
        await self._stop()


def _serve(factory: str) -> None:
    die_with_parent(_PARENT_PID_ENV)
    output = sys.stdout.buffer

    def send(header: Mapping[str, object], payload: bytes = b"") -> None:
        output.write(encode_frame(header, payload, validator=_validate))
        output.flush()

    def read_exactly(size: int) -> bytes:
        data = sys.stdin.buffer.read(size)
        if len(data) != size:
            raise EOFError
        return data

    # Reserve stdout for framing, including when model libraries print.
    with redirect_stdout(sys.stderr):
        module, function = factory.split(":", 1)
        create = getattr(importlib.import_module(module), function)
        synthesizer = cast(_Synthesizer, create())
        send({"type": "ready"})
        batches: deque[object] = deque()
        while True:
            try:
                frame = read_frame_blocking(read_exactly, validator=_validate)
            except EOFError:
                return
            try:
                if frame.header["type"] == "synthesize":
                    voice = synthesizer.bind(cast(str, frame.header["voice"]))
                    speed = float(cast(int | float, frame.header.get("speed", 1.0)))
                    prepared = synthesizer.prepare(
                        voice,
                        cast(str, frame.header["text"]),
                        cast(str, frame.header["language"]),
                        **({"speed": speed} if speed != 1.0 else {}),
                    )
                    if len(prepared) > _MAX_BATCHES:
                        raise ValueError("TTS preparation exceeds batch limit")
                    batches = deque(prepared)
                    send({"type": "prepared", "count": len(batches)})
                elif frame.header["type"] == "next":
                    samples, rate = synthesizer.synthesize(batches.popleft())
                    if samples.ndim != 1:
                        raise ValueError("TTS audio must be one-dimensional")
                    if samples.size > protocol.MAX_PAYLOAD_BYTES // 4:
                        raise ValueError("TTS audio exceeds float32 payload limit")
                    send(
                        {"type": "audio", "sample_rate": rate},
                        samples.astype("<f4", copy=False).tobytes(),
                    )
                else:
                    raise ValueError("unexpected TTS worker request")
            except Exception as exc:  # noqa: BLE001 - isolate native provider failures
                send({"type": "error", "error_type": type(exc).__name__})


if __name__ == "__main__":
    _serve(sys.argv[1])
