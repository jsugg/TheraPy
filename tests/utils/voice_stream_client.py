"""A real voice-stream-v2 WebSocket client and a uvicorn server for ingest tests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import threading
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import uvicorn
from websockets.asyncio.client import ClientConnection, connect

from therapy.voice.stream_ingest import WS_MAX_SIZE
from therapy.voice.stream_wire import (
    CAPABILITY,
    EMPTY_SHA256,
    MAX_FRAME_SAMPLES,
    BinaryFrame,
    JsonValue,
    Message,
    encode_binary,
    encode_text,
)

CAPTURE: Message = {
    "kind": "worklet",
    "settings": {
        "echoCancellation": True,
        "noiseSuppression": True,
        "autoGainControl": None,
        "sampleRate": 48000,
        "channelCount": 1,
    },
    "browser": {"family": "chrome-android", "version": "131.0.6778.135"},
    "resampler": {"id": "capture-v61-sinc16", "version": "1"},
    "build": "therapy-shell-test",
}


def speech(samples: int, seed: int = 1) -> bytes:
    """Distinct, non-repeating PCM16LE so a dropped, repeated or moved block shows."""
    out = bytearray()
    value = seed
    for _ in range(samples):
        value = (value * 1103515245 + 12345) & 0x7FFFFFFF
        out += ((value >> 8) % 20001 - 10000).to_bytes(2, "little", signed=True)
    return bytes(out)


def frames(pcm: bytes, first_sample: int = 0) -> list[tuple[int, bytes]]:
    step = 2 * MAX_FRAME_SAMPLES
    return [(first_sample + i // 2, pcm[i : i + step]) for i in range(0, len(pcm), step)]


def sha256(pcm: bytes) -> str:
    return hashlib.sha256(pcm).hexdigest() if pcm else EMPTY_SHA256


@dataclass
class Client:
    ws: ClientConnection
    seen: list[Message] = field(default_factory=lambda: [])
    arrivals: list[float] = field(default_factory=lambda: [])
    _cursor: int = 0

    @classmethod
    async def open(cls, url: str, **kwargs: Any) -> Client:
        ws = await connect(url, max_size=None, **kwargs)
        client = cls(ws)
        await client.send({"type": "hello", "version": 1, "capabilities": [CAPABILITY]})
        hello = await client.expect("hello")
        assert CAPABILITY in cast(list[str], hello["capabilities"])
        return client

    async def send(self, message: Mapping[str, JsonValue]) -> None:
        await self.ws.send(encode_text(message))

    async def frame(self, slot: int, first_sample: int, pcm: bytes) -> None:
        await self.ws.send(encode_binary(BinaryFrame(slot, first_sample, pcm)))

    async def begin(
        self, turn_id: str, session_id: str, slot: int = 0, live: bool = True, **meta: JsonValue
    ) -> Message:
        await self.send(
            {
                "type": "turn_begin",
                "turn_id": turn_id,
                "session_id": session_id,
                "slot": slot,
                "rate": 16000,
                "live": live,
                "capture": CAPTURE,
                **meta,
            }
        )
        return await self.expect("turn_progress", turn_id)

    async def end(self, turn_id: str, first_sample: int, end_sample: int, digest: str) -> Message:
        await self.send(
            {
                "type": "turn_end",
                "turn_id": turn_id,
                "first_sample": first_sample,
                "end_sample": end_sample,
                "sha256": digest,
            }
        )
        return await self.expect("audio_turn_ack", turn_id)

    async def expect(
        self, kind: str, turn_id: str | None = None, timeout: float = 5.0, **fields: JsonValue
    ) -> Message:
        """The next unread message of this type (and turn and fields) at or after the cursor."""
        deadline = time.monotonic() + timeout
        while True:
            for index in range(self._cursor, len(self.seen)):
                message = self.seen[index]
                if (
                    message.get("type") == kind
                    and (turn_id is None or message.get("turn_id") == turn_id)
                    and all(message.get(k) == v for k, v in fields.items())
                ):
                    self._cursor = index + 1
                    return message
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"no {kind} {turn_id} {fields}; seen {self.seen[self._cursor:]}")
            raw = await asyncio.wait_for(self.ws.recv(), remaining)
            self.seen.append(cast(Message, json.loads(raw)))
            self.arrivals.append(time.monotonic())

    async def drain(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                raw = await asyncio.wait_for(self.ws.recv(), remaining)
            except TimeoutError:
                return
            self.seen.append(cast(Message, json.loads(raw)))
            self.arrivals.append(time.monotonic())

    def kill(self) -> None:
        """Drop the TCP connection with no close handshake, as a lost network does."""
        transport = self.ws.transport
        transport.abort()


@dataclass
class RunningServer:
    url: str
    loop: asyncio.AbstractEventLoop


@contextmanager
def serve(app: Any, *, certfile: str | None = None, keyfile: str | None = None) -> Generator[RunningServer]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = cast(tuple[str, int], sock.getsockname())[1]
    config = uvicorn.Config(
        app, lifespan="off", log_level="warning", ws_max_size=WS_MAX_SIZE,
        ssl_certfile=certfile, ssl_keyfile=keyfile,
    )
    server = uvicorn.Server(config)
    loops: list[asyncio.AbstractEventLoop] = []

    def run() -> None:
        loop = asyncio.new_event_loop()
        loops.append(loop)
        loop.run_until_complete(server.serve(sockets=[sock]))
        loop.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.01)
    try:
        yield RunningServer(f"{'wss' if certfile else 'ws'}://127.0.0.1:{port}/api/voice/stream", loops[0])
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
