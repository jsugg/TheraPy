"""The ingest connection against a scripted socket: a stuck peer, a blocking lock check."""

from __future__ import annotations

import asyncio
import threading
from uuid import uuid4

from therapy.voice import stream_ingest
from therapy.voice.stream_wire import Message, encode_text

HELLO = encode_text({"type": "hello", "version": 1, "capabilities": ["voice_stream_v2"]})
CAPTURE: Message = {
    "kind": "worklet",
    "settings": {"echoCancellation": True, "noiseSuppression": True, "autoGainControl": None,
                 "sampleRate": 48000, "channelCount": 1},
    "browser": {"family": "chrome-android", "version": "131"},
    "resampler": {"id": "capture-v61-sinc16", "version": "1"},
    "build": "test",
}


class _Socket:
    def __init__(self, frames: list[str], *, stuck: bool = False) -> None:
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
        for frame in frames:
            self.incoming.put_nowait(frame)
        self.stuck = stuck
        self.sent: list[str] = []
        self.closed: int | None = None

    async def receive(self) -> str | bytes | None:
        return await self.incoming.get()

    async def send_text(self, text: str) -> None:
        if self.stuck:
            await asyncio.Event().wait()
        self.sent.append(text)

    async def close(self, code: int) -> None:
        self.closed = code
        self.incoming.put_nowait(None)


class _Acceptor:
    async def accept(self, session_id: str, turn_id: str, pcm: bytes, record: Message) -> Message:
        return stream_ingest.durable_ack(turn_id, session_id)

    async def stored(self, turn_id: str) -> stream_ingest.StoredTurn | None:
        return None


def test_a_peer_that_stops_reading_is_closed_after_the_send_timeout() -> None:
    async def scenario() -> _Socket:
        hub = stream_ingest.IngestHub(_Acceptor(), send_timeout=0.2)
        socket = _Socket([HELLO], stuck=True)
        await asyncio.wait_for(hub.serve(socket), 3.0)
        return socket

    socket = asyncio.run(scenario())
    assert socket.closed == 1011


def test_the_lock_check_runs_off_the_event_loop() -> None:
    loop_thread: list[int] = []
    checked_on: list[int] = []

    def admits() -> bool:
        checked_on.append(threading.get_ident())
        return True

    begin = encode_text({
        "type": "turn_begin", "turn_id": "t-admits", "session_id": uuid4().hex, "slot": 0,
        "rate": 16000, "live": True, "capture": CAPTURE,
    })

    async def scenario() -> None:
        loop_thread.append(threading.get_ident())
        hub = stream_ingest.IngestHub(_Acceptor())
        socket = _Socket([HELLO, begin])
        serving = asyncio.ensure_future(hub.serve(socket, admits=admits))
        while not any('"turn_progress"' in sent for sent in socket.sent):
            await asyncio.sleep(0.01)
        await socket.close(1000)
        await serving

    asyncio.run(scenario())
    assert checked_on
    assert loop_thread[0] not in checked_on
