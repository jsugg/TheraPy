"""A local stand-in for ElevenLabs' realtime Scribe WebSocket.

It speaks the documented wire (session_started, input_audio_chunk with
base64 PCM, committed_transcript, then committed_transcript_with_timestamps
carrying `language_code` only when the session asked for language detection or
timestamps) and records exactly what each connection sent, so a test can check
the audio Scribe heard byte for byte.

It can also behave as the live service was seen to on 2026-12-14: commit on its
own once enough audio is uncommitted, send a segment's two messages in either
order, and answer a commit with almost nothing uncommitted with
commit_throttled before closing 1000.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

Mode = Literal["ok", "refuse", "close", "hang", "error"]

#: 0.3 s of 16 kHz PCM16: a commit of less is throttled.
THROTTLE_BYTES = 9_600


@dataclass
class Heard:
    """One connection: its query, its headers and every chunk it sent."""

    query: dict[str, str]
    api_key: str | None
    chunks: list[bytes] = field(default_factory=list[bytes])
    commits: list[int] = field(default_factory=list[int])
    #: The chunk counts at which the server committed on its own.
    auto_commits: list[int] = field(default_factory=list[int])
    #: The audio of every segment it transcribed, in order.
    segments: list[bytes] = field(default_factory=list[bytes])

    @property
    def audio(self) -> bytes:
        return b"".join(self.chunks)


async def _close(ws: ServerConnection, code: int) -> None:
    closing = asyncio.ensure_future(ws.close(code))
    with suppress(ConnectionClosed):
        async for _ in ws:
            pass
    await closing


@dataclass
class ScribeServer:
    url: str = ""
    mode: Mode = "ok"
    status: int = 401
    error: str = "rate_limited"
    #: The reply for a committed segment, from its audio.
    reply: Callable[[bytes], tuple[str, str]] = lambda _: ("hello there", "eng")
    #: Optional query-aware reply returning (text, language) or (text, language, language_probability).
    reply_with_query: (
        Callable[[bytes, Mapping[str, str]], tuple[str, str] | tuple[str, str, float | None]] | None
    ) = None
    #: Optional language_probability included on committed_transcript_with_timestamps.
    language_probability: float | None = None
    words: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    #: Send a partial_transcript after every chunk, as the real service does while speech arrives.
    partials: bool = False
    partials_sent: int = 0
    #: Commit on its own once this much audio is uncommitted, as Scribe does at ~35 s with manual commits.
    auto_commit_bytes: int | None = None
    #: Send every second segment's timestamped copy before its committed_transcript.
    flip_timestamp_order: bool = False
    #: Answer a commit of under 0.3 s uncommitted audio with commit_throttled and close 1000.
    throttle_empty_commit: bool = False
    #: Send the timestamped copy even when the session asked for neither detection nor timestamps.
    always_timestamps: bool = False
    #: Answer a commit whose audio peaks below this with insufficient_audio_activity.
    quiet_peak: int | None = None
    ping_interval: float | None = 20.0
    ping_timeout: float | None = 20.0
    connections: list[Heard] = field(default_factory=list[Heard])

    def _process_request(self, _: ServerConnection, request: Request) -> Response | None:
        query = {key: values[-1] for key, values in parse_qs(urlsplit(request.path).query).items()}
        self.connections.append(Heard(query, request.headers.get("xi-api-key")))
        if self.mode == "refuse":
            return Response(self.status, HTTPStatus(self.status).phrase, Headers(), b"")
        return None

    async def _commit(self, ws: ServerConnection, heard: Heard, audio: bytes) -> None:
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.int32)
        if self.quiet_peak is not None and (not samples.size or int(np.abs(samples).max()) < self.quiet_peak):
            await ws.send(json.dumps({"message_type": "insufficient_audio_activity", "error": "x"}))
            return
        flipped = self.flip_timestamp_order and len(heard.segments) % 2 == 1
        heard.segments.append(audio)
        if self.reply_with_query is not None:
            answered = self.reply_with_query(audio, heard.query)
            text, language = answered[0], answered[1]
            probability = answered[2] if len(answered) == 3 else self.language_probability
        else:
            text, language = self.reply(audio)
            probability = self.language_probability
        plain: dict[str, object] = {"message_type": "committed_transcript", "text": text}
        timed: dict[str, object] = {
            "message_type": "committed_transcript_with_timestamps",
            "text": text, "language_code": language, "words": self.words,
        }
        if probability is not None:
            timed["language_probability"] = probability
        timestamps = self.always_timestamps or "true" in (
            heard.query.get("include_language_detection"), heard.query.get("include_timestamps"),
        )
        await ws.send(json.dumps({"message_type": "partial_transcript", "text": text[:3]}))
        for message in ([timed, plain] if flipped else [plain, timed]) if timestamps else [plain]:
            await ws.send(json.dumps(message))

    async def _handle(self, ws: ServerConnection) -> None:
        heard = self.connections[-1]
        uncommitted = bytearray()
        await ws.send(json.dumps({"message_type": "session_started", "session_id": "s", "config": {}}))
        async for raw in ws:
            message = json.loads(raw)
            assert message["message_type"] == "input_audio_chunk"
            assert message["sample_rate"] == 16_000
            chunk = base64.b64decode(message["audio_base_64"])
            heard.chunks.append(chunk)
            if self.mode == "close":
                await _close(ws, 1011)
                return
            if self.mode == "error":
                await ws.send(json.dumps({"message_type": self.error, "error": "x"}))
                continue
            uncommitted += chunk
            if self.auto_commit_bytes is not None and len(uncommitted) >= self.auto_commit_bytes:
                heard.auto_commits.append(len(heard.chunks))
                await self._commit(ws, heard, bytes(uncommitted))
                uncommitted.clear()
            if not message["commit"]:
                if self.partials:
                    await ws.send(json.dumps({"message_type": "partial_transcript", "text": "..."}))
                    self.partials_sent += 1
                continue
            heard.commits.append(len(heard.chunks))
            if self.mode == "hang":
                continue
            if self.throttle_empty_commit and len(uncommitted) < THROTTLE_BYTES:
                await ws.send(json.dumps({"message_type": "commit_throttled", "error": "x"}))
                await _close(ws, 1000)
                return
            await self._commit(ws, heard, bytes(uncommitted))
            uncommitted.clear()


@asynccontextmanager
async def scribe_server(
    *, reply: Callable[[bytes], tuple[str, str]] | None = None, **options: Any,
) -> AsyncGenerator[ScribeServer]:
    server = ScribeServer(**options) if reply is None else ScribeServer(reply=reply, **options)
    async with serve(
        server._handle, "127.0.0.1", 0, process_request=server._process_request,  # pyright: ignore[reportPrivateUsage]
        ping_interval=server.ping_interval, ping_timeout=server.ping_timeout,
    ) as running:
        port = next(iter(running.sockets)).getsockname()[1]
        server.url = f"ws://127.0.0.1:{port}/v1/speech-to-text/realtime"
        yield server
