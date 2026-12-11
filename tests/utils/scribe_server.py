"""A local stand-in for ElevenLabs' realtime Scribe WebSocket.

It speaks the documented wire (session_started, input_audio_chunk with
base64 PCM, committed_transcript, then committed_transcript_with_timestamps
carrying `language_code` only when the session asked for language detection or
timestamps) and records exactly what each connection sent, so a test can check
the audio Scribe heard byte for byte.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

Mode = Literal["ok", "refuse", "close", "hang", "error"]


@dataclass
class Heard:
    """One connection: its query, its headers and every chunk it sent."""

    query: dict[str, str]
    api_key: str | None
    chunks: list[bytes] = field(default_factory=list[bytes])
    commits: list[int] = field(default_factory=list[int])

    @property
    def audio(self) -> bytes:
        return b"".join(self.chunks)


@dataclass
class ScribeServer:
    url: str = ""
    mode: Mode = "ok"
    status: int = 401
    error: str = "rate_limited"
    #: The reply for a committed recording, from the audio it heard.
    reply: Callable[[bytes], tuple[str, str]] = lambda _: ("hello there", "eng")
    words: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    #: Send a partial_transcript after every chunk, as the real service does while speech arrives.
    partials: bool = False
    partials_sent: int = 0
    ping_interval: float | None = 20.0
    ping_timeout: float | None = 20.0
    connections: list[Heard] = field(default_factory=list[Heard])

    def _process_request(self, _: ServerConnection, request: Request) -> Response | None:
        query = {key: values[-1] for key, values in parse_qs(urlsplit(request.path).query).items()}
        self.connections.append(Heard(query, request.headers.get("xi-api-key")))
        if self.mode == "refuse":
            return Response(self.status, HTTPStatus(self.status).phrase, Headers(), b"")
        return None

    async def _handle(self, ws: ServerConnection) -> None:
        heard = self.connections[-1]
        await ws.send(json.dumps({"message_type": "session_started", "session_id": "s", "config": {}}))
        async for raw in ws:
            message = json.loads(raw)
            assert message["message_type"] == "input_audio_chunk"
            assert message["sample_rate"] == 16_000
            heard.chunks.append(base64.b64decode(message["audio_base_64"]))
            if self.mode == "close":
                closing = asyncio.ensure_future(ws.close(1011))
                with suppress(ConnectionClosed):
                    async for _ in ws:
                        pass
                await closing
                return
            if self.mode == "error":
                await ws.send(json.dumps({"message_type": self.error, "error": "x"}))
                continue
            if not message["commit"]:
                if self.partials:
                    await ws.send(json.dumps({"message_type": "partial_transcript", "text": "..."}))
                    self.partials_sent += 1
                continue
            heard.commits.append(len(heard.chunks))
            if self.mode == "hang":
                continue
            text, language = self.reply(heard.audio)
            await ws.send(json.dumps({"message_type": "partial_transcript", "text": text[:3]}))
            await ws.send(json.dumps({"message_type": "committed_transcript", "text": text}))
            if "true" not in (heard.query.get("include_language_detection"), heard.query.get("include_timestamps")):
                continue
            await ws.send(json.dumps({
                "message_type": "committed_transcript_with_timestamps",
                "text": text, "language_code": language, "words": self.words,
            }))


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
