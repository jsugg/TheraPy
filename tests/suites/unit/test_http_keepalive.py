# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import json
import logging
import socket
import struct
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, cast

import httpcore
import httpx
import pytest

from therapy.dialogue import llm_transport
from therapy.integrations.pipecat import pipeline
from therapy.observability.logging import BroadJsonFormatter
from therapy.speech import providers

_AUDIO = b"\x10\x00"
_OK = (
    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n"
    b"character-cost: 3\r\nrequest-id: test-receipt\r\n\r\n" + _AUDIO
)
_VOICE = "test-voice"
_KEY = "test-key"
_TEXT = "Hello."


def _assert_keepalive(client: httpx.AsyncClient | httpx.Client) -> None:
    pool = cast(Any, client._transport)._pool
    assert pool._keepalive_expiry == 60.0
    assert pool._max_connections == 100
    assert pool._max_keepalive_connections == 20
    assert not pool._http2


def test_route_bound_http_client_keepalive() -> None:
    async def run() -> None:
        async with llm_transport._new_client() as client:
            _assert_keepalive(client)

    asyncio.run(run())


def test_pipecat_anthropic_client_keepalive(monkeypatch: pytest.MonkeyPatch) -> None:
    def llm_key(_provider: str) -> str:
        return _KEY

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setattr(pipeline, "llm_key", llm_key)

    async def run() -> None:
        service = pipeline.make_llm_service()
        try:
            _assert_keepalive(cast(Any, service)._client._client)
        finally:
            await service.cleanup()

    asyncio.run(run())


def test_elevenlabs_sync_client_keepalive(monkeypatch: pytest.MonkeyPatch) -> None:
    def authorize(*_args: object) -> None:
        pass

    def respond(client: httpx.Client, request: httpx.Request) -> httpx.Response:
        _assert_keepalive(client)
        return httpx.Response(200, content=_AUDIO, request=request)

    monkeypatch.setattr(providers, "require_credential", authorize)
    monkeypatch.setattr(httpx.Client, "_send_single_request", respond)
    provider = providers.ElevenLabsProvider(_KEY)
    assert provider.synthesize(_TEXT, voice=_VOICE, language="en") == _AUDIO


@asynccontextmanager
async def _elevenlabs_server(
    *replies: bytes | None,
) -> AsyncGenerator[tuple[providers.ElevenLabsProvider, list[tuple[int, bytes]]]]:
    requests: list[tuple[int, bytes]] = []
    connections = 0
    handlers: set[asyncio.Task[None]] = set()

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        connection = connections
        try:
            while header := await reader.readline():
                assert header.startswith(b"POST ")
                headers = await reader.readuntil(b"\r\n\r\n")
                length = next(
                    int(line.split(b":", 1)[1])
                    for line in headers.splitlines()
                    if line.lower().startswith(b"content-length:")
                )
                requests.append((connection, await reader.readexactly(length)))
                reply = replies[len(requests) - 1]
                if reply is None:
                    raw_socket = writer.get_extra_info("socket")
                    raw_socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    writer.transport.abort()
                    return
                writer.write(reply)
                await writer.drain()
                if reply != _OK:
                    return
        finally:
            writer.close()
            await writer.wait_closed()

    def connected(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        handlers.add(asyncio.create_task(serve(reader, writer)))

    async with await asyncio.start_server(connected, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        provider = providers.ElevenLabsProvider(_KEY, base_url=f"http://127.0.0.1:{port}")
        try:
            async with asyncio.timeout(5):
                yield provider, requests
        finally:
            await provider.aclose()
            await asyncio.gather(*handlers)


async def _authorize() -> None:
    pass


async def _speak(provider: providers.ElevenLabsProvider) -> bytes:
    return b"".join([
        chunk async for chunk in provider.synthesize_stream(
            _TEXT, voice=_VOICE, language="en", before_request=_authorize,
        )
    ])


def _events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, object]]:
    formatter = BroadJsonFormatter(service_name="test", service_version="test", environment="test")
    return [
        json.loads(formatter.format(record))
        for record in caplog.records
        if getattr(record, "event_name", None) == name
    ]


def test_elevenlabs_async_client_keepalive_and_connection_telemetry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK) as (provider, requests):
            assert await _speak(provider) == _AUDIO
            assert provider._client is not None
            _assert_keepalive(provider._client)
            assert await _speak(provider) == _AUDIO
            assert [connection for connection, _ in requests] == [1, 1]

    asyncio.run(run())
    assert [event["outcome"] for event in _events(caplog, "tts.http_connection")] == [
        "fresh", "reused",
    ]


@pytest.mark.parametrize("explicit", [True, False], ids=["explicit", "context"])
def test_elevenlabs_retries_pre_send_failure_on_new_socket(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, explicit: bool,
) -> None:
    caplog.set_level(logging.INFO)
    send = httpcore.AsyncHTTP11Connection.handle_async_request
    attempts = 0
    authorized: list[int] = []

    async def fail_before_send(
        connection: httpcore.AsyncHTTP11Connection, request: httpcore.Request,
    ) -> httpcore.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            extensions = cast(
                dict[str, Callable[[str, dict[str, object]], Awaitable[None]]],
                cast(Any, request).extensions,
            )
            trace = extensions.get("trace")
            if trace is not None:
                await trace("http11.response_closed.started", {})
            raise httpcore.ReadError("stale before send")
        return await send(connection, request)

    async def authorize() -> None:
        authorized.append(attempts)

    async def unexpected_sleep(_seconds: float) -> None:
        pytest.fail("A pre-send socket retry slept")

    monkeypatch.setattr(httpcore.AsyncHTTP11Connection, "handle_async_request", fail_before_send)
    monkeypatch.setattr(asyncio, "sleep", unexpected_sleep)

    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK) as (provider, requests):
            assert await _speak(provider) == _AUDIO
            with providers.elevenlabs_before_request(None if explicit else authorize):
                assert b"".join([
                    chunk async for chunk in provider.synthesize_stream(
                        _TEXT, voice=_VOICE, language="en",
                        before_request=authorize if explicit else None,
                    )
                ]) == _AUDIO
            assert [connection for connection, _ in requests] == [1, 2]
            assert attempts == 3
            assert authorized == [1, 2]
            assert provider._resting_until == 0.0

    asyncio.run(run())
    assert [event["outcome"] for event in _events(caplog, "tts.stale_reused_reset")] == [
        "retry",
    ]


@pytest.mark.parametrize(
    ("reply", "reason"), [(b"", "RemoteProtocolError"), (None, "ReadError")],
    ids=["eof", "reset"],
)
def test_elevenlabs_does_not_replay_or_rest_on_reused_socket_without_response_bytes(
    caplog: pytest.LogCaptureFixture, reply: bytes | None, reason: str,
) -> None:
    caplog.set_level(logging.INFO)

    async def run() -> None:
        async with _elevenlabs_server(_OK, reply, _OK) as (provider, requests):
            assert await _speak(provider) == _AUDIO
            with pytest.raises(providers.SpeechProviderError, match=reason):
                await _speak(provider)
            assert [connection for connection, _ in requests] == [1, 1]
            assert provider._resting_until == 0.0
            assert provider.available
            assert await _speak(provider) == _AUDIO
            assert [connection for connection, _ in requests] == [1, 1, 2]

    asyncio.run(run())
    assert [event["outcome"] for event in _events(caplog, "tts.stale_reused_reset")] == [
        "cooldown_exempt",
    ]
    assert _KEY not in caplog.text
    assert _TEXT not in caplog.text


@pytest.mark.parametrize(
    ("warm", "reply", "reason"),
    [
        (False, b"", "RemoteProtocolError"),
        (True, b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\n\r\n", "HTTP 503"),
        (True, b"HTTP/1.1 200 OK\r\nContent-Len", "RemoteProtocolError"),
    ],
    ids=["fresh-disconnect", "reused-503", "reused-partial-headers"],
)
def test_elevenlabs_still_rests_after_other_failures(
    warm: bool, reply: bytes, reason: str,
) -> None:
    async def run() -> None:
        replies = (_OK, reply) if warm else (reply,)
        async with _elevenlabs_server(*replies) as (provider, requests):
            if warm:
                assert await _speak(provider) == _AUDIO
            with pytest.raises(providers.SpeechProviderError, match=reason):
                await _speak(provider)
            assert len(requests) == len(replies)
            assert not provider.available
            assert 59 < provider._resting_until - providers.time.monotonic() <= 60

    asyncio.run(run())


def test_elevenlabs_partial_audio_preserves_receipt_without_replay() -> None:
    async def run() -> None:
        partial_reply = _OK.replace(b"Content-Length: 2", b"Content-Length: 4")
        async with _elevenlabs_server(_OK, partial_reply, _OK) as (provider, requests):
            assert await _speak(provider) == _AUDIO
            receipts: list[tuple[int, float | None, str | None]] = []
            audio: list[bytes] = []

            def record(characters: int, cost: float | None, request_id: str | None) -> None:
                receipts.append((characters, cost, request_id))

            async def collect_audio() -> None:
                async for chunk in provider.synthesize_stream(
                    _TEXT, voice=_VOICE, language="en", before_request=_authorize, on_usage=record,
                ):
                    audio.append(chunk)

            with pytest.raises(providers.SpeechProviderError, match="RemoteProtocolError"):
                await collect_audio()

            assert [connection for connection, _ in requests] == [1, 1]
            assert audio == [_AUDIO]
            assert receipts == [(len(_TEXT), 3.0, "test-receipt")]
            assert not provider.available

    asyncio.run(run())
