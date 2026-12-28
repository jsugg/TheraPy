# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import json
import logging
import socket
import struct
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, cast

import httpx
import pytest

from therapy.dialogue import llm_transport
from therapy.extensions import LLMRoute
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
    server_writers: dict[int, asyncio.StreamWriter] | None = None,
    keep_open: bool = False,
) -> AsyncGenerator[tuple[providers.ElevenLabsProvider, list[tuple[int, bytes]]]]:
    requests: list[tuple[int, bytes]] = []
    connections = 0
    handlers: set[asyncio.Task[None]] = set()

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        connection = connections
        if server_writers is not None:
            server_writers[connection] = writer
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
                if reply != _OK and not keep_open:
                    return
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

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
            await providers.close_elevenlabs_transports()
            async with asyncio.timeout(5):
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


async def _close_peer_before_write(
    writer: asyncio.StreamWriter, *, rst: bool = False,
) -> None:
    if rst:
        raw_socket = writer.get_extra_info("socket")
        raw_socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        writer.transport.abort()
    else:
        writer.close()
        await writer.wait_closed()
    # Let the kernel deliver the loopback FIN/RST before the write runs.
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.parametrize("explicit", [True, False], ids=["explicit", "context"])
@pytest.mark.parametrize("rst", [False, True], ids=["fin", "rst"])
def test_elevenlabs_retries_checkout_to_write_disconnect_on_new_socket(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    explicit: bool,
    rst: bool,
) -> None:
    """Real checkout-to-write disconnect: peer closes after pool checkout, before write."""
    caplog.set_level(logging.INFO)
    writers: dict[int, asyncio.StreamWriter] = {}
    authorized: list[int] = []
    disconnected = False
    original_trace = providers._ElevenLabsAttempt.trace
    real_sleep = asyncio.sleep

    async def trace_with_mid_checkout_close(
        self: providers._ElevenLabsAttempt, event: str, info: dict[str, object],
    ) -> None:
        nonlocal disconnected
        await original_trace(self, event, info)
        if (
            event == "http11.send_request_headers.started"
            and self.reused
            and not disconnected
        ):
            disconnected = True
            await _close_peer_before_write(writers[1], rst=rst)

    async def authorize() -> None:
        authorized.append(len(authorized) + 1)

    async def no_backoff_sleep(seconds: float) -> None:
        if seconds > 0:
            pytest.fail(f"A pre-write stale-socket retry slept for {seconds}s")
        await real_sleep(0)

    monkeypatch.setattr(providers._ElevenLabsAttempt, "trace", trace_with_mid_checkout_close)
    monkeypatch.setattr(asyncio, "sleep", no_backoff_sleep)

    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK, server_writers=writers) as (provider, requests):
            assert await _speak(provider) == _AUDIO
            with providers.elevenlabs_before_request(None if explicit else authorize):
                assert b"".join([
                    chunk async for chunk in provider.synthesize_stream(
                        _TEXT, voice=_VOICE, language="en",
                        before_request=authorize if explicit else None,
                    )
                ]) == _AUDIO
            assert disconnected
            assert [connection for connection, _ in requests] == [1, 2]
            assert authorized == [1, 2]
            assert provider._resting_until == 0.0

    asyncio.run(run())
    assert [event["outcome"] for event in _events(caplog, "tts.stale_reused_reset")] == [
        "retry",
    ]


@pytest.mark.parametrize(
    "mode", ["stream", "post", "ollama_post", "ollama_stream_fallback"],
)
@pytest.mark.parametrize("rst", [False, True], ids=["fin", "rst"])
def test_llm_transport_retries_checkout_to_write_disconnect_without_backoff(
    monkeypatch: pytest.MonkeyPatch, mode: str, rst: bool,
) -> None:
    """Real checkout-to-write FIN/RST on pooled LLM transport retries with 0 ms sleep."""
    llm_ok = (
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )
    reject_body = b'{"error":{"message":"unsupported reasoning_effort"}}'
    llm_reject = (
        b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(reject_body)}\r\n\r\n".encode()
        + reject_body
    )
    requests: list[tuple[int, bytes]] = []
    writers: dict[int, asyncio.StreamWriter] = {}
    handlers: set[asyncio.Task[None]] = set()
    connections = 0
    disconnected = False
    before_sends = 0
    original_trace = llm_transport._LLMAttempt.trace
    real_sleep = asyncio.sleep

    async def trace_with_mid_checkout_close(
        self: llm_transport._LLMAttempt, event: str, info: dict[str, object],
    ) -> None:
        nonlocal disconnected
        await original_trace(self, event, info)
        if (
            event == "http11.send_request_headers.started"
            and self.reused
            and not disconnected
        ):
            disconnected = True
            await _close_peer_before_write(writers[1], rst=rst)

    async def no_backoff_sleep(seconds: float) -> None:
        if seconds > 0:
            pytest.fail(f"A pre-write LLM stale-socket retry slept for {seconds}s")
        await real_sleep(0)

    def authorize(*_args: object) -> None:
        nonlocal before_sends
        before_sends += 1

    def allow(*_args: object) -> None:
        return None

    monkeypatch.setattr(llm_transport._LLMAttempt, "trace", trace_with_mid_checkout_close)
    monkeypatch.setattr(asyncio, "sleep", no_backoff_sleep)
    monkeypatch.setattr(llm_transport, "require_credential", authorize)
    monkeypatch.setattr(llm_transport, "require_route_current", allow)

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        conn = connections
        writers[conn] = writer
        try:
            while header := await reader.readline():
                assert header.startswith(b"POST ")
                headers = await reader.readuntil(b"\r\n\r\n")
                length = next(
                    int(line.split(b":", 1)[1])
                    for line in headers.splitlines()
                    if line.lower().startswith(b"content-length:")
                )
                body = await reader.readexactly(length)
                requests.append((conn, body))
                if mode in ("ollama_post", "ollama_stream_fallback") and b"reasoning_effort" in body:
                    writer.write(llm_reject)
                else:
                    writer.write(llm_ok)
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def run() -> None:
        await llm_transport.close_llm_clients()
        async with await asyncio.start_server(
            lambda r, w: handlers.add(asyncio.create_task(serve(r, w))), "127.0.0.1", 0,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            endpoint = f"http://127.0.0.1:{port}/v1/messages"
            route = LLMRoute(
                provider="anthropic", model="claude-opus-5-5",
                credential_ref="ref-test", credential_generation="gen-1",
            )
            try:
                if mode == "stream":
                    for _ in range(2):
                        async with llm_transport.open_completion_stream(
                            endpoint, {"messages": []}, {}, route=route,
                        ) as resp:
                            assert await resp.aread() == b"{}"
                elif mode == "post":
                    for _ in range(2):
                        resp = await llm_transport.post_completion(
                            endpoint, {"messages": []}, {}, route=route,
                        )
                        assert resp.content == b"{}"
                elif mode == "ollama_post":
                    resp = await llm_transport.post_completion(
                        endpoint, {"messages": [], "reasoning_effort": "none"}, {},
                        route=route, ollama_compat=True,
                    )
                    assert resp.content == b"{}"
                else:
                    async with llm_transport.open_completion_stream(
                        endpoint, {"messages": [], "reasoning_effort": "none"}, {},
                        route=route, ollama_compat=True,
                    ) as resp:
                        assert await resp.aread() == b"{}"
                assert disconnected
                assert [c for c, _ in requests] == [1, 2]
                assert before_sends == 3
            finally:
                await llm_transport.close_llm_clients()
                await asyncio.gather(*handlers)

    asyncio.run(run())


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "post"])
def test_llm_transport_does_not_replay_post_write_disconnect(
    monkeypatch: pytest.MonkeyPatch, streaming: bool,
) -> None:
    """After a POST write reaches the peer, a zero-byte disconnect must NOT replay."""
    llm_ok = (
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )
    requests: list[tuple[int, bytes]] = []
    handlers: set[asyncio.Task[None]] = set()
    connections = 0

    def allow(*_args: object) -> None:
        return None

    monkeypatch.setattr(llm_transport, "require_credential", allow)
    monkeypatch.setattr(llm_transport, "require_route_current", allow)

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        conn = connections
        try:
            while await reader.readline():
                headers = await reader.readuntil(b"\r\n\r\n")
                length = next(
                    int(line.split(b":", 1)[1])
                    for line in headers.splitlines()
                    if line.lower().startswith(b"content-length:")
                )
                requests.append((conn, await reader.readexactly(length)))
                if len(requests) == 1:
                    writer.write(llm_ok)
                    await writer.drain()
                else:
                    return  # Drop after receiving POST body
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def run() -> None:
        await llm_transport.close_llm_clients()
        async with await asyncio.start_server(
            lambda r, w: handlers.add(asyncio.create_task(serve(r, w))), "127.0.0.1", 0,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            endpoint = f"http://127.0.0.1:{port}/v1/messages"
            route = LLMRoute(
                provider="anthropic", model="claude-opus-5-5",
                credential_ref="ref-test", credential_generation="gen-2",
            )
            try:
                if streaming:
                    async with llm_transport.open_completion_stream(
                        endpoint, {"messages": []}, {}, route=route,
                    ) as resp:
                        assert await resp.aread() == b"{}"
                    with pytest.raises(httpx.RemoteProtocolError):
                        async with llm_transport.open_completion_stream(
                            endpoint, {"messages": []}, {}, route=route,
                        ):
                            pass
                else:
                    resp = await llm_transport.post_completion(
                        endpoint, {"messages": []}, {}, route=route,
                    )
                    assert resp.content == b"{}"
                    with pytest.raises(httpx.RemoteProtocolError):
                        await llm_transport.post_completion(
                            endpoint, {"messages": []}, {}, route=route,
                        )
                assert [c for c, _ in requests] == [1, 1]
            finally:
                await llm_transport.close_llm_clients()
                await asyncio.gather(*handlers)

    asyncio.run(run())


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
