# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
from contextlib import aclosing
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import httpx
import pytest

from tests.suites.unit.test_http_keepalive import (
    _AUDIO,
    _KEY,
    _OK,
    _authorize,
    _elevenlabs_server,
    _speak,
)
from therapy.dialogue import llm_transport as llm
from therapy.extensions import (
    InferenceRouteUnavailable,
    LLMRoute,
    ProviderQuotaOrAuthError,
)
from therapy.integrations.pipecat import pipeline
from therapy.speech import providers, usage_spool
from therapy.voice.workers import __main__ as worker

if TYPE_CHECKING:
    from therapy.voice.workers.service import WorkerService

pytestmark = pytest.mark.unit
_JSON = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"


def _denial(status: int) -> bytes:
    return f"HTTP/1.1 {status} Refused\r\nContent-Length: 0\r\n\r\n".encode()


@pytest.mark.parametrize("source", ["env", "inherited", "x-api-key", "Authorization", "local"])
def test_llm_reuses_only_matching_credentials(source: str) -> None:
    async def run() -> None:
        async with _elevenlabs_server(_JSON, _JSON, _JSON, keep_open=True) as (server, requests):
            endpoint = server._base_url + "/v1/messages"
            try:
                for index, key in enumerate(("key-a", "key-a", "key-b")):
                    route = None
                    headers: dict[str, str] = {}
                    if source in ("env", "inherited"):
                        route = LLMRoute(
                            "anthropic", "model", api_key=key,
                            credential_ref="env" if source == "env" else None,
                        )
                    elif source != "local":
                        headers[source] = f"Bearer {key}" if source == "Authorization" else key
                    if index == 1:
                        async with llm.open_completion_stream(endpoint, {}, headers, route=route) as r:
                            assert await r.aread() == b"{}"
                    else:
                        assert (await llm.post_completion(endpoint, {}, headers, route=route)).content == b"{}"
                assert [n for n, _ in requests] == [1, 1, 1 if source == "local" else 2]
                assert "key-a" not in repr(llm._clients.keys())
                assert "key-b" not in repr(llm._clients.keys())
            finally:
                await llm.close_llm_clients()

    asyncio.run(run())


@pytest.mark.parametrize("status", [401, 403, None], ids=["401", "403", "revoked"])
def test_llm_retirement_drains_active_stream(status: int | None, monkeypatch: pytest.MonkeyPatch) -> None:
    def revoke(*args: object) -> None:
        raise InferenceRouteUnavailable("credential_unavailable")

    def report(*args: object) -> None:
        assert not llm._clients

    monkeypatch.setattr(llm, "report_provider_status", report)

    async def run() -> None:
        route = LLMRoute("anthropic", "model", credential_ref="test", credential_generation="g1")
        replies = [_JSON, _denial(status), _JSON] if status else [_JSON, _JSON]
        async with _elevenlabs_server(*replies, keep_open=True) as (server, requests):
            endpoint = server._base_url + "/v1/messages"
            try:
                async with llm.open_completion_stream(endpoint, {}, {}, route=route) as stream:
                    old, = llm._clients.values()
                    if status:
                        with pytest.raises(ProviderQuotaOrAuthError, match=str(status)):
                            await llm.post_completion(endpoint, {}, {}, route=route)
                    else:
                        with monkeypatch.context() as patch:
                            patch.setattr(llm, "require_credential", revoke)
                            with pytest.raises(InferenceRouteUnavailable):
                                await llm.post_completion(endpoint, {}, {}, route=route)
                    assert not llm._clients
                    assert old.retired
                    assert old.uses == 1
                    assert not old.http.is_closed
                    await llm.post_completion(endpoint, {}, {}, route=route)
                    assert requests[-1][0] == len(replies)
                    assert await stream.aread() == b"{}"
                assert old.uses == 0
                assert old.http.is_closed
            finally:
                await llm.close_llm_clients()

    asyncio.run(run())


@pytest.mark.parametrize("change", ["key", "generation", "ref"])
def test_recreated_providers_reuse_only_matching_sockets(change: str) -> None:
    async def run() -> None:
        writers: dict[int, asyncio.StreamWriter] = {}
        async with _elevenlabs_server(_OK, _OK, _OK, server_writers=writers) as (server, requests):
            for index in range(3):
                provider = providers.ElevenLabsProvider(
                    "other" if index == 2 and change == "key" else _KEY,
                    base_url=server._base_url,
                    credential_ref="other" if index == 2 and change == "ref" else "test",
                    credential_generation=("g2" if index == 2 else "g1") if change == "generation" else "",
                )
                async with aclosing(provider):
                    assert await _speak(provider) == _AUDIO
                    client = provider._client
                assert client is not None
                assert client.is_closed
            assert [n for n, _ in requests] == [1, 1, 2]
            await providers.close_elevenlabs_transports()
            for writer in writers.values():
                await writer.wait_closed()

    asyncio.run(run())


@pytest.mark.parametrize("status", [401, 403, 503, None], ids=["401", "403", "cooldown", "revoked"])
def test_speech_retirement_drains_other_provider(
    status: int | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(providers, "extension_manages_cooldowns", lambda: True)

    async def revoke() -> None:
        raise InferenceRouteUnavailable("credential_unavailable")

    async def run() -> None:
        writers: dict[int, asyncio.StreamWriter] = {}
        partial = _OK.replace(b"Length: 2", b"Length: 4")
        replies = [partial, _denial(status), _OK] if status else [partial, _OK]
        async with _elevenlabs_server(
            *replies, server_writers=writers, keep_open=True,
        ) as (server, requests):
            def new_provider() -> providers.ElevenLabsProvider:
                return providers.ElevenLabsProvider(_KEY, base_url=server._base_url, credential_ref="test")

            active, failing = new_provider(), new_provider()
            async with aclosing(active), aclosing(failing), aclosing(active.synthesize_stream(
                "first", voice="voice", language="en", before_request=_authorize,
            )) as stream:
                assert await anext(stream) == _AUDIO
                if status:
                    with pytest.raises(providers.SpeechProviderError, match=str(status)):
                        await _speak(failing)
                else:
                    with pytest.raises(InferenceRouteUnavailable):
                        await anext(failing.synthesize_stream(
                            "denied", voice="voice", language="en", before_request=revoke,
                        ))
                assert failing.available == (status != 503)
                assert active.available
                assert active._client is not None
                assert failing._client is not None
                assert active._client is not failing._client
                assert active._client._transport is failing._client._transport
                await failing.aclose()
                async with aclosing(new_provider()) as fresh:
                    assert await _speak(fresh) == _AUDIO
                    assert fresh._client is not None
                    assert fresh._client._transport is not active._client._transport
                    assert requests[-1][0] == len(replies)
                writers[1].write(_AUDIO)
                assert [part async for part in stream] == [_AUDIO]
            await writers[1].wait_closed()

    asyncio.run(run())


def test_cooldown_retires_warm_speech_transport() -> None:
    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK) as (server, requests):
            transport = httpx.MockTransport(lambda _: httpx.Response(503))
            async with aclosing(providers.ElevenLabsProvider(
                _KEY, base_url=server._base_url, sync_transport=transport,
            )) as provider:
                assert await _speak(provider) == _AUDIO
                with pytest.raises(providers.SpeechProviderError, match="HTTP 503"):
                    await asyncio.to_thread(provider.synthesize, "test", voice="voice", language="en")
                assert not provider.available
                assert server.available
                assert await _speak(server) == _AUDIO
                assert [n for n, _ in requests] == [1, 2]

    asyncio.run(run())


def test_speech_shutdown_drains_stream_after_wrapper_close() -> None:
    async def run() -> None:
        writers: dict[int, asyncio.StreamWriter] = {}
        partial = _OK.replace(b"Length: 2", b"Length: 4")
        async with _elevenlabs_server(
            partial, _OK, server_writers=writers, keep_open=True,
        ) as (provider, requests):
            async with aclosing(provider.synthesize_stream(
                "first", voice="voice", language="en", before_request=_authorize,
            )) as stream:
                assert await anext(stream) == _AUDIO
                await providers.close_elevenlabs_transports()
                await provider.aclose()
                assert await _speak(provider) == _AUDIO
                assert [n for n, _ in requests] == [1, 2]
                writers[1].write(_AUDIO)
                assert [part async for part in stream] == [_AUDIO]
                await writers[1].wait_closed()

    asyncio.run(run())


def test_speech_lru_rebinds_evicted_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers, "_MAX_SHARED_TRANSPORTS", 2)

    async def run() -> None:
        async with _elevenlabs_server(*[_OK] * 5) as (first, requests):
            async with (
                aclosing(providers.ElevenLabsProvider("second", base_url=first._base_url)) as second,
                aclosing(providers.ElevenLabsProvider("third", base_url=first._base_url)) as third,
            ):
                for provider in (first, second, first, third, second):
                    assert await _speak(provider) == _AUDIO
                assert [n for n, _ in requests] == [1, 2, 1, 3, 4]

    asyncio.run(run())


def test_injected_transport_bypasses_pool() -> None:
    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK) as (server, requests):
            assert await _speak(server) == _AUDIO
            transport = httpx.MockTransport(lambda _: httpx.Response(200, content=b"xx"))
            async with aclosing(providers.ElevenLabsProvider(
                _KEY, base_url=server._base_url, transport=transport,
            )) as custom:
                assert await _speak(custom) == b"xx"
            assert await _speak(server) == _AUDIO
            assert [n for n, _ in requests] == [1, 1]

    asyncio.run(run())


def test_worker_shutdown_closes_both_pools(monkeypatch: pytest.MonkeyPatch) -> None:
    close_llm, close_tts = AsyncMock(), AsyncMock()
    monkeypatch.setattr(llm, "close_llm_clients", close_llm)
    monkeypatch.setattr(providers, "close_elevenlabs_transports", close_tts, raising=False)
    monkeypatch.setattr(usage_spool, "start_tts_usage_spool_replay", lambda: None)
    monkeypatch.setattr(pipeline, "drain_tts_usage_reports", AsyncMock())
    monkeypatch.delenv("THERAPY_E2E_WORKER_STALL_FAULT", raising=False)
    service = cast("WorkerService", SimpleNamespace(run=AsyncMock()))
    asyncio.run(worker._serve_until_terminated(service, 1))
    close_llm.assert_awaited_once()
    close_tts.assert_awaited_once()
