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


@pytest.mark.parametrize("streaming", [False, True], ids=["post", "stream"])
def test_llm_pool_never_replays_set_cookie_across_accounts(
    monkeypatch: pytest.MonkeyPatch, streaming: bool,
) -> None:
    """Shared LLM clients discard Set-Cookie so one account's upstream session never leaks."""
    def allow(*_args: object) -> None:
        return None

    monkeypatch.setattr(llm, "require_credential", allow)
    monkeypatch.setattr(llm, "require_route_current", allow)
    seen_headers: list[bytes] = []
    seen_conns: list[int] = []
    handlers: set[asyncio.Task[None]] = set()
    connections = 0
    reply = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Set-Cookie: upstream_session=acct-a-secret; Path=/\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        conn = connections
        try:
            while await reader.readline():
                headers = await reader.readuntil(b"\r\n\r\n")
                seen_headers.append(headers.lower())
                length = next(
                    int(line.split(b":", 1)[1])
                    for line in headers.splitlines()
                    if line.lower().startswith(b"content-length:")
                )
                await reader.readexactly(length)
                seen_conns.append(conn)
                writer.write(reply)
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
        await llm.close_llm_clients()
        async with await asyncio.start_server(
            lambda r, w: handlers.add(asyncio.create_task(serve(r, w))), "127.0.0.1", 0,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            endpoint = f"http://127.0.0.1:{port}/v1/messages"
            req_headers = {"x-api-key": "shared-env-key"}
            try:
                for _ in range(2):
                    if streaming:
                        async with llm.open_completion_stream(
                            endpoint, {"messages": []}, req_headers, route=None,
                        ) as resp:
                            assert await resp.aread() == b"{}"
                    else:
                        resp = await llm.post_completion(
                            endpoint, {"messages": []}, req_headers, route=None,
                        )
                        assert resp.content == b"{}"
            finally:
                await llm.close_llm_clients()
                await asyncio.gather(*handlers)

    asyncio.run(run())
    assert seen_conns == [1, 1]
    assert len(seen_headers) == 2
    assert b"cookie:" not in seen_headers[1]
    assert b"acct-a-secret" not in seen_headers[1]


def test_speech_rebind_does_not_close_client_held_by_suspended_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rebinding a provider's retired transport never closes a wrapper held by an in-flight stream."""
    import threading

    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def slow_first_credential(*_args: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(5.0)

    monkeypatch.setattr(providers, "require_credential", slow_first_credential)

    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK) as (provider, requests):
            # Stream 1 acquires the initial wrapper and parks inside default require_credential.
            task1 = asyncio.create_task(_speak_default(provider))
            assert await asyncio.to_thread(entered.wait, 5.0)
            # Another caller retires the shared transport while stream 1 is still parked.
            await providers.close_elevenlabs_transports()
            # Stream 2 on the same provider rebinds to a fresh shared transport and wrapper.
            assert await _speak_default(provider) == _AUDIO
            # Stream 1 now resumes and must NOT fail with RuntimeError("client has been closed").
            release.set()
            assert await task1 == _AUDIO
            assert len(requests) == 2

    async def _speak_default(p: providers.ElevenLabsProvider) -> bytes:
        return b"".join([
            chunk async for chunk in p.synthesize_stream("hi", voice="voice", language="en")
        ])

    asyncio.run(run())


def test_sync_speech_failure_on_fresh_provider_retires_pool_warmed_by_another() -> None:
    """A fresh sync-only provider hitting 401/403/503 retires a pool warmed by another instance."""
    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK) as (warm, requests):
            assert await _speak(warm) == _AUDIO
            fresh_sync = providers.ElevenLabsProvider(
                _KEY,
                base_url=warm._base_url,
                sync_transport=httpx.MockTransport(lambda _: httpx.Response(401)),
            )
            assert fresh_sync._slot is None
            with pytest.raises(providers.SpeechProviderError, match="HTTP 401"):
                await asyncio.to_thread(fresh_sync.synthesize, "test", voice="voice", language="en")
            # Yield briefly so run_coroutine_threadsafe retirement settles on this loop.
            await asyncio.sleep(0.02)
            assert await _speak(warm) == _AUDIO
            assert [n for n, _ in requests] == [1, 2]

    asyncio.run(run())


def test_midstream_speech_revocation_retires_shared_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream revocation inside the pipeline retires the shared speech transport before exit."""
    from typing import Any

    from therapy import inference_routing
    from therapy.extensions import InferenceRouteUnavailable, TTSRoute

    checks = 0

    def allow(*_args: object, **_kwargs: object) -> None:
        return None

    def check_route(*_args: object, **_kwargs: object) -> None:
        nonlocal checks
        checks += 1
        if checks >= 2:
            raise InferenceRouteUnavailable("route_revoked")

    def no_alternate(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(inference_routing, "require_credential", allow)
    monkeypatch.setattr(inference_routing, "require_speech_admission", allow)
    monkeypatch.setattr(inference_routing, "require_route_current", check_route)
    monkeypatch.setattr(inference_routing, "alternate_tts_route", no_alternate)

    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK, _OK) as (provider, requests):
            assert await _speak(provider) == _AUDIO
            route = TTSRoute("elevenlabs", _KEY, model=provider.model, route_stamp="stamp-1")
            def not_aborted(_cid: str, _abort: object) -> bool:
                return False

            fake_service: Any = SimpleNamespace(
                _speech_account="acct-1",
                _persona=None,
                _speech_context_is_aborted=not_aborted,
            )

            async def drain() -> None:
                async with aclosing(
                    pipeline._SharedVoiceKokoroTTSService._elevenlabs_chunk(
                        fake_service, provider, route,
                        text="second", language="en", speed=1.0,
                        previous_text=None, next_text=None,
                        context_id="ctx-1", abort=asyncio.Event(),
                    )
                ) as pcm_stream:
                    async for _ in pcm_stream:
                        pass

            with pytest.raises(InferenceRouteUnavailable):
                await drain()
            assert await _speak(provider) == _AUDIO
            assert [n for n, _ in requests] == [1, 1, 2]

    asyncio.run(run())


def test_cancellation_during_speech_eviction_does_not_leak_transport_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a stream while begin_stream awaits LRU eviction never leaks a transport ref."""
    monkeypatch.setattr(providers, "_MAX_SHARED_TRANSPORTS", 1)

    async def run() -> None:
        async with _elevenlabs_server(_OK, _OK) as (first, _requests):
            assert await _speak(first) == _AUDIO
            assert first._slot is not None
            assert first._slot.shared is not None
            evicted = first._slot.shared
            entered = asyncio.Event()
            release = asyncio.Event()
            real_retire = evicted.retire

            async def slow_retire() -> None:
                entered.set()
                await release.wait()
                await real_retire()

            monkeypatch.setattr(evicted, "retire", slow_retire)
            second = providers.ElevenLabsProvider("second-key", base_url=first._base_url)
            try:
                task = asyncio.create_task(_speak(second))
                await entered.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert second._slot is not None
                assert second._slot.shared is not None
                shared2 = second._slot.shared
                assert shared2.uses == 1  # Wrapper only, zero leaked stream ref.
                await providers.close_elevenlabs_transports()
                await second.aclose()
                assert shared2.uses == 0
            finally:
                release.set()
                await second.aclose()

    asyncio.run(run())
