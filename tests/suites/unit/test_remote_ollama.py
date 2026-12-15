"""Remote routing through the real SDK, without a model or network listener."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from therapy.dialogue.remote_ollama import RemoteOllamaTransport


def delta(text: str = "", finish: str | None = None) -> bytes:
    return (
        "data: "
        + json.dumps(
            {
                "id": "synthetic",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "therapy-smollm3-capped",
                "choices": [
                    {"index": 0, "delta": {"content": text}, "finish_reason": finish}
                ],
            }
        )
        + "\n\n"
    ).encode()


class Body(httpx.AsyncByteStream):
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self.mode == "slow":
            await asyncio.Event().wait()
        yield delta("Remote words.")
        if self.mode == "dies":
            raise httpx.ReadError("synthetic private text must not enter logs")
        if self.mode == "stalls":
            await asyncio.Event().wait()
        yield delta(finish="stop")
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self.closed = True


async def scenario(
    mode: str, *, recover: bool = False, cancel: bool = False
) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    bodies: list[Body] = []
    calls: list[tuple[str, dict[str, Any]]] = []
    ready = asyncio.Event()

    async def remote(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            await ready.wait()
            return httpx.Response(
                200, json={"models": [{"name": "therapy-smollm3-capped:latest"}]}
            )
        payload = json.loads(await request.aread())
        if payload.get("max_tokens") == 4:
            return httpx.Response(
                200,
                content=delta("Ready") + delta(finish="stop") + b"data: [DONE]\n\n",
            )
        calls.append(("remote", payload))
        if mode == "headers_slow":
            await asyncio.Event().wait()
        if mode == "down":
            raise httpx.ConnectError("synthetic private text must not enter logs")
        if mode == "refuses":
            return httpx.Response(
                503, text="synthetic private text must not enter logs"
            )
        body = Body(mode)
        bodies.append(body)
        return httpx.Response(200, stream=body)

    async def local(request: httpx.Request) -> httpx.Response:
        calls.append(("local", json.loads(await request.aread())))
        return httpx.Response(
            200,
            content=delta("Local reply.") + delta(finish="stop") + b"data: [DONE]\n\n",
        )

    transport = RemoteOllamaTransport(
        remote_url="http://remote:11434/v1",
        local_transport=httpx.MockTransport(local),
        remote_transport=httpx.MockTransport(remote),
        health_transport=httpx.MockTransport(remote),
        first_token_timeout=0.03,
        gap_timeout=0.03,
        health_interval=0.001,
    )
    async with AsyncOpenAI(
        api_key="ollama",
        base_url="http://local:11434/v1",
        max_retries=2,
        http_client=httpx.AsyncClient(transport=transport),
    ) as client:

        async def ask() -> str:
            stream = await client.chat.completions.create(
                model="therapy-smollm3-capped",
                messages=[{"role": "user", "content": "Synthetic question."}],
                stream=True,
                temperature=0,
                max_tokens=256,
                extra_body={"reasoning_effort": "none"},
            )
            try:
                return "".join(
                    [part.choices[0].delta.content or "" async for part in stream]
                )
            finally:
                await stream.close()

        if cancel:
            task = asyncio.create_task(ask())
            while not calls:
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not any(host == "local" for host, _ in calls)
            return "", calls
        result = await ask()
        if recover:
            assert await ask() == "Local reply."
            assert [host for host, _ in calls] == ["remote", "local", "local"]
            mode = "healthy"
            ready.set()
            await asyncio.wait_for(transport.wait_until_ready(), 1)
            assert await ask() == "Remote words."
        assert all(body.closed for body in bodies)
    return result, calls


def test_remote_healthy_keeps_exact_request_body() -> None:
    result, calls = asyncio.run(scenario("healthy"))
    assert result == "Remote words."
    assert [host for host, _ in calls] == ["remote"]
    assert calls[0][1] == {
        "model": "therapy-smollm3-capped",
        "messages": [{"role": "user", "content": "Synthetic question."}],
        "stream": True,
        "temperature": 0,
        "max_tokens": 256,
        "reasoning_effort": "none",
    }


@pytest.mark.parametrize(
    "mode", ["down", "refuses", "dies", "headers_slow", "slow", "stalls"]
)
def test_failed_remote_is_discarded_and_local_request_is_identical(
    mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    result, calls = asyncio.run(scenario(mode))
    assert result == "Local reply."
    assert [host for host, _ in calls] == ["remote", "local"]
    assert calls[0][1] == calls[1][1]
    assert "remote_ollama_fallback" in caplog.text
    assert "synthetic private text" not in caplog.text


def test_next_turn_bypasses_failed_remote_and_health_restores_it() -> None:
    asyncio.run(scenario("down", recover=True))


@pytest.mark.parametrize("mode", ["slow", "stalls"])
def test_cancellation_does_not_start_a_local_request(mode: str) -> None:
    asyncio.run(scenario(mode, cancel=True))


@pytest.mark.parametrize("mode", ["empty", "truncated", "sse_error", "role_only"])
def test_incomplete_or_nonprogressing_remote_never_reaches_the_caller(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(self: Body) -> AsyncIterator[bytes]:
        if self.mode == "empty":
            yield delta(finish="stop")
            yield b"data: [DONE]\n\n"
        elif self.mode == "sse_error":
            yield delta("Private fragment")
            yield b'data: {"error":{"message":"synthetic private text"}}\n\n'
            yield delta(finish="stop")
            yield b"data: [DONE]\n\n"
        elif self.mode == "truncated":
            yield delta("Private fragment")
        elif self.mode == "role_only":
            while True:
                yield delta()
                await asyncio.sleep(0.005)

    monkeypatch.setattr(Body, "__aiter__", broken)
    result, calls = asyncio.run(scenario(mode))
    assert result == "Local reply."
    assert [host for host, _ in calls] == ["remote", "local"]


def test_cancellation_closes_the_remote_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []
    original = Body.aclose

    async def close(self: Body) -> None:
        await original(self)
        closed.append(self.closed)

    monkeypatch.setattr(Body, "aclose", close)
    asyncio.run(scenario("slow", cancel=True))
    assert closed
    assert all(closed)


def test_healthy_remote_does_not_log_prompt_or_reply(
    caplog: pytest.LogCaptureFixture,
) -> None:
    asyncio.run(scenario("healthy"))
    assert "Synthetic question." not in caplog.text
    assert "Remote words." not in caplog.text


@pytest.mark.parametrize("loaded", [[], [{"name": "another-model:latest"}]])
def test_a_running_process_without_the_requested_model_does_not_close_the_breaker(
    loaded: list[dict[str, str]],
) -> None:
    async def run() -> None:
        probes = asyncio.Event()
        posts: list[httpx.URL] = []

        async def remote(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/ps":
                probes.set()
                return httpx.Response(200, json={"models": loaded})
            posts.append(request.url)
            raise httpx.ConnectError("private exception body")

        async def local(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=delta("Local reply.")
                + delta(finish="stop")
                + b"data: [DONE]\n\n",
            )

        transport = RemoteOllamaTransport(
            remote_url="http://remote/v1",
            local_transport=httpx.MockTransport(local),
            remote_transport=httpx.MockTransport(remote),
            health_transport=httpx.MockTransport(remote),
            health_interval=0.001,
        )
        async with AsyncOpenAI(
            api_key="ollama",
            base_url="http://local/v1",
            max_retries=2,
            http_client=httpx.AsyncClient(transport=transport),
        ) as client:

            async def ask() -> str:
                stream = await client.chat.completions.create(
                    model="therapy-smollm3-capped",
                    messages=[{"role": "user", "content": "Synthetic question."}],
                    stream=True,
                )
                try:
                    return "".join(
                        [part.choices[0].delta.content or "" async for part in stream]
                    )
                finally:
                    await stream.close()

            assert await ask() == "Local reply."
            await asyncio.wait_for(probes.wait(), 1)
            assert await ask() == "Local reply."
            assert len(posts) == 1

    asyncio.run(run())


def test_another_conversation_in_the_worker_uses_the_open_breaker() -> None:
    async def run() -> None:
        posts: list[str] = []
        probing = asyncio.Event()

        async def remote(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/ps":
                await probing.wait()
                return httpx.Response(200, json={"models": []})
            posts.append("remote")
            raise httpx.ConnectError("private error")

        async def local(request: httpx.Request) -> httpx.Response:
            posts.append("local")
            return httpx.Response(
                200,
                content=delta("Local reply.")
                + delta(finish="stop")
                + b"data: [DONE]\n\n",
            )

        clients = [
            AsyncOpenAI(
                api_key="ollama",
                base_url="http://local/v1",
                http_client=httpx.AsyncClient(
                    transport=RemoteOllamaTransport(
                        remote_url="http://remote/v1",
                        local_transport=httpx.MockTransport(local),
                        remote_transport=httpx.MockTransport(remote),
                        health_transport=httpx.MockTransport(remote),
                    )
                ),
            )
            for _ in range(2)
        ]
        try:
            for client in clients:
                stream = await client.chat.completions.create(
                    model="therapy-smollm3-capped",
                    messages=[{"role": "user", "content": "Synthetic question."}],
                    stream=True,
                )
                try:
                    assert (
                        "".join(
                            [
                                part.choices[0].delta.content or ""
                                async for part in stream
                            ]
                        )
                        == "Local reply."
                    )
                finally:
                    await stream.close()
            assert posts == ["remote", "local", "local"]
        finally:
            for client in clients:
                await client.close()

    asyncio.run(run())


def test_breaker_state_survives_a_worker_event_loop(tmp_path: Path) -> None:
    posts: list[str] = []

    async def remote(request: httpx.Request) -> httpx.Response:
        assert request.url.path != "/api/ps"
        posts.append("remote")
        raise httpx.ConnectError("synthetic endpoint unavailable")

    async def local(request: httpx.Request) -> httpx.Response:
        posts.append("local")
        return httpx.Response(
            200,
            content=delta("Local reply.") + delta(finish="stop") + b"data: [DONE]\n\n",
        )

    async def turn() -> None:
        circuit = tmp_path / "ollama-breaker"
        transport = RemoteOllamaTransport(
            remote_url="http://remote/v1",
            circuit_file=circuit,
            local_transport=httpx.MockTransport(local),
            remote_transport=httpx.MockTransport(remote),
        )
        async with AsyncOpenAI(
            api_key="ollama",
            base_url="http://local/v1",
            http_client=httpx.AsyncClient(transport=transport),
        ) as client:
            stream = await client.chat.completions.create(
                model="therapy-smollm3-capped",
                messages=[{"role": "user", "content": "Synthetic question."}],
                stream=True,
            )
            try:
                assert (
                    "".join(
                        [part.choices[0].delta.content or "" async for part in stream]
                    )
                    == "Local reply."
                )
            finally:
                await stream.close()
        assert b"Synthetic question." not in circuit.read_bytes()

    asyncio.run(turn())
    asyncio.run(turn())
    assert posts == ["remote", "local", "local"]


@pytest.mark.parametrize("status", [400, 401, 402, 403, 429])
def test_remote_4xx_and_quota_denials_never_fall_back_to_local(status: int) -> None:
    from openai import APIStatusError

    posts: list[str] = []

    async def remote(_request: httpx.Request) -> httpx.Response:
        posts.append("remote")
        headers = {"retry-after": "15"} if status == 429 else {}
        return httpx.Response(status, headers=headers, text="synthetic private error body")

    async def local(_request: httpx.Request) -> httpx.Response:
        posts.append("local")
        return httpx.Response(
            200,
            content=delta("Local reply.") + delta(finish="stop") + b"data: [DONE]\n\n",
        )

    async def run_once() -> None:
        transport = RemoteOllamaTransport(
            remote_url="http://remote/v1",
            local_transport=httpx.MockTransport(local),
            remote_transport=httpx.MockTransport(remote),
        )
        async with AsyncOpenAI(
            api_key="ollama",
            base_url="http://local/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=transport),
        ) as client:
            with pytest.raises(APIStatusError) as exc_info:
                await client.chat.completions.create(
                    model="therapy-smollm3-capped",
                    messages=[{"role": "user", "content": "Hi"}],
                    stream=True,
                )
            assert exc_info.value.status_code == status
            assert "synthetic private error body" not in str(exc_info.value)
            if status == 429:
                assert exc_info.value.response.headers.get("retry-after") == "15"

    asyncio.run(run_once())
    assert posts == ["remote"]
