import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import cast

import httpx
import pytest
from openai import APIStatusError, AsyncOpenAI, InternalServerError
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.ollama.llm import OLLamaLLMService

from tests.suites.unit.test_remote_ollama import delta
from therapy.dialogue import policy_completion
from therapy.integrations.pipecat import pipeline

END = delta(finish="stop") + b"data: [DONE]\n\n"
CONTEXT = LLMContext(
    messages=[{"role": "user", "content": "Synthetic account conversation."}]
)


@pytest.fixture
def routed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "OPENAI_CUSTOM_HEADERS",
        "THERAPY_TEST_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("THERAPY_LLM_MODEL", "therapy-smollm3-capped")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://local.invalid:11434/v1")
    monkeypatch.setenv(
        "THERAPY_OLLAMA_REMOTE_BASE_URL", "http://remote.invalid:11435/v1"
    )
    monkeypatch.setenv("THERAPY_OLLAMA_CIRCUIT_FILE", str(tmp_path / "breaker"))


async def ask() -> str:
    service = pipeline.make_llm_service()
    assert isinstance(service, OLLamaLLMService)
    client = cast("AsyncOpenAI", vars(service)["_client"])
    async with client:
        stream = await service.get_chat_completions(CONTEXT)
        try:
            return "".join(
                [chunk.choices[0].delta.content or "" async for chunk in stream]
            )
        finally:
            await stream.close()


def test_local_redirect_does_not_replay_the_reply(
    routed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    posts: list[str] = []

    async def receive(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        posts.append(request.url.host)
        if request.url.host == "remote.invalid":
            return httpx.Response(500)
        if request.url.host == "local.invalid":
            return httpx.Response(
                307, headers={"location": "http://other.invalid/v1/chat/completions"}
            )
        return httpx.Response(200, content=delta("Redirected reply.") + END)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    with pytest.raises(APIStatusError) as exc:
        asyncio.run(ask())
    assert exc.value.status_code == 307
    assert posts == ["remote.invalid", "local.invalid"]


def test_remote_and_local_500_each_send_one_post(
    routed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each time the reply is asked for. That it is asked for again is a rule of its own."""
    monkeypatch.setattr(policy_completion, "ASK_AGAIN_FOR_S", 0.0)
    posts: list[str] = []

    async def receive(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        posts.append(request.url.host)
        return httpx.Response(500, headers={"retry-after-ms": "1"})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    with pytest.raises(InternalServerError):
        asyncio.run(ask())
    assert posts == ["remote.invalid", "local.invalid"]


def test_remote_forwards_only_protocol_headers(
    routed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[httpx.Request] = []

    async def receive(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=delta("Remote reply.") + END)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    monkeypatch.setenv("OPENAI_ORG_ID", "synthetic-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "synthetic-project")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS", "X-R83-Address: synthetic@example.invalid"
    )
    assert asyncio.run(ask()) == "Remote reply."
    assert len(sent) == 1
    assert set(sent[0].headers) == {"host", "content-length", "content-type", "accept"}
    assert sent[0].headers["content-type"] == "application/json"
    assert sent[0].headers["accept"] == "text/event-stream"


def test_loaded_but_stalled_runner_does_not_readmit_a_user(
    routed: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from therapy.dialogue.remote_ollama import RemoteOllamaTransport

    class FastChecks(RemoteOllamaTransport):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs, health_interval=0.001)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(
        "therapy.dialogue.remote_ollama.RemoteOllamaTransport", FastChecks
    )

    async def run() -> None:
        gets = asyncio.Event()
        synthetic = asyncio.Event()
        allow_word = asyncio.Event()
        requests: list[httpx.Request] = []
        opened = tmp_path / "breaker"
        opened.write_bytes(b"1")

        async def receive(
            self: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            if request.method == "GET":
                gets.set()
                return httpx.Response(
                    200, json={"models": [{"name": "therapy-smollm3-capped:latest"}]}
                )
            if request.url.host == "local.invalid":
                return httpx.Response(200, content=delta("Local reply.") + END)
            requests.append(request)
            synthetic.set()
            await allow_word.wait()
            return httpx.Response(200, content=delta("Ready") + END)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
        service = pipeline.make_llm_service()
        assert isinstance(service, OLLamaLLMService)
        client = cast("AsyncOpenAI", vars(service)["_client"])
        async with client:
            stream = await service.get_chat_completions(CONTEXT)
            await stream.close()
            await asyncio.wait_for(gets.wait(), 1)
            await asyncio.sleep(0.02)
            assert opened.read_bytes() == b"1"
            await asyncio.wait_for(synthetic.wait(), 1)
            stream = await service.get_chat_completions(CONTEXT)
            try:
                assert (
                    "".join(
                        [chunk.choices[0].delta.content or "" async for chunk in stream]
                    )
                    == "Local reply."
                )
            finally:
                await stream.close()
            probe = json.loads(await requests[0].aread())
            assert "Synthetic account conversation" not in json.dumps(probe)
            assert probe["max_tokens"] <= 4
            allow_word.set()
            async with asyncio.timeout(1):
                while opened.read_bytes():
                    await asyncio.sleep(0.001)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("first", "drip", "healthy"),
    [
        pytest.param("word", "." * 12, False, id="word-then-punctuation"),
        pytest.param("word", " " * 12, False, id="word-then-spaces"),
        pytest.param("", "." * 12, False, id="punctuation-only"),
        pytest.param("", " " * 12, False, id="spaces-only"),
        pytest.param("word", "x" + "." * 11, False, id="punctuation-inflated-rate"),
        pytest.param("word", " word word word", True, id="real-words"),
        pytest.param("word", " 你好世界你好世界你好世界", True, id="unicode-words"),
    ],
)
def test_remote_progress_floor_rejects_punctuation_credit(
    first: str,
    drip: str,
    healthy: bool,
    routed: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        started = loop.time()
        posts: list[tuple[str, float, bytes]] = []
        closed = False

        class Reply(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                begin = loop.time()
                if first:
                    yield delta(first)
                for i in range(31):
                    await asyncio.sleep(max(0, begin + (i + 1) * 0.2 - loop.time()))
                    yield delta(drip)
                yield END

            async def aclose(self) -> None:
                nonlocal closed
                closed = True

        async def receive(
            self: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            posts.append((request.url.host, loop.time() - started, await request.aread()))
            if request.url.host == "local.invalid":
                return httpx.Response(200, content=delta("Local reply.") + END)
            return httpx.Response(200, stream=Reply())

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
        result = await ask()
        assert closed
        if healthy:
            assert result == first + drip * 31
            assert [host for host, _, _ in posts] == ["remote.invalid"]
            assert loop.time() - started >= 6.2
        else:
            assert result == "Local reply."
            assert [host for host, _, _ in posts] == ["remote.invalid", "local.invalid"]
            assert posts[-1][1] <= 3.25
            assert posts[0][2] == posts[1][2]

    asyncio.run(run())


def test_whitespace_only_reply_falls_back(
    routed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    posts: list[str] = []

    async def receive(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        posts.append(request.url.host)
        text = "  " if request.url.host == "remote.invalid" else "Local reply."
        return httpx.Response(200, content=delta(text) + END)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    assert asyncio.run(ask()) == "Local reply."
    assert posts == ["remote.invalid", "local.invalid"]


def test_remote_connect_budget_is_one_second(
    routed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    connect: list[float] = []

    async def receive(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        assert request.url.host == "remote.invalid"
        connect.append(request.extensions["timeout"]["connect"])
        return httpx.Response(200, content=delta("Remote reply.") + END)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    assert asyncio.run(ask()) == "Remote reply."
    assert connect == [1.0]


@pytest.mark.parametrize("case", ["late_first_word", "slow_drip", "healthy_long"])
def test_remote_budget_uses_words_and_sustained_progress(
    case: str, routed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        time = loop.time
        elapsed = 0.0
        monkeypatch.setattr(loop, "time", lambda: time() + elapsed)
        posts: list[tuple[str, float]] = []

        class Reply(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                nonlocal elapsed
                if case == "late_first_word":
                    yield delta(" ")
                    elapsed = 2.1
                    yield delta("Late reply.")
                elif case == "slow_drip":
                    yield delta("Remote")
                    for _ in range(10):
                        elapsed += 0.48
                        yield delta(".")
                else:
                    for _ in range(60):
                        elapsed += 0.4
                        yield delta("abcd efgh ijkl ")
                yield END

        async def receive(
            self: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            posts.append((request.url.host, elapsed))
            if request.url.host == "local.invalid":
                return httpx.Response(200, content=delta("Local reply.") + END)
            return httpx.Response(200, stream=Reply())

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
        result = await ask()
        if case == "healthy_long":
            assert result == "abcd efgh ijkl " * 60
            assert len(posts) == 1
        else:
            assert result == "Local reply."
            assert len(posts) == 2
            assert posts[-1][1] <= (2.1 if case == "late_first_word" else 3.36)

    asyncio.run(run())
