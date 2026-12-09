import asyncio
import unicodedata
from collections.abc import AsyncIterator

import httpx
import pytest

from tests.suites.integration.test_remote_ollama_review import END, ask
from tests.suites.integration.test_remote_ollama_review import routed as routed
from tests.suites.unit.test_remote_ollama import delta


@pytest.mark.parametrize(
    ("first", "parts", "expected"),
    [
        pytest.param("", ("ℹ️" * 12,), "first", id="information-emoji-only"),
        pytest.param("word", ("ℹ️" * 12,), "gap", id="information-emoji-tail"),
        pytest.param("", tuple("ℹ️" * 12), "first", id="split-information-emoji-only"),
        pytest.param("word", tuple("ℹ️" * 12), "gap", id="split-information-emoji-tail"),
        pytest.param("word", ("\u115f" * 12,), "gap", id="choseong-filler"),
        pytest.param("word", ("\u1160" * 12,), "gap", id="jungseong-filler"),
        pytest.param("word", ("\u3164" * 12,), "gap", id="hangul-filler"),
        pytest.param("word", ("\uffa0" * 12,), "gap", id="halfwidth-hangul-filler"),
        pytest.param("word", ("1️⃣" * 12,), "gap", id="digit-keycap-tail"),
        pytest.param("", tuple("1️⃣" * 12), "first", id="split-digit-keycap-only"),
        pytest.param("word", tuple("1⃣" * 12), "gap", id="split-keycap-without-selector"),
        pytest.param("", ("áéíóúñç ãõ",), "remote", id="accented-prose"),
        pytest.param(
            "", (unicodedata.normalize("NFD", "áéíóúñç ãõ"),), "remote",
            id="decomposed-prose",
        ),
        pytest.param("", ("안녕하세요" * 3,), "remote", id="korean-prose"),
        pytest.param("", ("12345678",), "remote", id="plain-digits"),
        pytest.param(
            "", ("palabras y texto 1", "\ufe0f\u20e3"), "remote",
            id="words-with-split-keycap",
        ),
        pytest.param("word", ("̧́" * 6,), "gap", id="isolated-combining-marks"),
    ],
)
def test_remote_unicode_progress(
    first: str,
    parts: tuple[str, ...],
    expected: str,
    routed: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        posts: list[tuple[str, float, bytes]] = []
        closed = False

        class Reply(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                begin = loop.time()
                if first:
                    yield delta(first)
                for i in range(31):
                    await asyncio.sleep(max(0, begin + (i + 1) * 0.2 - loop.time()))
                    for part in parts:
                        yield delta(part)
                        await asyncio.sleep(0.001)
                yield END

            async def aclose(self) -> None:
                nonlocal closed
                closed = True

        async def receive(
            self: httpx.AsyncHTTPTransport, req: httpx.Request
        ) -> httpx.Response:
            posts.append((req.url.host, loop.time(), await req.aread()))
            if req.url.host == "remote.invalid":
                return httpx.Response(200, stream=Reply())
            return httpx.Response(200, content=delta("LOCAL") + END)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
        reply = await ask()
        elapsed = (posts[-1][1] if len(posts) == 2 else loop.time()) - posts[0][1]
        hosts = [host for host, _, _ in posts]
        print(f"OBS {hosts} {elapsed:.3f}s")
        assert closed
        if expected == "remote":
            assert hosts == ["remote.invalid"]
            assert reply == first + "".join(parts) * 31
            assert elapsed >= 6.2
        else:
            assert hosts == ["remote.invalid", "local.invalid"]
            assert reply == "LOCAL"
            assert posts[0][2] == posts[1][2]
            assert elapsed <= (2.25 if expected == "first" else 1.0)

    asyncio.run(run())


@pytest.mark.parametrize("prefix", ["", "word"], ids=["only", "tail"])
def test_split_keycap_revokes_progress_before_next_digit(
    prefix: str, routed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    suffix = "\ufe0f\u20e3"
    parts = [prefix + "1"] + [suffix + "1"] * 30 + [suffix]
    assert "".join(parts) == prefix + "1️⃣" * 31

    async def run() -> None:
        loop = asyncio.get_running_loop()
        posts: list[tuple[str, float, bytes]] = []
        closed = False

        class Reply(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                begin = loop.time()
                for index, part in enumerate(parts):
                    await asyncio.sleep(max(0, begin + index * 0.2 - loop.time()))
                    yield delta(part)
                yield END

            async def aclose(self) -> None:
                nonlocal closed
                closed = True

        async def receive(
            self: httpx.AsyncHTTPTransport, req: httpx.Request
        ) -> httpx.Response:
            posts.append((req.url.host, loop.time(), await req.aread()))
            if req.url.host == "remote.invalid":
                return httpx.Response(200, stream=Reply())
            return httpx.Response(200, content=delta("LOCAL") + END)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
        assert await ask() == "LOCAL"
        assert closed
        assert [host for host, _, _ in posts] == ["remote.invalid", "local.invalid"]
        assert posts[0][2] == posts[1][2]
        elapsed = posts[1][1] - posts[0][1]
        print(f"OBS shifted-keycaps prefix={prefix!r} fallback={elapsed:.3f}s")
        assert elapsed <= (1.0 if prefix else 2.25)

    asyncio.run(run())


def test_a_plain_digit_refreshes_progress_without_waiting_for_the_next_delta(
    routed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    posts: list[str] = []

    class Reply(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield delta("word")
            await asyncio.sleep(0.6)
            yield delta("1")
            await asyncio.sleep(0.6)
            yield delta("2")
            yield END

    async def receive(
        self: httpx.AsyncHTTPTransport, req: httpx.Request
    ) -> httpx.Response:
        posts.append(req.url.host)
        if req.url.host == "remote.invalid":
            return httpx.Response(200, stream=Reply())
        return httpx.Response(200, content=delta("LOCAL") + END)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    assert asyncio.run(ask()) == "word12"
    assert posts == ["remote.invalid"]
