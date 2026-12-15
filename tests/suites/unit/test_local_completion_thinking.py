from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, cast

import httpx
import pytest

from therapy.dialogue.responder import make_text_responder
from therapy.memory import summarizer
from therapy.observability.model import InteractionOperation

if TYPE_CHECKING:
    from therapy.knowledge.context import TurnContext


@pytest.fixture
def completion_requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **_kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "A compact answer."}}]},
            request=request,
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(summarizer, "capture_service", lambda: None)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return requests


LOCAL = {"reasoning_effort": "none", "max_tokens": 512}


def _assert_options(requests: list[httpx.Request], expected: dict[str, object]) -> None:
    assert len(requests) == 1
    assert requests[0].url.path.endswith("/v1/chat/completions")
    payload = json.loads(requests[0].content)
    assert {
        key: payload[key]
        for key in ("reasoning_effort", "max_tokens")
        if key in payload
    } == expected


@pytest.mark.parametrize(
    ("provider", "expected"), [("ollama", LOCAL), ("openrouter", {})]
)
def test_text_reply_is_capped_without_thinking_only_on_ollama(
    provider: str,
    expected: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    completion_requests: list[httpx.Request],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    reply = asyncio.run(
        make_text_responder().respond(
            "Hello.", cast("TurnContext", {}), history=[], language="en"
        )
    )
    assert reply == "A compact answer."
    _assert_options(completion_requests, expected)


@pytest.mark.parametrize(
    ("provider", "expected"), [("ollama", {**LOCAL, "max_tokens": 200}), ("openrouter", {})]
)
def test_session_summary_is_capped_without_thinking_only_on_ollama(
    provider: str,
    expected: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    completion_requests: list[httpx.Request],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    summary = asyncio.run(
        summarizer.make_summarizer().summarize([{"role": "user", "text": "Hello."}])
    )
    assert summary == "A compact answer."
    _assert_options(completion_requests, expected)


def test_memory_extraction_is_not_held_to_the_reply_cap(
    monkeypatch: pytest.MonkeyPatch, completion_requests: list[httpx.Request]
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    asyncio.run(
        summarizer.complete(
            "Extract.", "user: Hello.", operation=InteractionOperation.DISTILL
        )
    )
    _assert_options(completion_requests, {"reasoning_effort": "none"})


def test_longitudinal_judge_is_capped_without_thinking_on_ollama(
    monkeypatch: pytest.MonkeyPatch, completion_requests: list[httpx.Request]
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    asyncio.run(
        summarizer.complete(
            "Judge.",
            '{"statement":"Skips lunch."}',
            max_tokens=8,
            operation=InteractionOperation.JUDGE,
        )
    )
    _assert_options(completion_requests, {"reasoning_effort": "none", "max_tokens": 8})
