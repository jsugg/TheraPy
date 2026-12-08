from __future__ import annotations

import asyncio
import json
from typing import cast

import httpx
import pytest

from therapy.memory import summarizer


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


def _assert_budget(
    requests: list[httpx.Request], *, reason: str | None, budget: int | None
) -> None:
    assert len(requests) == 1
    assert requests[0].url.path.endswith("/v1/chat/completions")
    payload = cast(dict[str, object], json.loads(requests[0].content))
    assert {
        key: payload[key]
        for key in ("reasoning_effort", "max_tokens")
        if key in payload
    } == ({"reasoning_effort": reason, "max_tokens": budget} if reason else {})


@pytest.mark.parametrize(
    ("provider", "reason", "budget"),
    [("ollama", "none", 200), ("openrouter", None, None)],
)
def test_session_summary_limits_only_ollama(
    provider: str,
    reason: str | None,
    budget: int | None,
    monkeypatch: pytest.MonkeyPatch,
    completion_requests: list[httpx.Request],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    summary = asyncio.run(
        summarizer.make_summarizer().summarize([{"role": "user", "text": "Hello."}])
    )
    assert summary == "A compact answer."
    _assert_budget(completion_requests, reason=reason, budget=budget)


@pytest.mark.parametrize(
    "error",
    [
        {"error": 'invalid think value: "none"'},
        {"error": {"message": "Unsupported parameter", "param": "reasoning_effort"}},
    ],
)
def test_ollama_retries_without_reasoning_effort_but_keeps_budget(
    monkeypatch: pytest.MonkeyPatch, error: dict[str, object]
) -> None:
    payloads: list[dict[str, object]] = []

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **_kwargs: object
    ) -> httpx.Response:
        payloads.append(cast(dict[str, object], json.loads(request.content)))
        if len(payloads) == 1:
            return httpx.Response(400, json=error, request=request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "A compact answer."}}]},
            request=request,
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(summarizer, "capture_service", lambda: None)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    result = asyncio.run(
        summarizer.complete("Summarize.", "Hello.", provider="ollama", max_tokens=37)
    )

    assert result == "A compact answer."
    first, retry = payloads
    assert first.pop("reasoning_effort") == "none"
    assert first == retry
    assert retry["max_tokens"] == 37
