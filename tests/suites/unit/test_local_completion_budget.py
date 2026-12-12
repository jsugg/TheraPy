from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import httpx
import pytest

from therapy.dialogue.policy_completion import ProviderRequestFailed
from therapy.dialogue.responder import make_text_responder
from therapy.memory import summarizer

if TYPE_CHECKING:
    from therapy.knowledge.context import TurnContext

_OLLAMA_012_DECODER_ERROR = {
    "error": 'invalid think value: "none" (must be "high", "medium", "low", true, or false)'
}
_MAX_TOKENS_ERROR_WITH_REASONING_EFFORT_ECHO = {
    "error": {
        "message": "invalid parameter: max_tokens",
        "type": "invalid_request_error",
        "param": "max_tokens",
        "code": None,
    },
    "request": {"reasoning_effort": "none"},
}
_SUCCESS_RESPONSE = {
    "choices": [{"message": {"content": "A compact answer."}}]
}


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


def _stub_responses(
    monkeypatch: pytest.MonkeyPatch,
    responses: Sequence[tuple[int, Mapping[str, object]]],
) -> list[httpx.Request]:
    requests: list[httpx.Request] = []
    queued_responses = list(responses)
    monkeypatch.setattr(summarizer, "capture_service", lambda: None)

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **_kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        status, body = queued_responses.pop(0)
        return httpx.Response(status, json=dict(body), request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return requests


def _assert_budget(
    requests: list[httpx.Request], *, reason: str | None, budget: int | None
) -> None:
    assert len(requests) == 1
    assert requests[0].url.path.endswith("/v1/chat/completions")
    payload = json.loads(requests[0].content)
    assert {
        key: payload[key]
        for key in ("reasoning_effort", "max_tokens")
        if key in payload
    } == ({"reasoning_effort": reason, "max_tokens": budget} if reason else {})


@pytest.mark.parametrize(
    ("provider", "reason", "budget"),
    [("ollama", "none", 512), ("openrouter", None, None)],
)
def test_text_reply_limits_only_ollama(
    provider: str,
    reason: str | None,
    budget: int | None,
    monkeypatch: pytest.MonkeyPatch,
    completion_requests: list[httpx.Request],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    monkeypatch.delenv("THERAPY_REPLY_MAX_TOKENS", raising=False)
    reply = asyncio.run(
        make_text_responder().respond(
            "Hello.", cast("TurnContext", {}), history=[], language="en"
        )
    )
    assert reply == "A compact answer."
    _assert_budget(completion_requests, reason=reason, budget=budget)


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


def test_text_reply_retries_without_unsupported_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    requests = _stub_responses(
        monkeypatch,
        [
            (400, {"error": "unsupported parameter: reasoning_effort"}),
            (200, {"choices": [{"message": {"content": "A compact answer."}}]}),
        ],
    )

    reply = asyncio.run(
        make_text_responder().respond(
            "Hello.", cast("TurnContext", {}), history=[], language="en"
        )
    )

    assert reply == "A compact answer."
    assert len(requests) == 2
    initial = json.loads(requests[0].content)
    fallback = json.loads(requests[1].content)
    assert initial["reasoning_effort"] == "none"
    assert initial["max_tokens"] == 512
    assert "reasoning_effort" not in fallback
    assert fallback["max_tokens"] == 512


def test_text_reply_does_not_retry_unrelated_bad_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue.policy_completion import ProviderRequestFailed

    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    requests = _stub_responses(monkeypatch, [(400, {"error": "model not found"})])

    with pytest.raises(ProviderRequestFailed) as exc_info:
        asyncio.run(
            make_text_responder().respond(
                "Hello.", cast("TurnContext", {}), history=[], language="en"
            )
        )

    assert exc_info.value.status == 400
    assert len(requests) == 1


def test_text_reply_falls_back_for_ollama_012_decoder_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    monkeypatch.setenv("THERAPY_REPLY_MAX_TOKENS", "73")
    requests = _stub_responses(
        monkeypatch,
        [(400, _OLLAMA_012_DECODER_ERROR), (200, _SUCCESS_RESPONSE)],
    )

    reply = asyncio.run(
        make_text_responder().respond(
            "Hello.", cast("TurnContext", {}), history=[], language="en"
        )
    )

    assert reply == "A compact answer."
    assert len(requests) == 2
    fallback = json.loads(requests[1].content)
    assert "reasoning_effort" not in fallback
    assert fallback["max_tokens"] == 73


def test_text_reply_does_not_retry_max_tokens_error_with_echoed_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue.policy_completion import ProviderRequestFailed

    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    requests = _stub_responses(
        monkeypatch,
        [
            (400, _MAX_TOKENS_ERROR_WITH_REASONING_EFFORT_ECHO),
            (200, _SUCCESS_RESPONSE),
        ],
    )

    with pytest.raises(ProviderRequestFailed) as exc_info:
        asyncio.run(
            make_text_responder().respond(
                "Hello.", cast("TurnContext", {}), history=[], language="en"
            )
        )

    assert exc_info.value.status == 400
    assert len(requests) == 1


def test_session_summary_retries_without_unsupported_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    requests = _stub_responses(
        monkeypatch,
        [
            (400, {"error": "unsupported parameter: reasoning_effort"}),
            (200, {"choices": [{"message": {"content": "A compact answer."}}]}),
        ],
    )

    summary = asyncio.run(
        summarizer.make_summarizer().summarize([{"role": "user", "text": "Hello."}])
    )

    assert summary == "A compact answer."
    assert len(requests) == 2
    initial = json.loads(requests[0].content)
    fallback = json.loads(requests[1].content)
    assert initial["reasoning_effort"] == "none"
    assert initial["max_tokens"] == 200
    assert "reasoning_effort" not in fallback
    assert fallback["max_tokens"] == 200


def test_session_summary_does_not_retry_unrelated_bad_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    requests = _stub_responses(monkeypatch, [(400, {"error": "model not found"})])

    with pytest.raises(ProviderRequestFailed, match="provider_http_400"):
        asyncio.run(
            summarizer.complete(
                "Summarize.", "Hello.", provider="ollama", max_tokens=200
            )
        )

    assert len(requests) == 1


def test_session_summary_falls_back_for_ollama_012_decoder_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    requests = _stub_responses(
        monkeypatch,
        [(400, _OLLAMA_012_DECODER_ERROR), (200, _SUCCESS_RESPONSE)],
    )

    summary = asyncio.run(
        summarizer.complete(
            "Summarize.", "Hello.", provider="ollama", max_tokens=91
        )
    )

    assert summary == "A compact answer."
    assert len(requests) == 2
    fallback = json.loads(requests[1].content)
    assert "reasoning_effort" not in fallback
    assert fallback["max_tokens"] == 91


def test_session_summary_does_not_retry_max_tokens_error_with_echoed_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/v1")
    requests = _stub_responses(
        monkeypatch,
        [
            (400, _MAX_TOKENS_ERROR_WITH_REASONING_EFFORT_ECHO),
            (200, _SUCCESS_RESPONSE),
        ],
    )

    with pytest.raises(ProviderRequestFailed, match="provider_http_400"):
        asyncio.run(
            summarizer.complete(
                "Summarize.", "Hello.", provider="ollama", max_tokens=91
            )
        )

    assert len(requests) == 1


def test_blank_text_reply_budget_uses_default(
    monkeypatch: pytest.MonkeyPatch,
    completion_requests: list[httpx.Request],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("THERAPY_REPLY_MAX_TOKENS", " ")

    reply = asyncio.run(
        make_text_responder().respond(
            "Hello.", cast("TurnContext", {}), history=[], language="en"
        )
    )

    assert reply == "A compact answer."
    _assert_budget(completion_requests, reason="none", budget=512)


def test_text_reply_budget_uses_positive_override(
    monkeypatch: pytest.MonkeyPatch,
    completion_requests: list[httpx.Request],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("THERAPY_REPLY_MAX_TOKENS", "73")

    asyncio.run(
        make_text_responder().respond(
            "Hello.", cast("TurnContext", {}), history=[], language="en"
        )
    )

    _assert_budget(completion_requests, reason="none", budget=73)


@pytest.mark.parametrize("budget", [0, -1])
def test_text_reply_rejects_nonpositive_budget(
    budget: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("THERAPY_REPLY_MAX_TOKENS", str(budget))

    with pytest.raises(ValueError, match="positive"):
        make_text_responder()


@pytest.mark.parametrize("budget", [0, -1])
def test_session_summary_rejects_nonpositive_budget(
    budget: int,
    monkeypatch: pytest.MonkeyPatch,
    completion_requests: list[httpx.Request],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")

    with pytest.raises(ValueError, match="positive"):
        asyncio.run(
            summarizer.complete(
                "Summarize.", "Hello.", provider="ollama", max_tokens=budget
            )
        )

    assert completion_requests == []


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
