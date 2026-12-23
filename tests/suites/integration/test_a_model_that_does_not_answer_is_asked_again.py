"""A model that does not answer is asked again before anything is said.

The first failed request used to end the reply, in the companion's own voice: "I lost my words
for a moment. Could you say that again?", for words already recognised and stored.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, cast

import httpx
import pytest
from openai import APIConnectionError, APIStatusError
from pipecat.processors.aggregators.llm_context import LLMContext

from therapy.dialogue import policy_completion
from therapy.dialogue.policy_completion import (
    ProviderRequestFailed,
    ask_until_it_answers,
)
from therapy.extensions import InferenceRouteUnavailable, ProviderQuotaOrAuthError
from therapy.integrations.pipecat import pipeline

_REQUEST = httpx.Request("POST", "https://model.test/v1/chat/completions")


def _status(code: int, body: dict[str, object] | None = None) -> APIStatusError:
    return APIStatusError("refused", response=httpx.Response(code, request=_REQUEST), body=body)


def _unreachable(cause: Exception) -> APIConnectionError:
    error = APIConnectionError(request=_REQUEST)
    error.__cause__ = cause
    return error


@pytest.fixture(autouse=True)
def no_pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    real = asyncio.sleep

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        await real(0)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    return slept


def _failing(errors: list[Exception], asked: list[int]) -> Callable[[], Any]:
    async def ask() -> str:
        asked.append(1)
        if len(asked) <= len(errors):
            raise errors[len(asked) - 1]
        return "the reply"

    return ask


@pytest.mark.parametrize("error", [
    _status(500), _status(503), _status(529), _status(429), _unreachable(httpx.ConnectError("no route")),
    ProviderRequestFailed(502), ProviderRequestFailed(None),
], ids=["500", "503", "overloaded", "rate", "unreachable", "policy-502", "policy-unreachable"])
def test_a_failure_that_can_pass_is_asked_again(error: Exception, no_pauses: list[float]) -> None:
    """Mutation: raise the first failure -> RED."""
    asked: list[int] = []
    again: list[int] = []

    reply = asyncio.run(ask_until_it_answers(_failing([error] * 7, asked), failed=lambda: again.append(1)))

    assert (reply, len(asked), len(again)) == ("the reply", 8, 7)
    assert no_pauses == [0.5, 1.0, 2.0, 4.0, 5.0, 5.0, 5.0]


@pytest.mark.parametrize("error", [
    _status(400), _status(401), _status(404), _status(429, {"code": "insufficient_quota"}),
    _unreachable(InferenceRouteUnavailable("credential_unavailable")), ProviderQuotaOrAuthError(429),
    InferenceRouteUnavailable("multiple_routes"), ProviderRequestFailed(400), ValueError("ours"),
], ids=["400", "401", "404", "quota", "no-credential", "denied", "no-route", "policy-400", "bug"])
def test_an_answer_is_not_asked_for_again(error: Exception) -> None:
    """Mutation: ask again whatever it said -> RED."""
    asked: list[int] = []
    with pytest.raises(type(error)):
        asyncio.run(ask_until_it_answers(_failing([error] * 3, asked)))
    assert len(asked) == 1


def test_a_model_that_never_answers_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: ask without end -> RED, a request that never returns."""
    monkeypatch.setattr(policy_completion, "ASK_AGAIN_FOR_S", 0.05)
    asked: list[int] = []

    async def scenario() -> None:
        await asyncio.wait_for(ask_until_it_answers(_failing([_status(503)] * 10**6, asked)), 5)

    with pytest.raises(APIStatusError):
        asyncio.run(scenario())
    assert len(asked) > 1


@pytest.mark.parametrize("provider", ["openai_compatible", "openrouter", "ollama", "anthropic"])
def test_every_voice_model_service_asks_again(monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    """The shipped services, at the request each one opens its stream with."""
    monkeypatch.setenv("THERAPY_LLM", provider)
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "a-key")
    seen: list[httpx.Request] = []

    async def scenario() -> tuple[object, int]:
        service = cast(Any, pipeline.make_llm_service())
        again: list[int] = []
        service.asked_again = lambda: again.append(1)

        def answer(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if len(seen) <= 2:
                return httpx.Response(503, request=request)
            return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, text="")

        service._client._client._transport = httpx.MockTransport(answer)
        service._client._client._mounts = {}
        try:
            if provider == "anthropic":
                stream = await service._create_message_stream(service._client.beta.messages.create, {
                    "model": "a-model", "max_tokens": 10, "stream": True,
                    "messages": [{"role": "user", "content": "Are you there?"}],
                })
            else:
                stream = await service.get_chat_completions(
                    LLMContext(messages=[{"role": "user", "content": "Are you there?"}])
                )
            return stream, len(again)
        finally:
            await service._client.close()

    stream, again = asyncio.run(scenario())
    assert stream is not None
    assert (len(seen), again) == (3, 2)
