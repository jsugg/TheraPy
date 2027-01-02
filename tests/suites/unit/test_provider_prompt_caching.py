"""Inspect the outgoing SDK and HTTP requests without contacting providers."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from typing import Any, cast

import httpx
import pytest
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage

from therapy import extensions
from therapy.dialogue import llm_transport
from therapy.dialogue.policy import continuation_prompt_note
from therapy.dialogue.responder import (
    complete_policy_reply,
    make_text_responder,
    stream_policy_reply,
)
from therapy.extensions import LLMRoute, WorkerPolicy
from therapy.integrations.pipecat import pipeline
from therapy.knowledge import distill
from therapy.knowledge.context import RECENT_MARKER, TurnContext
from therapy.memory import summarizer

_OPENAI = LLMRoute("openai_compatible", "gpt-4o-mini", api_key="test", retention_policy="standard")
_ROUTER = LLMRoute("openrouter", "anthropic/claude-opus-5-5", api_key="test", retention_policy="standard")
_HISTORY = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
_MESSAGES = [{"role": "system", "content": "Persona"}, *_HISTORY, {"role": "user", "content": "Now"}]
_CACHE = {"type": "ephemeral"}


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    for key in (
        "THERAPY_TEST_MODE", "THERAPY_ANTHROPIC_PROMPT_CACHE", "THERAPY_ANTHROPIC_HISTORY_CACHE",
        "THERAPY_OPENAI_PROMPT_CACHE", "THERAPY_LLM_RETENTION_POLICY", "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    requests: list[dict[str, Any]] = []

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if body.get("stream"):
            event = {"model": body["model"], "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}]}
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())
        if "system" in body:
            answer = "[" if len(requests) < 3 else "[]"
            return httpx.Response(200, json={
                "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": answer}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 1},
            })
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    return requests


@pytest.mark.parametrize("routed", [False, True])
def test_distill_caches_transcript_only_on_retries(
    monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]], routed: bool,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    transcript = "A long conversation. " * 7000
    if routed:
        route = LLMRoute("anthropic", "claude-opus-5-5", api_key="test", retention_policy="standard", max_tokens=3210)
        policy = WorkerPolicy(resolve_llm=lambda _owner, _purpose: route)
        monkeypatch.setattr(extensions, "_worker_policies", (policy,))

    async def run() -> None:
        try:
            assert await distill._extract_with_retry(  # pyright: ignore[reportPrivateUsage]
                distill.extract_candidates, transcript, [], [], "session",
            ) == []
            assert await distill.extract_candidates("Next", []) == []
        finally:
            await llm_transport.close_llm_clients()

    asyncio.run(run())
    assert [body["max_tokens"] for body in sent] == [3210 if routed else 4000] * 4
    cached = [{"type": "text", "text": transcript, "cache_control": _CACHE}]
    assert [body["messages"][0]["content"] for body in sent] == [transcript, cached, cached, "Next"]
    assert all(body["system"][0]["cache_control"] == _CACHE for body in sent)


@pytest.mark.parametrize("off", [None, "THERAPY_ANTHROPIC_PROMPT_CACHE", "THERAPY_LLM_RETENTION_POLICY"])
def test_direct_background_system_cache(
    monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]], off: str | None,
) -> None:
    if off:
        monkeypatch.setenv(off, "zero_retention" if off.endswith("POLICY") else "0")
    asyncio.run(summarizer.complete("Persona", "Text", provider="anthropic"))
    assert sent[0]["system"] == ("Persona" if off else [{"type": "text", "text": "Persona", "cache_control": _CACHE}])
    assert sent[0]["messages"] == [{"role": "user", "content": "Text"}]
    asyncio.run(summarizer.complete("Persona", "Text", provider="anthropic", cache_user=True))
    if off:
        assert sent[1] == sent[0]
    else:
        assert sent[1]["messages"][0]["content"] == [{"type": "text", "text": "Text", "cache_control": _CACHE}]


async def _typed(route: LLMRoute | None) -> None:
    responder = make_text_responder(route)
    try:
        for clock in ("10:11", "10:12"):
            note = (
                f"{RECENT_MARKER}\nIt is now {clock} for the user. Use this to place dates. "
                "Do not remark on the hour unless the user does.\n1. Earlier conversation."
            )
            context = cast(TurnContext, {"note": note, "about_person": f"Ana {clock}"})
            assert await responder.respond("Now", context, history=list(_HISTORY), language="en") == "OK"
    finally:
        await llm_transport.close_llm_clients()


@pytest.mark.parametrize("route", [
    None, _OPENAI, _ROUTER,
    replace(_ROUTER, retention_policy="zero_retention_cache_approved", base_url="https://eu.openrouter.ai/api/v1"),
])
def test_typed_prefix_stays_stable_across_clock_changes(
    monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]], route: LLMRoute | None,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "openai_compatible")
    asyncio.run(_typed(route))
    for body, clock in zip(sent, ("10:11", "10:12"), strict=True):
        messages = body["messages"]
        assert messages[-1] == _MESSAGES[-1]
        assert messages[1:3] == _HISTORY
        prefix = messages[0]["content"]
        if route and route.provider == "openrouter":
            assert "prompt_cache_key" not in body
            assert messages[1:] == _MESSAGES[1:]
            assert prefix[0] == sent[0]["messages"][0]["content"][0]
            assert prefix[0]["cache_control"] == _CACHE
            assert len(prefix) == 2
            assert set(prefix[1]) == {"type", "text"}
            assert prefix[1]["type"] == "text"
            dynamic = prefix[1]["text"]
            prefix = prefix[0]["text"]
        else:
            assert re.fullmatch(r"therapy:[0-9a-f]{24}", body["prompt_cache_key"])
            assert body["prompt_cache_key"] == sent[0]["prompt_cache_key"]
            assert messages[:3] == sent[0]["messages"][:3]
            assert [m["role"] for m in messages] == ["system", "user", "assistant", "system", "user"]
            dynamic = messages[-2]["content"]
        assert f"It is now {clock}" in dynamic
        assert f"Ana {clock}" in dynamic
        assert RECENT_MARKER in prefix
        assert "Earlier conversation." in prefix
        assert "It is now" not in prefix
        assert "Ana " not in prefix


@pytest.mark.parametrize(("route", "switch"), [
    (replace(_OPENAI, base_url="https://api.openai.com.example/v1"), None),
    (replace(_OPENAI, retention_policy="zero_retention"), None),
    (replace(_OPENAI, retention_policy=None), None),
    (replace(_OPENAI, provider="ollama", base_url="http://localhost:11434/v1"), None),
    (_OPENAI, "THERAPY_OPENAI_PROMPT_CACHE"),
    (_ROUTER, "THERAPY_ANTHROPIC_PROMPT_CACHE"),
    (replace(_ROUTER, retention_policy="zero_retention"), None),
    (replace(_ROUTER, retention_policy=None), None),
    (replace(_ROUTER, model_revision="openai/gpt-4o"), None),
    (replace(_ROUTER, base_url="https://notopenrouter.ai/v1"), None),
])
def test_ineligible_requests_keep_single_system_layout(
    monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]], route: LLMRoute, switch: str | None,
) -> None:
    if switch:
        monkeypatch.setenv(switch, " OFF ")
    asyncio.run(_typed(route))
    for body in sent:
        assert "prompt_cache_key" not in body
        assert "cache_control" not in json.dumps(body)
        assert "Ana " in body["messages"][0]["content"]
        assert body["messages"][1:] == [*_HISTORY, _MESSAGES[-1]]


@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-5", "anthropic/claude-opus-4-7", _ROUTER.model])
def test_router_stage_one_only(
    monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]], model: str,
) -> None:
    if model == _ROUTER.model:
        monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "no")
    asyncio.run(_typed(replace(_ROUTER, model=model)))
    for body in sent:
        assert body["messages"][0]["content"][0]["cache_control"] == _CACHE
        assert json.dumps(body).count("cache_control") == 1
        assert body["messages"][-3:] == [*_HISTORY, _MESSAGES[-1]]


async def _stream_requests(route: LLMRoute | None) -> None:
    service = cast(Any, pipeline.make_llm_service(route))
    try:
        assert "".join([s async for s in stream_policy_reply(lambda: list(_MESSAGES), route)]) == "OK"
        context = LLMContext(messages=cast("list[LLMContextMessage]", list(_MESSAGES)))
        stream = await service.get_chat_completions(context)
        assert len([c async for c in stream]) == 1
    finally:
        await service.cleanup()
        await llm_transport.close_llm_clients()


@pytest.mark.parametrize("route", [_OPENAI, _ROUTER, replace(_ROUTER, retention_policy="zero_retention")])
def test_policy_stream_and_pipecat_send_same_cache_parameters(
    sent: list[dict[str, Any]], route: LLMRoute,
) -> None:
    asyncio.run(_stream_requests(route))
    assert len(sent) == 2
    for body in sent:
        if route.provider == "openai_compatible":
            assert body["prompt_cache_key"] == sent[0]["prompt_cache_key"]
        elif route.retention_policy == "standard":
            assert body["messages"][0]["content"][0]["cache_control"] == _CACHE
            assert body["messages"][2]["content"][0]["cache_control"] == _CACHE
        else:
            assert body["messages"] == _MESSAGES
            assert "prompt_cache_key" not in body


@pytest.mark.parametrize("provider", ["openai_compatible", "openrouter"])
@pytest.mark.parametrize("retention", ["standard", "zero_retention"])
def test_direct_core_background_and_voice(
    monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]], provider: str, retention: str,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("THERAPY_LLM_MODEL", _OPENAI.model if provider == "openai_compatible" else _ROUTER.model)
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", retention)

    async def run() -> None:
        assert await summarizer.complete("Persona", "Now") == "OK"
        assert await complete_policy_reply(lambda: list(_MESSAGES)) == "OK"
        await _stream_requests(None)

    asyncio.run(run())
    assert len(sent) == 4
    for body in sent:
        if retention == "zero_retention":
            assert "prompt_cache_key" not in body
            assert "cache_control" not in json.dumps(body)
        elif provider == "openai_compatible":
            assert body["prompt_cache_key"] == sent[0]["prompt_cache_key"]
        else:
            assert body["messages"][0]["content"][0]["cache_control"] == _CACHE


def test_direct_router_requires_cacheable_retention(
    monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "openrouter")
    monkeypatch.setenv("THERAPY_LLM_MODEL", _ROUTER.model)
    asyncio.run(_typed(None))
    assert all("cache_control" not in json.dumps(body) for body in sent)


@pytest.mark.parametrize("route", [_OPENAI, _ROUTER])
def test_mid_conversation_voice_note_stays_in_place(sent: list[dict[str, Any]], route: LLMRoute) -> None:
    note = {"role": "system", "content": "Current voice note"}
    messages = [*_MESSAGES[:-1], note, _MESSAGES[-1]]

    async def run() -> None:
        try:
            assert await complete_policy_reply(lambda: messages, route) == "OK"
        finally:
            await llm_transport.close_llm_clients()

    asyncio.run(run())
    wire = sent[0]["messages"]
    assert wire[1:] == [*_HISTORY, note, _MESSAGES[-1]]
    assert messages == [*_MESSAGES[:-1], note, _MESSAGES[-1]]


def test_direct_ollama_never_gets_host_specific_options(
    monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]],
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://api.openai.com/v1")
    asyncio.run(_typed(None))
    for body in sent:
        assert "prompt_cache_key" not in body
        assert "Ana " in body["messages"][0]["content"]
        assert body["messages"][1:] == [*_HISTORY, _MESSAGES[-1]]


@pytest.mark.parametrize("route", [_OPENAI, _ROUTER])
def test_guarded_voice_continuation_preserves_prefix(route: LLMRoute, sent: list[dict[str, Any]]) -> None:
    continuation = continuation_prompt_note("Already spoken.", language="en")
    notes = [("Profile A", ""), ("Profile B", ""), ("Profile B", continuation)]

    async def run() -> None:
        service = cast(Any, pipeline.make_llm_service(route))
        try:
            for profile, cue in notes:
                messages = pipeline._guarded_reply_messages(  # pyright: ignore[reportPrivateUsage]
                    "Persona", list(_MESSAGES), about_person=profile, continuation_note=cue,
                    separate_system_notes=pipeline._separate_system_notes(route),  # pyright: ignore[reportPrivateUsage]
                )
                context = LLMContext(messages=cast("list[LLMContextMessage]", messages))
                stream = await service.get_chat_completions(context)
                assert len([chunk async for chunk in stream]) == 1
        finally:
            await service.cleanup()

    asyncio.run(run())
    for body, (profile, cue) in zip(sent, notes, strict=True):
        dynamic = "\n\n".join(filter(None, [profile, cue]))
        messages = body["messages"]
        if route.provider == "openrouter":
            assert messages[0]["content"] == [
                {"type": "text", "text": "Persona", "cache_control": _CACHE},
                {"type": "text", "text": dynamic},
            ]
            assert messages[1:] == _MESSAGES[1:]
        else:
            assert messages == [*_MESSAGES[:-1], {"role": "system", "content": dynamic}, _MESSAGES[-1]]
            assert body["prompt_cache_key"] == sent[0]["prompt_cache_key"]


@pytest.mark.parametrize("route", [
    _OPENAI, _ROUTER, replace(_ROUTER, model_revision="openai/gpt-4o"),
    replace(_OPENAI, provider="ollama"), replace(_OPENAI, base_url="https://api.openai.com.invalid/v1"),
    replace(_ROUTER, retention_policy="zero_retention"), replace(_OPENAI, retention_policy="zero_retention"),
])
def test_voice_separates_notes_only_for_eligible_routes(
    route: LLMRoute, monkeypatch: pytest.MonkeyPatch,
) -> None:
    separate = pipeline._separate_system_notes  # pyright: ignore[reportPrivateUsage]
    assert separate(route) == (route in (_OPENAI, _ROUTER))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    assert not separate(route)
    monkeypatch.delenv("THERAPY_TEST_MODE")
    monkeypatch.setenv("THERAPY_OPENAI_PROMPT_CACHE", "0")
    monkeypatch.setenv("THERAPY_ANTHROPIC_PROMPT_CACHE", "no")
    assert not separate(route)
