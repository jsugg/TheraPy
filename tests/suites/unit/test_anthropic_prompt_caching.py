"""Inspect Anthropic requests and meter interrupted replies without live traffic."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing
from typing import Any, cast

import httpx
import pytest
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage

from therapy import extensions
from therapy.dialogue import llm_transport, policy_completion
from therapy.dialogue.dispatch import ProviderNotAdmitted
from therapy.dialogue.policy import build_system_prompt, continuation_prompt_note
from therapy.dialogue.responder import (
    Message,
    complete_policy_reply,
    stream_policy_reply,
)
from therapy.extensions import LLMRoute, LLMUsageReport, RetentionPolicy, WorkerPolicy
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.memory_search import SEARCH_TOOL, MemorySearch

_MODEL = "claude-opus-5-5"
_ENDPOINT = "https://anthropic.invalid/v1/messages"
_BASE = build_system_prompt("luna", style="standard", register="neutral", crisis_country="BR")
_CACHE = {"type": "ephemeral"}
_HISTORY = [
    {"role": "user", "content": "I am tired."},
    {"role": "assistant", "content": "That sounds difficult."},
]
_USER = {"role": "user", "content": "It has been a long week."}
_PRIOR_USAGE = {
    "input_tokens": 31,
    "output_tokens": 1,
    "cache_creation_input_tokens": 120,
    "cache_read_input_tokens": 1450,
}


def _route(retention: RetentionPolicy | None) -> LLMRoute:
    return LLMRoute(
        "anthropic", _MODEL, api_key="test-key", base_url="https://anthropic.invalid",
        retention_policy=retention,
    )


def _sse(*events: Mapping[str, object]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def _start(model: str = _MODEL) -> dict[str, object]:
    return {
        "type": "message_start",
        "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "content": [],
            "model": model, "stop_reason": None, "stop_sequence": None, "usage": _PRIOR_USAGE,
        },
    }


_TEXT = {
    "type": "content_block_start", "index": 0,
    "content_block": {"type": "text", "text": "Rest is allowed."},
}
_STOP = {"type": "message_stop"}
_DELTA = {
    "type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
    "usage": {"output_tokens": 8},
}


class _InterruptedStream(httpx.AsyncByteStream):
    def __init__(self, ending: str) -> None:
        self.ending = ending
        self.waiting = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _sse(_start(), _TEXT)
        if self.ending == "cancel":
            self.waiting.set()
            await asyncio.Event().wait()
        elif self.ending == "error":
            yield _sse({"type": "error", "error": {"type": "overloaded_error"}})
        else:
            yield _sse(_DELTA, _STOP)


@pytest.mark.parametrize("ending", ["error", "cancel", "close", "stop", "unconfirmed"])
def test_anthropic_stream_meters_usage_once(monkeypatch: pytest.MonkeyPatch, ending: str) -> None:
    reports: list[LLMUsageReport] = []
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(record_llm_usage=reports.append),))

    async def run() -> None:
        wire = _InterruptedStream(ending)
        response = (
            httpx.Response(200, content=_sse(_start("different-model"), _STOP))
            if ending == "unconfirmed" else httpx.Response(200, stream=wire)
        )
        with llm_transport.llm_request_scope("owner", "chat"):
            async with aclosing(response), aclosing(
                policy_completion.stream_anthropic_sse_response(
                    response, _ENDPOINT, {"model": _MODEL}, expected_model=_MODEL, route=_route("standard"),
                )
            ) as stream:
                if ending == "unconfirmed":
                    with pytest.raises(ProviderNotAdmitted, match="did not confirm"):
                        await anext(stream)
                    return
                assert await anext(stream) == "Rest is allowed."
                if ending == "error":
                    with pytest.raises(policy_completion.ProviderRequestFailed):
                        await anext(stream)
                elif ending == "cancel":
                    pending = asyncio.create_task(anext(stream))
                    await asyncio.wait_for(wire.waiting.wait(), 2)
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending
                elif ending == "close":
                    await stream.aclose()
                else:
                    assert [text async for text in stream] == []

    asyncio.run(run())
    if ending == "unconfirmed":
        assert reports == []
        return
    assert len(reports) == 1
    report = reports[0]
    assert (report.account_id, report.purpose) == ("owner", "chat")
    assert (report.input_tokens, report.output_tokens) == (31, 8 if ending == "stop" else 1)
    assert (report.cache_creation_tokens, report.cache_read_tokens) == (120, 1450)


@pytest.fixture(autouse=True)
def reset_cache_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("THERAPY_TEST_MODE", "THERAPY_ANTHROPIC_PROMPT_CACHE", "THERAPY_ANTHROPIC_HISTORY_CACHE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def wire_requests(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if body.get("stream"):
            return httpx.Response(200, content=_sse(
                _start(), _TEXT, {"type": "content_block_stop", "index": 0}, _DELTA, _STOP,
            ), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={
            "model": _MODEL, "content": [_TEXT["content_block"]],
            "choices": [{"message": {"content": "Rest is allowed."}}],
            "usage": _PRIOR_USAGE,
        })

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return requests


def _care_requests(messages: list[Message], route: LLMRoute) -> None:
    async def run() -> None:
        try:
            assert await complete_policy_reply(lambda: messages, route) == "Rest is allowed."
            if route.provider == "anthropic":
                assert "".join([text async for text in stream_policy_reply(lambda: messages, route)]) == "Rest is allowed."
        finally:
            await llm_transport.close_llm_clients()

    asyncio.run(run())


def _cache_count(value: object) -> int:
    if isinstance(value, dict):
        obj = cast("dict[str, object]", value)
        return int("cache_control" in obj) + sum(map(_cache_count, obj.values()))
    if isinstance(value, list):
        return sum(map(_cache_count, cast("list[object]", value)))
    return 0


def _native_service(route: LLMRoute | None) -> Any:
    return pipeline.make_llm_service(route)


def _native_requests(route: LLMRoute | None, *params: dict[str, object]) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    async def fake_call(**body: object) -> AsyncIterator[object]:
        sent.append(body)
        async def events() -> AsyncIterator[object]:
            yield object()
        return events()

    async def run() -> None:
        service = _native_service(route)
        try:
            for request in params:
                stream = await service._create_message_stream(fake_call, request)
                assert len([event async for event in stream]) == 1
        finally:
            await service.cleanup()

    asyncio.run(run())
    return sent


@pytest.mark.parametrize("retention", ["standard", "zero_retention_cache_approved", "zero_retention", "local_only", None])
def test_care_and_native_gate_caching_by_retention(
    wire_requests: list[dict[str, Any]], retention: RetentionPolicy | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "0")
    route = _route(retention)
    conversation = [*_HISTORY, _USER]
    messages = [{"role": "system", "content": _BASE}, *conversation]
    _care_requests(messages, route)
    native = _native_requests(route, {"system": _BASE, "messages": conversation})
    cached = retention in {"standard", "zero_retention_cache_approved"}
    for body in [*wire_requests, *native]:
        assert _cache_count(body) == int(cached)
        assert body["system"] == ([{"type": "text", "text": _BASE, "cache_control": _CACHE}] if cached else _BASE)
        assert body["messages"] == conversation


@pytest.mark.parametrize("off", ["0", "false", "off", "no"])
def test_kill_switch_strips_existing_breakpoints_on_standard_and_local_routes(
    monkeypatch: pytest.MonkeyPatch, wire_requests: list[dict[str, Any]], off: str,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_PROMPT_CACHE", off)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    def local_key(_provider: str) -> str:
        return "test-key"

    monkeypatch.setattr(pipeline, "llm_key", local_key)
    _care_requests([{"role": "system", "content": _BASE}, _USER], _route("standard"))
    params: dict[str, object] = {
        "system": [{"type": "text", "text": _BASE, "cache_control": _CACHE}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi", "cache_control": _CACHE}]}],
        "tools": [{**SEARCH_TOOL, "cache_control": _CACHE}],
    }
    for route in (_route("standard"), None):
        (body,) = _native_requests(route, params)
        assert body["system"] == _BASE
        assert _cache_count(body) == 0
    assert all(_cache_count(body) == 0 for body in wire_requests)
    assert _cache_count(params) == 3


def _guarded_messages(about: str, continuation: str, emotion: str, *, anthropic: bool = True) -> list[Message]:
    return pipeline._guarded_reply_messages(  # pyright: ignore[reportPrivateUsage]
        _BASE, [{"role": "system", "content": "Superseded base"}, *_HISTORY,
                {"role": "system", "content": emotion}, _USER],
        about_person=about, continuation_note=continuation, separate_system_notes=anthropic,
    )


def test_stage_one_caches_identical_base_across_guarded_care_turns(
    monkeypatch: pytest.MonkeyPatch, wire_requests: list[dict[str, Any]],
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "0")
    for number in (1, 2):
        about = f"About this person, version {number}"
        continuation = continuation_prompt_note(f"Already said {number}", language="pt")
        emotion = f"The latest emotion observation {number}"
        _care_requests(_guarded_messages(about, continuation, emotion), _route("standard"))
        dynamic = "\n\n".join((about, continuation, emotion))
        for body in wire_requests[-2:]:
            assert body["system"] == [
                {"type": "text", "text": _BASE, "cache_control": _CACHE},
                {"type": "text", "text": dynamic},
            ]
            assert body["messages"] == [*_HISTORY, _USER]
    monkeypatch.setenv("THERAPY_ANTHROPIC_PROMPT_CACHE", "0")
    _care_requests(_guarded_messages(about, continuation, emotion), _route("standard"))
    assert all(body["system"] == f"{_BASE}\n\n{dynamic}" for body in wire_requests[-2:])
    _care_requests(
        _guarded_messages(about, continuation, emotion, anthropic=False),
        LLMRoute("openai_compatible", "local", base_url="https://openai.invalid/v1"),
    )
    assert wire_requests[-1]["messages"] == [
        {"role": "system", "content": "\n\n".join((_BASE, about, continuation))}, *_HISTORY,
        {"role": "system", "content": emotion}, _USER,
    ]


@pytest.mark.parametrize("last", ["user", "assistant", "single"])
def test_stage_two_moves_dynamic_note_only_after_a_final_user(
    monkeypatch: pytest.MonkeyPatch, wire_requests: list[dict[str, Any]], last: str,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    conversation = [*_HISTORY, _USER] if last == "user" else _HISTORY if last == "assistant" else [_USER]
    dynamic = "Current context, changed since the last turn."
    system = [{"type": "text", "text": _BASE}, {"type": "text", "text": dynamic}]
    _care_requests([{"role": "system", "content": _BASE}, {"role": "system", "content": dynamic}, *conversation],
                   _route("standard"))
    native = _native_requests(_route("standard"), {"system": system, "messages": conversation})
    for body in [*wire_requests, *native]:
        stable = {"type": "text", "text": _BASE, "cache_control": _CACHE}
        if last == "user":
            assert body["system"] == [stable]
            assert body["messages"] == [
                _HISTORY[0],
                {"role": "assistant", "content": [
                    {"type": "text", "text": _HISTORY[1]["content"], "cache_control": _CACHE},
                ]},
                _USER,
                {"role": "system", "content": dynamic},
            ]
        else:
            assert body["messages"] == conversation
            assert body["system"] == [stable, system[1]]


@pytest.mark.parametrize("existing", [2, 5])
def test_native_breakpoint_budget_counts_existing_markers(
    monkeypatch: pytest.MonkeyPatch, existing: int,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    text = {"type": "text", "text": "Earlier", "cache_control": _CACHE}
    params: dict[str, object] = {
        "system": [{"type": "text", "text": _BASE, "cache_control": _CACHE}],
        "tools": [{**SEARCH_TOOL, "cache_control": _CACHE}],
        "messages": [{"role": "user", "content": [text] * (existing - 2)}, _HISTORY[1], _USER],
    }
    (body,) = _native_requests(_route("standard"), params)
    assert _cache_count(body) == min(4, existing + 1)
    assert body["messages"][-2]["content"][-1]["cache_control"] == _CACHE
    assert _cache_count(params) == existing


def test_native_service_resolves_search_before_binding_thoughts() -> None:
    from anthropic.types.beta import (
        BetaRawContentBlockDeltaEvent,
        BetaRawContentBlockStartEvent,
        BetaSignatureDelta,
        BetaThinkingBlock,
    )
    from pipecat.processors.aggregators.llm_context import LLMSpecificMessage

    async def run() -> None:
        service = _native_service(_route("standard"))
        requests: list[dict[str, Any]] = []
        offered = True

        async def search(_asked: str) -> MemorySearch | None:
            async def find(_args: object) -> str:
                return "Earlier context"
            return MemorySearch(find) if offered else None

        async def call(**body: Any) -> AsyncIterator[object]:
            requests.append(body)
            async def events() -> AsyncIterator[object]:
                if len(requests) == 1:
                    yield BetaRawContentBlockStartEvent(
                        type="content_block_start", index=0,
                        content_block=BetaThinkingBlock(type="thinking", thinking="", signature=""),
                    )
                    yield BetaRawContentBlockDeltaEvent(
                        type="content_block_delta", index=0,
                        delta=BetaSignatureDelta(type="signature_delta", signature="sig1"),
                    )
                yield type("Event", (), {"type": "ping"})()
            return events()

        def invocation(messages: list[LLMContextMessage]) -> dict[str, object]:
            return cast("dict[str, object]", service._get_llm_invocation_params(LLMContext(messages=messages)))

        base = cast("LLMContextMessage", {"role": "system", "content": _BASE})
        user = cast("LLMContextMessage", _USER)
        note = cast("LLMContextMessage", {"role": "system", "content": "Current note"})
        messages = [
            base, note, user,
            LLMSpecificMessage("anthropic", {"type": "thought", "text": "", "signature": "sig1"}),
            cast("LLMContextMessage", _HISTORY[1]),
            cast("LLMContextMessage", {"role": "user", "content": "Tell me more."}),
        ]
        service.memory_search = search
        try:
            for earlier in ([base, note, user], messages, messages):
                stream = await service._create_message_stream(call, invocation(earlier))
                assert len([event async for event in stream]) == 1
                if len(requests) == 2:
                    offered = False
            assert requests[0]["system"] == [
                {"type": "text", "text": _BASE, "cache_control": _CACHE},
                {"type": "text", "text": "Current note"},
            ]
            assert requests[1]["system"] == requests[0]["system"]
            assert requests[1]["messages"][1]["content"][-1]["cache_control"] == _CACHE
            assert requests[0]["tools"] == [SEARCH_TOOL]
            assert requests[1]["tools"] == [SEARCH_TOOL]
            assert any(block["type"] == "thinking" for block in requests[1]["messages"][1]["content"])
            assert not requests[2].get("tools")
            assert not any(block["type"] == "thinking" for block in requests[2]["messages"][1]["content"])
            fingerprint = pipeline._anthropic_prefix_fingerprint  # pyright: ignore[reportPrivateUsage]
            assert fingerprint(requests[0]["system"], [], [_USER]) == fingerprint(
                f"{_BASE}\n\nCurrent note", [], [_USER],
            )
        finally:
            await service.cleanup()

    asyncio.run(run())


def test_installed_pipecat_reports_cache_tokens_separately(wire_requests: list[dict[str, Any]]) -> None:
    async def run() -> list[LLMTokenUsage]:
        service = _native_service(_route("standard"))
        recorded: list[LLMTokenUsage] = []

        async def record(usage: LLMTokenUsage) -> None:
            recorded.append(usage)

        service.start_llm_usage_metrics = record
        context = LLMContext(messages=cast("list[LLMContextMessage]", [
            {"role": "system", "content": _BASE}, _USER,
        ]))
        try:
            await service._process_context(context)
            return recorded
        finally:
            await service.cleanup()

    (usage,) = asyncio.run(run())
    assert (usage.prompt_tokens, usage.cache_creation_input_tokens, usage.cache_read_input_tokens) == (31, 120, 1450)
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    assert len(wire_requests) == 1


@pytest.mark.parametrize("has_history", [False, True], ids=["first-turn", "with-history"])
def test_native_stage_two_tool_round_extends_the_sent_prefix(
    monkeypatch: pytest.MonkeyPatch, has_history: bool,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    requests: list[dict[str, Any]] = []
    offered_tool: dict[str, object] = {
        "type": "tool_use", "id": "tool_1", "name": SEARCH_TOOL["name"], "input": {},
    }
    follow_up = _sse(_start(), _TEXT, {"type": "content_block_stop", "index": 0}, _DELTA, _STOP)
    first = _sse(
        _start(),
        {
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "signature_delta", "signature": "search-thought"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": offered_tool},
        {"type": "content_block_stop", "index": 1},
        {**_DELTA, "delta": {"stop_reason": "tool_use", "stop_sequence": None}},
        _STOP,
    )

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, content=first if len(requests) == 1 else follow_up,
                              headers={"content-type": "text/event-stream"})

    async def run() -> None:
        service = _native_service(_route("standard"))

        async def find(_arguments: Mapping[str, object]) -> str:
            return "Earlier context"

        async def search(_asked: str) -> MemorySearch:
            return MemorySearch(find)

        service.memory_search = search
        try:
            stream = await service._create_message_stream(service._client.beta.messages.create, {
                "model": _MODEL, "max_tokens": 128, "stream": True, "thinking": {"type": "adaptive"},
                "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": "Turn note"}],
                "messages": [*_HISTORY, _USER] if has_history else [_USER],
            })
            assert [event.type async for event in stream].count("content_block_start") == 1
        finally:
            await service.cleanup()

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    asyncio.run(run())
    original, continued = requests
    if has_history:
        assert original["messages"][-2:] == [_USER, {"role": "system", "content": "Turn note"}]
    else:
        assert original["messages"] == [_USER]
        assert original["system"][-1] == {"type": "text", "text": "Turn note"}
    assert continued["system"] == original["system"]
    assert continued["messages"][:-2] == original["messages"]
    thought, tool = continued["messages"][-2]["content"]
    assert thought["signature"] == "search-thought"
    assert tool["id"] == "tool_1"
    assert continued["messages"][-1]["content"][0]["tool_use_id"] == "tool_1"
    assert _cache_count(continued) <= 4


def test_care_route_none_with_zero_retention_never_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue.anthropic_cache import anthropic_request_with_cache
    from therapy.dialogue.dispatch import active_admitted_provider
    from therapy.extensions import CapturePolicy, ProviderIdentity
    from therapy.observability.capture_policy import capture_scope

    payload: dict[str, object] = {
        "model": _MODEL,
        "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": "Dynamic note"}],
        "messages": [_USER],
    }

    # Case 1: Care admitted provider with zero_retention and route=None -> MUST NOT cache.
    zero_identity = ProviderIdentity(_ENDPOINT, _MODEL, "zero_retention")
    token = active_admitted_provider.set(zero_identity)
    try:
        zero_req = anthropic_request_with_cache(payload, route=None)
    finally:
        active_admitted_provider.reset(token)
    assert _cache_count(zero_req) == 0
    assert zero_req["system"] == f"{_BASE}\n\nDynamic note"

    # Case 2: Care metadata_only scope with THERAPY_LLM_RETENTION_POLICY=zero_retention and route=None.
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", "zero_retention")
    with capture_scope(CapturePolicy(True, "care_reply", "rev-1"), "rev-1"):
        scoped_zero = anthropic_request_with_cache(payload, route=None)
    assert _cache_count(scoped_zero) == 0

    # Case 3: Care metadata_only scope with zero_retention_cache_approved -> caches safely.
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", "zero_retention_cache_approved")
    with capture_scope(CapturePolicy(True, "care_reply", "rev-1"), "rev-1"):
        scoped_ok = anthropic_request_with_cache(payload, route=None)
    assert _cache_count(scoped_ok) == 1

    # Case 4: Unrestricted local direct key (no route, no Care scope, no env retention) -> caches.
    monkeypatch.delenv("THERAPY_LLM_RETENTION_POLICY", raising=False)
    local_req = anthropic_request_with_cache(payload, route=None)
    assert _cache_count(local_req) == 1


def test_stage_two_falls_back_to_stage_one_on_claude_4_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue.anthropic_cache import anthropic_request_with_cache

    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    payload: dict[str, object] = {
        "model": "claude-sonnet-4-6",
        "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": "Dynamic note"}],
        "messages": [*_HISTORY, _USER],
    }
    sonnet4_route = LLMRoute(
        "anthropic", "claude-sonnet-4-6", api_key="test-key", retention_policy="standard",
    )
    req4 = anthropic_request_with_cache(payload, sonnet4_route)
    assert req4["system"] == [
        {"type": "text", "text": _BASE, "cache_control": _CACHE},
        {"type": "text", "text": "Dynamic note"},
    ]
    assert all(msg["role"] != "system" for msg in cast("list[dict[str, object]]", req4["messages"]))

    # Supported Claude 5 model uses Stage 2 trailing role='system' after the user turn.
    payload5 = {**payload, "model": "claude-opus-5-5"}
    req5 = anthropic_request_with_cache(payload5, _route("standard"))
    assert req5["system"] == [{"type": "text", "text": _BASE, "cache_control": _CACHE}]
    assert cast("list[dict[str, object]]", req5["messages"])[-1] == {
        "role": "system", "content": "Dynamic note",
    }


def test_native_kill_switch_preserves_original_pipecat_prompt_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.adapters.services.anthropic_adapter import AnthropicLLMAdapter

    async def run() -> None:
        base_messages = cast("list[LLMContextMessage]", [
            {"role": "system", "content": _BASE},
            {"role": "system", "content": "Opening memory note"},
            _USER,
        ])
        expected = AnthropicLLMAdapter().get_llm_invocation_params(
            LLMContext(messages=list(base_messages)), enable_prompt_caching=False,
        )

        # Disabled via kill switch
        monkeypatch.setenv("THERAPY_ANTHROPIC_PROMPT_CACHE", "0")
        service_off = _native_service(_route("standard"))
        try:
            params_off = service_off._get_llm_invocation_params(LLMContext(messages=list(base_messages)))
        finally:
            await service_off.cleanup()
        assert params_off["system"] == expected["system"]
        assert params_off["messages"] == expected["messages"]

        # Disabled via zero_retention route
        monkeypatch.setenv("THERAPY_ANTHROPIC_PROMPT_CACHE", "1")
        service_zdr = _native_service(_route("zero_retention"))
        try:
            params_zdr = service_zdr._get_llm_invocation_params(LLMContext(messages=list(base_messages)))
        finally:
            await service_zdr.cleanup()
        assert params_zdr["system"] == expected["system"]
        assert params_zdr["messages"] == expected["messages"]

    asyncio.run(run())


def test_typed_care_anthropic_request_keeps_stable_base_separate_from_dynamic_context(
    wire_requests: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "0")
    from therapy.dialogue.responder import (
        _AnthropicResponder,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge.context import TurnContext

    responder = _AnthropicResponder(_MODEL, route=_route("standard"))

    async def run() -> None:
        ctx1 = cast(TurnContext, {"about_person": "Profile A", "note": "Memory A"})
        ctx2 = cast(TurnContext, {"about_person": "Profile B", "note": "Memory B"})
        await responder.respond("Hello", ctx1, history=[], language="en", persona="luna")
        await responder.respond("Next", ctx2, history=list(_HISTORY), language="en", persona="luna")

    asyncio.run(run())
    assert len(wire_requests) == 2
    first_sys, second_sys = wire_requests[0]["system"], wire_requests[1]["system"]
    assert isinstance(first_sys, list)
    assert isinstance(second_sys, list)
    assert first_sys[0] == second_sys[0]
    assert first_sys[0]["cache_control"] == _CACHE
    assert "Profile A" not in first_sys[0]["text"]
    assert "Memory A" not in first_sys[0]["text"]
    assert "Profile A" in first_sys[1]["text"]
    assert "Memory A" in first_sys[1]["text"]
    assert "cache_control" not in first_sys[1]
    assert "Profile B" in second_sys[1]["text"]
    assert "Memory B" in second_sys[1]["text"]


def test_retry_transcript_shares_the_four_breakpoint_budget() -> None:
    from therapy.dialogue.anthropic_cache import anthropic_request_with_cache

    payload = {"system": _BASE, "messages": [_USER], "tools": [{**SEARCH_TOOL, "cache_control": _CACHE}] * 4}
    request = anthropic_request_with_cache(payload, _route("standard"), cache_user=True)
    assert _cache_count(request) == 4
    assert _cache_count(request["system"]) == 1
    assert _cache_count(request["messages"]) == 1
    assert _cache_count(request["tools"]) == 2
    assert _cache_count(payload["tools"]) == 4
    assert _cache_count(payload["messages"]) == 0
    assert _cache_count(anthropic_request_with_cache(payload, _route("zero_retention"), cache_user=True)) == 0
