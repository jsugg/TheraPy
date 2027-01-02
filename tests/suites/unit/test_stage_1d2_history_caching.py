# pyright: reportPrivateUsage=false
"""Stage 1D-2 full conversation prompt caching, context splitting, SER alignment, and SignedThoughtAdapter."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMSpecificMessage,
)

from tests.utils.fake_ser import ser_record
from therapy import llm_defaults
from therapy.dialogue import llm_transport, policy_completion
from therapy.dialogue.anthropic_cache import anthropic_request_with_cache
from therapy.dialogue.dispatch import active_admitted_provider
from therapy.dialogue.policy import (
    build_system_prompt,
    plain_text_reply_note,
    reply_language_reminder,
)
from therapy.dialogue.responder import (
    _AnthropicResponder,
)
from therapy.extensions import LLMRoute, ProviderIdentity, RetentionPolicy
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.dialogue_context import DialogueContext
from therapy.knowledge.context import (
    _RECENT_FOOTER,
    MEMORY_MARKER,
    RECENT_MARKER,
    ContextAssembler,
    ContextBudget,
    TurnContext,
    has_recent_clock_line,
    split_recent_conversations_block,
)
from therapy.knowledge.memory_search import (
    SEARCH_TOOL,
    MemorySearch,
    active_memory_search,
)
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.observability.capture_policy import CapturePolicy, capture_scope
from therapy.perception.ser_adapter import (
    Reading,
    align_context_lines_for_trailing_note,
    context_line,
)

pytestmark = pytest.mark.unit

_MODEL = "claude-opus-5-5"
_ENDPOINT = "https://anthropic.invalid/v1/messages"
_BASE = build_system_prompt("luna", style="standard", register="neutral", crisis_country="BR")
_CACHE = {"type": "ephemeral"}
_U1 = {"role": "user", "content": "Oi Luna, hoje foi puxado."}
_A1 = {"role": "assistant", "content": "Oi Ana. O que mais pesou no seu dia?"}
_U2 = {"role": "user", "content": "Dormi super mal e o trabalho acumulou."}
_A2 = {"role": "assistant", "content": "Dormir mal deixa tudo mais pesado."}
_U3 = {"role": "user", "content": "Vou tentar desacelerar hoje."}


def _route(
    retention: RetentionPolicy | None = "standard",
    *,
    model: str = _MODEL,
    thinking_mode: str = "off",
    credential_ref: str | None = "anth-1",
    credential_pool: bool = False,
) -> LLMRoute:
    return LLMRoute(
        "anthropic",
        model,
        api_key="test-key",
        base_url="https://anthropic.invalid",
        retention_policy=retention,
        thinking_mode=cast(Any, thinking_mode),
        credential_ref=credential_ref,
        credential_pool=credential_pool,
    )


def _cache_count(value: object) -> int:
    if isinstance(value, dict):
        obj = cast("dict[str, object]", value)
        return int("cache_control" in obj) + sum(map(_cache_count, obj.values()))
    if isinstance(value, list):
        return sum(map(_cache_count, cast("list[object]", value)))
    return 0


def _recent_block(hhmm: str) -> str:
    return (
        f"{RECENT_MARKER}\n"
        f"It is now Monday 29 December 2026, {hhmm} for the user. Use this to place dates. "
        "Do not remark on the hour unless the user does.\n"
        '1. Sunday 28 December 2026, 20:00 "Rotina": Conversamos sobre descanso.\n'
        f"{_RECENT_FOOTER}"
    )


def _memory_note(hhmm: str) -> str:
    return f"{MEMORY_MARKER}\n\n# Standing\n- Prefers tea\n\n{_recent_block(hhmm)}"


def _sse(*events: Mapping[str, object]) -> bytes:
    return "".join(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events).encode()


def _start(model: str = _MODEL) -> dict[str, object]:
    return {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": model,
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 50, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1600},
        },
    }


def _ok_sse(text: str = "Estou aqui com você.", *, sig: str | None = None, model: str = _MODEL) -> bytes:
    events: list[Mapping[str, object]] = [_start(model)]
    idx = 0
    if sig is not None:
        events.extend([
            {"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
            {"type": "content_block_delta", "index": idx, "delta": {"type": "signature_delta", "signature": sig}},
            {"type": "content_block_stop", "index": idx},
        ])
        idx += 1
    events.extend([
        {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": text}},
        {"type": "content_block_stop", "index": idx},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 12}},
        {"type": "message_stop"},
    ])
    return _sse(*events)


@pytest.fixture(autouse=True)
def reset_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "THERAPY_TEST_MODE",
        "THERAPY_ANTHROPIC_PROMPT_CACHE",
        "THERAPY_ANTHROPIC_HISTORY_CACHE",
        "THERAPY_RECENT_CONVERSATIONS_MAX_CHARS",
        "THERAPY_LLM_MODEL",
        "THERAPY_LLM_MODEL_REVISION",
    ):
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. policy_completion.py route=None model injection
# ---------------------------------------------------------------------------


def test_policy_completion_injects_admitted_model_before_stage_1d2_when_route_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        if body.get("stream"):
            return httpx.Response(
                200,
                content=_ok_sse(model=str(body["model"])),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json={
            "model": body["model"],
            "content": [{"type": "text", "text": "Estou aqui com você."}],
            "usage": {"input_tokens": 50, "output_tokens": 10},
        })

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    sys_msgs = [
        {"role": "system", "content": _BASE},
        {"role": "system", "content": "About the person: Ana."},
    ]
    conv = [dict(_U1), dict(_A1), dict(_U2)]

    async def run(model_name: str) -> None:
        identity = ProviderIdentity(_ENDPOINT, model_name, "standard")
        tok = active_admitted_provider.set(identity)
        try:
            with capture_scope(CapturePolicy(True, "care_reply", "rev-1"), "rev-1"):
                text = await policy_completion.messages_with_metadata(
                    _ENDPOINT, sys_msgs, conv, max_tokens=128, route=None, api_key="k-test",
                )
                assert text == "Estou aqui com você."
                streamed = "".join([
                    chunk async for chunk in policy_completion.stream_messages_with_metadata(
                        _ENDPOINT, sys_msgs, conv, max_tokens=128, route=None, api_key="k-test",
                    )
                ])
                assert streamed == "Estou aqui com você."
        finally:
            active_admitted_provider.reset(tok)
            await llm_transport.close_llm_clients()

    # Claude 5.5 via route=None MUST activate Stage 1D-2 (both non-streaming and streaming)!
    asyncio.run(run("claude-opus-5-5"))
    assert len(captured) == 2
    for body in captured:
        assert body["model"] == "claude-opus-5-5"
        assert body["system"] == [{"type": "text", "text": _BASE, "cache_control": _CACHE}]
        assert body["messages"][-1] == {"role": "system", "content": "About the person: Ana."}
        assert body["messages"][1]["content"][-1]["cache_control"] == _CACHE

    # Claude 4.6 via route=None MUST safely fall back to Stage 1!
    captured.clear()
    asyncio.run(run("claude-sonnet-4-6"))
    assert len(captured) == 2
    for body in captured:
        assert body["model"] == "claude-sonnet-4-6"
        assert len(body["system"]) == 2
        assert all(m["role"] != "system" for m in body["messages"])


# ---------------------------------------------------------------------------
# 2. context.py ContextBudget bounds & split_recent_conversations_block
# ---------------------------------------------------------------------------


def test_context_budget_validates_recent_chars_and_splits_clock_out_of_recent_block() -> None:
    with pytest.raises(ValueError, match="recent_chars"):
        ContextBudget(recent_chars=100)
    with pytest.raises(ValueError, match="recent_chars"):
        ContextBudget(recent_chars=50_000)
    with pytest.raises(ValueError, match="recent_chars_local"):
        ContextBudget(recent_chars_local=50)
    with pytest.raises(ValueError, match="recent_chars_local"):
        ContextBudget(recent_chars_local=10_000)

    n1 = _memory_note("01:00")
    n2 = _memory_note("01:05")
    recent1, rem1 = split_recent_conversations_block(n1)
    recent2, rem2 = split_recent_conversations_block(n2)
    assert recent1 is not None
    assert recent1 == recent2
    assert recent1.startswith(RECENT_MARKER)
    assert "It is now " not in recent1
    assert "01:00" not in recent1
    assert "Rotina" in recent1
    assert "It is now Monday 29 December 2026, 01:00 for the user." in rem1
    assert "It is now Monday 29 December 2026, 01:05 for the user." in rem2
    assert "Prefers tea" in rem1
    assert RECENT_MARKER not in rem1


def test_stage_1d2_caches_stable_recent_in_system_and_keeps_clock_post_breakpoint_across_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    route = _route("standard")

    # Turn 1 (single user turn) + Turn 2 (1 min later) + Turn 3 (2 min later) on Care guarded path!
    def build_care_turn(hhmm: str, conversation: list[dict[str, object]]) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": _MODEL,
            "system": [
                {"type": "text", "text": _BASE},
                {"type": "text", "text": f"About the person: Ana.\n\n{_memory_note(hhmm)}"},
            ],
            "messages": conversation,
            "max_tokens": 128,
        }
        return anthropic_request_with_cache(payload, route)

    t1 = build_care_turn("01:00", [dict(_U1)])
    t2 = build_care_turn("01:01", [dict(_U1), dict(_A1), dict(_U2)])
    t3 = build_care_turn("01:02", [dict(_U1), dict(_A1), dict(_U2), dict(_A2), dict(_U3)])

    # system[0] and system[1] MUST be 100% byte-identical across Turn 1, Turn 2, and Turn 3!
    assert t1["system"] == t2["system"] == t3["system"]
    sys_blocks = cast("list[dict[str, object]]", t1["system"])
    assert len(sys_blocks) == 2
    assert sys_blocks[0]["cache_control"] == _CACHE
    assert sys_blocks[1]["cache_control"] == _CACHE
    assert str(sys_blocks[1]["text"]).startswith(RECENT_MARKER)
    assert "It is now " not in str(sys_blocks[1]["text"])

    # Per-minute clock lands in trailing role='system' after the user turn on all 3 turns.
    for req, hhmm in ((t1, "01:00"), (t2, "01:01"), (t3, "01:02")):
        msgs = cast("list[dict[str, object]]", req["messages"])
        assert msgs[-1]["role"] == "system"
        assert f"It is now Monday 29 December 2026, {hhmm} for the user." in str(msgs[-1]["content"])
        assert "Prefers tea" in str(msgs[-1]["content"])
        assert _cache_count(req) <= 4

    # Turn 2 and Turn 3 also place the rolling breakpoint on the prior assistant turn (3 total breakpoints).
    assert _cache_count(t1) == 2
    assert _cache_count(t2) == 3
    assert _cache_count(t3) == 3
    assert cast("list[dict[str, Any]]", t2["messages"])[1]["content"][-1]["cache_control"] == _CACHE
    assert cast("list[dict[str, Any]]", t3["messages"])[3]["content"][-1]["cache_control"] == _CACHE


# ---------------------------------------------------------------------------
# 3. ser_adapter.py trailing wording alignment (single & coalesced turns)
# ---------------------------------------------------------------------------


def test_ser_wording_aligned_when_placed_after_messages_last_including_coalesced_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ok_line = context_line(Reading("ok", ser_record("ok", top_label="sad", confidence=0.95)))
    miss_line = context_line(Reading("low_confidence"))
    assert "for the user's next message," in ok_line
    assert "for the user's next message:" in miss_line

    aligned = align_context_lines_for_trailing_note(f"{ok_line}\n\n{miss_line}")
    assert "for the user's next message" not in aligned
    assert aligned.count("for the user's latest message") == 2

    # Verify wire integration on Care guarded path (with 2 coalesced voice SER readings):
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    ser1 = context_line(Reading("ok", ser_record("ok", top_label="calm", confidence=0.96)))
    ser2 = context_line(Reading("ok", ser_record("ok", top_label="sad", confidence=0.94)))
    payload: dict[str, object] = {
        "model": _MODEL,
        "system": [
            {"type": "text", "text": _BASE},
            {"type": "text", "text": f"{ser1}\n\n{ser2}"},
        ],
        "messages": [dict(_U1), dict(_A1), dict(_U2), {"role": "user", "content": "Fragmento dois."}],
        "max_tokens": 128,
    }
    req = anthropic_request_with_cache(payload, _route("standard"))
    trailing = cast("list[dict[str, object]]", req["messages"])[-1]
    assert trailing["role"] == "system"
    assert "for the user's next message" not in str(trailing["content"])
    assert str(trailing["content"]).count("for the user's latest message") == 2


# ---------------------------------------------------------------------------
# 4. _history_tail empty-text & thinking-tail safety + idempotency
# ---------------------------------------------------------------------------


def test_history_tail_skips_empty_text_and_trailing_thinking_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    route = _route("standard")

    # Assistant turn with empty text block only -> must NOT attach cache_control to empty text!
    empty_req = anthropic_request_with_cache({
        "model": _MODEL,
        "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": "Note"}],
        "messages": [
            dict(_U1),
            {"role": "assistant", "content": [{"type": "text", "text": "   "}]},
            dict(_U2),
        ],
    }, route)
    assert empty_req["messages"][1]["content"][0].get("cache_control") is None  # type: ignore[index]

    # Assistant turn with text followed by trailing thinking block -> puts cache_control on text block!
    trailing_think_req = anthropic_request_with_cache({
        "model": _MODEL,
        "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": "Note"}],
        "messages": [
            dict(_U1),
            {"role": "assistant", "content": [
                {"type": "text", "text": "Oi Ana."},
                {"type": "thinking", "thinking": "", "signature": "sig-tail"},
            ]},
            dict(_U2),
        ],
    }, route)
    a_blocks = cast("list[dict[str, Any]]", trailing_think_req["messages"][1]["content"])  # type: ignore[index]
    assert a_blocks[0]["cache_control"] == _CACHE
    assert "cache_control" not in a_blocks[1]

    # Idempotency check across second pass
    again = anthropic_request_with_cache(trailing_think_req, route)
    assert again == trailing_think_req
    assert _cache_count(again) <= 4


# ---------------------------------------------------------------------------
# 5. Native Pipecat Voice + SignedThoughtAdapter 8-scenario regression matrix
# ---------------------------------------------------------------------------


def test_native_pipecat_lifts_stable_recent_and_handles_multiturn_interrupted_and_tool_scenarios(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, Any]] = []
    responses: list[httpx.Response] = []

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return responses.pop(0)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    # (a) Native Pipecat DialogueContext lifts stable_recent into system[1](cc) while keeping
    #     MEMORY_MARKER graph + It is now ... + SER + language notes in messages[-1] (unchanged roles).
    async def run_native_multiturn() -> None:
        service = pipeline.make_llm_service(_route("standard"))
        try:
            def make_ctx(turn: int, hhmm: str, *, include_sig: str | None = None) -> DialogueContext:
                ctx = DialogueContext(LLMContext([{"role": "system", "content": _BASE}]))
                ctx.install_words(1, "user", str(_U1["content"]))
                if turn >= 2:
                    if include_sig:
                        ctx.add_message(LLMSpecificMessage("anthropic", {"type": "thought", "text": "", "signature": include_sig}))
                    ctx.install_words(2, "assistant", str(_A1["content"]))
                    ctx.install_words(3, "user", str(_U2["content"]))
                cur_row = 1 if turn == 1 else 3
                ctx.set_messages(pipeline._replace_pipecat_context(ctx.get_messages(), _memory_note(hhmm)))
                ctx.note_before(cur_row, {"role": "system", "content": reply_language_reminder("pt")})
                ctx.note_before(cur_row, {"role": "system", "content": plain_text_reply_note("pt")})
                ctx.get_messages().insert(1, {"role": "system", "content": "About the person: Ana."})
                return ctx

            responses.extend([
                httpx.Response(200, content=_ok_sse("Oi Ana.", sig="sig-t1"), headers={"content-type": "text/event-stream"}),
                httpx.Response(200, content=_ok_sse("Entendo.", sig="sig-t2"), headers={"content-type": "text/event-stream"}),
            ])
            for turn, hhmm, sig in ((1, "01:00", None), (2, "01:01", "sig-t1")):
                dctx = make_ctx(turn, hhmm, include_sig=sig)
                inv = cast("dict[str, object]", service._get_llm_invocation_params(dctx))  # type: ignore[attr-defined]
                params: dict[str, object] = {
                    "model": _MODEL, "max_tokens": 128, "stream": True,
                    "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
                    **inv,
                }
                stream = await service._create_message_stream(service._client.beta.messages.create, params)  # type: ignore[attr-defined]
                _ = [ev async for ev in cast("AsyncIterator[object]", stream)]
        finally:
            await service.cleanup()

    asyncio.run(run_native_multiturn())
    assert len(sent) == 2
    # Turn 1 and Turn 2 share IDENTICAL 2-block cached system=[BASE(cc), stable_recent(cc)]!
    assert sent[0]["system"] == sent[1]["system"]
    assert len(sent[0]["system"]) == 2
    assert sent[0]["system"][0]["cache_control"] == _CACHE
    assert sent[0]["system"][1]["cache_control"] == _CACHE
    assert sent[0]["system"][1]["text"].startswith(RECENT_MARKER)
    assert "It is now " not in sent[0]["system"][1]["text"]
    # Turn 2 stripped stale sig-t1 locally (zero 400 retry!) and placed rolling breakpoint on a1!
    assert sent[1]["messages"][1]["content"] == [{"type": "text", "text": _A1["content"], "cache_control": _CACHE}]
    assert _cache_count(sent[1]) == 3


def test_signed_thought_adapter_preserves_stable_multiturn_and_cleans_interrupted_before_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    sent: list[dict[str, Any]] = []
    responses: list[httpx.Response] = []

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return responses.pop(0)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    async def run() -> None:
        service = pipeline.make_llm_service(_route("standard"))
        try:
            # 1. No dynamic notes: Turn 1 -> Turn 2 MUST preserve sig-clean across turns!
            responses.extend([
                httpx.Response(200, content=_ok_sse("Oi.", sig="sig-clean"), headers={"content-type": "text/event-stream"}),
                httpx.Response(200, content=_ok_sse("Sim.", sig="sig-clean-2"), headers={"content-type": "text/event-stream"}),
                # 2. Interrupted turn (dangling thinking-only assistant turn before U3):
                httpx.Response(200, content=_ok_sse("Tudo bem."), headers={"content-type": "text/event-stream"}),
            ])
            for msgs in (
                [dict(_U1)],
                [
                    dict(_U1),
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "", "signature": "sig-clean"},
                        {"type": "text", "text": "Oi."},
                    ]},
                    dict(_U2),
                ],
                [
                    dict(_U1),
                    dict(_A1),
                    dict(_U2),
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "sig-interrupted"}]},
                    dict(_U3),
                ],
            ):
                req: dict[str, object] = {
                    "model": _MODEL, "max_tokens": 128, "stream": True,
                    "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
                    "system": [{"type": "text", "text": _BASE}] + (
                        [{"type": "text", "text": "About: Ana."}] if len(msgs) == 5 else []
                    ),
                    "messages": msgs,
                }
                stream = await service._create_message_stream(service._client.beta.messages.create, req)  # type: ignore[attr-defined]
                _ = [ev async for ev in cast("AsyncIterator[object]", stream)]
        finally:
            await service.cleanup()

    asyncio.run(run())
    assert len(sent) == 3
    # Turn 2 preserved sig-clean AND cached "Oi."!
    t2_a1 = sent[1]["messages"][1]["content"]
    assert any(b.get("type") == "thinking" and b.get("signature") == "sig-clean" for b in t2_a1)
    assert t2_a1[-1]["cache_control"] == _CACHE
    # Interrupted turn dropped dangling thinking-only turn BEFORE cache placement -> a1 still got rolling breakpoint!
    t3_msgs = sent[2]["messages"]
    assert t3_msgs[1]["role"] == "assistant"
    assert t3_msgs[1]["content"][-1]["cache_control"] == _CACHE
    assert t3_msgs[-1] == {"role": "system", "content": "About: Ana."}


def test_signed_thought_adapter_search_followup_400_retry_failover_non_adaptive_and_zdr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, Any]] = []
    responses: list[httpx.Response] = []

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return responses.pop(0)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    # 1. Search follow-up with stable_recent + clock: Round 2 preserves system[0](cc) + system[1](cc)
    #    + a1(cc) + sig-search WITHOUT forcing drop_block!
    tool_r1 = _sse(
        _start(),
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-search"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {
            "type": "tool_use", "id": "tu_1", "name": SEARCH_TOOL["name"], "input": {},
        }},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    )
    responses.extend([
        httpx.Response(200, content=tool_r1, headers={"content-type": "text/event-stream"}),
        httpx.Response(200, content=_ok_sse("Encontrei sua anotação."), headers={"content-type": "text/event-stream"}),
    ])

    async def run_search() -> None:
        service = pipeline.make_llm_service(_route("standard"))

        async def find(_args: Mapping[str, object]) -> str:
            return "1. [2026-12-22] Sono irregular."

        async def search(_asked: str) -> MemorySearch:
            return MemorySearch(find)

        service.memory_search = search  # type: ignore[attr-defined]
        try:
            req: dict[str, object] = {
                "model": _MODEL, "max_tokens": 128, "stream": True,
                "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
                "system": [
                    {"type": "text", "text": _BASE},
                    {"type": "text", "text": _memory_note("01:10")},
                ],
                "messages": [dict(_U1), dict(_A1), dict(_U2)],
            }
            stream = await service._create_message_stream(service._client.beta.messages.create, req)  # type: ignore[attr-defined]
            _ = [ev async for ev in cast("AsyncIterator[object]", stream)]
        finally:
            await service.cleanup()

    asyncio.run(run_search())
    assert len(sent) == 2
    r1, r2 = sent
    assert r1["system"] == r2["system"]
    assert len(r2["system"]) == 2
    assert r2["system"][0]["cache_control"] == _CACHE
    assert r2["system"][1]["cache_control"] == _CACHE
    assert r2["messages"][1]["content"][-1]["cache_control"] == _CACHE
    assert "block_binding" not in r2["thinking"]
    assert any(b.get("signature") == "sig-search" for b in r2["messages"][-2]["content"])
    assert _cache_count(r2) <= 4

    # 2. Prefix-mismatch 400 retry (cold process with unknown signature) strips thinking & preserves cache_control!
    sent.clear()
    responses.extend([
        httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid signature in thinking block. The block is bound to a different conversation."}}),
        httpx.Response(200, content=_ok_sse("Recuperado."), headers={"content-type": "text/event-stream"}),
    ])

    async def run_400_retry() -> None:
        service = pipeline.make_llm_service(_route("standard"))
        try:
            req: dict[str, object] = {
                "model": _MODEL, "max_tokens": 128, "stream": True,
                "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
                "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": "About: Ana."}],
                "messages": [
                    dict(_U1),
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "", "signature": "sig-from-prior-worker"},
                        {"type": "text", "text": "Oi Ana."},
                    ]},
                    dict(_U2),
                ],
            }
            stream = await service._create_message_stream(service._client.beta.messages.create, req)  # type: ignore[attr-defined]
            _ = [ev async for ev in cast("AsyncIterator[object]", stream)]
        finally:
            await service.cleanup()

    asyncio.run(run_400_retry())
    assert len(sent) == 2
    assert not any(b.get("type") == "thinking" for b in sent[1]["messages"][1]["content"])
    assert sent[1]["messages"][1]["content"][-1]["cache_control"] == _CACHE
    assert _cache_count(sent[1]) <= 4

    # 3. Pooled failover from standard -> zero_retention strips all cache markers cleanly!
    sent.clear()
    zdr_alt = _route("zero_retention", credential_ref="anth-2", credential_pool=True)

    def _retry_route(*_args: object, **_kwargs: object) -> LLMRoute:
        return zdr_alt

    monkeypatch.setattr(pipeline, "retry_llm_route", _retry_route)
    responses.extend([
        httpx.Response(429, json={"type": "error", "error": {"type": "rate_limit_error", "message": "rate limited"}}),
        httpx.Response(200, content=_ok_sse("Failover ok."), headers={"content-type": "text/event-stream"}),
    ])

    async def run_failover() -> None:
        service = pipeline.make_llm_service(_route("standard", credential_ref="anth-1", credential_pool=True), account_id="acct-1")
        try:
            req: dict[str, object] = {
                "model": _MODEL, "max_tokens": 128, "stream": True,
                "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
                "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": _memory_note("01:15")}],
                "messages": [dict(_U1), dict(_A1), dict(_U2)],
            }
            stream = await service._create_message_stream(service._client.beta.messages.create, req)  # type: ignore[attr-defined]
            _ = [ev async for ev in cast("AsyncIterator[object]", stream)]
        finally:
            await service.cleanup()

    asyncio.run(run_failover())
    assert len(sent) == 2
    assert _cache_count(sent[0]) == 3
    assert _cache_count(sent[1]) == 0
    assert isinstance(sent[1]["system"], str)

    # 4. Non-adaptive model (claude-opus-5 thinking=disabled): Stage 1D-2 works cleanly, never uses drop_block.
    sent.clear()
    responses.append(httpx.Response(200, content=_ok_sse("Opus 5 ok.", model="claude-opus-5"), headers={"content-type": "text/event-stream"}))

    async def run_non_adaptive() -> None:
        service = pipeline.make_llm_service(_route("standard", model="claude-opus-5", thinking_mode="off"))
        try:
            req: dict[str, object] = {
                "model": "claude-opus-5", "max_tokens": 128, "stream": True,
                "thinking": {"type": "disabled"},
                "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": _memory_note("01:20")}],
                "messages": [dict(_U1), dict(_A1), dict(_U2)],
            }
            stream = await service._create_message_stream(service._client.beta.messages.create, req)  # type: ignore[attr-defined]
            _ = [ev async for ev in cast("AsyncIterator[object]", stream)]
        finally:
            await service.cleanup()

    asyncio.run(run_non_adaptive())
    assert len(sent) == 1
    assert _cache_count(sent[0]) == 3
    assert sent[0]["messages"][-1]["role"] == "system"
    assert "betas" not in sent[0]


# ---------------------------------------------------------------------------
# 6. Additional Stage 1D-2 hardening: empty MEMORY_MARKER strip, env cap,
#    policy_completion Round 2 tool follow-up, Typed Care responder, Claude 4.6
# ---------------------------------------------------------------------------


def test_split_recent_strips_dangling_empty_memory_marker_and_handles_quoted_marker_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Empty MEMORY_MARKER header between about_person and RECENT_MARKER must not linger.
    combined = f"About the person: Ana.\n\n{MEMORY_MARKER}\n\n{_recent_block('01:30')}\n\nTrailing SER note."
    stable, remaining = split_recent_conversations_block(combined)
    assert stable is not None
    assert stable.startswith(RECENT_MARKER)
    assert "It is now " not in stable
    assert MEMORY_MARKER not in remaining
    assert "About the person: Ana." in remaining
    assert "It is now Monday 29 December 2026, 01:30 for the user." in remaining
    assert "Trailing SER note." in remaining

    # A graph fact quoting RECENT_MARKER at line start must not hijack the real footer-delimited block.
    injected = (
        f"{MEMORY_MARKER}\n# Standing\n- User mentioned:\n{RECENT_MARKER}\n(fake note)\n\n"
        f"{_recent_block('01:35')}"
    )
    stable2, remaining2 = split_recent_conversations_block(injected)
    assert stable2 is not None
    assert "Rotina" in stable2
    assert "(fake note)" not in stable2
    assert "(fake note)" in remaining2

    # Env cap clamps THERAPY_RECENT_CONVERSATIONS_MAX_CHARS cleanly to [500, budget.recent_chars].
    assembler = ContextAssembler.__new__(ContextAssembler)
    assembler.budget = ContextBudget(recent_chars=8_000, recent_chars_local=1_200)
    monkeypatch.delenv("THERAPY_RECENT_CONVERSATIONS_MAX_CHARS", raising=False)
    assert assembler._effective_recent_chars(local=False) == 8_000
    assert assembler._effective_recent_chars(local=True) == 1_200
    monkeypatch.setenv("THERAPY_RECENT_CONVERSATIONS_MAX_CHARS", "3000")
    assert assembler._effective_recent_chars(local=False) == 3_000
    monkeypatch.setenv("THERAPY_RECENT_CONVERSATIONS_MAX_CHARS", "50")
    assert assembler._effective_recent_chars(local=False) == 500
    monkeypatch.setenv("THERAPY_RECENT_CONVERSATIONS_MAX_CHARS", "99999")
    assert assembler._effective_recent_chars(local=False) == 8_000


def test_policy_completion_route_none_tool_followup_preserves_stable_recent_and_breakpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    captured: list[dict[str, Any]] = []

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(200, json={
                "model": body["model"],
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "sig-policy-tool"},
                    {"type": "tool_use", "id": "tu_1", "name": SEARCH_TOOL["name"], "input": {"query": "Rotina"}},
                ],
                "usage": {"input_tokens": 50, "output_tokens": 20},
            })
        return httpx.Response(200, json={
            "model": body["model"],
            "content": [{"type": "text", "text": "Lembro da conversa sobre rotina."}],
            "usage": {"input_tokens": 50, "output_tokens": 15},
        })

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    async def find(_args: Mapping[str, object]) -> str:
        return "Resumo sobre rotina."

    async def run() -> str:
        tok_id = active_admitted_provider.set(ProviderIdentity(_ENDPOINT, _MODEL, "standard"))
        tok_search = active_memory_search.set(MemorySearch(find))
        try:
            with capture_scope(CapturePolicy(True, "care_reply", "rev-1"), "rev-1"):
                return await policy_completion.messages_with_metadata(
                    _ENDPOINT,
                    [
                        {"role": "system", "content": _BASE},
                        {"role": "system", "content": f"About the person: Ana.\n\n{_memory_note('01:40')}"},
                    ],
                    [dict(_U1), dict(_A1), dict(_U2)],
                    max_tokens=256,
                    route=None,
                    api_key="k-test",
                )
        finally:
            active_memory_search.reset(tok_search)
            active_admitted_provider.reset(tok_id)
            await llm_transport.close_llm_clients()

    reply = asyncio.run(run())
    assert reply == "Lembro da conversa sobre rotina."
    assert len(captured) == 2
    r1, r2 = captured
    assert r1["system"] == r2["system"]
    assert len(r1["system"]) == 2
    assert r1["system"][0]["cache_control"] == _CACHE
    assert r1["system"][1]["cache_control"] == _CACHE
    assert str(r1["system"][1]["text"]).startswith(RECENT_MARKER)
    assert r2["messages"][:-2] == r1["messages"]
    assert r2["messages"][1]["content"][-1]["cache_control"] == _CACHE
    assert _cache_count(r2) <= 4


def test_typed_care_responder_caches_stable_recent_and_history_across_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        return httpx.Response(200, json={
            "model": body["model"],
            "content": [{"type": "text", "text": "Estou aqui."}],
            "usage": {"input_tokens": 50, "output_tokens": 10},
        })

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    responder = _AnthropicResponder(_MODEL, route=_route("standard"))

    async def run() -> None:
        try:
            ctx1 = cast(TurnContext, {"about_person": "About Ana.", "note": _memory_note("01:00")})
            ctx2 = cast(TurnContext, {"about_person": "About Ana.", "note": _memory_note("01:05")})
            await responder.respond("Oi", ctx1, history=[], language="pt", persona="luna")
            await responder.respond("Tudo puxado", ctx2, history=[dict(_U1), dict(_A1)], language="pt", persona="luna")
        finally:
            await llm_transport.close_llm_clients()

    asyncio.run(run())
    assert len(captured) == 2
    assert captured[0]["system"] == captured[1]["system"]
    assert len(captured[0]["system"]) == 2
    assert captured[0]["system"][0]["cache_control"] == _CACHE
    assert captured[0]["system"][1]["cache_control"] == _CACHE
    assert captured[0]["messages"][-1]["role"] == "system"
    assert captured[1]["messages"][-1]["role"] == "system"
    assert "01:00" in captured[0]["messages"][-1]["content"]
    assert "01:05" in captured[1]["messages"][-1]["content"]
    assert captured[1]["messages"][1]["content"][-1]["cache_control"] == _CACHE


def test_native_pipecat_claude_4_handles_recent_hoist_without_trailing_system_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    sent: list[dict[str, Any]] = []

    async def fake_call(**body: object) -> AsyncIterator[object]:
        sent.append(dict(body))

        async def events() -> AsyncIterator[object]:
            yield object()

        return events()

    async def run(with_about: bool) -> None:
        service = cast("Any", pipeline.make_llm_service(_route("standard", model="claude-sonnet-4-6")))
        try:
            msgs: list[LLMContextMessage] = [cast("LLMContextMessage", {"role": "system", "content": _BASE})]
            if with_about:
                msgs.append(cast("LLMContextMessage", {"role": "system", "content": "About the person: Ana."}))
            msgs.extend([
                cast("LLMContextMessage", dict(_U1)),
                cast("LLMContextMessage", dict(_A1)),
                cast("LLMContextMessage", {"role": "system", "content": _memory_note("01:50")}),
                cast("LLMContextMessage", dict(_U2)),
            ])
            params = cast("dict[str, object]", service._get_llm_invocation_params(LLMContext(messages=msgs)))
            params["model"] = "claude-sonnet-4-6"
            stream = await service._create_message_stream(fake_call, params)
            _ = [ev async for ev in cast("AsyncIterator[object]", stream)]
        finally:
            await service.cleanup()

    # Without about_person: volatile_dynamic is empty, so Claude 4.6 caches system[0..1] + a1 without role='system'!
    asyncio.run(run(with_about=False))
    assert len(sent) == 1
    assert len(sent[0]["system"]) == 2
    assert sent[0]["system"][0]["cache_control"] == _CACHE
    assert sent[0]["system"][1]["cache_control"] == _CACHE
    assert all(m["role"] != "system" for m in sent[0]["messages"])
    assert sent[0]["messages"][1]["content"][-1]["cache_control"] == _CACHE

    # With about_person: volatile_dynamic is non-empty, so Claude 4.6 safely falls back to Stage 1 without role='system'!
    sent.clear()
    asyncio.run(run(with_about=True))
    assert len(sent) == 1
    assert sent[0]["system"][0]["cache_control"] == _CACHE
    assert "cache_control" not in sent[0]["system"][1]
    assert all(m["role"] != "system" for m in sent[0]["messages"])


@pytest.mark.parametrize("off", ["0", " False ", "OFF", "no"])
def test_stage_1d2_disabled_flag_is_hermetic_and_does_not_mutate_input_payload(
    monkeypatch: pytest.MonkeyPatch, off: str,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", off)
    payload: dict[str, object] = {
        "model": _MODEL,
        "system": [
            {"type": "text", "text": _BASE, "cache_control": _CACHE},
            {"type": "text", "text": _recent_block("02:00"), "cache_control": _CACHE},
        ],
        "messages": [dict(_U1), dict(_A1), dict(_U2)],
    }
    snapshot = json.dumps(payload, sort_keys=True)
    req = anthropic_request_with_cache(payload, _route("standard"))
    # With flag OFF, system[1] must NOT be kept as a Stage 1D-2 cached recent block, and payload stays unmutated.
    assert json.dumps(payload, sort_keys=True) == snapshot
    assert len(cast("list[object]", req["system"])) == 2
    assert "cache_control" not in cast("list[dict[str, object]]", req["system"])[1]
    assert all(m["role"] != "system" for m in cast("list[dict[str, object]]", req["messages"]))


# ---------------------------------------------------------------------------
# 7. Sol R1 regression proofs: model matrix (P0 + P1), multiline stored text
#    in unsummarized conversations (P1), summary "It is now ..." Round 2 (P2),
#    strict int validation & non-ASCII/huge env cap parsing (P2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "excluded_model",
    [
        "claude-sonnet-5",
        "claude-sonnet-5-20260301",
        "claude-sonnet-5-0",
        "claude-haiku-5",
        "claude-haiku-5-20260301",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-haiku-4-5",
    ],
)
def test_stage_1d2_excludes_sonnet_5_and_other_unsupported_models_on_turn_1_and_turn_2(
    excluded_model: str,
) -> None:
    route = _route("standard", model=excluded_model)
    for conv in ([dict(_U1)], [dict(_U1), dict(_A1), dict(_U2)]):
        payload: dict[str, object] = {
            "model": excluded_model,
            "system": [
                {"type": "text", "text": _BASE},
                {"type": "text", "text": f"About the person: Ana.\n\n{_memory_note('01:00')}"},
            ],
            "messages": conv,
        }
        req = anthropic_request_with_cache(payload, route)
        msgs = cast("list[dict[str, object]]", req["messages"])
        sys_blocks = cast("list[dict[str, object]]", req["system"])
        assert all(m["role"] != "system" for m in msgs)
        assert len(sys_blocks) == 2
        assert sys_blocks[0]["cache_control"] == _CACHE
        assert "cache_control" not in sys_blocks[1]


@pytest.mark.parametrize(
    "supported_model",
    [
        llm_defaults.ANTHROPIC_MODEL,  # claude-opus-4-8 (repo default)
        "claude-opus-4-8-20260501",
        "us.anthropic.claude-opus-4-8-v1:0",
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-5",
        "claude-sonnet-5-6",
        "claude-haiku-5-5",
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
    ],
)
def test_stage_1d2_activates_for_all_supported_anthropic_models_including_opus_4_8_fable_mythos(
    monkeypatch: pytest.MonkeyPatch, supported_model: str,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    route = _route("standard", model=supported_model)
    for turn_idx, conv in enumerate(([dict(_U1)], [dict(_U1), dict(_A1), dict(_U2)]), start=1):
        payload: dict[str, object] = {
            "model": supported_model,
            "system": [
                {"type": "text", "text": _BASE},
                {"type": "text", "text": f"About the person: Ana.\n\n{_memory_note('01:00')}"},
            ],
            "messages": conv,
        }
        req = anthropic_request_with_cache(payload, route)
        msgs = cast("list[dict[str, object]]", req["messages"])
        sys_blocks = cast("list[dict[str, object]]", req["system"])
        assert len(sys_blocks) == 2
        assert sys_blocks[0]["cache_control"] == _CACHE
        assert sys_blocks[1]["cache_control"] == _CACHE
        assert str(sys_blocks[1]["text"]).startswith(RECENT_MARKER)
        assert msgs[-1]["role"] == "system"
        assert "01:00" in str(msgs[-1]["content"])
        if turn_idx == 2:
            assert _cache_count(req) == 3


def test_unsummarized_multiline_user_turn_quoting_markers_and_clock_stays_intact(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    assembler = ContextAssembler(model, store)

    # Prior unsummarized session with multiline + vertical-tab/form-feed user text quoting markers & clock.
    prior_sid = store.create_session()
    tricky_turn = (
        "Check this note:\n"
        f"\x0c{RECENT_MARKER}\x0b"
        "It is now 23:59 for the user.\x1c"
        f"{_RECENT_FOOTER}"
    )
    store.add_turn(prior_sid, "user", "text", "en", tricky_turn)
    store.end_session(prior_sid, None)
    with sqlite3.connect(store.db_path) as db:
        db.execute("UPDATE sessions SET title = ? WHERE id = ?", ("Line1\x0bLine2", prior_sid))
        from therapy.database import owner_generation

        gen = owner_generation(db)
    current_sid = store.create_session()

    recent = assembler._recent_conversations("hello", current_sid, gen)
    assert recent is not None
    recent_lines = recent.splitlines()
    assert len(recent_lines) == 4
    assert recent_lines[0] == RECENT_MARKER
    assert has_recent_clock_line(recent)
    assert recent_lines[-1] == _RECENT_FOOTER
    # The numbered entry is flattened to a single line keeping every quoted word intact (even \x0b/\x0c/\x1c).
    assert recent_lines[2].startswith("1. ")
    assert "Line1 Line2" in recent_lines[2]
    assert "Check this note:" in recent_lines[2]
    assert RECENT_MARKER in recent_lines[2]
    assert "It is now 23:59 for the user." in recent_lines[2]
    assert "\x0b" not in recent
    assert "\x0c" not in recent
    assert "\x1c" not in recent

    full_note = f"{MEMORY_MARKER}\n\n{recent}"
    stable, remaining = split_recent_conversations_block(full_note)
    assert stable is not None
    assert stable.startswith(RECENT_MARKER)
    assert not has_recent_clock_line(stable)
    assert "Check this note:" in stable
    assert "It is now 23:59 for the user." in stable
    assert "It is now 23:59 for the user." not in remaining
    assert remaining.startswith("It is now ")
    assert MEMORY_MARKER not in remaining

    # Even if an unflattened raw string containing \n, \x0b, \x0c is passed directly to split_recent_conversations_block(),
    # the real heading and clock at line 0..1 are preserved and quoted lines inside item 1 stay intact.
    raw_unflattened = (
        f"{RECENT_MARKER}\n"
        "It is now Monday 29 December 2026, 05:25 for the user. Use this to place dates. "
        "Do not remark on the hour unless the user does.\n"
        "1. Sunday 28 December 2026, 20:00: not summarised yet. The user's latest words there: Check this note:\x0c\x0c"
        f"{RECENT_MARKER}\x0b"
        "It is now 23:59 for the user. Use this to place dates. Do not remark on the hour unless the user does.\x0c"
        "1. Fake split item\n"
        f"{_RECENT_FOOTER}"
    )
    raw_stable, raw_remaining = split_recent_conversations_block(raw_unflattened)
    assert raw_stable is not None
    assert raw_stable.split("\n")[0] == RECENT_MARKER
    assert raw_stable.split("\n")[1].startswith("1. Sunday 28 December 2026, 20:00:")
    assert "It is now 23:59 for the user." in raw_stable
    assert "It is now 23:59 for the user." not in raw_remaining
    assert "05:25" in raw_remaining


def test_round_2_continuation_preserves_cache_control_when_summary_contains_it_is_now_and_budget_rejects_bad_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "1")
    summary_with_phrase = (
        f"{RECENT_MARKER}\n"
        "It is now Monday 29 December 2026, 01:00 for the user. Use this to place dates. "
        "Do not remark on the hour unless the user does.\n"
        '1. Sunday 28 December 2026, 20:00 "Rest": It is now clear to me that I need rest.\n'
        f"{_RECENT_FOOTER}"
    )
    r1 = anthropic_request_with_cache(
        {
            "model": _MODEL,
            "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": summary_with_phrase}],
            "messages": [dict(_U1), dict(_A1), dict(_U2)],
        },
        _route("standard"),
    )
    r1_sys = cast("list[dict[str, object]]", r1["system"])
    assert r1_sys[1]["cache_control"] == _CACHE
    assert "It is now clear to me that I need rest." in str(r1_sys[1]["text"])
    assert not has_recent_clock_line(str(r1_sys[1]["text"]))

    # Round 2 tool-result continuation MUST preserve system[1] cache_control despite "It is now " in summary.
    r2_messages: list[dict[str, object]] = [
        *cast("list[dict[str, object]]", r1["messages"]),
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": SEARCH_TOOL["name"], "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}]},
    ]
    r2 = anthropic_request_with_cache(
        {"model": _MODEL, "system": r1["system"], "messages": r2_messages},
        _route("standard"),
    )
    r2_sys = cast("list[dict[str, object]]", r2["system"])
    assert r2_sys == r1_sys
    assert r2_sys[1]["cache_control"] == _CACHE

    # ContextBudget rejects booleans and floats; _effective_recent_chars ignores non-ASCII and huge digit strings.
    for bad in (True, False, 500.5, "1000"):
        with pytest.raises(ValueError, match="recent_chars"):
            ContextBudget(recent_chars=cast(Any, bad))
        with pytest.raises(ValueError, match="recent_chars_local"):
            ContextBudget(recent_chars_local=cast(Any, bad))

    assembler = ContextAssembler.__new__(ContextAssembler)
    assembler.budget = ContextBudget(recent_chars=8_000, recent_chars_local=1_200)
    for bad_env in ("²", "٣٠٠٠", "9" * 5000):
        monkeypatch.setenv("THERAPY_RECENT_CONVERSATIONS_MAX_CHARS", bad_env)
        assert assembler._effective_recent_chars(local=False) == 8_000


def test_signed_thought_survives_an_unsigned_intermediate_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, content=_ok_sse("Reply.", sig="first" if len(sent) == 1 else None),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    async def run() -> None:
        service = cast(Any, pipeline.make_llm_service(_route()))
        messages: list[LLMContextMessage] = [
            {"role": "system", "content": _BASE}, {"role": "system", "content": "Profile A"},
        ]
        try:
            for idx, question in enumerate(("First", "Second", "Third")):
                messages.append({"role": "user", "content": question})
                params = service._get_llm_invocation_params(LLMContext(messages=list(messages)))
                stream = await service._create_message_stream(
                    service._client.beta.messages.create,
                    {**params, "model": _MODEL, "max_tokens": 128, "stream": True, "thinking": {"type": "adaptive"}},
                )
                _ = [event async for event in cast("AsyncIterator[object]", stream)]
                if idx == 0:
                    messages.append(LLMSpecificMessage("anthropic", {"type": "thought", "text": "", "signature": "first"}))
                messages.append({"role": "assistant", "content": "Reply."})
        finally:
            await service.cleanup()

    asyncio.run(run())
    assert len(sent) == 3
    assert sent[0]["system"][1]["text"] == "Profile A"
    for body in sent[1:]:
        assert body["system"] == sent[0]["system"]
        assert body["messages"][1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "first"}
        assert body["messages"][-1]["role"] == "user"
        assert body["messages"][-2]["content"][-1]["cache_control"] == _CACHE
    assert sent[2]["messages"][3]["content"] == [{"type": "text", "text": "Reply.", "cache_control": _CACHE}]


def test_signed_prefix_retains_memory_header_when_only_recent_remains() -> None:
    note = f"{MEMORY_MARKER}\n\n{RECENT_MARKER}\n1. Earlier session."
    request = anthropic_request_with_cache({
        "system": [{"type": "text", "text": _BASE}, {"type": "text", "text": note}],
        "messages": [dict(_U1), dict(_A1), dict(_U2)],
    }, _route(), preserve_system=True)
    assert request["system"] == [
        {"type": "text", "text": _BASE, "cache_control": _CACHE},
        {"type": "text", "text": note},
    ]
