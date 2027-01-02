"""Anthropic replies on models whose thinking cannot be turned off.

Claude Opus 5.5 rejects `thinking={"type": "disabled"}` with HTTP 400, and its
default thinking display streams signed thinking blocks with empty text. Both
reached the owner as the canned "lost my words" line on every turn.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal, cast

import httpx
import pytest
from anthropic import AsyncAnthropic
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMContextFrame,
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.anthropic.llm import AnthropicLLMService

from therapy.dialogue import policy_completion
from therapy.extensions import LLMRoute
from therapy.integrations.pipecat import pipeline

SIGNATURE = "EqQBCkYIBxgCKkBsignature"
REPLY = "Estou aqui com você."


def _sse(events: list[dict[str, Any]]) -> str:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    )


def _turn_with_omitted_thinking(model: str) -> str:
    return _sse(
        [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": SIGNATURE},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": REPLY},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            {"type": "message_stop"},
        ]
    )


def _service(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    thinking_mode: Literal["default", "off", "adaptive"],
) -> tuple[AnthropicLLMService, list[dict[str, Any]], list[Frame]]:
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")
    monkeypatch.setenv("THERAPY_LLM_MODEL", model)
    monkeypatch.setenv("THERAPY_LLM_THINKING_MODE", thinking_mode)
    service = pipeline.make_llm_service()
    assert isinstance(service, AnthropicLLMService)
    requests: list[dict[str, Any]] = []
    pushed: list[Frame] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(await request.aread())
        requests.append(body)
        if body.get("thinking") == {"type": "disabled"} and model.startswith(
            "claude-opus-5-5"
        ):
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": '"thinking.type.disabled" is not supported for this model.',
                    },
                },
            )
        return httpx.Response(
            200,
            text=_turn_with_omitted_thinking(model),
            headers={"content-type": "text/event-stream"},
        )

    async def push(frame: Frame, *_args: object) -> None:
        pushed.append(frame)

    service._client = AsyncAnthropic(  # pyright: ignore[reportPrivateUsage]
        api_key="synthetic",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(respond), trust_env=False
        ),
    )
    monkeypatch.setattr(service, "push_frame", push)
    return service, requests, pushed


async def _store_like_the_assistant_aggregator(
    context: LLMContext, pushed: list[Frame]
) -> None:
    aggregator = LLMAssistantAggregator(context)
    for frame in pushed:
        if isinstance(frame, LLMThoughtStartFrame):
            await aggregator._handle_thought_start(frame)  # pyright: ignore[reportPrivateUsage]
        elif isinstance(frame, LLMThoughtTextFrame):
            await aggregator._handle_thought_text(frame)  # pyright: ignore[reportPrivateUsage]
        elif isinstance(frame, LLMThoughtEndFrame):
            await aggregator._handle_thought_end(frame)  # pyright: ignore[reportPrivateUsage]
    text = "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
    context.add_message({"role": "assistant", "content": text})


@pytest.mark.parametrize("history_cache", [True, False])
def test_second_turn_replays_an_empty_signed_thinking_block(
    monkeypatch: pytest.MonkeyPatch, history_cache: bool,
) -> None:
    if not history_cache:
        monkeypatch.setenv("THERAPY_ANTHROPIC_HISTORY_CACHE", "0")
    service, requests, pushed = _service(monkeypatch, "claude-opus-5-5", "default")
    context = LLMContext(
        messages=[
            {"role": "system", "content": "Persona."},
            {"role": "user", "content": "Oi."},
        ]
    )

    async def scenario() -> None:
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        await _store_like_the_assistant_aggregator(context, pushed)
        thought = context.get_messages("anthropic")[-2]
        assert getattr(thought, "message", None) == {
            "type": "thought",
            "text": "",
            "signature": SIGNATURE,
        }
        context.add_message({"role": "user", "content": "Você ainda está aí?"})
        pushed.clear()
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

    asyncio.run(scenario())

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    assert (
        "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
        == REPLY
    )
    assert len(requests) == 2
    assert requests[1]["messages"] == [
        {"role": "user", "content": "Oi."},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": SIGNATURE},
                {
                    "type": "text", "text": REPLY,
                    **({"cache_control": {"type": "ephemeral"}} if history_cache else {}),
                },
            ],
        },
        {"role": "user", "content": "Você ainda está aí?"},
    ]


def test_a_thought_without_a_signature_is_dropped_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.processors.aggregators.llm_context import LLMSpecificMessage

    service, _requests, _pushed = _service(monkeypatch, "claude-opus-5-5", "default")
    adapter = service.get_llm_adapter()
    context = LLMContext(
        messages=[
            {"role": "user", "content": "Oi."},
            LLMSpecificMessage(
                llm="anthropic",
                message={"type": "thought", "text": "", "signature": ""},
            ),
            LLMSpecificMessage(
                llm="anthropic",
                message={"type": "thought", "text": None, "signature": SIGNATURE},
            ),
            {"role": "assistant", "content": REPLY},
            {"role": "user", "content": "E agora?"},
        ]
    )

    params = adapter.get_llm_invocation_params(context, enable_prompt_caching=False)

    assert params["messages"] == [
        {"role": "user", "content": "Oi."},
        {"role": "assistant", "content": REPLY},
        {"role": "user", "content": "E agora?"},
    ]


@pytest.mark.parametrize(
    "model", ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"]
)
@pytest.mark.parametrize(
    ("thinking_mode", "expected"),
    [
        (
            "default",
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        ),
        ("off", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}),
        ("adaptive", {"thinking": {"type": "adaptive"}}),
    ],
)
def test_always_thinking_models_never_get_disabled_thinking(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    thinking_mode: Literal["default", "off", "adaptive"],
    expected: dict[str, object],
) -> None:
    service, requests, pushed = _service(monkeypatch, model, thinking_mode)

    asyncio.run(
        service.process_frame(
            LLMContextFrame(
                context=LLMContext(messages=[{"role": "user", "content": "Oi."}])
            ),
            FrameDirection.DOWNSTREAM,
        )
    )

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    (request,) = requests
    assert request["thinking"] == expected["thinking"]
    assert request.get("output_config") == expected.get("output_config")


@pytest.mark.parametrize(
    "model",
    ["claude-opus-5", "claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-5-5"],
)
@pytest.mark.parametrize(
    ("thinking_mode", "expected"),
    [
        ("default", "disabled"),
        ("off", "disabled"),
        ("adaptive", "adaptive"),
    ],
)
def test_models_that_accept_disabled_thinking_keep_it(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    thinking_mode: Literal["default", "off", "adaptive"],
    expected: str,
) -> None:
    service, requests, _pushed = _service(monkeypatch, model, thinking_mode)

    asyncio.run(
        service.process_frame(
            LLMContextFrame(
                context=LLMContext(messages=[{"role": "user", "content": "Oi."}])
            ),
            FrameDirection.DOWNSTREAM,
        )
    )

    (request,) = requests
    assert request["thinking"] == {"type": expected}
    assert "output_config" not in request


@pytest.mark.parametrize("thinking_mode", ["default", "off", "adaptive"])
def test_background_completion_never_disables_thinking_on_opus_5_5(
    monkeypatch: pytest.MonkeyPatch,
    thinking_mode: Literal["default", "off", "adaptive"],
) -> None:
    sent: list[dict[str, object]] = []

    async def post(
        _endpoint: str, payload: dict[str, object], *_args: object, **_kwargs: object
    ) -> str:
        sent.append(payload)
        return "ok"

    monkeypatch.setattr(policy_completion, "_post_with_metadata", post)
    route = LLMRoute(
        "anthropic", "claude-opus-5-5", api_key="synthetic", thinking_mode=thinking_mode
    )

    asyncio.run(
        policy_completion.messages_with_metadata(
            "https://llm.invalid/v1/messages",
            "Persona.",
            [{"role": "user", "content": "Oi."}],
            max_tokens=64,
            route=route,
        )
    )

    (payload,) = sent
    assert (
        cast(dict[str, object], payload.get("thinking", {})).get("type") != "disabled"
    )
    assert payload.get("thinking") == {"type": "adaptive"}
    assert payload.get("output_config") == (
        None if thinking_mode == "adaptive" else {"effort": "low"}
    )


def _turn_with_tool_use(model: str, signature: str, tool_id: str) -> str:
    return _sse(
        [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_tool",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 12, "output_tokens": 0},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": signature},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "tool_use",
                    "id": tool_id,
                    "name": "lookup_note",
                    "input": {},
                },
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"topic":"sleep"}'},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"input_tokens": 12, "output_tokens": 8},
            },
            {"type": "message_stop"},
        ]
    )


def _turn_with_redacted_thinking_and_tool_use(
    model: str, redacted_data: str, tool_id: str
) -> str:
    return _sse(
        [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_redacted_tool",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 12, "output_tokens": 0},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "redacted_thinking",
                    "data": redacted_data,
                },
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "tool_use",
                    "id": tool_id,
                    "name": "lookup_note",
                    "input": {},
                },
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"topic":"sleep"}'},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"input_tokens": 12, "output_tokens": 8},
            },
            {"type": "message_stop"},
        ]
    )


def _strip_cache_and_thinking(value: object) -> object:
    if isinstance(value, dict):
        raw = cast("dict[object, object]", value)
        return {
            str(key): _strip_cache_and_thinking(item)
            for key, item in raw.items()
            if key != "cache_control"
        }
    if isinstance(value, list):
        items = cast("list[object]", value)
        result: list[object] = []
        for item in items:
            if isinstance(item, dict):
                raw_item = cast("dict[str, object]", item)
                if raw_item.get("type") in ("thinking", "redacted_thinking"):
                    continue
                result.append(_strip_cache_and_thinking(raw_item))
            else:
                result.append(_strip_cache_and_thinking(item))
        return result
    return value


def _normalized_prefix(body: dict[str, Any], upto: int) -> str:
    norm_messages: list[dict[str, Any]] = []
    for msg in body["messages"][:upto]:
        content = msg["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        norm_messages.append(
            {"role": msg["role"], "content": _strip_cache_and_thinking(content)}
        )
    return json.dumps(
        {
            "system": _strip_cache_and_thinking(body.get("system")),
            "tools": _strip_cache_and_thinking(body.get("tools", [])),
            "messages": norm_messages,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _prefix_checking_service(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    responses: list[tuple[str, str]],
) -> tuple[AnthropicLLMService, list[dict[str, Any]], list[Frame]]:
    """Anthropic mock that enforces Anthropic's preserved-thinking prefix checks."""
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")
    monkeypatch.setenv("THERAPY_LLM_MODEL", model)
    monkeypatch.setenv("THERAPY_LLM_THINKING_MODE", "default")
    service = pipeline.make_llm_service()
    assert isinstance(service, AnthropicLLMService)
    requests: list[dict[str, Any]] = []
    pushed: list[Frame] = []
    issued: dict[str, tuple[str, str | None]] = {}
    turn_index = [0]

    async def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(await request.aread())
        requests.append(body)
        drop_block = (
            isinstance(body.get("thinking"), dict)
            and isinstance(body["thinking"].get("block_binding"), dict)
            and body["thinking"]["block_binding"].get("prefix_mismatch_behavior")
            == "drop_block"
            and "thinking-binding-controls-2026-08-01"
            in (request.headers.get("anthropic-beta") or "")
        )
        last_seen_sig: str | None = None
        messages_in = body.get("messages", [])
        if (
            len(messages_in) >= 2
            and messages_in[-1].get("role") == "user"
            and isinstance(messages_in[-1].get("content"), list)
            and any(
                isinstance(b, dict)
                and cast("dict[str, object]", b).get("type") == "tool_result"
                for b in cast("list[object]", messages_in[-1]["content"])
            )
            and messages_in[-2].get("role") == "assistant"
            and isinstance(messages_in[-2].get("content"), list)
        ):
            prev_blocks = cast("list[object]", messages_in[-2]["content"])
            has_tool_use = any(
                isinstance(b, dict)
                and cast("dict[str, object]", b).get("type") == "tool_use"
                for b in prev_blocks
            )
            first_is_thinking = bool(prev_blocks) and isinstance(
                prev_blocks[0], dict
            ) and cast("dict[str, object]", prev_blocks[0]).get("type") in (
                "thinking",
                "redacted_thinking",
            )
            if has_tool_use and not first_is_thinking:
                return httpx.Response(
                    400,
                    json={
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": (
                                f"messages.{len(messages_in) - 2}.content.0: Expected `thinking` "
                                "or `redacted_thinking`, but found `tool_use`."
                            ),
                        },
                    },
                )
        for idx, msg in enumerate(messages_in):
            content = msg.get("content")
            if msg.get("role") != "assistant" or not isinstance(content, list):
                continue
            for block_idx, raw_block in enumerate(cast("list[object]", content)):
                if not isinstance(raw_block, dict):
                    continue
                block = cast("dict[str, object]", raw_block)
                block_type = block.get("type")
                if block_type == "thinking":
                    sig = block.get("signature")
                elif block_type == "redacted_thinking":
                    data_val = block.get("data")
                    sig = f"redacted:{data_val}" if isinstance(data_val, str) else None
                else:
                    continue
                if not isinstance(sig, str) or sig not in issued:
                    if not drop_block:
                        return httpx.Response(
                            400,
                            json={
                                "type": "error",
                                "error": {
                                    "type": "invalid_request_error",
                                    "message": (
                                        f"messages.{idx}.content.{block_idx}: Invalid `signature` in `thinking` block. "
                                        "The block is bound to a different conversation. Remove the block, or set "
                                        '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block".'
                                    ),
                                },
                            },
                        )
                    continue
                expected_prefix, expected_prev = issued[sig]
                actual_prefix = _normalized_prefix(body, idx)
                prev_ok = last_seen_sig is None or expected_prev == last_seen_sig
                if actual_prefix != expected_prefix or not prev_ok:
                    if not drop_block:
                        return httpx.Response(
                            400,
                            json={
                                "type": "error",
                                "error": {
                                    "type": "invalid_request_error",
                                    "message": (
                                        f"messages.{idx}.content.{block_idx}: Invalid `signature` in `thinking` block. "
                                        "The block is bound to a different conversation. Remove the block, or set "
                                        '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block".'
                                    ),
                                },
                            },
                        )
                    continue
                last_seen_sig = sig
        sig_out, sse_body = responses[turn_index[0]]
        turn_index[0] += 1
        issued[sig_out] = (_normalized_prefix(body, len(body["messages"])), last_seen_sig)
        return httpx.Response(
            200,
            text=sse_body,
            headers={"content-type": "text/event-stream"},
        )

    async def push(frame: Frame, *_args: object) -> None:
        pushed.append(frame)

    service._client = AsyncAnthropic(  # pyright: ignore[reportPrivateUsage]
        api_key="synthetic",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(respond), trust_env=False
        ),
    )
    monkeypatch.setattr(service, "push_frame", push)
    return service, requests, pushed


def test_production_memory_refresh_and_prefix_edit_succeed_without_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live voice/typed memory refresh transforms a DialogueContext holding an
    empty signed thought, removes the old memory note, and repositions the new
    note before Turn 2 without raising TypeError or failing Anthropic prefix checks."""
    from pipecat.frames.frames import LLMMessagesTransformFrame
    from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator

    from therapy.integrations.pipecat.dialogue_context import DialogueContext
    from therapy.knowledge.context import MEMORY_MARKER

    sig1 = "EqQBCkYIBxgCKkBturn1"
    sig2 = "EqQBCkYIBxgCKkBturn2"
    turn1_sse = _turn_with_omitted_thinking("claude-fable-5-2").replace(SIGNATURE, sig1)
    turn2_sse = _turn_with_omitted_thinking("claude-fable-5-2").replace(SIGNATURE, sig2)
    service, requests, pushed = _prefix_checking_service(
        monkeypatch, "claude-fable-5-2", [(sig1, turn1_sse), (sig2, turn2_sse)]
    )
    context = DialogueContext(
        LLMContext(
            messages=[
                {"role": "system", "content": "Persona."},
                {"role": "system", "content": f"{MEMORY_MARKER}\nold memory"},
            ]
        )
    )
    context.install_words(1, "user", "Oi.")
    user_aggregator = LLMUserAggregator(context)

    async def scenario() -> None:
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        await _store_like_the_assistant_aggregator(context, pushed)
        pushed.clear()
        await user_aggregator.process_frame(
            LLMMessagesTransformFrame(
                transform=lambda messages: pipeline._replace_pipecat_context(  # pyright: ignore[reportPrivateUsage]
                    messages, f"{MEMORY_MARKER}\nfresh memory"
                ),
                run_llm=False,
            ),
            FrameDirection.DOWNSTREAM,
        )
        context.install_words(2, "user", "Você ainda está aí?")
        context.reposition_before(2, pipeline._is_memory_note)  # pyright: ignore[reportPrivateUsage]
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

    asyncio.run(scenario())

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    assert (
        "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
        == REPLY
    )
    assert len(requests) == 2
    assistant_msg = requests[1]["messages"][1]
    assert assistant_msg["role"] == "assistant"
    # Turn 1's thinking block was invalidated by removing old memory and dropped proactively.
    if isinstance(assistant_msg["content"], list):
        assert not any(
            isinstance(block, dict)
            and cast("dict[str, object]", block).get("type") == "thinking"
            for block in cast("list[object]", assistant_msg["content"])
        )


def test_reposition_before_earlier_user_turn_drops_invalidated_thought(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving a note ahead of an earlier user turn invalidates thoughts after it."""
    from therapy.integrations.pipecat.dialogue_context import DialogueContext
    from therapy.knowledge.context import MEMORY_MARKER

    sig1 = "EqQBCkYIBxgCKkBrepos1"
    sig2 = "EqQBCkYIBxgCKkBrepos2"
    turn1_sse = _turn_with_omitted_thinking("claude-mythos-5-2").replace(SIGNATURE, sig1)
    turn2_sse = _turn_with_omitted_thinking("claude-mythos-5-2").replace(SIGNATURE, sig2)
    service, requests, pushed = _prefix_checking_service(
        monkeypatch, "claude-mythos-5-2", [(sig1, turn1_sse), (sig2, turn2_sse)]
    )
    context = DialogueContext(
        LLMContext(messages=[{"role": "system", "content": "Persona."}])
    )
    context.install_words(1, "user", "Primeiro turno.")

    async def scenario() -> None:
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        await _store_like_the_assistant_aggregator(context, pushed)
        pushed.clear()
        context.add_message({"role": "system", "content": f"{MEMORY_MARKER}\nlate note"})
        context.install_words(2, "user", "Segundo turno.")
        # Reposition the memory note before row 1, mutating sig1's prefix.
        context.reposition_before(1, pipeline._is_memory_note)  # pyright: ignore[reportPrivateUsage]
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

    asyncio.run(scenario())

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    assert len(requests) == 2
    assert (
        "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
        == REPLY
    )


def test_tool_continuation_preserves_required_thinking_after_earlier_memory_edit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After Turn 1's memory edit invalidates Turn 1's thought, Turn 2's tool
    call produces a fresh thinking block whose prefix stays intact and MUST be
    replayed alongside tool_use on the tool-result continuation."""
    from pipecat.adapters.schemas.function_schema import FunctionSchema
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

    from therapy.integrations.pipecat.dialogue_context import DialogueContext
    from therapy.knowledge.context import MEMORY_MARKER

    sig1 = "EqQBCkYIBxgCKkBtoolturn1"
    sig2 = "EqQBCkYIBxgCKkBtoolturn2"
    sig3 = "EqQBCkYIBxgCKkBtoolturn3"
    turn1_sse = _turn_with_omitted_thinking("claude-opus-5-5").replace(SIGNATURE, sig1)
    turn2_sse = _turn_with_tool_use("claude-opus-5-5", sig2, "toolu_01")
    turn3_sse = _turn_with_omitted_thinking("claude-opus-5-5").replace(SIGNATURE, sig3)
    service, requests, pushed = _prefix_checking_service(
        monkeypatch,
        "claude-opus-5-5",
        [(sig1, turn1_sse), (sig2, turn2_sse), (sig3, turn3_sse)],
    )

    async def _skip_tool_exec(_calls: object) -> None:
        return None

    monkeypatch.setattr(service, "run_function_calls", _skip_tool_exec)
    tools = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="lookup_note",
                description="Look up a note",
                properties={"topic": {"type": "string"}},
                required=["topic"],
            )
        ]
    )
    context = DialogueContext(
        LLMContext(
            messages=[
                {"role": "system", "content": "Persona."},
                {"role": "system", "content": f"{MEMORY_MARKER}\nold memory"},
            ],
            tools=tools,
        )
    )
    context.set_tools(tools)
    context.install_words(1, "user", "Oi.")

    async def scenario() -> None:
        # Turn 1
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        await _store_like_the_assistant_aggregator(context, pushed)
        pushed.clear()
        # Turn 2 memory refresh invalidates sig1, then model emits sig2 + tool_use
        context.set_messages(
            pipeline._replace_pipecat_context(  # pyright: ignore[reportPrivateUsage]
                context.get_messages(), f"{MEMORY_MARKER}\nnew memory"
            )
        )
        context.install_words(2, "user", "Veja minha nota sobre sono.")
        context.reposition_before(2, pipeline._is_memory_note)  # pyright: ignore[reportPrivateUsage]
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        # Store sig2 + tool_use + tool_result in context (as Pipecat does for tool continuations)
        aggregator = LLMAssistantAggregator(context)
        for frame in pushed:
            if isinstance(frame, LLMThoughtStartFrame):
                await aggregator._handle_thought_start(frame)  # pyright: ignore[reportPrivateUsage]
            elif isinstance(frame, LLMThoughtTextFrame):
                await aggregator._handle_thought_text(frame)  # pyright: ignore[reportPrivateUsage]
            elif isinstance(frame, LLMThoughtEndFrame):
                await aggregator._handle_thought_end(frame)  # pyright: ignore[reportPrivateUsage]
        context.add_message(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "toolu_01",
                        "type": "function",
                        "function": {
                            "name": "lookup_note",
                            "arguments": '{"topic":"sleep"}',
                        },
                    }
                ],
            }
        )
        context.add_message(
            {
                "role": "tool",
                "tool_call_id": "toolu_01",
                "content": "Dormiu 7 horas.",
            }
        )
        pushed.clear()
        # Turn 2 tool continuation
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

    asyncio.run(scenario())

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    assert len(requests) == 3
    continuation = requests[2]["messages"]
    # Turn 1 assistant message must NOT carry invalidated sig1
    turn1_content = continuation[1]["content"]
    if isinstance(turn1_content, list):
        assert not any(
            isinstance(block, dict)
            and cast("dict[str, object]", block).get("type") == "thinking"
            for block in cast("list[object]", turn1_content)
        )
    # Turn 2 tool_use assistant message MUST preserve sig2 before tool_use
    tool_assistant = continuation[3]
    assert tool_assistant["role"] == "assistant"
    assert tool_assistant["content"][0] == {
        "type": "thinking",
        "thinking": "",
        "signature": sig2,
    }
    assert tool_assistant["content"][1]["type"] == "tool_use"
    assert (
        "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
        == REPLY
    )


def test_untracked_prefix_mismatch_400_recovers_once_without_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If an externally supplied signed thought fails Anthropic's prefix check
    with HTTP 400, the service retries once without invalidated thinking blocks."""
    from pipecat.processors.aggregators.llm_context import LLMSpecificMessage

    sig_new = "EqQBCkYIBxgCKkBrecovered"
    sse_ok = _turn_with_omitted_thinking("claude-fable-5-2").replace(SIGNATURE, sig_new)
    service, requests, pushed = _prefix_checking_service(
        monkeypatch, "claude-fable-5-2", [(sig_new, sse_ok)]
    )
    context = LLMContext(
        messages=[
            {"role": "system", "content": "Persona."},
            {"role": "user", "content": "Oi."},
            LLMSpecificMessage(
                llm="anthropic",
                message={"type": "thought", "text": "", "signature": "stale-foreign-sig"},
            ),
            {"role": "assistant", "content": "Olá."},
            {"role": "user", "content": "Tudo bem?"},
        ]
    )

    asyncio.run(
        service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
    )

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    assert len(requests) == 2
    assert (
        "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
        == REPLY
    )


def test_adapter_handles_thinking_only_empty_text_and_malformed_specific_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thinking-only turn or empty assistant string must not emit an empty
    text block or a thinking-only turn between cached user messages, and
    malformed Anthropic LLMSpecificMessages must be dropped instead of raising."""
    from pipecat.processors.aggregators.llm_context import LLMSpecificMessage

    service, _requests, _pushed = _service(monkeypatch, "claude-opus-5-5", "default")
    adapter = service.get_llm_adapter()

    # 1. Thinking-only interrupted assistant turn with prompt caching enabled
    thinking_only_ctx = LLMContext(
        messages=[
            {"role": "user", "content": "Oi."},
            LLMSpecificMessage(
                llm="anthropic",
                message={"type": "thought", "text": "", "signature": SIGNATURE},
            ),
            {"role": "user", "content": "Espera."},
        ]
    )
    params_thinking_only = adapter.get_llm_invocation_params(
        thinking_only_ctx, enable_prompt_caching=True
    )
    assert all(msg["role"] != "assistant" for msg in params_thinking_only["messages"])

    # 2. Thinking + empty assistant string must not emit {"type": "text", "text": ""}
    empty_assistant_ctx = LLMContext(
        messages=[
            {"role": "user", "content": "Oi."},
            LLMSpecificMessage(
                llm="anthropic",
                message={"type": "thought", "text": "", "signature": SIGNATURE},
            ),
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "Ainda aí?"},
        ]
    )
    params_empty = adapter.get_llm_invocation_params(
        empty_assistant_ctx, enable_prompt_caching=False
    )
    for msg in params_empty["messages"]:
        content = msg["content"]
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    assert block.get("text") != ""
    assert all(msg["role"] != "assistant" for msg in params_empty["messages"])

    # 3. Malformed provider-specific payloads without type="thought" must not raise
    malformed_ctx = LLMContext(
        messages=[
            {"role": "user", "content": "Oi."},
            LLMSpecificMessage(llm="anthropic", message={"foo": "bar"}),
            LLMSpecificMessage(llm="anthropic", message="not-a-dict"),
            LLMSpecificMessage(llm="anthropic", message={"role": "assistant"}),
        ]
    )
    params_malformed = adapter.get_llm_invocation_params(
        malformed_ctx, enable_prompt_caching=False
    )
    assert params_malformed["messages"] == [{"role": "user", "content": "Oi."}]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-5-5", True),
        ("claude-opus-5-5-20261021", True),
        ("claude-opus-5-5-latest", True),
        ("claude-sonnet-5-5", True),
        ("claude-fable-5", True),
        ("claude-fable-5-1", True),
        ("claude-fable-5-2", True),
        ("claude-fable-5-2-20261101", True),
        ("claude-mythos-5-preview", True),
        ("claude-mythos-5-2", True),
        ("aliasclaude-opus-5-5", False),
        ("claude-opus-5-5-6", False),
        ("claude-opus-5-50", False),
        ("claude-opus-5", False),
        ("claude-haiku-5-5", False),
        ("claude-opus-4-8", False),
    ],
)
def test_always_thinking_model_matcher_is_anchored(model: str, expected: bool) -> None:
    from therapy import llm_defaults

    assert llm_defaults.anthropic_thinking_always_on(model) is expected


def test_late_memory_refresh_keeps_older_thought_and_preserves_fresh_tool_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Turn 3's memory refresh keeps Turn 1's valid thought (sig1) and
    invalidates Turn 2's middle thought (sig2), Turn 3's fresh tool-call thought
    (sig3, recorded with prev=sig1) MUST still be preserved on Request 4."""
    from pipecat.adapters.schemas.function_schema import FunctionSchema
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

    from therapy.integrations.pipecat.dialogue_context import DialogueContext
    from therapy.knowledge.context import MEMORY_MARKER

    sig1 = "EqQBCkYIBxgCKkBlate1"
    sig2 = "EqQBCkYIBxgCKkBlate2"
    sig3 = "EqQBCkYIBxgCKkBlate3"
    sig4 = "EqQBCkYIBxgCKkBlate4"
    service, requests, pushed = _prefix_checking_service(
        monkeypatch,
        "claude-opus-5-5",
        [
            (sig1, _turn_with_omitted_thinking("claude-opus-5-5").replace(SIGNATURE, sig1)),
            (sig2, _turn_with_omitted_thinking("claude-opus-5-5").replace(SIGNATURE, sig2)),
            (sig3, _turn_with_tool_use("claude-opus-5-5", sig3, "toolu_late_1")),
            (sig4, _turn_with_omitted_thinking("claude-opus-5-5").replace(SIGNATURE, sig4)),
        ],
    )

    async def _skip_tool_exec(_calls: object) -> None:
        return None

    monkeypatch.setattr(service, "run_function_calls", _skip_tool_exec)
    tools = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="lookup_note",
                description="Look up a note",
                properties={"topic": {"type": "string"}},
                required=["topic"],
            )
        ]
    )
    context = DialogueContext(
        LLMContext(messages=[{"role": "system", "content": "Persona."}], tools=tools)
    )
    context.set_tools(tools)
    context.install_words(1, "user", "Turno 1 sem memória.")

    async def scenario() -> None:
        # Request 1 (no memory): produces sig1
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        await _store_like_the_assistant_aggregator(context, pushed)
        pushed.clear()

        # Request 2 (memory added before user 2 — sig1 stays valid!): produces sig2 (prev=sig1)
        context.set_messages(
            pipeline._replace_pipecat_context(  # pyright: ignore[reportPrivateUsage]
                context.get_messages(), f"{MEMORY_MARKER}\nmemory 2"
            )
        )
        context.install_words(2, "user", "Turno 2 com memória 2.")
        context.reposition_before(2, pipeline._is_memory_note)  # pyright: ignore[reportPrivateUsage]
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        await _store_like_the_assistant_aggregator(context, pushed)
        pushed.clear()

        # Request 3 (late memory refresh removes memory 2, invalidating sig2 while keeping sig1):
        # produces sig3 (prev=sig1) + tool_use
        context.set_messages(
            pipeline._replace_pipecat_context(  # pyright: ignore[reportPrivateUsage]
                context.get_messages(), f"{MEMORY_MARKER}\nmemory 3"
            )
        )
        context.install_words(3, "user", "Turno 3 chama ferramenta.")
        context.reposition_before(3, pipeline._is_memory_note)  # pyright: ignore[reportPrivateUsage]
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        aggregator = LLMAssistantAggregator(context)
        for frame in pushed:
            if isinstance(frame, LLMThoughtStartFrame):
                await aggregator._handle_thought_start(frame)  # pyright: ignore[reportPrivateUsage]
            elif isinstance(frame, LLMThoughtTextFrame):
                await aggregator._handle_thought_text(frame)  # pyright: ignore[reportPrivateUsage]
            elif isinstance(frame, LLMThoughtEndFrame):
                await aggregator._handle_thought_end(frame)  # pyright: ignore[reportPrivateUsage]
        context.add_message(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "toolu_late_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_note",
                            "arguments": '{"topic":"sleep"}',
                        },
                    }
                ],
            }
        )
        context.add_message(
            {
                "role": "tool",
                "tool_call_id": "toolu_late_1",
                "content": "Dormiu bem.",
            }
        )
        pushed.clear()

        # Request 4 (tool continuation): MUST keep sig1, omit sig2, AND keep sig3!
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

    asyncio.run(scenario())

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    assert len(requests) == 4
    req4 = requests[3]["messages"]
    assert req4[1]["content"][0]["signature"] == sig1
    turn2_content = req4[3]["content"]
    if isinstance(turn2_content, list):
        assert not any(
            isinstance(b, dict)
            and cast("dict[str, object]", b).get("type") == "thinking"
            for b in cast("list[object]", turn2_content)
        )
    tool_assistant = req4[5]
    assert tool_assistant["role"] == "assistant"
    assert tool_assistant["content"][0] == {
        "type": "thinking",
        "thinking": "",
        "signature": sig3,
    }
    assert tool_assistant["content"][1]["type"] == "tool_use"
    assert (
        "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
        == REPLY
    )


def test_redacted_thinking_is_preserved_and_replayed_on_tool_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anthropic redacted_thinking blocks streamed before tool_use must be
    stored and replayed verbatim as redacted_thinking on the tool continuation."""
    from pipecat.adapters.schemas.function_schema import FunctionSchema
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

    redacted_data = "EmwKAhgB_opaque_redacted_payload"
    sig_final = "EqQBCkYIBxgCKkBafterRedacted"
    service, requests, pushed = _prefix_checking_service(
        monkeypatch,
        "claude-opus-5-5",
        [
            (
                f"redacted:{redacted_data}",
                _turn_with_redacted_thinking_and_tool_use(
                    "claude-opus-5-5", redacted_data, "toolu_redacted_1"
                ),
            ),
            (
                sig_final,
                _turn_with_omitted_thinking("claude-opus-5-5").replace(
                    SIGNATURE, sig_final
                ),
            ),
        ],
    )

    async def _skip_tool_exec(_calls: object) -> None:
        return None

    monkeypatch.setattr(service, "run_function_calls", _skip_tool_exec)
    tools = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="lookup_note",
                description="Look up a note",
                properties={"topic": {"type": "string"}},
                required=["topic"],
            )
        ]
    )
    context = LLMContext(
        messages=[
            {"role": "system", "content": "Persona."},
            {"role": "user", "content": "Veja a nota."},
        ],
        tools=tools,
    )

    async def scenario() -> None:
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        aggregator = LLMAssistantAggregator(context)
        for frame in pushed:
            if isinstance(frame, LLMThoughtStartFrame):
                await aggregator._handle_thought_start(frame)  # pyright: ignore[reportPrivateUsage]
            elif isinstance(frame, LLMThoughtTextFrame):
                await aggregator._handle_thought_text(frame)  # pyright: ignore[reportPrivateUsage]
            elif isinstance(frame, LLMThoughtEndFrame):
                await aggregator._handle_thought_end(frame)  # pyright: ignore[reportPrivateUsage]
        context.add_message(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "toolu_redacted_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_note",
                            "arguments": '{"topic":"sleep"}',
                        },
                    }
                ],
            }
        )
        context.add_message(
            {
                "role": "tool",
                "tool_call_id": "toolu_redacted_1",
                "content": "Nota encontrada.",
            }
        )
        pushed.clear()
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

    asyncio.run(scenario())

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    assert len(requests) == 2
    tool_assistant = requests[1]["messages"][1]
    assert tool_assistant["role"] == "assistant"
    assert tool_assistant["content"][0] == {
        "type": "redacted_thinking",
        "data": redacted_data,
    }
    assert tool_assistant["content"][1]["type"] == "tool_use"
    assert (
        "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
        == REPLY
    )


def test_memory_edit_between_tool_use_and_tool_result_recovers_active_tool_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If memory changes AFTER Claude emits thinking + tool_use and BEFORE
    tool_result is dispatched, the active tool exchange must NOT strip its
    required thinking block and fail with HTTP 400; instead it must send the
    block with prefix_mismatch_behavior='drop_block' + beta header, and the
    following turn must stay valid without drop_block."""
    from pipecat.adapters.schemas.function_schema import FunctionSchema
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

    from therapy.integrations.pipecat.dialogue_context import DialogueContext
    from therapy.knowledge.context import MEMORY_MARKER

    sig_tool = "EqQBCkYIBxgCKkBmidTool1"
    sig_after = "EqQBCkYIBxgCKkBmidTool2"
    sig_next = "EqQBCkYIBxgCKkBmidTool3"
    service, requests, pushed = _prefix_checking_service(
        monkeypatch,
        "claude-opus-5-5",
        [
            (sig_tool, _turn_with_tool_use("claude-opus-5-5", sig_tool, "toolu_mid_1")),
            (
                sig_after,
                _turn_with_omitted_thinking("claude-opus-5-5").replace(
                    SIGNATURE, sig_after
                ),
            ),
            (
                sig_next,
                _turn_with_omitted_thinking("claude-opus-5-5").replace(
                    SIGNATURE, sig_next
                ),
            ),
        ],
    )

    async def _skip_tool_exec(_calls: object) -> None:
        return None

    monkeypatch.setattr(service, "run_function_calls", _skip_tool_exec)
    tools = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="lookup_note",
                description="Look up a note",
                properties={"topic": {"type": "string"}},
                required=["topic"],
            )
        ]
    )
    context = DialogueContext(
        LLMContext(
            messages=[
                {"role": "system", "content": "Persona."},
                {"role": "system", "content": f"{MEMORY_MARKER}\nmemory before tool"},
            ],
            tools=tools,
        )
    )
    context.set_tools(tools)
    context.install_words(1, "user", "Veja minha nota.")

    async def scenario() -> None:
        # Request 1: emits sig_tool + tool_use
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        aggregator = LLMAssistantAggregator(context)
        for frame in pushed:
            if isinstance(frame, LLMThoughtStartFrame):
                await aggregator._handle_thought_start(frame)  # pyright: ignore[reportPrivateUsage]
            elif isinstance(frame, LLMThoughtTextFrame):
                await aggregator._handle_thought_text(frame)  # pyright: ignore[reportPrivateUsage]
            elif isinstance(frame, LLMThoughtEndFrame):
                await aggregator._handle_thought_end(frame)  # pyright: ignore[reportPrivateUsage]
        context.add_message(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "toolu_mid_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_note",
                            "arguments": '{"topic":"sleep"}',
                        },
                    }
                ],
            }
        )
        # Memory edit occurs BETWEEN tool_use and tool_result, invalidating sig_tool's prefix!
        context.set_messages(
            pipeline._replace_pipecat_context(  # pyright: ignore[reportPrivateUsage]
                context.get_messages(), f"{MEMORY_MARKER}\nmemory changed mid-tool"
            )
        )
        context.add_message(
            {
                "role": "tool",
                "tool_call_id": "toolu_mid_1",
                "content": "Dormiu 8 horas.",
            }
        )
        pushed.clear()

        # Request 2 (tool continuation): MUST succeed using drop_block without stripping thinking
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
        assert (
            "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
            == REPLY
        )
        await _store_like_the_assistant_aggregator(context, pushed)
        pushed.clear()

        # Request 3 (normal next user turn): sig_tool is now stripped locally and sig_after replays cleanly
        context.install_words(2, "user", "Obrigado.")
        await service.process_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

    asyncio.run(scenario())

    assert not [frame for frame in pushed if isinstance(frame, ErrorFrame)]
    assert len(requests) == 3
    # Request 2 kept the thinking block for the open tool exchange and sent drop_block
    req2 = requests[1]
    assert req2["thinking"].get("block_binding") == {
        "prefix_mismatch_behavior": "drop_block"
    }
    assert req2["messages"][1]["content"][0] == {
        "type": "thinking",
        "thinking": "",
        "signature": sig_tool,
    }
    assert req2["messages"][1]["content"][1]["type"] == "tool_use"
    # Request 3 did NOT need drop_block and preserved sig_after while stripping stale sig_tool
    req3 = requests[2]
    assert "block_binding" not in req3["thinking"]
    assert req3["messages"][1]["content"][0]["type"] == "tool_use"
    assert req3["messages"][3]["content"][0] == {
        "type": "thinking",
        "thinking": "",
        "signature": sig_after,
    }
    assert (
        "".join(frame.text for frame in pushed if isinstance(frame, LLMTextFrame))
        == REPLY
    )
