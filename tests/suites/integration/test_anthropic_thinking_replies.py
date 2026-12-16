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


def test_second_turn_replays_an_empty_signed_thinking_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
                {"type": "text", "text": REPLY},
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
    assert payload.get("thinking") == (
        {"type": "adaptive"} if thinking_mode == "adaptive" else None
    )
