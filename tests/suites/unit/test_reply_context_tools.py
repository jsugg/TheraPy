"""A private reply context asks the provider exactly what a tool-less context asks."""

from __future__ import annotations

import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from openai import NOT_GIVEN
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.suites.integration.test_voice_turn_pipeline import (
    exercise_recognized_recovery_projection,
    exercise_reconnect_courtesy_speech_ownership,
)
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.dialogue_context import DialogueContext

type _Dispatch = tuple[str, LLMContext, tuple[object, ...], tuple[object, ...]]


def _requests(monkeypatch: pytest.MonkeyPatch) -> Callable[[LLMContext], tuple[object, ...]]:
    """What the OpenAI-compatible and Anthropic services would send for a context."""
    from pipecat.services.anthropic.llm import AnthropicLLMService
    from pipecat.services.ollama.llm import OLLamaLLMService

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    local = pipeline.make_llm_service()
    assert isinstance(local, OLLamaLLMService)
    hosted = AnthropicLLMService(api_key="unused", settings=AnthropicLLMService.Settings(model="unused"))

    def build(context: LLMContext) -> tuple[object, ...]:
        openai_params = local.get_llm_adapter().get_llm_invocation_params(
            context, system_instruction=None, convert_developer_to_user=not local.supports_developer_role,
        )
        return (
            cast(
                "dict[str, object]",
                local.build_chat_completion_params(openai_params),  # pyright: ignore[reportUnknownMemberType]
            ),
            hosted._get_llm_invocation_params(context),  # pyright: ignore[reportPrivateUsage]
        )

    return build


def _record_dispatches(monkeypatch: pytest.MonkeyPatch) -> list[_Dispatch]:
    """Every context the model is handed, labelled by the function that built it."""
    build = _requests(monkeypatch)
    built_in: dict[int, str] = {}
    seen: list[_Dispatch] = []
    model = pipeline.DeterministicTestLLM
    process = FrameProcessor.process_frame
    construct = DialogueContext.__init__

    def label(self: DialogueContext, source: LLMContext) -> None:
        construct(self, source)
        built_in[id(self)] = sys._getframe(1).f_code.co_name  # pyright: ignore[reportPrivateUsage]

    async def observe(self: FrameProcessor, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(self, model) and isinstance(frame, LLMContextFrame):
            tool_less = LLMContext(messages=deepcopy(frame.context.get_messages()))
            seen.append((built_in.get(id(frame.context), "?"), frame.context, build(frame.context), build(tool_less)))
        await process(self, frame, direction)

    monkeypatch.setattr(DialogueContext, "__init__", label)
    monkeypatch.setattr(FrameProcessor, "process_frame", observe)
    return seen


def _assert_tool_less(seen: list[_Dispatch], *expected_builders: str) -> None:
    assert {builder for builder, *_ in seen} >= set(expected_builders), [builder for builder, *_ in seen]
    for builder, context, request, tool_less in seen:
        assert isinstance(context, DialogueContext), builder
        assert (context.tools, context.tool_choice) == (NOT_GIVEN, NOT_GIVEN), builder
        assert request == tool_less, f"the context {builder} built asked the provider more than its messages"


def test_recognized_recovery_and_its_follow_up_ask_only_their_messages(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    seen = _record_dispatches(monkeypatch)
    exercise_recognized_recovery_projection(monkeypatch, "before-rebuild")
    _assert_tool_less(seen, "_recognized_recovery_request", "_request_at_the_boundary")


def test_reconnect_courtesy_asks_only_its_messages(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    seen = _record_dispatches(monkeypatch)
    exercise_reconnect_courtesy_speech_ownership(monkeypatch, "quiet")
    _assert_tool_less(seen, "_queue_reconnect_courtesy")


def _root_contexts(monkeypatch: pytest.MonkeyPatch) -> list[DialogueContext]:
    """Every dialogue context `run_bot` builds itself: the conversation's root."""
    roots: list[DialogueContext] = []
    construct = DialogueContext.__init__

    def keep(self: DialogueContext, source: LLMContext) -> None:
        construct(self, source)
        if sys._getframe(1).f_code.co_name == pipeline.run_bot.__name__:  # pyright: ignore[reportPrivateUsage]
            roots.append(self)

    monkeypatch.setattr(DialogueContext, "__init__", keep)
    return roots


# Red means the root now carries tools: the private copies in `_recognized_recovery_request`,
# `_request_at_the_boundary` and `_queue_reconnect_courtesy` drop them: revisit those three.
def test_the_root_context_offers_the_model_no_tools(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    roots = _root_contexts(monkeypatch)
    exercise_reconnect_courtesy_speech_ownership(monkeypatch, "quiet")
    assert len(roots) == 1, roots
    assert (roots[0].tools, roots[0].tool_choice) == (NOT_GIVEN, NOT_GIVEN)
