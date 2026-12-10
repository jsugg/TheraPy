"""The request answering a barge-in is told how much of the reply before it was heard.

Only that request's own copy of the conversation changes: the stored reply and the
shared context keep its words whole.
"""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.dialogue_context import DialogueContext

_REPLY = (
    "I hear how tired you are this week and I wonder whether the late nights at "
    "work have something to do with it"
)
_UNHEARD = (
    "[Your previous reply was cut off before the user heard it because they kept "
    "talking. Answer both their previous message and this one together as one "
    "cohesive reply.]"
)
_BARELY_HEARD = (
    "[Your reply above was cut off right as it started because the user kept "
    "talking. Answer both their previous message and this one together without "
    "repeating what they already heard.]"
)


def _system(content: str) -> LLMContextMessage:
    return cast(LLMContextMessage, {"role": "system", "content": content})


def _conversation(*parts: str) -> DialogueContext:
    """Prompt, the owner's first message (1), the reply cut off (2), then each part
    the owner went on with (3, 4, ...)."""
    context = DialogueContext(LLMContext(messages=[_system("prompt")]))
    context.install_words(1, "user", "This week has been a lot.")
    context.install_words(2, "assistant", _REPLY)
    for row, words in enumerate(parts, start=3):
        context.install_words(row, "user", words)
    return context


def _said(context: LLMContext) -> list[tuple[str, str]]:
    return [
        (str(message.get("role")), str(message.get("content")))
        for message in context.get_messages()
        if isinstance(message, dict)
    ]


def _first_words(count: int) -> str:
    return " ".join(_REPLY.split()[:count])


# --- DialogueContext.replace_words ---------------------------------------------------


def test_replaced_words_change_this_copy_only() -> None:
    shared = _conversation("And then my boss called.")
    shared_message = next(m for m in shared.get_messages() if m.get("content") == _REPLY)  # type: ignore[union-attr]
    before = deepcopy(shared.get_messages())
    request = DialogueContext(shared)

    assert request.replace_words(2, "I hear how tired [interrupted by user]")

    assert request.matches_words(2, "assistant", "I hear how tired [interrupted by user]")
    assert shared.get_messages() == before
    assert shared.matches_words(2, "assistant", _REPLY)
    assert shared_message == {"role": "assistant", "content": _REPLY}
    assert _said(request)[2] == ("assistant", "I hear how tired [interrupted by user]")
    copied = DialogueContext(request)
    assert copied.matches_words(2, "assistant", "I hear how tired [interrupted by user]")


def test_replaced_words_keep_their_row_and_its_notes() -> None:
    request = _conversation("And then my boss called.")
    assert request.note_before(2, _system("tone note"))

    assert request.replace_words(2, "shorter")

    assert request.holds(2)
    assert _said(request)[1:4] == [
        ("user", "This week has been a lot."),
        ("system", "tone note"),
        ("assistant", "shorter"),
    ]
    assert [row for row, _note in request.notes()] == [2]
    request.omit_rows(frozenset({2}))
    assert not request.holds(2)
    assert ("assistant", "shorter") not in _said(request)
    assert ("system", "tone note") not in _said(request)


def test_replaced_words_are_restricted_like_any_row() -> None:
    request = _conversation("And then my boss called.")
    assert request.replace_words(3, "later words")

    request.restrict(2)

    assert not request.holds(3)
    assert ("user", "later words") not in _said(request)


def test_a_row_this_copy_does_not_hold_is_not_replaced() -> None:
    request = _conversation()
    before = deepcopy(request.get_messages())

    assert not request.replace_words(9, "nothing")

    assert request.get_messages() == before


# --- What the page says it played --------------------------------------------------


@pytest.mark.parametrize(
    ("wire", "expected"),
    [
        (1234, 1234),
        (1234.9, 1234),
        (pipeline._BARGE_IN_HEARD_MAX_MS + 5, pipeline._BARGE_IN_HEARD_MAX_MS),  # pyright: ignore[reportPrivateUsage]
        (0, None),
        (-40, None),
        (True, None),
        (False, None),
        ("900", None),
        (None, None),
        (math.nan, None),
        (math.inf, None),
        ([900], None),
    ],
)
def test_only_a_positive_count_from_the_page_is_used(wire: object, expected: int | None) -> None:
    assert pipeline._wire_heard_ms(wire) == expected  # pyright: ignore[reportPrivateUsage]


def test_without_the_pages_count_the_heard_time_is_the_bots_own_less_its_lag() -> None:
    heard = pipeline._barge_in_heard_ms  # pyright: ignore[reportPrivateUsage]

    assert heard(1500, speaking_since=10.0, now=20.0) == 1500
    assert heard(0, speaking_since=10.0, now=12.5) == 2200
    assert heard(None, speaking_since=10.0, now=10.1) == 0
    assert heard("bad", speaking_since=None, now=12.0) == 0


# --- The words estimated heard -------------------------------------------------------


@pytest.mark.parametrize(
    ("heard_ms", "count"),
    [(0, 1), (399, 1), (800, 2), (1999, 4), (5000, 12), (600_000, len(_REPLY.split()))],
)
def test_the_spoken_prefix_is_whole_words_at_a_steady_pace(heard_ms: int, count: int) -> None:
    prefix = pipeline._spoken_prefix(_REPLY, heard_ms)  # pyright: ignore[reportPrivateUsage]

    assert prefix == _first_words(count)


def test_a_reply_with_one_long_word_is_never_split() -> None:
    assert pipeline._spoken_prefix("Supercalifragilistic.", 10_000) == "Supercalifragilistic."  # pyright: ignore[reportPrivateUsage]


# --- The three tiers -----------------------------------------------------------------


def _projected(heard_ms: int, *parts: str) -> tuple[DialogueContext, DialogueContext]:
    shared = _conversation(*(parts or ("And then my boss called.",)))
    request = DialogueContext(shared)
    pipeline._project_barge_in(  # pyright: ignore[reportPrivateUsage]
        request, pipeline._BargedInReply(2, _REPLY, heard_ms)  # pyright: ignore[reportPrivateUsage]
    )
    return shared, request


@pytest.mark.parametrize("heard_ms", [0, 300, 499])
def test_a_reply_cut_off_before_it_was_heard_is_left_out_and_explained(heard_ms: int) -> None:
    shared, request = _projected(heard_ms)

    assert _said(request) == [
        ("system", "prompt"),
        ("user", "This week has been a lot."),
        ("system", _UNHEARD),
        ("user", "And then my boss called."),
    ]
    assert shared.matches_words(2, "assistant", _REPLY)
    assert len(shared.get_messages()) == 4


@pytest.mark.parametrize(("heard_ms", "count"), [(500, 1), (1200, 3), (1999, 4)])
def test_a_reply_barely_begun_keeps_what_was_heard_and_says_so(heard_ms: int, count: int) -> None:
    shared, request = _projected(heard_ms)

    assert _said(request) == [
        ("system", "prompt"),
        ("user", "This week has been a lot."),
        ("assistant", f"{_first_words(count)} [cut off as user kept talking]"),
        ("system", _BARELY_HEARD),
        ("user", "And then my boss called."),
    ]
    assert shared.matches_words(2, "assistant", _REPLY)


@pytest.mark.parametrize(("heard_ms", "count"), [(2000, 5), (4000, 10)])
def test_a_reply_heard_in_part_keeps_what_was_heard(heard_ms: int, count: int) -> None:
    shared, request = _projected(heard_ms)

    assert _said(request) == [
        ("system", "prompt"),
        ("user", "This week has been a lot."),
        ("assistant", f"{_first_words(count)} [interrupted by user]"),
        ("user", "And then my boss called."),
    ]
    assert shared.matches_words(2, "assistant", _REPLY)


def test_the_note_goes_before_the_message_that_cut_in_not_the_last_part() -> None:
    _shared, request = _projected(300, "And then my boss called.", "He wants me in Sunday.")

    assert _said(request)[1:] == [
        ("user", "This week has been a lot."),
        ("system", _UNHEARD),
        ("user", "And then my boss called."),
        ("user", "He wants me in Sunday."),
    ]


def test_a_request_that_does_not_hold_the_reply_is_left_as_it_is() -> None:
    shared = _conversation("And then my boss called.")
    request = DialogueContext(shared)
    request.omit_rows(frozenset({2}))
    before = deepcopy(request.get_messages())

    pipeline._project_barge_in(  # pyright: ignore[reportPrivateUsage]
        request, pipeline._BargedInReply(2, _REPLY, 300)  # pyright: ignore[reportPrivateUsage]
    )

    assert request.get_messages() == before


# --- What waits for the request that answers the barge-in ------------------------------


def test_a_barge_in_waits_for_its_own_turns_request_only() -> None:
    pending = pipeline._BargeIns()  # pyright: ignore[reportPrivateUsage]
    reply = pipeline._BargedInReply(2, _REPLY, 1200)  # pyright: ignore[reportPrivateUsage]
    pending.note("part-two", (reply,))

    assert pending.take(("unrelated",)) == ()
    assert pending.take(("part-two",)) == (reply,)
    assert pending.take(("part-two",)) == ()


@pytest.mark.parametrize("ending", ["cancelled", "empty", "unheard", "disconnected"])
def test_a_barge_in_whose_turn_comes_to_nothing_is_forgotten(ending: str) -> None:
    pending = pipeline._BargeIns()  # pyright: ignore[reportPrivateUsage]
    pending.note("part-two", (pipeline._BargedInReply(2, _REPLY, 300),))  # pyright: ignore[reportPrivateUsage]
    pending.note("part-three", (pipeline._BargedInReply(5, _REPLY, 300),))  # pyright: ignore[reportPrivateUsage]

    if ending == "disconnected":
        pending.clear()
    else:
        pending.forget("part-two")

    assert pending.take(("part-two",)) == ()
    assert pending.take(("part-three",)) == (() if ending == "disconnected" else (
        pipeline._BargedInReply(5, _REPLY, 300),  # pyright: ignore[reportPrivateUsage]
    ))


def test_the_barge_ins_waiting_are_bounded() -> None:
    pending = pipeline._BargeIns()  # pyright: ignore[reportPrivateUsage]
    reply = pipeline._BargedInReply(2, _REPLY, 300)  # pyright: ignore[reportPrivateUsage]
    for number in range(100):
        pending.note(f"turn-{number}", (reply,))

    assert pending.take(("turn-0",)) == ()
    assert pending.take(("turn-99",)) == (reply,)


# --- Every provider is asked a well-formed conversation ------------------------------


def test_every_provider_accepts_the_two_messages_left_side_by_side(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    from pipecat.services.anthropic.llm import AnthropicLLMService
    from pipecat.services.ollama.llm import OLLamaLLMService
    from pipecat.services.openrouter.llm import OpenRouterLLMService

    del data_dir
    _shared, request = _projected(300)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    local = pipeline.make_llm_service()
    assert isinstance(local, OLLamaLLMService)
    hosted_free = OpenRouterLLMService(
        api_key="unused", settings=OpenRouterLLMService.Settings(model="unused")
    )
    anthropic = AnthropicLLMService(
        api_key="unused", settings=AnthropicLLMService.Settings(model="unused")
    )

    for service in (local, hosted_free):
        params = service.get_llm_adapter().get_llm_invocation_params(
            request, system_instruction=None,
            convert_developer_to_user=not service.supports_developer_role,
        )
        roles = [(m["role"], m["content"]) for m in params["messages"]]  # type: ignore[index]
        assert roles[1:] == [
            ("user", "This week has been a lot."),
            ("system", _UNHEARD),
            ("user", "And then my boss called."),
        ], roles
    hosted = anthropic._get_llm_invocation_params(request)  # pyright: ignore[reportPrivateUsage]
    messages = cast("list[dict[str, object]]", hosted["messages"])
    assert [m["role"] for m in messages] == ["user"]
    asked = str(messages[0]["content"])
    for words in ("This week has been a lot.", _UNHEARD, "And then my boss called."):
        assert words in asked, asked
