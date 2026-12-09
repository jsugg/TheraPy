"""DialogueContext.install_words_before: a later row placed ahead of an earlier one."""

from __future__ import annotations

from typing import cast

from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage

from therapy.integrations.pipecat.dialogue_context import DialogueContext

NOTE = "I'm sorry, I couldn't finish that reply. Please try again."
TYPED = "Answer this current turn beside the old note."
LATE = "My late recognition was already answered by the note."
PIN = "Reply to the user's next message entirely in English."


def _system(content: str) -> LLMContextMessage:
    return cast(LLMContextMessage, {"role": "system", "content": content})


def _context() -> DialogueContext:
    context = DialogueContext(LLMContext(messages=[_system("prompt")]))
    context.install_words(10, "assistant", NOTE)
    context.get_messages().append(_system(PIN))
    context.install_words(11, "user", TYPED)
    return context


def _said(context: DialogueContext) -> list[tuple[str, str]]:
    return [
        (str(message.get("role")), str(message.get("content")))
        for message in context.get_messages()
        if isinstance(message, dict)
    ]


def test_a_later_row_goes_ahead_of_the_anchor_and_its_leading_notes() -> None:
    context = _context()

    assert context.install_words_before(11, 12, "user", LATE)

    assert _said(context) == [
        ("system", "prompt"),
        ("assistant", NOTE),
        ("user", LATE),
        ("system", PIN),
        ("user", TYPED),
    ]
    assert context.matches_words(12, "user", LATE)


def test_two_later_rows_keep_their_order_ahead_of_the_anchor() -> None:
    context = _context()

    assert context.install_words_before(11, 12, "user", LATE)
    assert context.install_words_before(11, 13, "user", "And a second late one.")

    assert [said for said in _said(context) if said[0] != "system"] == [
        ("assistant", NOTE),
        ("user", LATE),
        ("user", "And a second late one."),
        ("user", TYPED),
    ]


def test_an_anchor_held_but_no_longer_listed_still_gets_the_row() -> None:
    context = _context()
    typed = next(
        m
        for m in context.get_messages()
        if isinstance(m, dict) and m.get("content") == TYPED
    )
    context.get_messages().remove(typed)

    assert context.install_words_before(11, 12, "user", LATE)

    assert _said(context)[-1] == ("user", LATE), "the row was held but never sent"
    assert context.matches_words(12, "user", LATE)


def test_an_unheld_anchor_falls_back_to_row_order() -> None:
    context = _context()

    assert context.install_words_before(99, 12, "user", LATE)

    assert _said(context)[-1] == ("user", LATE)


def test_a_row_already_held_is_not_installed_twice() -> None:
    context = _context()

    assert not context.install_words_before(11, 10, "assistant", NOTE)
    assert _said(context).count(("assistant", NOTE)) == 1
