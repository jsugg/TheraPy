"""Writing up a conversation must not take longer than the quiet it was given.

Everything on this machine queues behind one model server, so the length of a
housekeeping job is the length of the outage it can cause. The gate next door
keeps these jobs from *starting* while the owner is waiting, and leaves the
machine alone for thirty seconds after a conversation ends — because the most
likely thing to happen next is the owner opening another one. Neither helps once
a job is already under way: cancelling a local generation gives the machine back
far more slowly than starting it again takes it, so a job that overruns simply
overruns.

That makes the summary's own budget the thing that decides whether the settle is
enough. Measured in the browser lane at `d4f9255`:

    llm.attempt  operation=summary  outcome=success  duration_ms=46383.011

Forty-six seconds, against a thirty-second settle — so a summary begun as the
settle expires is still holding the machine when the next conversation tries to
negotiate, which is the failure the settle was added to prevent, arriving from
underneath it.

The prompt asks for "at most about eight sentences". The request was carrying the
generic five-hundred-token budget: two or three times as much rope as the thing
it was asking for, all of it spent on the owner's own machine while they wait.
Nothing reads a longer summary — it is prose for a future conversation to lean
on — so the budget should say what the prompt already says.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from therapy.memory import summarizer

pytestmark = pytest.mark.integration

#: What the prompt actually asks for: about eight sentences of plain prose.
#: Generous at roughly four lines of English per sentence, and far below the
#: five-hundred-token default it used to inherit.
EIGHT_SENTENCES_OF_PROSE = 200

A_CONVERSATION = [
    {"role": "user", "content": "I had a hard morning and I want to talk about it."},
    {"role": "assistant", "content": "I'm here. What happened?"},
]


def _budget_asked_for(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Note what the completion was asked for, without letting it reach a model."""
    asked: dict[str, Any] = {}

    async def note_the_request(*args: object, **kwargs: object) -> str:
        asked.update(kwargs)
        return "The user said their morning had been hard."

    monkeypatch.setattr(summarizer, "complete", note_the_request)
    return asked


def test_the_summary_asks_for_a_budget_the_settle_can_absorb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the write-up is bounded by what it was asked to write.

    This is the defect. `summarize` named a provider, a model and a base URL and
    said nothing about length, so it inherited the generic five-hundred-token
    budget — and the one number that decides how long the machine is gone was
    the one nobody had chosen.
    """
    asked = _budget_asked_for(monkeypatch)

    asyncio.run(summarizer.LLMSummarizer(provider="ollama").summarize(A_CONVERSATION))

    budget = asked.get("max_tokens")
    assert isinstance(budget, int), (
        "the summary of my conversation went to the model with no length on it "
        "at all, so how long my machine is busy afterwards is whatever the "
        "model felt like writing"
    )
    assert budget <= EIGHT_SENTENCES_OF_PROSE, (
        f"the summary is allowed to run to {budget} tokens when the prompt asks "
        "for about eight sentences, and every token over that is my own machine "
        "spent writing something nobody will read — while I am trying to open "
        "the next conversation on it"
    )


def test_a_conversation_with_nothing_in_it_is_not_written_up_at_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the cheapest summary is the one that never runs.

    Guarded here because it is the same concern read the other way: an empty
    session must not reach the model at all, or the app pays a generation for a
    conversation that never happened.
    """
    asked = _budget_asked_for(monkeypatch)

    written = asyncio.run(summarizer.LLMSummarizer(provider="ollama").summarize([]))

    assert written == ""
    assert not asked, (
        "the app spent a whole generation summarising a conversation I never "
        "had, on the machine I am about to ask for something"
    )
