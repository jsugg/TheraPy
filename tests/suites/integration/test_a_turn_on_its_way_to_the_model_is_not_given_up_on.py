"""Between being understood and being answered, a turn is still being worked on.

The backstop counts quiet and speaks for a turn nobody is working on. It reads
four signals to decide that: the recording still arriving, the recording being
understood, a reply being written, the reply being spoken. Together they were
meant to cover the whole life of a turn.

They do not. Between the last word being decoded and the model's first token
there is a stretch where none of them is true — the transcript is written and
stored, memory is refreshed, the context is assembled, the request goes out —
and all of that is real work on this turn that reads as silence.

Caught in the browser lane against the real pipeline:

    03:03:29.830  voice.turn_refused  operation=no_progress  duration_ms=8000
    03:03:30.377  llm.attempt         operation=reply        outcome=success

The app gave up on the turn 547 ms before answering it, and the request had not
even gone out when it did. From where the owner sits this is the worst thing
this app does: they are told their message could not be made out, and then the
answer to it arrives underneath the apology.

So the handoff is a signal too. Bounded, unlike the others, because twice now an
in-progress flag with no way of clearing itself has been how a turn gets held
open for ever — a model that never starts must not cost the owner the promise
that they always hear *something*.
"""

from __future__ import annotations

import pytest

from therapy.integrations.pipecat.pipeline import (
    _handed_to_the_model,  # pyright: ignore[reportPrivateUsage]
    _no_longer_with_the_model,  # pyright: ignore[reportPrivateUsage]
    _still_on_its_way_to_the_model,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.integration]

MY_TURN = "the-turn-I-am-waiting-on"
SOMEONE_ELSES = "a-turn-that-is-not-mine"


# Named without the leading underscore because an autouse fixture is reached
# for by pytest rather than by anything in this file, and a private name that
# nothing calls reads as dead code to every tool that looks.
@pytest.fixture(autouse=True)
def forget_every_handoff() -> object:
    """Leave no turn registered behind, in either direction."""
    yield
    for turn in (MY_TURN, SOMEONE_ELSES):
        _no_longer_with_the_model(turn)


def test_a_turn_handed_to_the_model_is_not_a_turn_nobody_is_working_on() -> None:
    """The point: the gap between hearing me and answering me is not silence.

    This is the defect exactly. Everything between the last decoded word and
    the model's first token — storing what I said, refreshing what it knows,
    assembling the context, making the request — happens with every signal the
    backstop reads reading false, so it counts that work as nothing happening
    and gives up on the turn in the middle of it.
    """
    _handed_to_the_model(MY_TURN)

    assert _still_on_its_way_to_the_model(MY_TURN), (
        "my message had been understood and was on its way to the model, and "
        "the app counted that as nothing happening — so it is about to tell me "
        "it could not make out what I said, and then answer me"
    )


def test_another_turns_handoff_is_not_work_on_mine() -> None:
    """The point: the lesson the decode counter already taught, applied here.

    A signal that answers about the process rather than about this turn holds
    every waiting turn open, which is the same outage from the other side. It
    cost two fixes to learn once; this one is per turn from the start.
    """
    _handed_to_the_model(SOMEONE_ELSES)

    assert not _still_on_its_way_to_the_model(MY_TURN), (
        "somebody else's message was on its way to the model and the app "
        "counted that as progress on mine, so the turn nothing will ever "
        "answer is held open by traffic it has nothing to do with"
    )


def test_a_model_that_never_starts_does_not_hold_my_turn_for_ever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: this signal can always let go, unlike the two before it.

    Twice now a flag meaning "work is happening" has had no path back to false
    and held a turn open for the life of the conversation. If the model never
    starts at all, the honest thing is to stop claiming it is about to and let
    the backstop do the job it exists for — late is survivable, never is not.
    """
    _handed_to_the_model(MY_TURN)
    # Pushing the clock rather than sleeping: the allowance is generous by
    # design, and a test that sat through it would be paying for the app's
    # patience out of the suite's wall clock.
    monkeypatch.setattr(
        "therapy.integrations.pipecat.pipeline._MODEL_MAY_TAKE_THE_TURN_S", 0.0
    )

    assert not _still_on_its_way_to_the_model(MY_TURN), (
        "the model never picked my message up and the app will say it is "
        "still on its way for ever, so the one thing that was going to speak "
        "for the turn never will"
    )


def test_a_turn_the_model_has_taken_up_is_no_longer_on_its_way() -> None:
    """The point: the handoff ends when it is over, not only when it times out.

    Once the reply is being written the relay's own signal covers the turn, and
    a register that never has anything removed from it grows for the life of
    the process.
    """
    _handed_to_the_model(MY_TURN)
    _no_longer_with_the_model(MY_TURN)

    assert not _still_on_its_way_to_the_model(MY_TURN), (
        "the model has my message and the app still says it is on its way "
        "there, which is a note about my turn that nothing will ever clear"
    )
