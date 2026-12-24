"""A spoken turn had no identity, so waiting for one looked like nothing at all.

Between "the owner stopped speaking" and "a transcript appeared" the client
tracked nothing. There was no record of the turn, no name for where it got to,
and so nothing to show. The screen was identical whether the audio was being
transcribed, was silently dropped, or died with the connection — and when it
went wrong the app said "something went wrong", which was the complaint.

Some of these states only the server can witness. The client cannot know that
speech-to-text has started or that the model is composing; it can only know
what it captured and what it put on the wire. So the machine is fed from both
ends, and it has to stay honest against a server that reports none of it —
version skew must degrade to silence and a finished turn, never to a spinner
that outlives the conversation.

These pin that contract now that it exists.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import open_ramp_microphone

pytestmark = pytest.mark.dom


def _live(app: AppHarness, *, ramp: bool = False) -> None:
    if ramp:
        open_ramp_microphone(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _speak(app: AppHarness, *, ramp: bool = False) -> None:
    """One held turn, start to finish, through the gesture layer.

    With `ramp`, the turn holds a 100 ms ramp: a turn of only zeros is kept as a draft."""
    halo = """document.getElementById("mic")"""
    app.page.evaluate(
        f"""() => {halo}.dispatchEvent(new PointerEvent("pointerdown", {{
            pointerId: 1, isPrimary: true, button: 0, buttons: 1, bubbles: true,
        }}))""",
    )
    app.page.wait_for_function("() => window.Turn?.state === 'capturing'")
    if ramp:
        app.page.evaluate("() => window.__rampMic.play(1_600, 0)")
    app.page.evaluate(
        f"""() => {halo}.dispatchEvent(new PointerEvent("pointerup", {{
            pointerId: 1, isPrimary: true, button: 0, bubbles: true,
        }}))""",
    )


def _report(app: AppHarness, state: str, **extra: object) -> None:
    """A turn state as the server reports it, addressed to this conversation."""
    app.receive({"type": "turn", "pc_id": app.peer_id(), "state": state, **extra})


def test_a_turn_is_tracked_from_the_moment_it_starts(app: AppHarness) -> None:
    """A pin: a turn is tracked the moment it starts, so there is a state to ask.

    Every other test here names a state. Without one, the wait between speaking
    and being answered cannot be shown, logged or tested, and the only thing the
    owner can do is guess from a screen that never changes.
    """
    _live(app)
    _speak(app)

    assert app.turn["state"] == "sending"


def test_the_states_only_the_server_can_see_are_shown_when_it_reports_them(
    app: AppHarness,
) -> None:
    """A pin: states only the server can see are shown once it reports them.

    "Arrived", "being transcribed" and "composing a reply" are three different
    answers to *should I keep waiting*, and the client has no way to distinguish
    them on its own. They are the reason the message type exists.
    """
    _live(app, ramp=True)
    _speak(app, ramp=True)

    for state in ("received", "transcribing", "answering"):
        _report(app, state)
        assert app.turn["state"] == state


def test_a_turn_the_server_failed_puts_nothing_in_the_dock(app: AppHarness) -> None:
    """The recording is held, here or by the server, and is worked on again. If that is given up
    on, the message itself says so, with the one button. The dock used to ask me to say it again."""
    _live(app, ramp=True)
    for reason in ("audio_lost", "transcription_unavailable", "reply_unavailable"):
        _speak(app, ramp=True)
        _report(app, "failed", reason=reason)

        assert app.turn == {"state": "failed", "reason": reason}
        assert app.page.locator("#turn-status").text_content() == ""
        assert app.page.locator(".turn-banner button").count() == 0


def test_a_server_that_never_reports_a_turn_still_ends_it(app: AppHarness) -> None:
    """The degradation path, which is the version-skew case and today's server.

    A client that only leaves `sending` when told to would hang forever against
    a server that never learned to say it. Arriving at the reply is proof the
    turn completed, whoever did or did not narrate the middle.
    """
    _live(app, ramp=True)
    _speak(app, ramp=True)
    assert app.turn["state"] == "sending"

    app.receive(
        {"type": "transcript", "role": "user", "text": "hello", "language": "en"}
    )
    app.receive(
        {"type": "transcript", "role": "assistant", "text": "hi", "language": "en"}
    )

    assert app.turn["state"] == "complete"


def test_a_turn_state_meant_for_a_peer_that_is_gone_is_ignored(
    app: AppHarness,
) -> None:
    """A reconnect must not let a dead conversation narrate the live one.

    Turn states are addressed to the connection that produced them. In-flight
    messages from a peer that has since been replaced would otherwise land on
    whatever turn is current now, so a stale failure could mark a healthy turn
    dead — and a stale `answering` could keep a failed one looking alive.
    """
    _live(app, ramp=True)
    _speak(app, ramp=True)
    stale = app.peer_id()

    app.page.evaluate("() => { disconnectConversation(); }")
    _live(app, ramp=True)
    _speak(app, ramp=True)

    app.receive(
        {
            "type": "turn",
            "pc_id": stale,
            "state": "failed",
            "reason": "peer_closed",
        }
    )

    assert app.turn["state"] == "sending", "a dead peer's turn state was applied"


def test_a_late_reply_does_not_finish_the_turn_i_am_still_speaking(
    app: AppHarness,
) -> None:
    """A reply to the last turn cannot complete the one I have just started.

    A reply is published with its audio, so it can land seconds after its words
    were ready — by then the owner may be holding the button again. Completing
    whatever turn is current would mark the new recording finished while the
    owner is still speaking into it.
    """
    _live(app)
    halo = """document.getElementById("mic")"""
    app.page.evaluate(
        f"""() => {halo}.dispatchEvent(new PointerEvent("pointerdown", {{
            pointerId: 1, isPrimary: true, button: 0, buttons: 1, bubbles: true,
        }}))""",
    )
    app.page.wait_for_function("() => window.Turn?.state === 'capturing'")

    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "text": "That reply was for the turn before.",
            "pc_id": app.peer_id(),
        }
    )

    assert app.turn["state"] == "capturing", (
        f"a late reply settled the turn I am still recording: {app.turn}"
    )
