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


def test_a_turn_that_fails_offers_a_retry(app: AppHarness) -> None:
    """A pin: a failed turn says so and offers a way out, not silence.

    The owner spoke; the words are gone. Silence about it would leave them
    waiting. A failure has to say that it failed, say what went wrong rather
    than "something went wrong", and offer the action that gets out of it.
    """
    _live(app, ramp=True)
    _speak(app, ramp=True)

    _report(app, "failed", reason="transcription_unavailable")

    assert app.turn["state"] == "failed"
    assert app.turn["reason"] == "transcription_unavailable"
    assert app.page.locator("#turn-retry").is_visible(), (
        "a turn that failed left the owner waiting with nothing to do"
    )
    # Look at it, not just the assertions: the reason sentence and the way out
    # have to be on screen together, not merely present in the machine.
    app.screenshot("turn-failed")


def test_a_failed_turn_says_more_than_that_it_failed(app: AppHarness) -> None:
    """The reason has to reach the screen, not just the machine.

    Carrying a reason nobody renders is the same silence with extra steps, and
    the two failures the owner can act on differently — the model is
    unavailable, the audio never arrived — would still read identically.
    """
    _live(app, ramp=True)
    _speak(app, ramp=True)

    _report(app, "failed", reason="transcription_unavailable")

    shown = app.page.locator("#turn-status").text_content() or ""
    assert shown.strip(), "the turn failed without saying anything"
    assert "something went wrong" not in shown.lower()
    # And it has to be *this* reason's sentence, not the catch-all. A known
    # reason that fell through to the generic copy would still pass the checks
    # above while telling the owner nothing they could act on differently.
    generic = app.page.evaluate("() => window.I18n.t('turnNotDelivered')")
    assert shown.strip() != (generic or "").strip(), (
        "a specific failure reason rendered the generic fallback sentence"
    )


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
    assert not app.page.locator("#turn-retry").is_visible()


def test_a_turn_that_recovers_stops_showing_its_failure(app: AppHarness) -> None:
    """The inverse: terminal for the turn is not terminal for the conversation.

    A retry that leaves the previous failure on screen tells the owner their
    words are still lost while the reply to them is arriving, which is the same
    class of lie as never reporting the failure at all.
    """
    _live(app, ramp=True)
    _speak(app, ramp=True)
    _report(app, "failed", reason="transcription_unavailable")
    assert app.page.locator("#turn-retry").is_visible()

    _speak(app, ramp=True)

    assert app.turn["state"] == "sending"
    assert app.turn["reason"] is None
    assert not app.page.locator("#turn-retry").is_visible(), (
        "the previous failure is still on screen while a new turn is in flight"
    )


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
