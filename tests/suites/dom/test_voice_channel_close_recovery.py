"""A closed voice channel rebuilds itself before the owner has to ask.

A peer can stay connected after the data channel it carried dies. From the
owner's side the conversation is simply gone: nothing moves until they press to
speak again. These tests hold the missing promise. The current channel closing
starts recovery on its own, while an old channel or a conversation the owner
ended stays quiet. A voice turn not yet confirmed rides that recovery whole, so
the channel dropping does not take the owner's words with it.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]


def _press(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1,
                clientY: 200, bubbles: true,
            }),
        )""",
    )


def _lift(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerup", {
                pointerId: 1, isPrimary: true, button: 0, bubbles: true,
            }),
        )""",
    )


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    """The audio-turn messages on the channel the client is using now."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _live(app: AppHarness) -> None:
    """Take the current peer all the way to a channel that is carrying."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _send_a_turn_on_a_live_channel(app: AppHarness) -> str:
    """Speak one whole turn and return the id the server must confirm."""
    open_ramp_microphone(app)
    _live(app)
    _press(app)
    play(app, 4_800, 0)  # the message the owner is entrusting to us
    _lift(app)
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
    )
    turn_ids = {message.get("turn_id") for message in _audio_turns(app)}
    assert len(turn_ids) == 1, "one spoken turn did not reach the channel under one id"
    (turn_id,) = turn_ids
    assert isinstance(turn_id, str), (
        "the spoken turn reached the channel with an id the server cannot confirm"
    )
    assert turn_id, (
        "the spoken turn reached the channel without an id the server can confirm"
    )
    return turn_id


def _wait_for_recovery_attempt(app: AppHarness, after: int) -> None:
    """Fire the scheduled retry, then wait for its real work to build a peer."""
    app.page.wait_for_function(
        "() => window.Reconnect.recovering === true",
        timeout=1000,
    )
    first_delay_ms = app.page.evaluate("() => window.Reconnect.DELAYS_MS[0]")
    app.fast_forward(first_delay_ms / 1000)
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count",
        arg=after,
        timeout=8000,
    )
    app.await_connection_attempt()


def _open_replacement(app: AppHarness, after: int) -> None:
    """Let the recovery replacement become the channel carrying now."""
    _wait_for_recovery_attempt(app, after)
    app.drive("connected")
    app.open_channel()


def _advance_past_first_retry(app: AppHarness) -> None:
    """Cross the longest first-retry slot without waiting on the wall clock."""
    first_delay_ms = app.page.evaluate("() => window.Reconnect.DELAYS_MS[0]")
    app.fast_forward(first_delay_ms / 1000)
    app.page.evaluate("() => new Promise((resolve) => queueMicrotask(resolve))")


def test_the_current_channel_closing_starts_recovery_without_another_gesture(
    app: AppHarness,
) -> None:
    """The point: a dead current channel rebuilds while its peer still lives."""
    _live(app)
    before = app.page.evaluate("() => window.__rtc.peers.length")

    app.close_channel()
    _wait_for_recovery_attempt(app, before)

    assert app.page.evaluate("() => window.__rtc.peers.length") == before + 1, (
        "the live peer kept a dead current channel and no replacement began "
        "until the owner asked again"
    )


def test_a_conversation_the_owner_ended_schedules_no_recovery(
    app: AppHarness,
) -> None:
    """The inverse: ending the conversation must leave it ended."""
    _live(app)
    before = app.page.evaluate("() => window.__rtc.peers.length")

    app.page.evaluate("() => disconnectVoice().catch(() => {})")

    assert not app.page.evaluate("() => window.Reconnect.recovering"), (
        "ending the conversation was mistaken for a dropped channel"
    )
    _advance_past_first_retry(app)
    assert app.page.evaluate("() => window.__rtc.peers.length") == before, (
        "the conversation the owner ended rebuilt itself behind their back"
    )
    assert not app.page.evaluate("() => window.Reconnect.recovering"), (
        "ending the conversation left a recovery waiting to restart it"
    )


def test_a_superseded_channel_closing_schedules_no_extra_recovery(
    app: AppHarness,
) -> None:
    """An old channel's late close cannot replace the connection carrying now."""
    _live(app)
    old_channel = app.page.evaluate_handle("() => window.__rtc.channel()")
    before = app.page.evaluate("() => window.__rtc.peers.length")

    app.close_channel()
    _open_replacement(app, before)
    settled = app.page.evaluate("() => window.__rtc.peers.length")

    old_channel.evaluate("(closedChannel) => closedChannel.onclose()")
    old_channel.dispose()
    assert not app.page.evaluate("() => window.Reconnect.recovering"), (
        "an old channel's late close scheduled another replacement"
    )
    _advance_past_first_retry(app)
    assert app.page.evaluate("() => window.__rtc.peers.length") == settled, (
        "the settled replacement was itself replaced when its old channel closed"
    )


def test_an_unconfirmed_turn_rides_the_recovery_a_closed_channel_creates(
    app: AppHarness,
) -> None:
    """A dropped channel cannot take an unconfirmed voice turn with it."""
    turn_id = _send_a_turn_on_a_live_channel(app)
    before = app.page.evaluate("() => window.__rtc.peers.length")

    app.close_channel()  # the server never confirmed the turn it carried
    _open_replacement(app, before)

    resent = _audio_turns(app)
    phases = [message.get("phase") for message in resent]
    assert phases.count("begin") == 1, (
        "the recovery left the unconfirmed turn behind; the owner's words were lost"
    )
    assert phases.count("end") == 1, (
        "the recovered turn never finished; the owner's words were cut short"
    )
    assert {message.get("turn_id") for message in resent} == {turn_id}, (
        "the recovered turn changed id; the server could store the owner's words twice"
    )
    assert any(
        message.get("phase") == "chunk" and message.get("pcm") for message in resent
    ), "the recovery carried the turn's framing but lost the owner's audio"
