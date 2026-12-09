"""Once the server says it has my recording, the phone stops sending it again.

A held turn is kept until the server settles it, and while nothing has been said
about it the client resends the whole recording every fifteen seconds, twice.
That was the only thing standing between a lost turn and silence, so it had to
be there — but it costs a whole retransmission each time, and each resent
``begin`` lands on a server that has to work out it is not somebody starting to
speak over the reply it is already writing.

The server now says, as soon as it has the whole turn, that it has it. That is
not a verdict — what became of the recording still comes later — but it is
enough to stop asking, and enough to stop the bubble claiming the connection is
what the message is waiting for, which was never true and never actionable.

What it must not do is let go. A receipt cannot outlive the channel it arrived
on: if that channel dies before the turn is settled, the recording is still the
client's to deliver, and the inverse below is what holds that.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness, as_replayed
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
    """Every audio-turn message on the wire of the channel that is current."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _i_speak_one_message(app: AppHarness) -> str:
    """Press the halo, say something, let go — and wait for it to be on the wire."""
    open_ramp_microphone(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _press(app)
    play(app, 4_800, 0)
    _lift(app)
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
    )
    turn_ids = {message.get("turn_id") for message in _audio_turns(app)}
    assert len(turn_ids) == 1, f"one press put {len(turn_ids)} messages on the wire"
    (turn_id,) = turn_ids
    assert isinstance(turn_id, str)
    assert turn_id
    return turn_id


def _the_server_says_it_has_it(app: AppHarness, turn_id: str) -> None:
    app.receive({"type": "audio_turn_received", "turn_id": turn_id})


def _long_enough_to_have_asked_again(app: AppHarness) -> None:
    """Cross one whole waiting budget, settling page work as it goes."""
    budget_ms = int(app.page.evaluate("() => AUDIO_TURN_ACK_DEADLINE_MS"))
    remaining_ms = budget_ms + 1
    while remaining_ms:
        step_ms = min(1000, remaining_ms)
        app.fast_forward(step_ms / 1000)
        app.page.evaluate("() => new Promise((resolve) => queueMicrotask(resolve))")
        remaining_ms -= step_ms


def test_a_message_the_server_has_is_not_sent_all_over_again(
    app: AppHarness,
) -> None:
    """The point: I said it once and my phone sends it once.

    Sending the whole recording again is not free — it is the message a second
    time over a connection the owner may be paying for, and it arrives at a
    server that is in the middle of answering the first copy. Doing it because
    nothing has been said yet is one thing; doing it after the server has said
    it has the recording is asking a question that has been answered.
    """
    turn_id = _i_speak_one_message(app)
    first_time = _audio_turns(app)

    _the_server_says_it_has_it(app, turn_id)
    _long_enough_to_have_asked_again(app)

    assert _audio_turns(app) == first_time, (
        "the server said it had my message and my phone sent the whole recording "
        "again anyway"
    )


def test_a_message_the_server_has_is_still_mine_to_deliver_until_it_is_settled(
    app: AppHarness,
) -> None:
    """The inverse, and the one that matters: a receipt is not a verdict.

    Nothing about "I have it" survives the channel it came over — the server
    can be restarted, or the connection replaced, between having the recording
    and storing it. So the client keeps its copy until the turn is settled, and
    the next channel to open carries it again. A client that let go on the
    receipt would pass the test above and lose the message.
    """
    turn_id = _i_speak_one_message(app)
    first_time = _audio_turns(app)
    _the_server_says_it_has_it(app, turn_id)

    peers = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    # close_channel arms the app's autonomous retry (~400ms). If it lands after
    # our manual reconnect below, `peers[last]` is the stray peer it builds —
    # unopened, empty `sent` — and the assertion would read it as "the new
    # channel did not carry the turn". Stop the autonomous retry so the only
    # peer after the manual reconnect is the one we drove open.
    app.page.evaluate("() => window.Reconnect.stop()")
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }"
    )
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=peers, timeout=8000
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()

    assert _audio_turns(app) == as_replayed(first_time), (
        "the connection dropped before my message was settled and the new one "
        "did not carry it"
    )


def test_a_message_the_server_has_stops_blaming_the_connection(
    app: AppHarness,
) -> None:
    """The point: what the bubble says is true.

    While a turn is in flight the bubble reads "sending…" — honest, because the
    recording is captured and on its way, and calm, because there is nothing for
    the owner to do. It must never read "waiting for the connection" for a turn
    that is simply in transit (AC-1): that sentence is the one that makes the
    owner reach for aeroplane mode when the only thing to do is wait, and it is
    reserved for a delivery that has genuinely stalled. Once the server has the
    recording the bubble stops blaming anything and says it is being thought about.
    """
    turn_id = _i_speak_one_message(app)
    bubble = ".msg.user[data-voice-pending]"
    sending = app.page.evaluate("() => I18n.t('voiceMessageSending')")
    waiting = app.page.evaluate("() => I18n.t('voiceMessageWaiting')")
    assert app.page.locator(bubble).inner_text() == sending, (
        "the message I just sent was not drawn as one being sent"
    )
    assert app.page.locator(bubble).inner_text() != waiting, (
        "a turn merely in transit was drawn as waiting for the connection, the "
        "alarming state AC-1 reserves for a genuinely stalled delivery"
    )

    _the_server_says_it_has_it(app, turn_id)

    assert app.page.locator(bubble).count() == 1, (
        "the server only said it had my message and the app stopped holding it"
    )
    assert app.page.locator(bubble).inner_text() != waiting, (
        "the server has my message and the app still says it is waiting for the "
        "connection"
    )
