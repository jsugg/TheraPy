"""Every hang-up names the voice messages the server has not confirmed yet.

A message's end travels on the data channel; a hang-up travels as an HTTP POST.
They can arrive in either order, and only the owner-left POST used to name the
unconfirmed turns. When a plain hang-up won the race, the server stopped the
conversation as having nothing pending and the message was never answered
(real-e2e: `.e2e-tmp/g10d-combined-1.log`, server `voice.retirement stop count=0`
6 ms before `soft_pending_turns`). Whichever POST arrives first must carry them.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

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


def _send_an_unacknowledged_turn(app: AppHarness) -> str:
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
        timeout=30000,
    )
    turn_ids = {
        message.get("turn_id")
        for message in app.sent()
        if message.get("type") == "audio_turn"
    }
    assert len(turn_ids) == 1
    (turn_id,) = turn_ids
    assert isinstance(turn_id, str)
    return turn_id


def _named_turns(url: str) -> list[str]:
    return parse_qs(urlparse(url).query).get("pending_turn", [])


def test_switching_conversations_names_the_unacknowledged_turn(app: AppHarness) -> None:
    """Observation window: the switch's own hang-up POST, the first request to
    `/api/voice/disconnect` after the owner asks for a new conversation."""
    turn_id = _send_an_unacknowledged_turn(app)

    with app.page.expect_request(
        lambda request: "/api/voice/disconnect" in request.url, timeout=8000
    ) as hang_up:
        app.page.evaluate(
            "() => document.dispatchEvent(new Event('therapy:session-new'))"
        )

    assert _named_turns(hang_up.value.url) == [turn_id], (
        f"the switch's hang-up did not name the unconfirmed turn: {hang_up.value.url}"
    )


def test_the_hidden_page_teardown_names_the_unacknowledged_turn(
    app: AppHarness,
) -> None:
    """Observation window: the teardown POST sent once the hidden page's bounded
    ACK wait settles (the old channel closes), after the owner-left POST."""
    turn_id = _send_an_unacknowledged_turn(app)
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: true});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "hidden",
            });
            document.dispatchEvent(new Event("visibilitychange"));
            window.dispatchEvent(new Event("pagehide"));
        }"""
    )

    with app.page.expect_request(
        lambda request: (
            "/api/voice/disconnect" in request.url and "owner_left" not in request.url
        ),
        timeout=8000,
    ) as teardown:
        app.close_channel()

    assert _named_turns(teardown.value.url) == [turn_id], (
        f"the hidden-page teardown did not name the unconfirmed turn: {teardown.value.url}"
    )
