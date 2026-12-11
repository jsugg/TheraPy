"""A v61 reconnect retires an unconfirmed press and keeps one with PCM."""

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    play,
    reconnect_mid_turn,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    V61,
    _prepare,  # pyright: ignore[reportPrivateUsage]
    _press,  # pyright: ignore[reportPrivateUsage]
    _turn_report,  # pyright: ignore[reportPrivateUsage]
    _type_during_hold,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    dom_browser as dom_browser,
)

pytestmark = [pytest.mark.dom, WORKLET_ONLY, pytest.mark.skipif(not V61, reason="v61 dock")]


def test_replacing_peer_retires_unconfirmed_press_before_old_pointerup(app: AppHarness) -> None:
    page = _prepare(app)
    app.type_message("Typed on the old peer")
    _turn_report(app, "answering")
    old_peer = app.peer_id()
    _press(app)
    assert page.evaluate("() => capturedChunks.length === 0")

    reconnect_mid_turn(app)
    assert app.peer_id() != old_peer
    pressed = page.locator("#mic").get_attribute("aria-pressed")
    _type_during_hold(app, "Typed on replacement peer")
    _turn_report(app, "answering")
    app.receive({"type": "turn", "pc_id": old_peer, "state": "failed", "reason": "reply_unavailable"})
    assert app.turn == {"state": "answering", "reason": None}

    page.mouse.up()
    after_release = app.turn
    _turn_report(app, "failed", "reply_unavailable")
    status = page.locator("#turn-status")
    print("Old press after replacement", pressed, "after pointerup", after_release, "typed state", app.turn)
    assert after_release == {"state": "answering", "reason": None}
    assert app.turn == {"state": "failed", "reason": "reply_unavailable"}
    expect(status).to_have_text(page.evaluate("() => I18n.t('turnNoReply')"))
    assert pressed == "false"


def test_confirmed_hold_keeps_its_audio_and_id_across_reconnect(app: AppHarness) -> None:
    page = _prepare(app)
    _press(app)
    page.evaluate("() => captureGraph.node.port.postMessage('test:open-input')")
    page.wait_for_function("() => captureActive && capturedChunks.some(chunk => chunk.length)")
    turn_id = page.evaluate("() => audioTurnId")
    page.evaluate("() => { window.__originalMicTrack = micTrack; }")
    play(app, 4_000, 0)
    page.wait_for_function("() => window.__rampMic.indexNow() >= 4_000 + 512")

    reconnect_mid_turn(app)
    page.wait_for_function("() => micTrack && micTrack !== window.__originalMicTrack && captureSource")
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "true")
    assert page.evaluate("() => audioTurnId") == turn_id
    play(app, 4_000, 4_000)
    page.wait_for_function("() => window.__rampMic.indexNow() >= 4_000 + 512")
    page.mouse.up()
    wait_for_phase(app, "end")

    assert list(wire_turns(app)) == [turn_id]
    samples = wire_turns(app)[turn_id]
    assert_whole_ramp(samples, 0, 4_000)
    assert_whole_ramp(samples, 4_000, 4_000)
    assert any(
        message.get("turn_id") == turn_id and message.get("phase") == "end"
        for message in app.sent()
    )
