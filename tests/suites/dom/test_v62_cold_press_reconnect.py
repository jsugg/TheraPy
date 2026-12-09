"""A v62 cold contact belongs to the peer on which it started."""

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import reconnect_mid_turn
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    V61,
    _prepare,  # pyright: ignore[reportPrivateUsage]
    _press,  # pyright: ignore[reportPrivateUsage]
    _turn_report,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    dom_browser as dom_browser,
)

pytestmark = [pytest.mark.dom, WORKLET_ONLY, pytest.mark.skipif(V61, reason="v62 cold contact")]


def test_replacing_peer_retires_cold_contact_before_old_pointerup(app: AppHarness) -> None:
    page = _prepare(app)
    app.type_message("Typed on the old peer")
    _turn_report(app, "answering")
    old_peer = app.peer_id()
    _press(app)

    reconnect_mid_turn(app)
    assert app.peer_id() != old_peer
    before_release = page.evaluate("""() => ({
        pressed: document.getElementById("mic").ariaPressed,
        waiting: Boolean(captureGraph?.ledger?.waitingForMicrophone),
        copy: document.getElementById("turn-status").textContent,
    })""")
    page.mouse.up()

    app.type_message("Typed on the replacement peer")
    assert app.sent()[-1] == {"type": "user_text", "text": "Typed on the replacement peer"}
    _turn_report(app, "answering")
    _turn_report(app, "failed", "reply_unavailable")
    status = page.locator("#turn-status")
    print("Before releasing old contact", before_release, "replacement status", status.inner_text())
    assert app.turn == {"state": "failed", "reason": "reply_unavailable"}
    expect(status).to_have_text(page.evaluate("() => I18n.t('turnNoReply')"))
    assert before_release == {"pressed": "false", "waiting": False, "copy": ""}
    assert not any(message["type"] == "audio_turn" for message in app.sent_on_every_peer())
