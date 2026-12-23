"""Show each voice startup timeout once and preserve newer typed replies."""

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    STARTING,
    TRACE_FIRST_PCM_TIMEOUT,
    V61,
    _expect_separate_failure,  # pyright: ignore[reportPrivateUsage]
    _gate_input,  # pyright: ignore[reportPrivateUsage]
    _prepare,  # pyright: ignore[reportPrivateUsage]
    _press,  # pyright: ignore[reportPrivateUsage]
    _turn_report,  # pyright: ignore[reportPrivateUsage]
    _wait_for_expiry,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    dom_browser as dom_browser,
)

pytestmark = [pytest.mark.dom, WORKLET_ONLY]


def test_next_timeout_owns_display_after_chat_notice(app: AppHarness) -> None:
    page = _prepare(app)
    app.type_message("Typed before the first timeout")
    _turn_report(app, "answering")
    _press(app)
    _wait_for_expiry(page)
    page.mouse.up()
    _expect_separate_failure(page)
    no_audio = page.get_by_text(page.evaluate("() => I18n.t('microphoneNoAudio')"), exact=True)
    expect(no_audio).to_have_count(1)

    _turn_report(app, "failed", "reply_unavailable")
    status = page.locator("#turn-status")
    expect(status).to_have_text(page.evaluate("() => I18n.t('turnNoReply')"))
    _press(app)
    page.wait_for_function("() => __firstPcmTimers.filter(t => 'elapsed' in t).length === 2", timeout=8_000)
    _wait_for_expiry(page)
    page.mouse.up()

    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    expect(status).to_be_empty()
    expect(page.locator("#microphone-notice-text")).to_contain_text(
        page.evaluate("() => I18n.t('microphoneNoAudio')")
    )
    expect(page.locator("#microphone-retry")).to_be_visible()
    expect(no_audio).to_have_count(1)


def _finish_typed_before_expiry(app: AppHarness, text: str) -> None:
    page = app.page
    assert app.sent()[-1] == {"type": "user_text", "text": text}
    assert app.turn == {"state": "sending", "reason": None}
    _turn_report(app, "answering")
    app.receive({"type": "transcript", "role": "assistant", "text": "Typed reply during the hold"})
    expect(page.locator("#chat .msg.assistant").last).to_contain_text("Typed reply during the hold")
    assert app.turn == {"state": "complete", "reason": None}
    _wait_for_expiry(page)
    page.mouse.up()
    assert app.turn == {"state": "complete", "reason": None}
    expect(page.locator("#turn-status")).to_be_empty()
    _expect_separate_failure(page)


@pytest.mark.skipif(V61, reason="v62 dock and queued text path")
def test_queued_text_starts_and_completes_during_cold_hold(app: AppHarness) -> None:
    page = app.page
    page.context.route("**/capture-v62/render-worklet.js", _gate_input)
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    page.evaluate(RAMP_MICROPHONE)
    page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)
    page.evaluate(TRACE_FIRST_PCM_TIMEOUT)
    text = "Queued until the data channel opens"
    app.type_message(text)
    app.await_connection_attempt()
    app.drive("connected")
    expect(page.locator("#chat [data-queued]")).to_contain_text(text)
    assert app.turn == {"state": "idle", "reason": None}

    _press(app)
    assert app.turn == {"state": "idle", "reason": None}
    app.open_channel()
    assert [item for item in app.sent() if item.get("type") == "user_text"] == [
        {"type": "user_text", "text": text},
    ]
    _finish_typed_before_expiry(app, text)


@pytest.mark.skipif(V61, reason="v62 dock and pre-opened draft path")
def test_preopened_draft_starts_and_completes_during_cold_hold(app: AppHarness) -> None:
    page = _prepare(app)
    page.locator("#text-toggle").click()
    field = page.locator("#text")
    text = "Draft submitted during the hold"
    field.fill(text)
    _press(app)
    expect(page.locator("#turn-status")).to_have_text(STARTING)
    assert app.turn == {"state": "idle", "reason": None}

    expect(field).to_have_value(text)
    field.press("Enter")
    assert page.evaluate("() => captureGraph.ledger.waitingForMicrophone")
    _finish_typed_before_expiry(app, text)
