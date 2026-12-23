"""The no-audio copy belongs to the voice failure that raised it."""

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)

pytestmark = pytest.mark.dom


def test_no_audio_copy_stays_with_its_failed_voice_turn(app: AppHarness) -> None:
    page = app.page
    status = page.locator("#turn-status")
    page.evaluate("""() => {
        Turn.capture();
        Turn.endCapture();
        Turn.report(Turn.STATES.FAILED, "not_recorded");
        Companion.setMicrophoneNotice("no-audio");
    }""")
    notice = page.locator("#microphone-notice-text")
    expect(notice).to_contain_text(page.evaluate("() => I18n.t('microphoneNoAudio')"))
    expect(page.locator("#microphone-retry")).to_be_visible()
    expect(status).to_be_empty()

    page.evaluate("""() => {
        Turn.capture();
        Turn.endCapture();
        Turn.report(Turn.STATES.FAILED, "not_recorded");
    }""")
    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    # Without the no-audio copy, the chat notice alone tells a capture failure.
    expect(status).to_be_empty()
    expect(page.locator("#turn-retry")).to_be_hidden()
    expect(notice).to_be_empty()
    expect(page.locator("#microphone-retry")).to_be_hidden()
