"""Watch an assistant voice bubble while Luna speaks it live, and after she stops."""

from __future__ import annotations

import pytest
from playwright.sync_api import Locator, expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

REPLY: dict[str, object] = {
    "type": "transcript",
    "role": "assistant",
    "id": 17,
    "session_id": "test-session",
    "text": "Here is my reply.",
    "language": "en",
}
AUDIO: dict[str, object] = {
    **REPLY,
    "type": "transcript_audio",
    "has_audio": True,
    "audio_duration_ms": 4000,
}


def played(bubble: Locator) -> int:
    return bubble.locator(".wave-bar.played").count()


def live_conversation(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def expect_idle(bubble: Locator) -> None:
    expect(bubble.locator(".wave-bar.played")).to_have_count(0)
    expect(bubble.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    expect(bubble.locator(".wave-bars")).to_have_attribute("aria-valuenow", "0")
    expect(bubble.locator(".voice-duration")).to_have_text("0:04")


def test_waveform_advances_while_the_reply_is_spoken_then_resets(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.receive(REPLY)
    app.receive({"type": "presence", "state": "speaking"})
    app.receive(AUDIO)
    bubble = app.page.locator(".msg.assistant").last

    expect(bubble.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )
    app.page.wait_for_function(
        "() => document.querySelectorAll('.msg.assistant .wave-bar.played').length > 0"
    )
    first = played(bubble)
    app.page.wait_for_function(
        "(first) => document.querySelectorAll('.msg.assistant .wave-bar.played').length > first",
        arg=first,
    )
    assert played(bubble) <= 40

    app.receive({"type": "presence", "state": "listening"})
    expect_idle(bubble)
    app.page.wait_for_timeout(250)
    expect_idle(bubble)
    assert bubble.locator(".play-button").get_attribute("data-resume-at") is None


def test_speech_that_begins_before_the_bubble_arrives_still_binds_to_it(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.receive({"type": "presence", "state": "speaking"})
    app.receive(REPLY)
    app.receive({**AUDIO, "audio_duration_ms": None})
    bubble = app.page.locator(".msg.assistant").last
    app.page.wait_for_function(
        "() => document.querySelectorAll('.msg.assistant .wave-bar.played').length > 0"
    )
    assert played(bubble) < 40

    app.receive(AUDIO)
    expect(bubble.locator(".voice-duration")).to_have_text("0:04")
    app.receive({"type": "presence", "state": "thinking"})
    expect_idle(bubble)


def test_tapping_the_live_bubble_pauses_its_progress_without_playing_the_archive(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.receive(REPLY)
    app.receive({"type": "presence", "state": "speaking"})
    app.receive(AUDIO)
    bubble = app.page.locator(".msg.assistant").last
    app.page.wait_for_function(
        "() => document.querySelectorAll('.msg.assistant .wave-bar.played').length > 0"
    )

    bubble.locator(".play-button").click()

    expect(bubble.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    expect(bubble.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    paused = played(bubble)
    assert paused > 0, "pausing Luna's reply rewound it to 0:00"
    resume_at = bubble.locator(".play-button").get_attribute("data-resume-at")
    assert resume_at is not None
    assert float(resume_at) > 0
    app.page.wait_for_timeout(250)
    assert played(bubble) == paused
    assert app.page.evaluate(
        "() => [...document.querySelectorAll('audio[hidden]')].every(a => a.paused)"
    )


def test_hanging_up_mid_speech_resets_the_bubble(app: AppHarness) -> None:
    live_conversation(app)
    app.receive(REPLY)
    app.receive({"type": "presence", "state": "speaking"})
    app.receive(AUDIO)
    bubble = app.page.locator(".msg.assistant").last
    app.page.wait_for_function(
        "() => document.querySelectorAll('.msg.assistant .wave-bar.played').length > 0"
    )

    app.drive("failed")

    expect_idle(bubble)
    app.page.wait_for_timeout(250)
    expect_idle(bubble)
