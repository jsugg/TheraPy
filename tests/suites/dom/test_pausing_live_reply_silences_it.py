"""Pause Luna while she speaks a reply live: she stops being heard, not only drawn."""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_talk_silences_playback import (
    SESSION,
    archive_position,
    bot_audio,
    expect_cut_off,
    live_conversation,
    play_archived_reply,
    serve_ranged,
    speak,
    tone_wav,
)

pytestmark = pytest.mark.dom


def test_pausing_the_live_bubble_silences_luna_and_playing_resumes_the_archive(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.page.route(
        f"**/api/sessions/{SESSION}/turns/91/audio",
        lambda route: serve_ranged(route, tone_wav(4)),
    )
    item = speak(app, 91)
    app.page.wait_for_timeout(1200)

    item.locator(".play-button").click()

    assert bot_audio(app) == {"muted": True, "paused": False}
    resume_at = expect_cut_off(item)
    played = item.locator(".wave-bar.played").count()
    app.page.wait_for_timeout(250)
    assert item.locator(".wave-bar.played").count() == played
    assert bot_audio(app)["muted"] is True

    item.locator(".play-button").click()

    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused && a.currentTime > 0)"
    )
    [resumed] = archive_position(app)
    assert cast(float, resumed["time"]) >= resume_at - 0.05, (
        f"the reply restarted at {resumed['time']}s, not where I paused at {resume_at}s"
    )
    expect(item.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )
    assert bot_audio(app)["muted"] is True, "Luna's live tail talks over her archive"


def test_the_next_reply_is_heard_after_pausing_one(app: AppHarness) -> None:
    live_conversation(app)
    item = speak(app, 92)
    item.locator(".play-button").click()
    assert bot_audio(app)["muted"] is True

    app.receive({"type": "presence", "state": "listening"})
    speak(app, 93)

    assert bot_audio(app) == {"muted": False, "paused": False}


def test_the_next_turn_is_heard_after_pausing_a_reply(app: AppHarness) -> None:
    live_conversation(app)
    speak(app, 94).locator(".play-button").click()
    assert bot_audio(app)["muted"] is True

    app.receive({"type": "presence", "state": "thinking"})

    app.page.wait_for_function("() => !document.getElementById('bot-audio').muted")


def test_a_pause_outlasts_a_gap_in_luna_speaking(app: AppHarness) -> None:
    live_conversation(app)
    speak(app, 95).locator(".play-button").click()

    app.receive({"type": "presence", "state": "listening"})
    app.receive({"type": "presence", "state": "speaking"})
    app.page.wait_for_timeout(100)

    assert bot_audio(app)["muted"] is True


def test_playing_an_earlier_reply_while_luna_speaks_silences_her(
    app: AppHarness,
) -> None:
    live_conversation(app)
    earlier = play_archived_reply(app, 96)
    earlier.locator(".play-button").click()
    expect(earlier.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    speak(app, 97)
    assert bot_audio(app) == {"muted": False, "paused": False}

    earlier.locator(".play-button").click()

    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused)"
    )
    assert bot_audio(app)["muted"] is True, "two voices talk over each other"


def test_the_speaker_switch_still_owns_reply_audio_after_a_pause(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.page.locator("#speaker").click()
    expect(app.page.locator("#speaker")).to_have_attribute("aria-pressed", "false")
    speak(app, 98).locator(".play-button").click()

    app.receive({"type": "presence", "state": "thinking"})
    app.page.wait_for_timeout(100)

    assert bot_audio(app)["muted"] is True
