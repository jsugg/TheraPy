"""Deactivating hands-free or settling a capture clears the mic halo, red dot, and detector state.

Field & browser findings (2026-12-24):
1. Programmatic `setHandsFree(false)` (e.g. `Companion.onMicMode("push")`) only cancelled an
   unpromoted press, leaving an active hands-free turn's `.armed` halo and `#recording-cue`
   red dot lit after `#hands-free` turned off.
2. Turning hands-free off or cancelling a hands-free turn left `meterSource` in `capture-core.js`
   with a stale `lastVoiceUs` / Smart Turn hold / stall timer, so a stale `endpoint` fired 1.2 s
   later and aborted a subsequent manual tap (`not-recorded: no_sound`), and speech heard while
   hands-free was off could latch `lastVoiceUs` and deafen re-enabling hands-free.
3. A worker-initiated settlement (`discarded` / `draft` / `not-recorded` `no_sound` /
   `capture-abandoned`) cleared `nativeGesture` without resetting `Turn.STATES.CAPTURING`,
   leaving `#recording-cue` visible.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    open_ramp_microphone,
    play,
    speak_in_band,
)

pytestmark = pytest.mark.dom

CUE = "#recording-cue"


def _setup_live(app: AppHarness, producer: str) -> None:
    open_ramp_microphone(app, producer)
    go_live(app, producer)
    app.receive({
        "type": "session",
        "session_id": "test-session",
        "turns": [],
        "resumed": False,
        "voice_intakes": [],
        "capabilities": ["voice_turn_upload_v1"],
    })
    app.page.route(
        "**/api/sessions/*/voice-turns/*",
        lambda route: route.fulfill(status=202, content_type="application/json", body="{}"),
    )
    speak_in_band(app)


def _sent_audio_turns(app: AppHarness) -> list[dict[str, object]]:
    return app.page.evaluate(
        """() => (window.__rtc?.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .filter((msg) => msg.type === "audio_turn")"""
    )


@pytest.mark.realtime_audio
@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_programmatic_hands_free_off_cancels_active_turn_and_clears_red_dot(
    app: AppHarness, producer: str
) -> None:
    """`Companion.onMicMode('push')` / `VoiceDock.setHandsFree(false)` mid-turn cancels it at once."""
    _setup_live(app, producer)
    page = app.page

    page.click("#hands-free")
    page.wait_for_function("() => !pushToTalk")
    play(app, 24_000, 6_000)
    page.wait_for_function(
        "() => window.Turn.state === 'capturing' && !document.getElementById('recording-cue').hidden",
        timeout=5_000,
    )
    expect(page.locator(CUE)).to_be_visible()
    page.wait_for_function(
        "() => (window.__rtc?.channel()?.sent || []).some((raw) => JSON.parse(raw).phase === 'begin')",
        timeout=5_000,
    )
    active_turn_id = next(
        msg["turn_id"] for msg in reversed(_sent_audio_turns(app)) if msg.get("phase") == "begin"
    )

    page.evaluate("() => window.Companion.onMicMode('push', false)")

    # Must cancel synchronously — not wait for a 1.2 s silence endpoint to finish the turn.
    after = page.evaluate(
        """() => ({
            hfPressed: document.getElementById('hands-free').getAttribute('aria-pressed'),
            micPressed: document.getElementById('mic').getAttribute('aria-pressed'),
            micArmed: document.getElementById('mic').classList.contains('armed'),
            micHandsFree: document.getElementById('mic').classList.contains('hands-free'),
            cueHidden: document.getElementById('recording-cue').hidden,
            turnState: window.Turn.state,
            nativeGesture,
        })"""
    )
    assert after == {
        "hfPressed": "false",
        "micPressed": "false",
        "micArmed": False,
        "micHandsFree": False,
        "cueHidden": True,
        "turnState": "idle",
        "nativeGesture": None,
    }, after
    ends = [
        msg
        for msg in _sent_audio_turns(app)
        if msg.get("turn_id") == active_turn_id and msg.get("phase") == "end"
    ]
    assert ends, f"active hands-free turn {active_turn_id} was never closed on wire: {_sent_audio_turns(app)}"


@pytest.mark.realtime_audio
@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_cancelling_hands_free_mid_turn_does_not_let_stale_endpoint_kill_next_hold(
    app: AppHarness, producer: str
) -> None:
    """Turning hands-free off mid-turn resets the worker detector so the next hold stays open until release."""
    _setup_live(app, producer)
    page = app.page

    page.click("#hands-free")
    page.wait_for_function("() => !pushToTalk")
    play(app, 16_000, 6_000)
    page.wait_for_function(
        "() => window.Turn.state === 'capturing' && !document.getElementById('recording-cue').hidden",
        timeout=5_000,
    )
    page.click("#focus-exit")
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator(CUE)).to_be_hidden()
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")

    # Wait briefly, then press and hold silent past the old 1.2 s endpoint window.
    page.wait_for_timeout(200)
    box = page.locator("#mic").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    try:
        expect(page.locator("#mic")).to_have_attribute("aria-pressed", "true")
        page.wait_for_timeout(1_800)

        assert page.evaluate("() => document.getElementById('mic').getAttribute('aria-pressed')") == "true", (
            "stale hands-free endpoint killed the subsequent held recording"
        )
        assert page.evaluate("() => window.Turn.state") == "capturing"
        assert page.evaluate("() => nativeGesture !== null") is True

        # Speaking and releasing now ends the held turn cleanly.
        play(app, 8_000, 6_000)
    finally:
        page.mouse.up()
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false", timeout=5_000)
    expect(page.locator(CUE)).to_be_hidden()


@pytest.mark.realtime_audio
@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_reenabling_hands_free_after_sound_while_off_still_detects_speech(
    app: AppHarness, producer: str
) -> None:
    """Sound heard while hands-free is off must not leave `lastVoiceUs` latched when re-enabled."""
    _setup_live(app, producer)
    page = app.page

    # Play a turn, then deactivate hands-free while a prior turn is still pending settlement so the
    # source stays live; play sound while hands-free is off, then re-enable hands-free and speak.
    page.click("#hands-free")
    page.wait_for_function("() => !pushToTalk")
    for _ in range(2):
        play(app, 8_000, 6_000)
        page.wait_for_function(
            "() => window.Turn.state === 'capturing' && !document.getElementById('recording-cue').hidden",
            timeout=5_000,
        )
        page.wait_for_function("() => window.Turn.state !== 'capturing'", timeout=5_000)
        app.receive({"type": "presence", "state": "speaking"})
        page.wait_for_timeout(100)
        app.receive({"type": "presence", "state": "listening"})
        page.wait_for_timeout(100)

    page.click("#focus-exit")
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    play(app, 8_000, 6_000)
    page.wait_for_timeout(400)
    expect(page.locator(CUE)).to_be_hidden()

    page.click("#hands-free")
    page.wait_for_function("() => !pushToTalk")
    page.wait_for_timeout(150)
    play(app, 16_000, 6_000)
    page.wait_for_function(
        "() => window.Turn.state === 'capturing' && !document.getElementById('recording-cue').hidden",
        timeout=5_000,
    )
    expect(page.locator(CUE)).to_be_visible()

    page.click("#focus-exit")
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator(CUE)).to_be_hidden()
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize(
    "effect",
    [
        {"type": "discarded"},
        {"type": "not-recorded", "reason": "no_sound"},
        {"type": "capture-abandoned"},
    ],
    ids=["discarded", "no-sound", "capture-abandoned"],
)
def test_worker_settlement_while_capturing_clears_recording_cue(
    app: AppHarness, producer: str, effect: dict[str, object]
) -> None:
    """When the worker settles the active `nativeGesture` directly, `#recording-cue` clears."""
    _setup_live(app, producer)
    page = app.page

    page.click("#hands-free")
    page.wait_for_function("() => !pushToTalk")
    play(app, 16_000, 6_000)
    page.wait_for_function(
        "() => window.Turn.state === 'capturing' && !document.getElementById('recording-cue').hidden",
        timeout=5_000,
    )
    expect(page.locator(CUE)).to_be_visible()

    page.evaluate(
        """(rawEffect) => {
            const id = nativeGesture;
            const payload = {...rawEffect, id, session: openSessionId};
            applyCaptureEffect(payload);
            applyGraphEffect(captureGraph, payload);
        }""",
        effect,
    )

    assert page.evaluate("() => nativeGesture") is None
    assert page.evaluate("() => window.Turn.state") == "idle"
    expect(page.locator(CUE)).to_be_hidden()
