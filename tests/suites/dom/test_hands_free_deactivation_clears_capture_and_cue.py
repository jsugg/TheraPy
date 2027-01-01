"""Deactivating hands-free or settling a capture clears the mic halo, red dot, and detector state,
while releasing and sending anything the user already spoke.

Field & browser findings (2026-12-24 & 2027-01-01):
1. Programmatic `setHandsFree(false)` (e.g. `Companion.onMicMode("push")`) must end an active
   hands-free turn synchronously — clearing the `.armed` halo and `#recording-cue` red dot — while
   releasing and sending the speech already captured rather than cancelling and dropping it.
2. Turning hands-free off mid-turn must reset `meterSource` in `capture-core.js` so no stale
   `endpoint` fires 1.2 s later to abort a subsequent manual hold, and sound heard while
   hands-free was off cannot latch `lastVoiceUs` and deafen re-enabling hands-free.
3. A worker-initiated settlement (`discarded` / `draft` / `not-recorded` `no_sound` /
   `capture-abandoned`) cleared `nativeGesture` without resetting `Turn.STATES.CAPTURING`,
   leaving `#recording-cue` visible.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    observe_ledger_reasons,
    open_ramp_microphone,
    play,
    speak_in_band,
)

pytestmark = pytest.mark.dom

CUE = "#recording-cue"


def _setup_live(app: AppHarness, producer: str) -> list[tuple[str, bytes]]:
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
    uploads: list[tuple[str, bytes]] = []

    def accept(route: Route) -> None:
        uploads.append((route.request.url, route.request.post_data_buffer or b""))
        route.fulfill(status=202, content_type="application/json", body="{}")

    app.page.route("**/api/sessions/*/voice-turns/*", accept)
    app.page.evaluate("() => window.__rtc.serveAudioTurns()")
    speak_in_band(app)
    return uploads


def _sent_audio_turns(app: AppHarness) -> list[dict[str, object]]:
    return app.page.evaluate(
        """() => (window.__rtc?.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .filter((msg) => msg.type === "audio_turn")"""
    )


@pytest.mark.realtime_audio
@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_programmatic_hands_free_off_releases_active_turn_and_clears_red_dot(
    app: AppHarness, producer: str
) -> None:
    """`Companion.onMicMode('push')` / `VoiceDock.setHandsFree(false)` mid-turn sends speech and clears UI at once."""
    uploads = _setup_live(app, producer)
    observe_ledger_reasons(app)
    page = app.page

    page.click("#hands-free")
    page.wait_for_function("() => !pushToTalk")
    # Let the native relay finish its initial startup prime before speaking (as in test_the_portrait_view_listens).
    page.wait_for_timeout(800)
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
    page.wait_for_timeout(300)

    page.evaluate("() => window.Companion.onMicMode('push', false)")

    # Must clear capture cue and enter sending synchronously — not wait for a 1.2 s silence endpoint.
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
        "turnState": "sending",
        "nativeGesture": None,
    }, after
    page.wait_for_function(
        "(id) => (window.__rtc?.channel()?.sent || []).some((raw) => {"
        "  const m = JSON.parse(raw); return m.type === 'audio_turn' && m.turn_id === id && m.phase === 'end';"
        "})",
        arg=active_turn_id,
        timeout=8_000,
    )
    messages = _sent_audio_turns(app)
    ends = [
        msg
        for msg in messages
        if msg.get("turn_id") == active_turn_id and msg.get("phase") == "end"
    ]
    assert ends, f"active hands-free turn {active_turn_id} was never closed on wire: {_sent_audio_turns(app)}"
    try:
        assert ends[-1].get("posted") is True, (
            f"active hands-free turn {active_turn_id} was dropped instead of uploaded: {ends!r}"
        )
    except AssertionError as error:
        wire = [
            (msg.get("phase"), msg.get("seq"), msg.get("posted", False))
            for msg in messages if msg.get("turn_id") == active_turn_id
        ]
        sizes = [len(body) for url, body in uploads if str(active_turn_id) in url]
        error.add_note(f"{producer} wire={wire} HTTP bytes={sizes}")
        with suppress(PlaywrightError):
            evidence = page.evaluate("""id => {
              const draft = captureRecoveryStore?.items().find(({record}) => record.ids.includes(id))?.record.effect;
              return {
                retained: draft && {reason: draft.reason, disposition: draft.disposition, samples: draft.pcm?.length},
                effects: window.__ledgerReasons?.filter(effect => effect.id === id),
              };
            }""", active_turn_id)
            error.add_note(f"Capture evidence: {evidence}")
        raise
    matching_uploads = [body for url, body in uploads if str(active_turn_id) in url]
    assert matching_uploads, f"no HTTP upload recorded for {active_turn_id}"
    assert len(matching_uploads[0]) > 4_000, (
        f"expected spoken PCM uploaded for {active_turn_id}, got {[len(b) for b in matching_uploads]}"
    )


@pytest.mark.realtime_audio
@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_closing_hands_free_mid_turn_sends_speech_without_letting_stale_endpoint_kill_next_hold(
    app: AppHarness, producer: str
) -> None:
    """Turning hands-free off mid-turn sends the spoken turn and resets the detector so the next hold stays open."""
    uploads = _setup_live(app, producer)
    page = app.page

    page.click("#hands-free")
    page.wait_for_function("() => !pushToTalk")
    page.wait_for_timeout(800)
    play(app, 16_000, 6_000)
    page.wait_for_function(
        "() => window.Turn.state === 'capturing' && !document.getElementById('recording-cue').hidden",
        timeout=5_000,
    )
    page.wait_for_timeout(300)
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
        page.wait_for_timeout(600)
    finally:
        page.mouse.up()
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false", timeout=5_000)
    expect(page.locator(CUE)).to_be_hidden()
    page.wait_for_function(
        "() => (window.__rtc?.channel()?.sent || []).filter((raw) => {"
        "  const m = JSON.parse(raw); return m.type === 'audio_turn' && m.phase === 'end';"
        "}).length >= 2",
        timeout=8_000,
    )
    assert len(uploads) == 2, f"expected 2 uploads, got {[(u, len(b)) for u, b in uploads]}"
    assert all(len(body) > 2_000 for _, body in uploads), (
        f"expected both turns uploaded with audio, got {[(u, len(b)) for u, b in uploads]}"
    )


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
    page.wait_for_timeout(800)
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


@pytest.mark.parametrize("how", ["click", "programmatic"])
@pytest.mark.parametrize("dock_script", ["capture-v62/worklet-dock.js", "ui/voice-dock.js"])
def test_fallback_voice_docks_release_active_hands_free_turn_on_close(
    load_ui: Callable[..., Page], dock_script: str, how: str,
) -> None:
    """Fallback docks (`worklet-dock.js` and legacy `ui/voice-dock.js`) also send active hands-free speech on close."""
    page = load_ui(
        dock_script,
        html=(
            '<!doctype html><div id="composer"><div id="controls">'
            '<button id="mic" aria-pressed="false"></button>'
            '<button id="hands-free" aria-pressed="false"></button>'
            '<button id="text-toggle"></button>'
            '<textarea id="text"></textarea><button id="send"></button>'
            "</div></div>"
        ),
    )
    events = page.evaluate(
        """(how) => {
            const ended = [];
            const started = [];
            document.addEventListener("therapy:voice-start", e => started.push(e.detail.mode));
            document.addEventListener("therapy:voice-end", e => ended.push({
                cancelled: e.detail.cancelled, lifecycle: e.detail.lifecycle,
            }));
            document.getElementById("hands-free").click();
            window.VoiceDock.setMicLevel(0.2);
            if (how === "click") document.getElementById("hands-free").click();
            else window.VoiceDock.setHandsFree(false);
            return {
                started,
                ended,
                hfPressed: document.getElementById("hands-free").getAttribute("aria-pressed"),
                micPressed: document.getElementById("mic").getAttribute("aria-pressed"),
            };
        }""",
        how,
    )
    assert events == {
        "started": ["hands-free"],
        "ended": [{"cancelled": False, "lifecycle": False}],
        "hfPressed": "false",
        "micPressed": "false",
    }, events
