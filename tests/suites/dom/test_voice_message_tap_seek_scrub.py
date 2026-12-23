"""WhatsApp-style tap-to-seek and drag-to-scrub on voice message waveforms.

Every test drives the shipped client (capture-v62/app.js + companion.js +
ui/voice-wave.js + styles.css) against real HTTP 206 byte-ranged WAV archives
in Chromium (and WebKit where installed), asserting real `<audio>` playback
position, waveform bar fill, ARIA slider state, and phone layout containment.
"""

from __future__ import annotations

import wave
from collections.abc import Generator
from io import BytesIO
from os import getenv
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Browser, Locator, Page, Route, expect, sync_playwright

from tests.suites.dom.harness import AppHarness
from tests.utils import current_chrome

pytestmark = pytest.mark.dom

SESSION = "seek-session"
PHONE_WIDTHS = (320, 375, 414)
SAMPLE_PEAKS = "ANh2orOakIaKi3VOOgEAlc2cj7pZhm97epRhTjBkAAAAAAAAAAAAAA=="


@pytest.fixture(scope="module")
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    engine = getattr(request, "param", "chromium")
    with sync_playwright() as play:
        if engine == "webkit":
            if not Path(play.webkit.executable_path).is_file():
                pytest.skip("Playwright WebKit is not installed")
            browser = play.webkit.launch()
        else:
            browser = play.chromium.launch(
                **cast(dict[str, Any], current_chrome.launch_options()),
                args=[
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                    "--autoplay-policy="
                    + getenv("THERAPY_DOM_AUTOPLAY_POLICY", "no-user-gesture-required"),
                    "--disable-features=AudioServiceOutOfProcess",
                    "--disable-audio-output",
                ],
            )
            current_chrome.confirm(browser)
        try:
            yield browser
        finally:
            browser.close()


def _make_wav(seconds: float, rate: int = 8000) -> bytes:
    """Build a real 16-bit mono WAV with non-silent alternating samples."""
    buffer = BytesIO()
    frame_count = max(1, round(seconds * rate))
    # 4-byte period (two 16-bit samples) repeated cleanly for the exact frame count.
    pattern = b"\x00\x18\x00\xe8"
    raw = (pattern * ((frame_count // 2) + 1))[: frame_count * 2]
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(raw)
    return buffer.getvalue()


def _serve_ranged(route: Route, body: bytes) -> None:
    """Serve WAV bytes with RFC 9110 byte ranges (200 / 206 / 416)."""
    total = len(body)
    requested = route.request.headers.get("range")
    if not requested:
        route.fulfill(
            status=200,
            content_type="audio/wav",
            headers={"Accept-Ranges": "bytes", "Content-Length": str(total)},
            body=body,
        )
        return
    spec = requested.strip().removeprefix("bytes=")
    first, _, last = spec.partition("-")
    if first:
        start = int(first)
        end = min(int(last), total - 1) if last else total - 1
    else:
        suffix = int(last)
        start = max(total - suffix, 0)
        end = total - 1
    if start >= total or start > end:
        route.fulfill(
            status=416,
            headers={"Accept-Ranges": "bytes", "Content-Range": f"bytes */{total}"},
        )
        return
    chunk = body[start : end + 1]
    route.fulfill(
        status=206,
        content_type="audio/wav",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{total}",
            "Content-Length": str(len(chunk)),
        },
        body=chunk,
    )


def _wait_layout_settled(page: Page) -> None:
    """Wait for the companion portrait collapse transition to finish before pointer drags."""
    page.wait_for_function(
        """() => {
          const portrait = document.querySelector('.companion-portrait');
          return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )


def _open_session(app: AppHarness, turns: list[dict[str, object]]) -> None:
    app.api[f"/api/sessions/{SESSION}"] = {
        "session": {"id": SESSION, "title": "Seek test"},
        "turns": turns,
    }
    app.page.evaluate(
        """sid => document.dispatchEvent(new CustomEvent("therapy:session-open",
          {detail: {sessionId: sid}}))""",
        SESSION,
    )
    expect(app.page.locator("#chat .voice-wave")).to_have_count(len(turns))
    _wait_layout_settled(app.page)


def _voice_turn(
    turn_id: int,
    *,
    role: str = "user",
    duration_ms: int | None = 20_000,
    text: str = "Voice message transcript",
) -> dict[str, object]:
    turn: dict[str, object] = {
        "id": turn_id,
        "role": role,
        "language": "en",
        "text": text,
        "session_id": SESSION,
        "modality": "voice",
        "has_audio": True,
        "peaks": SAMPLE_PEAKS,
    }
    if duration_ms is not None:
        turn["audio_duration_ms"] = duration_ms
    return turn


def _wave_box(bars: Locator) -> dict[str, float]:
    box = bars.bounding_box()
    assert box is not None
    return cast(dict[str, float], box)


def _audio_state(page: Page) -> dict[str, object]:
    return cast(
        dict[str, object],
        page.evaluate(
            """() => {
              const a = document.querySelector("audio[hidden]");
              if (!a) return { exists: false };
              return {
                exists: true,
                src: a.src,
                currentSrc: a.currentSrc,
                currentTime: a.currentTime,
                duration: Number.isFinite(a.duration) ? a.duration : null,
                paused: a.paused,
                ended: a.ended,
                seeking: a.seeking,
                readyState: a.readyState,
              };
            }"""
        ),
    )


def _tap_wave(page: Page, bars: Locator, ratio: float) -> None:
    del page
    box = _wave_box(bars)
    bars.click(position={"x": box["width"] * ratio, "y": box["height"] / 2})


def _bubble_turn(page: Page, turn_id: int) -> Locator:
    return page.locator(f'#chat .msg[data-turn-id="{turn_id}"]')


def _live_conversation(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(
        """async () => {
          const context = new AudioContext();
          const tone = context.createOscillator();
          const downlink = context.createMediaStreamDestination();
          tone.connect(downlink);
          tone.start();
          await context.resume();
          const audio = document.getElementById("bot-audio");
          audio.srcObject = downlink.stream;
          await audio.play();
        }"""
    )
    app.page.wait_for_function(
        "() => { const a = document.getElementById('bot-audio'); return !a.paused && !a.muted; }"
    )
    app.receive({"type": "presence", "state": "listening"})


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_tap_playing_voice_message_seeks_and_keeps_playing(app: AppHarness) -> None:
    page = app.page
    wav = _make_wav(20.0)
    page.route("**/turns/101/audio", lambda route: _serve_ranged(route, wav))
    _open_session(app, [_voice_turn(101, duration_ms=20_000)])

    bubble = _bubble_turn(page, 101)
    bubble.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.15; }"
    )

    bars = bubble.locator(".wave-bars")
    _tap_wave(page, bars, 0.90)

    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && !a.paused && !a.seeking && a.duration > 0 && a.currentTime / a.duration >= 0.84;
        }"""
    )
    state = _audio_state(page)
    ratio = cast(float, state["currentTime"]) / cast(float, state["duration"])
    assert 0.84 <= ratio <= 0.97, f"expected seek near 90%, got {ratio:.2%} ({state})"
    assert state["paused"] is False
    assert state["ended"] is False

    # Playback continues advancing after the seek.
    before = cast(float, state["currentTime"])
    page.wait_for_function(
        "(t) => { const a = document.querySelector('audio[hidden]'); return a && a.currentTime > t + 0.1; }",
        arg=before,
    )
    played_bars = bubble.locator(".wave-bar.played").count()
    assert 34 <= played_bars <= 40, f"expected ~36 played bars at 90%, got {played_bars}"
    aria_val = int(bars.get_attribute("aria-valuenow") or "0")
    assert 84 <= aria_val <= 99, f"expected aria-valuenow near 90, got {aria_val}"


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_tap_unstarted_long_voice_message_seeks_directly_to_95_percent_and_plays(
    app: AppHarness,
) -> None:
    page = app.page
    wav_60s = _make_wav(60.0)
    wav_unknown_meta = _make_wav(20.0)
    page.route("**/turns/201/audio", lambda route: _serve_ranged(route, wav_60s))
    page.route("**/turns/202/audio", lambda route: _serve_ranged(route, wav_unknown_meta))
    _open_session(
        app,
        [
            _voice_turn(201, duration_ms=60_000, text="One minute message"),
            _voice_turn(202, role="assistant", duration_ms=None, text="Unknown duration"),
        ],
    )

    # Tapping directly at 95% on an UNSTARTED 60s clip must jump to ~57s and start playing.
    bubble1 = _bubble_turn(page, 201)
    bars1 = bubble1.locator(".wave-bars")
    _tap_wave(page, bars1, 0.95)

    # Immediate visual feedback before playback even settles.
    immediate_aria = int(bars1.get_attribute("aria-valuenow") or "0")
    assert 90 <= immediate_aria <= 99, (
        f"unstarted tap did not immediately update aria-valuenow: {immediate_aria}"
    )
    assert bubble1.locator(".wave-bar.played").count() >= 36

    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && !a.paused && !a.seeking && a.currentTime >= 53;
        }"""
    )
    state = _audio_state(page)
    assert 53.0 <= cast(float, state["currentTime"]) <= 59.8, (
        f"tapping 95% of 60s unstarted clip landed at {state}"
    )
    assert state["paused"] is False
    expect(bubble1.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )

    # Also works when audio_duration_ms is unknown ("–:––"): resolves against real WAV duration.
    bubble2 = _bubble_turn(page, 202)
    bars2 = bubble2.locator(".wave-bars")
    _tap_wave(page, bars2, 0.80)
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.currentSrc.endsWith('/turns/202/audio')
            && !a.paused && !a.seeking && a.currentTime >= 14.5;
        }"""
    )
    state2 = _audio_state(page)
    assert 14.5 <= cast(float, state2["currentTime"]) <= 18.0, (
        f"unknown-duration clip did not seek against real WAV duration: {state2}"
    )
    expect(bubble2.locator(".voice-duration")).to_have_text("0:20")


def test_tap_different_voice_message_stops_current_and_plays_target_from_tap(
    app: AppHarness,
) -> None:
    page = app.page
    wav = _make_wav(20.0)
    page.route("**/turns/301/audio", lambda route: _serve_ranged(route, wav))
    page.route("**/turns/302/audio", lambda route: _serve_ranged(route, wav))
    _open_session(
        app,
        [
            _voice_turn(301, role="user", duration_ms=20_000, text="Clip A"),
            _voice_turn(302, role="assistant", duration_ms=20_000, text="Clip B"),
        ],
    )

    bubble_a = _bubble_turn(page, 301)
    bubble_b = _bubble_turn(page, 302)
    bubble_a.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.15; }"
    )
    expect(bubble_a.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )

    # Tap 75% on clip B while clip A is playing.
    _tap_wave(page, bubble_b.locator(".wave-bars"), 0.75)

    expect(bubble_a.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    expect(bubble_b.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.currentSrc.endsWith('/turns/302/audio')
            && !a.paused && !a.seeking && a.currentTime >= 13.5;
        }"""
    )
    state = _audio_state(page)
    assert 13.5 <= cast(float, state["currentTime"]) <= 17.0, state
    assert 27 <= bubble_b.locator(".wave-bar.played").count() <= 34


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_drag_scrub_tracks_pointer_without_jitter_and_commits_on_release(
    app: AppHarness,
) -> None:
    page = app.page
    wav = _make_wav(20.0)
    page.route("**/turns/401/audio", lambda route: _serve_ranged(route, wav))
    _open_session(app, [_voice_turn(401, duration_ms=20_000)])

    bubble = _bubble_turn(page, 401)
    bubble.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.15; }"
    )

    bars = bubble.locator(".wave-bars")
    box = _wave_box(bars)
    y = box["y"] + box["height"] / 2
    x_25 = box["x"] + box["width"] * 0.25
    x_50 = box["x"] + box["width"] * 0.50
    x_75 = box["x"] + box["width"] * 0.75

    # Press at 25%: visual progress locks to finger without rAF pulling it back to ~1%.
    page.mouse.move(x_25, y)
    page.mouse.down()
    expect(bars).to_have_attribute("data-scrubbing", "true")
    page.wait_for_timeout(120)
    val_25 = int(bars.get_attribute("aria-valuenow") or "0")
    assert 20 <= val_25 <= 30, f"rAF fought scrub hold at 25%: aria-valuenow={val_25}"

    # Drag smoothly to 50% and 75%: bars track pointer monotonically without seeking audio yet.
    page.mouse.move(x_50, y, steps=5)
    val_50 = int(bars.get_attribute("aria-valuenow") or "0")
    assert 45 <= val_50 <= 55, f"drag midpoint expected ~50, got {val_50}"
    mid_time = cast(float, _audio_state(page)["currentTime"])
    assert mid_time < 4.0, (
        f"audio.currentTime thrashed mid-drag before pointerup: {mid_time}s"
    )

    page.mouse.move(x_75, y, steps=5)
    val_75 = int(bars.get_attribute("aria-valuenow") or "0")
    assert 70 <= val_75 <= 80, f"drag endpoint expected ~75, got {val_75}"
    assert 27 <= bubble.locator(".wave-bar.played").count() <= 33

    # Release commits the seek cleanly to ~15s and clears scrubbing state.
    page.mouse.up()
    expect(bars).not_to_have_attribute("data-scrubbing", "true")
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && !a.paused && !a.seeking && a.currentTime >= 13.5;
        }"""
    )
    committed = _audio_state(page)
    assert 13.5 <= cast(float, committed["currentTime"]) <= 17.0, committed

    # Pause and verify pointercancel restores visual progress to actual audio position.
    bubble.locator(".play-button").click()
    page.wait_for_function("() => document.querySelector('audio[hidden]').paused")
    before_cancel = int(bars.get_attribute("aria-valuenow") or "0")
    before_time = cast(float, _audio_state(page)["currentTime"])
    page.evaluate(
        """() => {
          const el = document.querySelector('.msg .wave-bars');
          const r = el.getBoundingClientRect();
          el.dispatchEvent(new PointerEvent('pointerdown', {
            bubbles: true, pointerId: 9, pointerType: 'touch',
            clientX: r.left + r.width * 0.1, clientY: r.top + r.height / 2,
          }));
          el.dispatchEvent(new PointerEvent('pointercancel', {
            bubbles: true, pointerId: 9, pointerType: 'touch',
          }));
        }"""
    )
    expect(bars).not_to_have_attribute("data-scrubbing", "true")
    after_cancel = int(bars.get_attribute("aria-valuenow") or "0")
    assert abs(after_cancel - before_cancel) <= 2, (
        f"pointercancel did not restore progress: {before_cancel} -> {after_cancel}"
    )
    assert abs(cast(float, _audio_state(page)["currentTime"]) - before_time) < 0.1


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_seek_paused_and_ended_clips_and_resume_from_sought_position(
    app: AppHarness,
) -> None:
    page = app.page
    wav_long = _make_wav(10.0)
    wav_short = _make_wav(1.5)
    page.route("**/turns/501/audio", lambda route: _serve_ranged(route, wav_long))
    page.route("**/turns/502/audio", lambda route: _serve_ranged(route, wav_short))
    _open_session(
        app,
        [
            _voice_turn(501, duration_ms=10_000, text="Paused clip"),
            _voice_turn(502, role="assistant", duration_ms=1_500, text="Ended clip"),
        ],
    )

    # 1. Paused clip: seek stays paused and Play resumes from sought position.
    paused_bubble = _bubble_turn(page, 501)
    paused_bubble.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.15; }"
    )
    paused_bubble.locator(".play-button").click()
    page.wait_for_function("() => document.querySelector('audio[hidden]').paused")

    _tap_wave(page, paused_bubble.locator(".wave-bars"), 0.70)
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.paused && !a.seeking && a.currentTime >= 6.4;
        }"""
    )
    paused_state = _audio_state(page)
    assert paused_state["paused"] is True
    assert 6.4 <= cast(float, paused_state["currentTime"]) <= 7.6, paused_state

    paused_bubble.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime >= 6.4; }"
    )
    resumed_paused = _audio_state(page)
    assert cast(float, resumed_paused["currentTime"]) >= 6.4, resumed_paused
    paused_bubble.locator(".play-button").click()
    page.wait_for_function("() => document.querySelector('audio[hidden]').paused")

    # 2. Ended clip: seek clears ended, updates position, and Play plays from sought spot.
    ended_bubble = _bubble_turn(page, 502)
    ended_bubble.locator(".play-button").click()
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.currentSrc.endsWith('/turns/502/audio') && a.ended;
        }""",
        timeout=8_000,
    )
    expect(ended_bubble.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )

    _tap_wave(page, ended_bubble.locator(".wave-bars"), 0.40)
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.paused && !a.ended && !a.seeking && a.currentTime >= 0.45 && a.currentTime <= 0.80;
        }"""
    )
    ended_sought = _audio_state(page)
    assert ended_sought["ended"] is False
    assert ended_sought["paused"] is True
    sought_t = cast(float, ended_sought["currentTime"])
    assert 0.45 <= sought_t <= 0.80, ended_sought
    assert 13 <= ended_bubble.locator(".wave-bar.played").count() <= 20

    ended_bubble.locator(".play-button").click()
    page.wait_for_function(
        "(t) => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime >= t; }",
        arg=sought_t - 0.05,
    )
    resumed_ended = _audio_state(page)
    assert cast(float, resumed_ended["currentTime"]) >= sought_t - 0.05, (
        f"Play after seeking ended clip restarted at {resumed_ended['currentTime']}s instead of {sought_t}s"
    )


def test_tap_live_assistant_waveform_silences_downlink_and_plays_archive_from_tap(
    app: AppHarness,
) -> None:
    _live_conversation(app)
    page = app.page
    wav = _make_wav(20.0)
    page.route("**/api/sessions/test-session/turns/77/audio", lambda r: _serve_ranged(r, wav))
    reply: dict[str, object] = {
        "type": "transcript",
        "role": "assistant",
        "id": 77,
        "session_id": "test-session",
        "text": "Live spoken reply with archived audio.",
        "language": "en",
    }
    app.receive(reply)
    app.receive({"type": "presence", "state": "speaking"})
    app.receive({
        **reply,
        "type": "transcript_audio",
        "has_audio": True,
        "audio_duration_ms": 20_000,
    })

    bubble = page.locator('.msg.assistant[data-turn-id="77"]')
    expect(bubble.locator(".voice-wave")).to_have_attribute("data-live", "true")
    page.wait_for_function(
        "() => document.querySelectorAll('.msg.assistant[data-turn-id=\"77\"] .wave-bar.played').length > 0"
    )

    _tap_wave(page, bubble.locator(".wave-bars"), 0.70)

    expect(bubble.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    assert page.evaluate("() => document.getElementById('bot-audio').muted") is True
    assert bubble.locator(".play-button").get_attribute("data-resume-at") is None
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.currentSrc.endsWith('/turns/77/audio')
            && !a.paused && !a.seeking && a.currentTime >= 12.5;
        }"""
    )
    state = _audio_state(page)
    assert 12.5 <= cast(float, state["currentTime"]) <= 16.0, state
    expect(bubble.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )


def test_keyboard_seek_works_on_unstarted_and_loaded_waveforms(app: AppHarness) -> None:
    page = app.page
    wav = _make_wav(30.0)
    page.route("**/turns/601/audio", lambda route: _serve_ranged(route, wav))
    _open_session(app, [_voice_turn(601, duration_ms=30_000)])

    bars = _bubble_turn(page, 601).locator(".wave-bars")
    bars.focus()

    # Pressing ArrowRight on an UNSTARTED waveform starts playback around 5s.
    page.keyboard.press("ArrowRight")
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && !a.paused && !a.seeking && a.currentTime >= 4.0;
        }"""
    )
    first = cast(float, _audio_state(page)["currentTime"])
    assert 4.0 <= first <= 7.0, f"ArrowRight on unstarted clip landed at {first}s"

    # ArrowRight again jumps +5s to ~10s.
    page.keyboard.press("ArrowRight")
    page.wait_for_function(
        "(t) => { const a = document.querySelector('audio[hidden]'); return a && !a.seeking && a.currentTime >= t + 3.5; }",
        arg=first,
    )
    second = cast(float, _audio_state(page)["currentTime"])
    assert second >= first + 3.5, (first, second)

    # ArrowLeft jumps -5s back down.
    page.keyboard.press("ArrowLeft")
    page.wait_for_function(
        "(t) => { const a = document.querySelector('audio[hidden]'); return a && !a.seeking && a.currentTime <= t - 3.0; }",
        arg=second,
    )

    # Home returns to 0.
    page.keyboard.press("Home")
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.seeking && a.currentTime < 1.0; }"
    )


def test_history_session_and_merged_voice_bubble_are_seekable(app: AppHarness) -> None:
    page = app.page
    wav = _make_wav(20.0)
    page.route("**/turns/merged-audio**", lambda route: _serve_ranged(route, wav))
    page.route("**/turns/703/audio", lambda route: _serve_ranged(route, wav))

    # 1. Coalesced/merged user voice bubble (/turns/merged-audio?ids=701,702)
    app.api[f"/api/sessions/{SESSION}"] = {
        "session": {"id": SESSION, "title": "Merged"},
        "turns": [
            {
                **_voice_turn(701, duration_ms=10_000, text="Part one."),
                "covered_by_reply": 705,
            },
            {
                **_voice_turn(702, duration_ms=10_000, text="Part two."),
                "covered_by_reply": 705,
            },
        ],
    }
    page.evaluate(
        """sid => document.dispatchEvent(new CustomEvent("therapy:session-open",
          {detail: {sessionId: sid}}))""",
        SESSION,
    )
    merged = page.locator("#chat .msg.user[data-merged-turn-ids]")
    expect(merged).to_have_count(1)
    _wait_layout_settled(page)
    _tap_wave(page, merged.locator(".wave-bars"), 0.80)
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.currentSrc.includes('/turns/merged-audio')
            && !a.paused && !a.seeking && a.currentTime >= 14.5;
        }"""
    )

    # 2. Historical ended session opened from the Sessions drawer
    history_sid = "history-seek-session"
    app.api["/api/sessions"] = {
        "sessions": [
            {
                "id": history_sid,
                "title": "Past voice session",
                "started_at": "2026-12-15T10:00:00+00:00",
                "ended_at": "2026-12-15T10:15:00+00:00",
                "turn_count": 1,
                "preview": "Archived history reply",
                "persona": "luna",
                "pinned": False,
            }
        ]
    }
    app.api[f"/api/sessions/{history_sid}"] = {
        "session": {"id": history_sid, "title": "Past voice session"},
        "turns": [
            {
                **_voice_turn(
                    703, role="assistant", duration_ms=20_000, text="Archived history reply"
                ),
                "session_id": history_sid,
            }
        ],
    }
    page.locator("#history").click()
    card = page.locator(".session-card").first
    card.wait_for(state="visible")
    card.click()
    history_bubble = _bubble_turn(page, 703)
    expect(history_bubble.locator(".wave-bars")).to_have_count(1)
    _wait_layout_settled(page)
    _tap_wave(page, history_bubble.locator(".wave-bars"), 0.65)
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.currentSrc.endsWith('/turns/703/audio')
            && !a.paused && !a.seeking && a.currentTime >= 11.5;
        }"""
    )


@pytest.mark.parametrize("width", [*PHONE_WIDTHS, 1280])
def test_voice_wave_layout_containment_at_rest_and_while_scrubbing(
    app: AppHarness, width: int
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 844})
    wav = _make_wav(20.0)
    page.route("**/turns/801/audio", lambda route: _serve_ranged(route, wav))
    page.route("**/turns/802/audio", lambda route: _serve_ranged(route, wav))
    _open_session(
        app,
        [
            _voice_turn(
                801,
                role="user",
                duration_ms=623_000,
                text="A longer voice message transcript to ensure width stays stable.",
            ),
            _voice_turn(
                802,
                role="assistant",
                duration_ms=59_000,
                text="Assistant reply with waveform and duration at phone widths.",
            ),
        ],
    )

    def check_containment(phase: str) -> dict[str, dict[str, float]]:
        result = cast(
            dict[str, object],
            page.evaluate(
                """() => {
                  const issues = [];
                  const metrics = {};
                  const slack = 0.5;
                  for (const msg of document.querySelectorAll('#chat .msg:has(.voice-wave)')) {
                    const id = msg.dataset.turnId || 'unknown';
                    const msgRect = msg.getBoundingClientRect();
                    const css = getComputedStyle(msg);
                    const content = {
                      left: msgRect.left + parseFloat(css.borderLeftWidth) + parseFloat(css.paddingLeft),
                      right: msgRect.right - parseFloat(css.borderRightWidth) - parseFloat(css.paddingRight),
                      top: msgRect.top + parseFloat(css.borderTopWidth) + parseFloat(css.paddingTop),
                      bottom: msgRect.bottom - parseFloat(css.borderBottomWidth) - parseFloat(css.paddingBottom),
                    };
                    const row = msg.querySelector('.voice-wave-row').getBoundingClientRect();
                    const play = msg.querySelector('.play-button').getBoundingClientRect();
                    const barsWrap = msg.querySelector('.wave-bars');
                    const track = barsWrap.getBoundingClientRect();
                    const duration = msg.querySelector('.voice-duration').getBoundingClientRect();
                    metrics[id] = { trackWidth: track.width, durationLeft: duration.left };

                    for (const [name, box] of [
                      ['voice-wave-row', row],
                      ['play-button', play],
                      ['wave-bars', track],
                      ['voice-duration', duration],
                    ]) {
                      if (box.left < content.left - slack) {
                        issues.push(`turn ${id} ${name} overflows left (${box.left.toFixed(2)} < ${content.left.toFixed(2)})`);
                      }
                      if (box.right > content.right + slack) {
                        issues.push(`turn ${id} ${name} overflows right (${box.right.toFixed(2)} > ${content.right.toFixed(2)})`);
                      }
                      if (box.top < content.top - slack) {
                        issues.push(`turn ${id} ${name} overflows top (${box.top.toFixed(2)} < ${content.top.toFixed(2)})`);
                      }
                      if (box.bottom > content.bottom + slack) {
                        issues.push(`turn ${id} ${name} overflows bottom (${box.bottom.toFixed(2)} > ${content.bottom.toFixed(2)})`);
                      }
                    }
                    if (track.height < 44) issues.push(`turn ${id} wave-bars height ${track.height} < 44px`);
                    if (play.width < 44 || play.height < 44) issues.push(`turn ${id} play-button < 44x44`);
                    if (track.right > duration.left + slack) {
                      issues.push(`turn ${id} wave-bars overlaps voice-duration`);
                    }
                    if (play.right > track.left + slack) {
                      issues.push(`turn ${id} play-button overlaps wave-bars`);
                    }
                    const bars = [...msg.querySelectorAll('.wave-bar')];
                    if (bars.length !== 40) issues.push(`turn ${id} expected 40 bars, got ${bars.length}`);
                    for (const [i, bar] of bars.entries()) {
                      const b = bar.getBoundingClientRect();
                      if (b.left < track.left - slack || b.right > track.right + slack
                          || b.top < track.top - slack || b.bottom > track.bottom + slack) {
                        issues.push(`turn ${id} bar ${i} escapes .wave-bars`);
                      }
                    }
                    const trackStyle = getComputedStyle(barsWrap);
                    if (trackStyle.touchAction !== 'pan-y') {
                      issues.push(`turn ${id} touch-action is ${trackStyle.touchAction}, expected pan-y`);
                    }
                    if (trackStyle.userSelect !== 'none') {
                      issues.push(`turn ${id} user-select is ${trackStyle.userSelect}, expected none`);
                    }
                  }
                  const root = document.documentElement;
                  const chat = document.getElementById('chat');
                  if (root.scrollWidth > root.clientWidth) {
                    issues.push(`page overflows horizontally: ${root.scrollWidth} > ${root.clientWidth}`);
                  }
                  if (chat.scrollWidth > chat.clientWidth) {
                    issues.push(`chat overflows horizontally: ${chat.scrollWidth} > ${chat.clientWidth}`);
                  }
                  return { issues, metrics };
                }"""
            ),
        )
        assert result["issues"] == [], f"at {width}px ({phase}): {result['issues']}"
        return cast(dict[str, dict[str, float]], result["metrics"])

    rest_metrics = check_containment("rest")

    # Begin scrubbing on the assistant bubble and verify zero overflow and zero layout shift.
    assistant_bars = _bubble_turn(page, 802).locator(".wave-bars")
    box = _wave_box(assistant_bars)
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] * 0.2, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.85, y, steps=4)
    expect(assistant_bars).to_have_attribute("data-scrubbing", "true")
    scrub_metrics = check_containment("scrubbing")
    for turn_key in ("801", "802"):
        assert abs(scrub_metrics[turn_key]["trackWidth"] - rest_metrics[turn_key]["trackWidth"]) <= 0.5
        assert abs(scrub_metrics[turn_key]["durationLeft"] - rest_metrics[turn_key]["durationLeft"]) <= 0.5
    page.mouse.up()


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_detaching_waveform_mid_drag_does_not_lock_subsequent_seeks(app: AppHarness) -> None:
    """Switching conversations while a waveform has pointer capture must clear scrub state."""
    page = app.page
    wav = _make_wav(20.0)
    page.route("**/turns/901/audio", lambda route: _serve_ranged(route, wav))
    page.route("**/turns/902/audio", lambda route: _serve_ranged(route, wav))
    _open_session(app, [_voice_turn(901, duration_ms=20_000, text="Session one clip")])

    bars1 = _bubble_turn(page, 901).locator(".wave-bars")
    box1 = _wave_box(bars1)
    page.mouse.move(box1["x"] + box1["width"] * 0.25, box1["y"] + box1["height"] / 2)
    page.mouse.down()
    expect(bars1).to_have_attribute("data-scrubbing", "true")

    other_sid = "seek-other-session"
    app.api[f"/api/sessions/{other_sid}"] = {
        "session": {"id": other_sid, "title": "Other"},
        "turns": [
            {
                **_voice_turn(902, role="assistant", duration_ms=20_000, text="Session two clip"),
                "session_id": other_sid,
            }
        ],
    }
    page.evaluate(
        """sid => document.dispatchEvent(new CustomEvent("therapy:session-open",
          {detail: {sessionId: sid}}))""",
        other_sid,
    )
    bars2 = _bubble_turn(page, 902).locator(".wave-bars")
    expect(bars2).to_have_count(1)
    page.mouse.up()
    _wait_layout_settled(page)

    _tap_wave(page, bars2, 0.70)
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.currentSrc.endsWith('/turns/902/audio')
            && !a.paused && !a.seeking && a.currentTime >= 12.5;
        }"""
    )
    state = _audio_state(page)
    assert 12.5 <= cast(float, state["currentTime"]) <= 16.0, state


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_delayed_seek_cancelled_when_switching_conversation(app: AppHarness) -> None:
    """A held WAV archive response must not start playing after switching away from its session."""
    page = app.page
    wav = _make_wav(20.0)
    held: list[Route] = []
    page.route("**/turns/911/audio", lambda route: held.append(route))
    _open_session(app, [_voice_turn(911, duration_ms=20_000, text="Delayed clip")])

    _tap_wave(page, _bubble_turn(page, 911).locator(".wave-bars"), 0.60)
    page.wait_for_timeout(150)

    other_sid = "seek-empty-other"
    app.api[f"/api/sessions/{other_sid}"] = {
        "session": {"id": other_sid, "title": "Other empty"},
        "turns": [],
    }
    page.evaluate(
        """sid => document.dispatchEvent(new CustomEvent("therapy:session-open",
          {detail: {sessionId: sid}}))""",
        other_sid,
    )
    expect(page.locator("#chat .msg")).to_have_count(0)

    for route in held:
        try:
            _serve_ranged(route, wav)
        except Exception:
            pass
    page.wait_for_timeout(400)
    state = _audio_state(page)
    assert state.get("paused", True) is True, f"stale delayed seek started playing: {state}"


def test_delayed_seek_cancelled_when_new_live_reply_starts(app: AppHarness) -> None:
    """A held archive seek must not play over a brand-new unmuted live reply."""
    _live_conversation(app)
    page = app.page
    wav = _make_wav(20.0)
    held: list[Route] = []
    page.route("**/api/sessions/test-session/turns/921/audio", lambda route: held.append(route))

    old_reply: dict[str, object] = {
        "type": "transcript",
        "role": "assistant",
        "id": 921,
        "session_id": "test-session",
        "text": "Earlier archived reply.",
        "language": "en",
    }
    app.receive(old_reply)
    app.receive({**old_reply, "type": "transcript_audio", "has_audio": True, "audio_duration_ms": 20_000})
    bubble_old = _bubble_turn(page, 921)
    expect(bubble_old.locator(".wave-bars")).to_have_count(1)
    _wait_layout_settled(page)

    _tap_wave(page, bubble_old.locator(".wave-bars"), 0.60)
    page.wait_for_timeout(150)

    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 922,
        "session_id": "test-session",
        "text": "Fresh live reply arriving now.",
        "language": "en",
    })
    app.receive({"type": "presence", "state": "speaking"})
    page.wait_for_timeout(100)

    for route in held:
        try:
            _serve_ranged(route, wav)
        except Exception:
            pass
    page.wait_for_timeout(400)
    assert page.evaluate("() => document.getElementById('bot-audio').muted") is False
    state = _audio_state(page)
    assert state.get("paused", True) is True, f"delayed archive played over live reply: {state}"


@pytest.mark.parametrize("width", [320, 414])
def test_vertical_touch_swipe_on_waveform_scrolls_and_does_not_play(
    app: AppHarness, width: int
) -> None:
    """Starting a vertical touch swipe over a waveform must scroll chat, not trigger playback."""
    page = app.page
    page.set_viewport_size({"width": width, "height": 640})
    wav = _make_wav(20.0)
    page.route("**/turns/*/audio", lambda route: _serve_ranged(route, wav))
    turns = [
        _voice_turn(930 + i, role="user" if i % 2 == 0 else "assistant", duration_ms=20_000, text=f"Msg {i}")
        for i in range(16)
    ]
    _open_session(app, turns)
    page.evaluate("() => { const c = document.getElementById('chat'); c.scrollTop = c.scrollHeight; }")
    before_scroll = cast(float, page.evaluate("() => document.getElementById('chat').scrollTop"))
    assert before_scroll > 50

    target_bars = _bubble_turn(page, 943).locator(".wave-bars")
    box = _wave_box(target_bars)
    x = box["x"] + box["width"] * 0.65
    y_start = box["y"] + box["height"] / 2

    cdp: Any = page.context.new_cdp_session(page)
    cdp.send("Input.dispatchTouchEvent", {
        "type": "touchStart",
        "touchPoints": [{"x": x, "y": y_start, "id": 1}],
    })
    for step in range(1, 11):
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchMove",
            "touchPoints": [{"x": x, "y": y_start + step * 12, "id": 1}],
        })
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    page.wait_for_timeout(300)

    after_scroll = cast(float, page.evaluate("() => document.getElementById('chat').scrollTop"))
    assert after_scroll < before_scroll - 20, (
        f"vertical swipe over waveform did not scroll chat at {width}px: {before_scroll} -> {after_scroll}"
    )
    state = _audio_state(page)
    assert state.get("paused", True) is True, f"vertical swipe started playback: {state}"

    # Horizontal touch drag on a visible waveform still scrubs and commits playback.
    horiz_bars = _bubble_turn(page, 942).locator(".wave-bars")
    hbox = _wave_box(horiz_bars)
    hx_start = hbox["x"] + hbox["width"] * 0.15
    hy = hbox["y"] + hbox["height"] / 2
    cdp.send("Input.dispatchTouchEvent", {
        "type": "touchStart",
        "touchPoints": [{"x": hx_start, "y": hy, "id": 2}],
    })
    for step in range(1, 9):
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchMove",
            "touchPoints": [{"x": hx_start + hbox["width"] * 0.65 * (step / 8), "y": hy, "id": 2}],
        })
    expect(horiz_bars).to_have_attribute("data-scrubbing", "true")
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && a.currentSrc.endsWith('/turns/942/audio')
            && !a.paused && !a.seeking && a.currentTime >= 13.0;
        }"""
    )


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_short_140ms_clip_midpoint_seek_not_clamped_to_zero(app: AppHarness) -> None:
    """Explicit midpoint seek on a 140ms clip must not be clamped to 0 by the 150ms resume guard."""
    page = app.page
    wav_short = _make_wav(0.14)
    page.route("**/turns/951/audio", lambda route: _serve_ranged(route, wav_short))
    _open_session(app, [_voice_turn(951, duration_ms=140, text="Oi!")])

    page.evaluate(
        """() => {
          window.__seekTimes = [];
          const orig = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'currentTime');
          Object.defineProperty(HTMLMediaElement.prototype, 'currentTime', {
            configurable: true,
            get() { return orig.get.call(this); },
            set(v) {
              if (this.hidden) window.__seekTimes.push(v);
              return orig.set.call(this, v);
            },
          });
        }"""
    )
    bars = _bubble_turn(page, 951).locator(".wave-bars")
    _tap_wave(page, bars, 0.50)
    page.wait_for_function("() => window.__seekTimes.length > 0")
    sought = cast(list[float], page.evaluate("() => window.__seekTimes"))
    assert 0.04 <= sought[-1] <= 0.11, f"initial midpoint seek on 140ms clip was clamped: {sought}"


def test_seek_waiting_for_target_byte_range_cancelled_on_session_switch_and_restores_progress(
    app: AppHarness,
) -> None:
    """Serve initial range (bytes=0-...), hold target range for 90%, switch away & back, release."""
    page = app.page
    wav = _make_wav(120.0)
    held_target: list[Route] = []

    def handle_961(route: Route) -> None:
        rng = route.request.headers.get("range", "")
        if not rng or rng.startswith("bytes=0-"):
            end = min(327_679, len(wav) - 1)
            route.fulfill(
                status=206,
                content_type="audio/wav",
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes 0-{end}/{len(wav)}",
                    "Content-Length": str(end + 1),
                },
                body=wav[: end + 1],
            )
            return
        start = int(rng.removeprefix("bytes=").split("-", 1)[0])
        if start < 500_000:
            end = min(len(wav) - 1, start + 65_535)
            chunk = wav[start : end + 1]
            route.fulfill(
                status=206,
                content_type="audio/wav",
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{len(wav)}",
                    "Content-Length": str(len(chunk)),
                },
                body=chunk,
            )
            return
        held_target.append(route)

    page.route("**/turns/961/audio", handle_961)
    _open_session(app, [_voice_turn(961, duration_ms=120_000, text="Ranged clip")])

    bars = _bubble_turn(page, 961).locator(".wave-bars")
    _tap_wave(page, bars, 0.90)
    # Confirm the initial header/data arrived and the target byte-range request is actively held while seeking.
    deadline = 5.0
    for _ in range(int(deadline / 0.05)):
        seeking_now = page.evaluate(
            "() => { const a = document.querySelector('audio[hidden]'); return Boolean(a && a.readyState >= 1 && a.seeking); }"
        )
        if held_target and seeking_now:
            break
        page.wait_for_timeout(50)
    assert held_target, "expected Chromium to request a second byte range for 90% seek"
    assert page.evaluate("() => Boolean(document.querySelector('audio[hidden]')?.seeking)") is True

    other_sid = "seek-ranged-other"
    app.api[f"/api/sessions/{other_sid}"] = {"session": {"id": other_sid, "title": "Other"}, "turns": []}
    page.evaluate(
        "sid => document.dispatchEvent(new CustomEvent('therapy:session-open', {detail: {sessionId: sid}}))",
        other_sid,
    )
    expect(page.locator("#chat .msg")).to_have_count(0)
    # Switch back to the original session while target range is still held.
    page.evaluate(
        "sid => document.dispatchEvent(new CustomEvent('therapy:session-open', {detail: {sessionId: sid}}))",
        SESSION,
    )
    expect(_bubble_turn(page, 961)).to_have_count(1)
    for route in held_target:
        try:
            _serve_ranged(route, wav)
        except Exception:
            pass
    page.wait_for_timeout(350)
    state = _audio_state(page)
    assert state.get("paused", True) is True, f"held target-range seek started after switch: {state}"
    expect(_bubble_turn(page, 961).locator(".wave-bars")).to_have_attribute("aria-valuenow", "0")


def test_native_bot_audio_playing_cancels_queued_seek_even_when_server_presence_latched(
    app: AppHarness,
) -> None:
    """Audible downlink startup cancels a queued seek and restores waveform progress even when presence is listening."""
    _live_conversation(app)
    page = app.page
    wav = _make_wav(20.0)
    held: list[Route] = []
    page.route("**/api/sessions/test-session/turns/971/audio", lambda r: held.append(r))
    # No downlink yet, as before a peer's track arrives, while server presence is latched to listening.
    page.evaluate("""() => {
      const b = document.getElementById('bot-audio');
      window.__downlink = b.srcObject;
      b.srcObject = null;
    }""")
    app.receive({"type": "presence", "state": "listening"})

    reply: dict[str, object] = {
        "type": "transcript",
        "role": "assistant",
        "id": 971,
        "session_id": "test-session",
        "text": "Untouched archived reply.",
        "language": "en",
    }
    app.receive(reply)
    app.receive({**reply, "type": "transcript_audio", "has_audio": True, "audio_duration_ms": 20_000})
    bubble = _bubble_turn(page, 971)
    expect(bubble.locator(".wave-bars")).to_have_count(1)
    _wait_layout_settled(page)

    _tap_wave(page, bubble.locator(".wave-bars"), 0.60)
    assert int(bubble.locator(".wave-bars").get_attribute("aria-valuenow") or "0") >= 50
    page.wait_for_timeout(150)

    # Start bot-audio natively WITHOUT sending presence: speaking.
    page.evaluate("""async () => {
      const b = document.getElementById('bot-audio');
      b.srcObject = window.__downlink;
      await b.play();
    }""")
    page.wait_for_timeout(100)
    for route in held:
        try:
            _serve_ranged(route, wav)
        except Exception:
            pass
    page.wait_for_timeout(300)
    state = _audio_state(page)
    assert state.get("paused", True) is True, f"archive played over native unmuted downlink: {state}"
    # Waveform progress must restore to 0% (prior position), not stay stuck at 60%.
    expect(bubble.locator(".wave-bars")).to_have_attribute("aria-valuenow", "0")
    expect(bubble.locator(".wave-bar.played")).to_have_count(0)


def test_second_tap_during_stalled_seek_applies_latest_target_and_invalid_wav_restores_progress(
    app: AppHarness,
) -> None:
    """Tapping a second target while a seek is stalled applies the second target; invalid WAV restores 0%."""
    page = app.page
    wav = _make_wav(120.0)
    held: list[Route] = []
    released = False

    def handle_981(route: Route) -> None:
        if released:
            _serve_ranged(route, wav)
            return
        rng = route.request.headers.get("range", "")
        if not rng or rng.startswith("bytes=0-"):
            end = min(327_679, len(wav) - 1)
            route.fulfill(
                status=206,
                content_type="audio/wav",
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes 0-{end}/{len(wav)}",
                    "Content-Length": str(end + 1),
                },
                body=wav[: end + 1],
            )
            return
        start = int(rng.removeprefix("bytes=").split("-", 1)[0])
        if start < 500_000:
            end = min(len(wav) - 1, start + 65_535)
            chunk = wav[start : end + 1]
            route.fulfill(
                status=206,
                content_type="audio/wav",
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{len(wav)}",
                    "Content-Length": str(len(chunk)),
                },
                body=chunk,
            )
            return
        held.append(route)

    page.route("**/turns/981/audio", handle_981)
    page.route(
        "**/turns/982/audio",
        lambda r: r.fulfill(status=200, content_type="audio/wav", body=b"not-a-valid-wav"),
    )
    _open_session(
        app,
        [
            _voice_turn(981, duration_ms=120_000, text="Ranged clip"),
            _voice_turn(982, duration_ms=20_000, text="Corrupt clip"),
        ],
    )

    bars1 = _bubble_turn(page, 981).locator(".wave-bars")
    _tap_wave(page, bars1, 0.90)
    for _ in range(100):
        if held and page.evaluate("() => Boolean(document.querySelector('audio[hidden]')?.seeking)"):
            break
        page.wait_for_timeout(50)
    assert held, "first seek target range was never held"
    assert page.evaluate("() => Boolean(document.querySelector('audio[hidden]')?.seeking)") is True

    # Second tap to 40% while first seek is stalled (after loadeddata already fired, readyState may drop to HAVE_METADATA).
    _tap_wave(page, bars1, 0.40)
    # Switch to serving full ranged responses atomically (avoiding an unroute/route 404 gap) and release held requests.
    released = True
    while held:
        route = held.pop(0)
        try:
            _serve_ranged(route, wav)
        except Exception:
            pass
    page.wait_for_function(
        """() => {
          const a = document.querySelector('audio[hidden]');
          return a && !a.paused && !a.seeking && a.currentTime >= 42.0 && a.currentTime <= 56.0;
        }""",
        timeout=8_000,
    )
    # Opening another conversation releases the clip.
    other_sid = "seek-second-tap-other"
    app.api[f"/api/sessions/{other_sid}"] = {"session": {"id": other_sid, "title": "Other"}, "turns": []}
    page.evaluate(
        "sid => document.dispatchEvent(new CustomEvent('therapy:session-open', {detail: {sessionId: sid}}))",
        other_sid,
    )
    expect(page.locator("#chat .msg")).to_have_count(0)
    assert _audio_state(page).get("paused") is True

    # Switch back and tap 90% on invalid WAV -> must restore waveform to 0%, not stay at 90%.
    page.evaluate(
        "sid => document.dispatchEvent(new CustomEvent('therapy:session-open', {detail: {sessionId: sid}}))",
        SESSION,
    )
    bars2 = _bubble_turn(page, 982).locator(".wave-bars")
    expect(bars2).to_have_count(1)
    # Count readiness listeners added/removed across 3 corrupt-WAV retries to ensure zero leaks.
    page.evaluate(
        """() => {
          const a = document.querySelector('audio[hidden]');
          window.__listenerDelta = 0;
          const origAdd = a.addEventListener.bind(a);
          const origRem = a.removeEventListener.bind(a);
          a.addEventListener = (type, fn, opts) => {
            if (['loadeddata', 'canplay', 'seeked', 'error', 'abort'].includes(type)) window.__listenerDelta += 1;
            return origAdd(type, fn, opts);
          };
          a.removeEventListener = (type, fn, opts) => {
            if (['loadeddata', 'canplay', 'seeked', 'error', 'abort'].includes(type)) window.__listenerDelta -= 1;
            return origRem(type, fn, opts);
          };
        }"""
    )
    for _ in range(3):
        _tap_wave(page, bars2, 0.90)
        expect(bars2).to_have_attribute("aria-valuenow", "0", timeout=8_000)
        page.wait_for_timeout(100)
    expect(_bubble_turn(page, 982).locator(".wave-bar.played")).to_have_count(0)
    assert page.evaluate("() => window.__listenerDelta") == 0
