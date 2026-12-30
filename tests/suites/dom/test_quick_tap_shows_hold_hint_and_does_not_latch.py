"""Quick `< 200 ms` taps on `#mic` cancel cleanly on touch/mobile (and keyboard) and show a brief `"Hold to talk"` hint.

On mobile/touch devices (`pointer: coarse` / `pointerType: "touch"`), press-and-hold (`#mic`, >= 200 ms)
and hands-free (`#hands-free`) are the only two voice modes: a quick tap must never latch recording open;
it cancels any pre-roll, leaves `#mic` idle, and surfaces a localized `"Hold to talk"` toast unless
hands-free is on or `#microphone-notice` is already visible. (On computers with `pointer: fine`, a quick
mouse/trackpad click is click-to-record / click-to-stop; see `test_turn_hold_release.py`.)
"""

from __future__ import annotations

import os
from typing import cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.ramp_microphone import (
    RATE,
    go_live,
    ledger_reasons,
    observe_ledger_reasons,
    open_ramp_microphone,
    play,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate

pytestmark = pytest.mark.dom

FIREFOX = os.getenv("THERAPY_TYPE_NOMIC_BROWSER") == "firefox"
HOLD_HINT_SELECTOR = '.toast.show[data-notice="hold-to-talk"]'

_LOCALES = [
    ("en", "Hold to talk"),
    ("es", "Mantén presionado para hablar"),
    ("pt", "Mantenha pressionado para falar"),
]


def _prepare_live(app: AppHarness, producer: str, *, with_ramp: bool = False) -> None:
    if producer == "mstp" and FIREFOX:
        pytest.skip("Firefox uses the AudioWorklet capture producer (no MediaStreamTrackProcessor)")
    if with_ramp:
        if producer == "worklet":
            simulate_default_audio_rate(app, RATE)
        open_ramp_microphone(app, producer, in_capture_context=producer == "worklet")
        go_live(app, producer)
        return
    use_capture_kind(app, producer)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null",
        timeout=8_000,
    )


def _quick_tap_mic(app: AppHarness, trigger: str = "pointer") -> None:
    mic = app.page.locator("#mic")
    if trigger == "pointer":
        app.page.evaluate(
            """() => {
              const mic = document.getElementById('mic');
              mic.dispatchEvent(new PointerEvent('pointerdown', {
                pointerId: 1, pointerType: 'touch', isPrimary: true, button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true,
              }));
              mic.dispatchEvent(new PointerEvent('pointerup', {
                pointerId: 1, pointerType: 'touch', isPrimary: true, button: 0, buttons: 0,
                clientY: 200, bubbles: true, cancelable: true,
              }));
            }"""
        )
        return
    mic.focus()
    app.page.keyboard.down(trigger)
    app.page.keyboard.up(trigger)


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("trigger", ["pointer", " ", "Enter"], ids=["pointer", "space", "enter"])
def test_quick_tap_cancels_and_shows_hold_hint(
    app: AppHarness, producer: str, trigger: str
) -> None:
    _prepare_live(app, producer)
    mic = app.page.locator("#mic")
    toast = app.page.locator(HOLD_HINT_SELECTOR)

    _quick_tap_mic(app, trigger)

    expect(mic).to_have_attribute("aria-pressed", "false")
    assert not app.page.evaluate("() => document.getElementById('mic').classList.contains('armed')")
    expect(toast).to_be_visible(timeout=2_000)
    expect(toast.locator(".msg")).to_have_text("Hold to talk")

    # Stays idle past HOLD_MS with no turn opened or sent.
    app.page.wait_for_timeout(300)
    expect(mic).to_have_attribute("aria-pressed", "false")
    assert not app.page.evaluate("() => document.getElementById('mic').classList.contains('armed')")
    assert app.page.evaluate(
        "() => nativeGesture === null && [...nativeRows.values()].every(row => row.ended)"
    )
    assert _audio_turns(app) == []


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize(("locale", "expected"), _LOCALES)
def test_hold_hint_toast_locales_and_phone_widths_fit_cleanly(
    app: AppHarness, producer: str, locale: str, expected: str
) -> None:
    _prepare_live(app, producer)
    app.page.evaluate("locale => I18n.setLocale(locale)", locale)
    toast = app.page.locator(HOLD_HINT_SELECTOR)

    for width in (320, 390, 414):
        app.page.set_viewport_size({"width": width, "height": 844})
        _quick_tap_mic(app, "pointer")
        expect(toast).to_be_visible(timeout=2_000)
        expect(toast.locator(".msg")).to_have_text(expected)

        # Wait for the toast transform transition to finish before measuring geometry.
        app.page.wait_for_timeout(300)
        geometry = cast(
            "dict[str, object]",
            app.page.evaluate(
                """() => {
                  const toast = document.querySelector('.toast.show[data-notice="hold-to-talk"]');
                  const msg = toast.querySelector('.msg');
                  const mic = document.getElementById('mic');
                  const t = toast.getBoundingClientRect();
                  const m = msg.getBoundingClientRect();
                  const b = mic.getBoundingClientRect();
                  return {
                    viewportWidth: window.innerWidth,
                    viewportHeight: window.innerHeight,
                    docScrollWidth: document.documentElement.scrollWidth,
                    toast: { left: t.left, right: t.right, top: t.top, bottom: t.bottom, width: t.width, height: t.height },
                    msg: {
                      left: m.left, right: m.right, top: m.top, bottom: m.bottom,
                      scrollWidth: msg.scrollWidth, clientWidth: msg.clientWidth,
                    },
                    micTop: b.top,
                  };
                }"""
            ),
        )
        t = cast("dict[str, float]", geometry["toast"])
        m = cast("dict[str, float]", geometry["msg"])
        vw = cast("float", geometry["viewportWidth"])
        vh = cast("float", geometry["viewportHeight"])
        assert cast("float", geometry["docScrollWidth"]) <= vw, (width, locale, geometry)
        assert t["width"] > 0 and t["height"] > 0, (width, locale, geometry)  # noqa: PT018
        assert t["left"] >= 0 and t["right"] <= vw, (width, locale, geometry)  # noqa: PT018
        assert t["top"] >= 0 and t["bottom"] <= vh, (width, locale, geometry)  # noqa: PT018
        assert m["left"] >= t["left"] - 0.5 and m["right"] <= t["right"] + 0.5, (width, locale, geometry)  # noqa: PT018
        assert m["top"] >= t["top"] - 0.5 and m["bottom"] <= t["bottom"] + 0.5, (width, locale, geometry)  # noqa: PT018
        assert m["scrollWidth"] <= m["clientWidth"] + 1, (width, locale, geometry)
        assert t["bottom"] <= cast("float", geometry["micTop"]) + 1, (width, locale, geometry)

        app.page.evaluate("() => window.Toast?.dismiss()")
        expect(toast).to_have_count(0)


@pytest.mark.realtime_audio
@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_holding_mic_dismisses_hint_arms_from_t0_and_ends_strictly_on_release(
    app: AppHarness, producer: str
) -> None:
    _prepare_live(app, producer, with_ramp=True)
    observe_ledger_reasons(app)
    mic = app.page.locator("#mic")
    toast = app.page.locator(HOLD_HINT_SELECTOR)

    _quick_tap_mic(app, "pointer")
    expect(toast).to_be_visible(timeout=2_000)

    box = mic.bounding_box()
    assert box is not None
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    # Start audio at press (t=0) and hold past HOLD_MS = 200 ms.
    app.page.mouse.move(cx, cy)
    app.page.mouse.down()
    try:
        app.page.evaluate("() => { void window.__rampMic.play(8_000, 0); }")
        expect(mic).to_have_attribute("aria-pressed", "true", timeout=4_000)
        assert app.page.evaluate("() => document.getElementById('mic').classList.contains('armed')")
        # Holding >= 200 ms immediately dismisses the visible "Hold to talk" toast.
        expect(toast).to_have_count(0, timeout=1_000)

        wait_for_phase(app, "begin")
        # Pause silently while still holding: turn must NOT end before release.
        app.page.wait_for_timeout(450)
        expect(mic).to_have_attribute("aria-pressed", "true")
        assert not any(m.get("phase") == "end" for m in _audio_turns(app))
        play(app, 4_000, 10_000)
    finally:
        app.page.mouse.up()

    expect(mic).to_have_attribute("aria-pressed", "false", timeout=2_000)
    assert not app.page.evaluate("() => document.getElementById('mic').classList.contains('armed')")
    wait_for_phase(app, "end")

    turns = wire_turns(app)
    assert len(turns) == 1, (list(turns), _audio_turns(app), ledger_reasons(app))
    [pcm] = turns.values()
    ramp = [-sample for sample in pcm if sample < 0]
    assert ramp, "recorded hold had no ramp audio"
    # Pre-roll from t=0 was captured (early samples near start of first ramp) and later ramp too.
    assert any(1 <= value <= 4_000 for value in ramp), (ramp[:10], ramp[-10:])
    assert any(10_001 <= value <= 14_000 for value in ramp), (ramp[:10], ramp[-10:])

    # Hands-free turning ON also dismisses any visible "Hold to talk" toast immediately.
    _quick_tap_mic(app, "pointer")
    expect(toast).to_be_visible(timeout=2_000)
    app.page.locator("#hands-free").click()
    expect(toast).to_have_count(0, timeout=1_000)
    app.page.locator("#focus-exit").click()

    # Starting typing also dismisses any visible "Hold to talk" toast immediately.
    _quick_tap_mic(app, "pointer")
    expect(toast).to_be_visible(timeout=2_000)
    app.page.locator("#text-toggle").click()
    expect(toast).to_have_count(0, timeout=1_000)


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_quick_tap_while_hands_free_on_does_not_show_hint_or_disrupt_hands_free(
    app: AppHarness, producer: str
) -> None:
    _prepare_live(app, producer)
    mic = app.page.locator("#mic")
    hands_free = app.page.locator("#hands-free")
    toast = app.page.locator(HOLD_HINT_SELECTOR)

    hands_free.click()
    expect(app.page.locator("#focus-mode")).to_be_visible()
    expect(hands_free).to_have_attribute("aria-pressed", "true")
    expect(mic).to_have_attribute("aria-pressed", "true")
    assert app.page.evaluate("() => !pushToTalk && document.getElementById('mic').classList.contains('hands-free')")

    # Even if pointer/keyboard quick-tap events reach #mic directly while hands-free is on,
    # voice-dock ignores them without showing the Hold-to-talk hint or dropping hands-free.
    app.page.evaluate(
        """() => {
            const mic = document.getElementById('mic');
            mic.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 1, isPrimary: true, button: 0, bubbles: true }));
            mic.dispatchEvent(new PointerEvent('pointerup', { pointerId: 1, isPrimary: true, button: 0, bubbles: true }));
            mic.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', bubbles: true }));
            mic.dispatchEvent(new KeyboardEvent('keyup', { key: ' ', bubbles: true }));
        }"""
    )
    app.page.wait_for_timeout(150)
    expect(toast).to_have_count(0)
    expect(hands_free).to_have_attribute("aria-pressed", "true")
    expect(mic).to_have_attribute("aria-pressed", "true")
    assert app.page.evaluate(
        "() => !pushToTalk"
        " && document.getElementById('mic').classList.contains('hands-free')"
        " && document.getElementById('mic').classList.contains('armed')"
    )


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("problem", ["microphone_unavailable", "no-audio"])
def test_quick_tap_when_microphone_notice_visible_does_not_clobber_it(
    app: AppHarness, producer: str, problem: str
) -> None:
    _prepare_live(app, producer, with_ramp=True)
    app.page.wait_for_function("() => voiceCaptureWasLive", timeout=8_000)
    notice = app.page.locator("#microphone-notice")
    toast = app.page.locator(HOLD_HINT_SELECTOR)

    app.page.evaluate(
        """problem => {
          if (problem === "no-audio") window.Turn.captureFailed();
          window.Companion.setMicrophoneNotice(problem);
        }""",
        problem,
    )
    assert not app.page.evaluate("() => document.getElementById('microphone-notice').classList.contains('sr-only')")
    before_text = app.page.locator("#microphone-notice-text").inner_text()
    assert before_text

    _quick_tap_mic(app, "pointer")
    app.page.wait_for_timeout(200)

    expect(toast).to_have_count(0)
    assert not app.page.evaluate("() => document.getElementById('microphone-notice').classList.contains('sr-only')")
    expect(notice.locator("#microphone-notice-text")).to_have_text(before_text)


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_quick_tap_when_cold_microphone_notice_visible_does_not_show_hold_hint(
    app: AppHarness, producer: str
) -> None:
    """Even before the mic has ever delivered PCM (`voiceCaptureWasLive === false`),
    a visible `#microphone-notice` suppresses the `"Hold to talk"` toast on quick tap."""
    _prepare_live(app, producer)
    app.page.evaluate(
        """() => {
          voiceCaptureWasLive = false;
          window.Companion.setMicrophoneNotice("microphone_denied");
        }"""
    )
    assert not app.page.evaluate("() => document.getElementById('microphone-notice').classList.contains('sr-only')")

    _quick_tap_mic(app, "pointer")
    app.page.wait_for_timeout(200)

    expect(app.page.locator(HOLD_HINT_SELECTOR)).to_have_count(0)


def test_worklet_dock_quick_tap_disarms_without_latching_and_calls_on_quick_tap(
    static_page: Page,
) -> None:
    static_page.set_content(
        """<section id="composer"><div id="controls">
          <button id="mic" type="button" aria-pressed="false"></button>
          <button id="hands-free" type="button" aria-pressed="false"></button>
          <button id="text-toggle" type="button"></button>
          <textarea id="text"></textarea>
          <button id="send" type="button"></button>
        </div></section>"""
    )
    static_page.add_script_tag(url="/capture-v62/worklet-dock.js")
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """() => {
              const events = [];
              let quickTaps = 0;
              for (const name of ['therapy:voice-arm', 'therapy:voice-disarm', 'therapy:voice-start', 'therapy:voice-end']) {
                document.addEventListener(name, event => events.push([name, event.detail?.mode ?? null]));
              }
              VoiceDock.init({ onQuickTap: () => { quickTaps += 1; } });
              const mic = document.getElementById('mic');

              // Quick pointer tap
              mic.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 1, isPrimary: true, button: 0, clientY: 100, cancelable: true }));
              mic.dispatchEvent(new PointerEvent('pointerup', { pointerId: 1, isPrimary: true, button: 0, clientY: 100, cancelable: true }));
              const afterPointer = {
                pressed: mic.getAttribute('aria-pressed'),
                armed: mic.classList.contains('armed'),
                quickTaps,
              };

              // Quick Space key tap
              mic.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', cancelable: true }));
              mic.dispatchEvent(new KeyboardEvent('keyup', { key: ' ', cancelable: true }));
              const afterKey = {
                pressed: mic.getAttribute('aria-pressed'),
                armed: mic.classList.contains('armed'),
                quickTaps,
              };

              // Quick tap while hands-free is ON does not fire onQuickTap
              document.getElementById('hands-free').click();
              mic.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 2, isPrimary: true, button: 0, clientY: 100, cancelable: true }));
              mic.dispatchEvent(new PointerEvent('pointerup', { pointerId: 2, isPrimary: true, button: 0, clientY: 100, cancelable: true }));
              const afterHandsFree = {
                pressed: mic.getAttribute('aria-pressed'),
                armed: mic.classList.contains('armed'),
                quickTaps,
              };

              return { events, afterPointer, afterKey, afterHandsFree };
            }"""
        ),
    )
    assert result["afterPointer"] == {"pressed": "false", "armed": False, "quickTaps": 1}, result
    assert result["afterKey"] == {"pressed": "false", "armed": False, "quickTaps": 2}, result
    assert result["afterHandsFree"] == {"pressed": "true", "armed": True, "quickTaps": 2}, result
    assert ["therapy:voice-start", "tap"] not in cast("list[list[object]]", result["events"]), result
    assert cast("list[list[object]]", result["events"]).count(["therapy:voice-disarm", None]) == 3, result
