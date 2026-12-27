"""Tapping the hands-free button (∞) is the sole trigger for the fullscreen portrait listening view.

Owner directive (2026-12-27):
- Only the `#hands-free` (`∞`) button triggers the hands-free fullscreen portrait listening view
  (`#focus-mode`) — clicking `#avatar-frame` (centered home portrait) or `#avatar-pick` (top
  companion selector chip) never opens `#focus-mode` or turns hands-free on.
- Tapping `#hands-free` (`∞`) always opens `#focus-mode` and turns hands-free ON (both on an empty
  home screen and mid-conversation).
- Tapping `#focus-exit` (`×`) or pressing `Escape` closes `#focus-mode`, turns hands-free OFF
  (cancelling any active turn cleanly), and returns to the usual chat view containing any
  exchanged turns/bubbles — or keeps the centered home portrait visible if `#chat` is still empty
  (never collapsing into a blank black screen).
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    decode_speech_band,
    open_ramp_microphone,
    play,
    ramp_span,
    speak_in_band,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_focus_mode import (
    _allow_synthetic_microphone,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom

PHONE_WIDTHS = (320, 360, 390, 414)
SPOKEN = 24_000


_LAYOUT_CHECK = """(selectors) => {
  const vw = document.documentElement.clientWidth;
  const vh = window.innerHeight;
  const issues = [];
  if (document.documentElement.scrollWidth > vw + 1) {
    issues.push(["viewport-overflow", document.documentElement.scrollWidth, vw]);
  }
  const boxes = [];
  for (const sel of selectors) {
    const el = document.querySelector(sel);
    if (!el) { issues.push(["missing", sel]); continue; }
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || el.hidden) {
      issues.push(["hidden", sel]);
      continue;
    }
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) {
      issues.push(["zero-box", sel, r.width, r.height]);
      continue;
    }
    if (r.left < -1 || r.right > vw + 1 || r.top < -1 || r.bottom > vh + 1) {
      issues.push(["offscreen", sel, r.left, r.top, r.right, r.bottom, vw, vh]);
    }
    if (el.id !== "focus-avatar-frame" && el.scrollWidth > el.clientWidth + 1) {
      issues.push(["scroll-overflow", sel, el.scrollWidth, el.clientWidth]);
    }
    boxes.push([sel, r]);
  }
  const focusOverlay = document.getElementById("focus-mode");
  if (focusOverlay && focusOverlay.scrollWidth > focusOverlay.clientWidth + 1) {
    issues.push(["focus-scroll-overflow", focusOverlay.scrollWidth, focusOverlay.clientWidth]);
  }
  const img = document.getElementById("focus-avatar");
  const frame = document.getElementById("focus-avatar-frame");
  if (img && frame) {
    const ir = img.getBoundingClientRect();
    const fr = frame.getBoundingClientRect();
    if (ir.left < fr.left - 1 || ir.right > fr.right + 1 || ir.top < fr.top - 1 || ir.bottom > fr.bottom + 1) {
      issues.push(["portrait-escapes-frame", ir, fr]);
    }
  }
  for (let i = 0; i < boxes.length; i += 1) {
    for (let j = i + 1; j < boxes.length; j += 1) {
      const [s1, a] = boxes[i];
      const [s2, b] = boxes[j];
      const overlap = Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1
        && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1;
      if (overlap) issues.push(["overlap", s1, s2]);
    }
  }
  return issues;
}"""


def _connect(app: AppHarness) -> None:
    app.page.wait_for_function("() => window.__rtc.latest() !== null", timeout=8_000)
    app.open_channel()
    app.drive("connected")


def _assert_focus_contained(page: Page, *, include_cue: bool = False) -> None:
    selectors = ["#focus-exit", "#focus-avatar-frame", "#focus-presence", "#focus-hint"]
    if include_cue:
        selectors.append("#recording-cue")
    for width in PHONE_WIDTHS:
        page.set_viewport_size({"width": width, "height": 780})
        issues = cast("list[object]", page.evaluate(_LAYOUT_CHECK, selectors))
        assert issues == [], (width, issues)


def test_only_hands_free_button_opens_fullscreen_portrait_view(app: AppHarness) -> None:
    """Clicking the home portrait or top selector chip never opens #focus-mode or hands-free."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)

    portrait = page.locator("#avatar-frame")
    expect(portrait).to_be_visible()
    assert portrait.get_attribute("role") is None
    assert portrait.get_attribute("tabindex") is None

    # Clicking or pressing keys on the centered home portrait does nothing.
    portrait.click()
    page.keyboard.press("Enter")
    page.keyboard.press(" ")
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")

    # Clicking the top companion selector chip opens the picker sheet, never focus mode/hands-free.
    page.locator("#avatar-pick").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    page.locator(".sheet.show button.opt.ghost").click()
    expect(page.locator(".sheet.show")).to_be_hidden()

    # Tapping the hands-free button opens #focus-mode and turns hands-free ON.
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _assert_focus_contained(page)


@pytest.mark.parametrize("how", ["button", "Escape"])
def test_exiting_empty_hands_free_keeps_home_portrait_never_blank_screen(
    app: AppHarness, how: str
) -> None:
    """Fresh app -> tap ∞ -> WebRTC connects (conversation-active) -> exit -> centered portrait stays visible."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)

    # Tapping ∞ on fresh home screen immediately opens fullscreen portrait listening view.
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _connect(app)
    page.wait_for_function(
        "() => document.documentElement.classList.contains('conversation-active')",
        timeout=5_000,
    )

    # Close without exchanging any messages.
    if how == "Escape":
        page.keyboard.press("Escape")
    else:
        page.locator("#focus-exit").click()

    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")

    # Because #chat is empty, the centered welcome portrait and talk hint MUST stay visible
    # (never collapsing to a blank black screen!).
    for width in PHONE_WIDTHS:
        page.set_viewport_size({"width": width, "height": 780})
        page.wait_for_timeout(150)
        box = page.locator("#avatar-frame").bounding_box()
        assert box is not None, width
        assert box["height"] >= 140, (width, box)
        assert box["width"] >= 140, (width, box)
        expect(page.locator("#avatar")).to_be_visible()
        expect(page.locator("#talk-hint")).to_be_visible()


def test_hands_free_exchanged_messages_appear_in_chat_after_closing_and_reentry_works(
    app: AppHarness,
) -> None:
    """Messages spoken/replied during hands-free appear in #chat on exit, and tapping ∞ mid-chat re-enters."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)

    # 1. Start hands-free from the fresh home screen.
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _connect(app)

    # 2. Simulate an exchanged turn while fullscreen portrait mode is open.
    app.receive({"type": "transcript", "role": "user", "text": "Testing hands-free mode"})
    app.receive({"type": "transcript", "role": "assistant", "text": "I hear you clearly."})

    # 3. Exit fullscreen hands-free -> hands-free OFF, chat shows exchanged bubbles, portrait collapsed.
    page.locator("#focus-exit").click()
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#chat .msg.user")).to_contain_text("Testing hands-free mode")
    expect(page.locator("#chat .msg.assistant")).to_contain_text("I hear you clearly.")
    page.wait_for_function(
        "() => document.querySelector('.companion-portrait').getBoundingClientRect().height < 8",
        timeout=4_000,
    )

    # 4. Mid-conversation: tapping ∞ again re-opens fullscreen portrait listening view.
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _assert_focus_contained(page)

    # 5. Closing via Escape turns hands-free OFF and returns to the chat transcript.
    page.keyboard.press("Escape")
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#chat .msg.assistant")).to_contain_text("I hear you clearly.")


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_hands_free_fullscreen_shows_live_recording_cue_and_delivers_speech_whole(
    app: AppHarness, producer: str
) -> None:
    """Speaking in fullscreen hands-free lights #recording-cue inside #focus-mode and delivers audio whole."""
    page = app.page
    if page.context.browser is not None and page.context.browser.browser_type.name != "chromium":
        pytest.skip("ramp microphone AudioWorklet/MSTP synthesis runs on Chromium")
    page.set_viewport_size({"width": 390, "height": 844})
    deliveries = _Deliveries(app)
    if producer == "worklet":
        simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, producer, in_capture_context=producer == "worklet")
    speak_in_band(app)

    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    _connect(app)
    page.wait_for_function(
        "kind => captureGraph?.kind === kind && captureSource !== null && micTrack?.enabled",
        arg=producer,
        timeout=8_000,
    )
    page.wait_for_timeout(800)

    # Start speaking -> #recording-cue becomes visible inside #focus-mode and does not overlap.
    play(app, SPOKEN, 0)
    page.wait_for_function("() => window.Turn.state === 'capturing'", timeout=5_000)
    expect(page.locator("#focus-mode #recording-cue")).to_be_visible()
    _assert_focus_contained(page, include_cue=True)

    # Wait for turn to finish and verify audio delivered whole.
    for _ in range(60):
        turns = [*wire_turns(app).values(), *(b for _, b in deliveries.posted)]
        if turns:
            break
        page.wait_for_timeout(100)
    turns = [*wire_turns(app).values()]
    assert [ramp_span(decode_speech_band(t)) for t in turns if t] == [(1, SPOKEN, True)]

    # Exiting returns #recording-cue to #composer and turns hands-free off.
    page.locator("#focus-exit").click()
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    assert page.evaluate(
        "() => document.getElementById('composer').contains(document.getElementById('recording-cue'))"
    )


def test_hands_free_mic_denial_closes_fullscreen_and_surfaces_notice_for_typing(
    app: AppHarness,
) -> None:
    """If the microphone is denied on tapping ∞, #focus-mode closes and the notice shows above the dock."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    app.refuse_microphone("NotAllowedError")

    page.locator("#hands-free").click()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false", timeout=5_000)
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#microphone-notice")).to_be_visible()
    assert page.evaluate(
        "() => document.getElementById('composer').contains(document.getElementById('microphone-notice'))"
    )
    expect(page.locator("#avatar-frame")).to_be_visible()
    expect(page.locator("#text-toggle")).to_be_visible()
