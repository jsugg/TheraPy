"""Focus mode is the immersive, voice-first view: tap the portrait and the
companion fills the screen, its presence foregrounded, everything else out of
the way. Voice and barge-in behave exactly as with hands-free in the base view,
and it is a separate overlay laid over the untouched base layout, not a reflow
of it.

It had an end-to-end test that opens and closes it and an integration test that
its markup is present, but nothing in the dom lane and no screenshot: the one
place a person actually meets it — the enlarged portrait, the presence line that
must track what the header pill says, the pulse that must follow only real
sound, and the way out that a keyboard has to reach — was never looked at. These
drive it there and photograph it live.
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom

_OVERLAY = "#focus-mode"
_EXIT = "#focus-exit"
_OPENER = "#avatar-frame"
_FOCUS_FRAME = "#focus-avatar-frame"
_FOCUS_PRESENCE = "#focus-presence"

# The i18n key the overlay reads for each driven presence, mirroring the header.
_PRESENCE_KEYS = {
    "listening": "presenceListening",
    "speaking": "presenceSpeaking",
    "thinking": "presenceThinking",
}


def _allow_synthetic_microphone(app: AppHarness) -> None:
    """Playwright WebKit on Linux has no fake audio device flag; synthesize a live silent track."""
    app.page.evaluate(
        """() => {
          if (window.__focusSyntheticInstalled) return;
          window.__focusSyntheticInstalled = true;
          const proto = typeof MediaDevices !== "undefined" ? MediaDevices.prototype : null;
          const nativeGum = proto?.getUserMedia;
          if (!proto || !nativeGum) return;
          const invoke = async (self, constraints) => {
            window.__micAsks = (window.__micAsks || 0) + 1;
            if (window.__micRefusal) {
              throw new DOMException("refused by the dom lane", window.__micRefusal);
            }
            try {
              return await nativeGum.call(self, constraints);
            } catch {
              if (!window.__focusSyntheticMic) {
                const ctx = new (window.AudioContext || window.webkitAudioContext)();
                const dest = ctx.createMediaStreamDestination();
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                gain.gain.value = 0;
                osc.connect(gain).connect(dest);
                osc.start();
                window.__focusSyntheticMic = { ctx, dest, osc, gain };
              }
              await window.__focusSyntheticMic.ctx.resume();
              const track = window.__focusSyntheticMic.dest.stream.getAudioTracks()[0].clone();
              return new MediaStream([track]);
            }
          };
          proto.getUserMedia = function (constraints) {
            return invoke(this, constraints);
          };
          if (navigator.mediaDevices) delete navigator.mediaDevices.getUserMedia;
        }"""
    )


def _live(app: AppHarness) -> None:
    """Finish the conversation focus mode began, where presence is inferred, not offline."""
    app.page.wait_for_function("() => window.__rtc.latest() !== null")
    app.open_channel()
    app.drive("connected")


def _open_focus(app: AppHarness) -> None:
    """Tap the portrait to enter focus mode, and wait for the overlay to arrive.

    Entered before the conversation goes live, on purpose: a listening portrait
    pulses, and a forever-animating element is never "stable" for a click, so the
    tap is made while the companion is still at rest and presence is driven after.
    """
    _allow_synthetic_microphone(app)
    app.page.locator(_OPENER).click()
    expect(app.page.locator(_OVERLAY)).to_be_visible()


def _t(app: AppHarness, expr: str) -> str:
    """Read a shipped label off the page's own i18n, so a test tracks the copy."""
    return app.page.evaluate(f"() => {expr}")


def test_tapping_the_portrait_opens_the_immersive_view(app: AppHarness) -> None:
    """The portrait is the door: tapping it enlarges the companion and foregrounds it.

    The base view stays put behind — this is an overlay, not a reflow — so
    entering it should reveal the enlarged portrait, the presence line, and the
    hint that tells a person they can just speak. Photographed live, as it is met.
    """
    _open_focus(app)
    _live(app)

    expect(app.page.locator("#focus-avatar")).to_be_visible()
    expect(app.page.locator("#focus-hint")).to_be_visible()
    expect(app.page.locator(_FOCUS_PRESENCE)).not_to_be_empty()
    app.screenshot("focus-mode")


def test_focus_mode_mirrors_the_live_presence(app: AppHarness) -> None:
    """Open, the immersive view is no snapshot: it tracks presence as it changes.

    Whatever the companion is doing, the enlarged portrait says the same as the
    header pill — the word and the pulse both. Driven through listening, speaking
    and thinking, the overlay follows each, and pulses only while there is sound
    to pulse for.
    """
    _open_focus(app)
    _live(app)
    frame = app.page.locator(_FOCUS_FRAME)

    for presence, pulses in (
        ("listening", True),
        ("speaking", True),
        ("thinking", False),
    ):
        app.page.evaluate("(p) => window.Companion.setServerPresence(p)", presence)
        expect(frame).to_have_attribute("data-presence", presence)
        label = _t(app, f"window.I18n.t('{_PRESENCE_KEYS[presence]}')")
        expect(app.page.locator(_FOCUS_PRESENCE)).to_have_text(label)
        if pulses:
            expect(frame).to_have_class(re.compile(r"\bis-pulsing\b"))
        else:
            expect(frame).not_to_have_class(re.compile(r"\bis-pulsing\b"))


def test_the_exit_button_leaves_focus_mode(app: AppHarness) -> None:
    """The way out closes the overlay and releases the scroll lock behind it."""
    _open_focus(app)

    app.page.locator(_EXIT).click()
    expect(app.page.locator(_OVERLAY)).to_be_hidden()
    expect(app.page.locator(_OVERLAY)).to_have_attribute("aria-hidden", "true")
    classes = app.page.get_attribute("html", "class") or ""
    assert "focus-active" not in classes, "the scroll lock outlived the overlay"


def test_escape_leaves_focus_mode(app: AppHarness) -> None:
    """A modal overlay answers Escape: the key closes it as the exit button does."""
    _open_focus(app)

    app.page.keyboard.press("Escape")
    expect(app.page.locator(_OVERLAY)).to_be_hidden()


def test_focus_mode_moves_the_keyboard_to_the_exit_and_back(app: AppHarness) -> None:
    """Opening moves focus to the way out; closing returns it to the portrait.

    An overlay that hands the keyboard nowhere strands a user behind it. Entering
    focuses the exit so the next key acts on the overlay, not the page beneath;
    leaving restores the portrait that opened it, so the next Tab is where it was.
    """
    app.hang("/api/offer")
    _open_focus(app)
    assert app.page.evaluate("() => document.activeElement.id") == "focus-exit"

    app.page.locator(_EXIT).click()
    expect(app.page.locator(_OVERLAY)).to_be_hidden()
    assert app.page.evaluate("() => document.activeElement.id") == "avatar-frame"


_SHOWN = """selector => {
  const element = document.querySelector(selector), box = element.getBoundingClientRect();
  const points = [[.5, .5], [.02, .5], [.98, .5]].map(([x, y]) =>
    document.elementFromPoint(box.left + box.width * x, box.top + box.height * y));
  return box.width > 0 && box.left >= 0 && box.top >= 0 && box.right <= innerWidth
    && box.bottom <= innerHeight && points.every(hit => hit && element.contains(hit));
}"""

_OVERLAPS = """([first, second]) => {
  const a = document.querySelector(first).getBoundingClientRect();
  const b = document.querySelector(second).getBoundingClientRect();
  return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
}"""


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize(
    "size",
    [(320, 568), (390, 844), (414, 896), (1366, 633)],
    ids=["small-phone", "phone", "large-phone", "laptop"],
)
def test_focus_mode_renders_cleanly_in_dark_and_light_themes(
    app: AppHarness, theme: str, size: tuple[int, int],
) -> None:
    """In both dark and light themes from 320 px phones to laptop, the overlay fits without overlap."""
    page = app.page
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.evaluate("mode => { Appearance.mode = mode; }", theme)
    if theme == "light":
        expect(page.locator("html")).to_have_attribute("data-theme", "light")
    else:
        assert not page.locator("html[data-theme]").count()

    _open_focus(app)
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _live(app)

    for selector in (_EXIT, _FOCUS_FRAME, _FOCUS_PRESENCE, "#focus-hint"):
        assert page.evaluate(_SHOWN, selector), (theme, size, selector)
    assert not page.evaluate(_OVERLAPS, [_EXIT, _FOCUS_FRAME]), (theme, size)
    assert not page.evaluate(_OVERLAPS, [_FOCUS_FRAME, _FOCUS_PRESENCE]), (theme, size)
    assert not page.evaluate(_OVERLAPS, [_FOCUS_PRESENCE, "#focus-hint"]), (theme, size)
    assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth"), (theme, size)

    page.locator(_EXIT).click()
    expect(page.locator(_OVERLAY)).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("size", [(320, 568), (414, 896)], ids=["small-phone", "large-phone"])
def test_focus_mode_mic_error_layout_fits_on_phones(
    app: AppHarness, theme: str, size: tuple[int, int],
) -> None:
    """Microphone refusal inside focus mode fits on 320–414 px phones with no overlap across themes."""
    page = app.page
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.evaluate("mode => { Appearance.mode = mode; }", theme)
    app.refuse_microphone("NotAllowedError")

    _open_focus(app)
    _live(app)

    expect(page.locator("#microphone-notice")).to_have_attribute("data-cause", "microphone_denied")
    expect(page.locator("#focus-hint")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    for selector in (_EXIT, _FOCUS_FRAME, _FOCUS_PRESENCE, "#microphone-notice", "#microphone-retry"):
        assert page.evaluate(_SHOWN, selector), (theme, size, selector)
    assert not page.evaluate(_OVERLAPS, [_EXIT, _FOCUS_FRAME]), (theme, size)
    assert not page.evaluate(_OVERLAPS, [_FOCUS_FRAME, "#microphone-notice"]), (theme, size)
    assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth"), (theme, size)

    page.locator(_EXIT).click()
    expect(page.locator(_OVERLAY)).to_be_hidden()
