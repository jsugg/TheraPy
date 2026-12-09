"""Focus mode is the immersive, voice-first view: tap the portrait and the
companion fills the screen, its presence foregrounded, everything else out of
the way. Voice and barge-in behave exactly as in the base view — it only
enlarges the companion — so it is a separate overlay laid over the untouched
base layout, not a reflow of it.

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


def _live(app: AppHarness) -> None:
    """Take the client to a live conversation, where presence is inferred, not offline."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _open_focus(app: AppHarness) -> None:
    """Tap the portrait to enter focus mode, and wait for the overlay to arrive.

    Entered before the conversation goes live, on purpose: a listening portrait
    pulses, and a forever-animating element is never "stable" for a click, so the
    tap is made while the companion is still at rest and presence is driven after.
    """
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
    _open_focus(app)
    assert app.page.evaluate("() => document.activeElement.id") == "focus-exit"

    app.page.locator(_EXIT).click()
    expect(app.page.locator(_OVERLAY)).to_be_hidden()
    assert app.page.evaluate("() => document.activeElement.id") == "avatar-frame"
