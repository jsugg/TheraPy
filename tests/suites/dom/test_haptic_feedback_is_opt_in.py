"""Haptic feedback on the mic is the owner's choice, and when chosen it is felt.

The only buzz a hold used to get fired when the turn's first sound arrived, long
after the press and outside its gesture, so Chrome for Android often dropped it,
and at 12 ms a Galaxy A15 barely registered the ones it kept. It was also always
on, which nobody asked for.

Now haptics stay off until switched on in the menu beside "Recording sound".
Switched on, the press buzzes inside the pointerdown that made it, and the
release that ends a recording buzzes inside its pointerup. Reduced motion still
wins over the opt-in.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import go_live, open_ramp_microphone

pytestmark = pytest.mark.dom

_SPY = """() => {
    window.__vibes = [];
    navigator.vibrate = (pattern) => { window.__vibes.push(pattern); return true; };
}"""

# Dispatch on #mic and report the vibrations made before dispatchEvent returned:
# a buzz counted here fired inside the gesture's own event.
_POINTER = """([type, clientY]) => {
    const before = window.__vibes.length;
    document.getElementById("mic").dispatchEvent(new PointerEvent(type, {
        pointerId: 1, isPrimary: true, button: 0, buttons: type === "pointerup" ? 0 : 1,
        clientY, bubbles: true, cancelable: true,
    }));
    return window.__vibes.slice(before);
}"""


def _live(app: AppHarness, kind: str = "mstp") -> None:
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.page.evaluate(_SPY)


def _pointer(app: AppHarness, kind: str, client_y: int = 200) -> list[object]:
    return app.page.evaluate(_POINTER, [kind, client_y])


def _hold_and_release(app: AppHarness) -> tuple[list[object], list[object]]:
    pressed = _pointer(app, "pointerdown")
    app.page.wait_for_function(
        "() => document.getElementById('mic').getAttribute('aria-pressed') === 'true'",
        timeout=4000,
    )
    released = _pointer(app, "pointerup")
    return pressed, released


def _felt(vibes: list[object]) -> list[object]:
    """Drop zero patterns: they cancel a vibration rather than make one."""
    return [pattern for pattern in vibes if pattern != 0]


def _turn_haptic_on_from_the_menu(app: AppHarness) -> list[object]:
    app.page.locator("#more").click()
    sheet = app.page.locator(".sheet.show")
    sheet.get_by_role("button", name="Haptic feedback").click()
    expect(
        sheet.get_by_text("A brief vibration when you press and release to talk.")
    ).to_be_visible()
    before = app.page.evaluate("() => window.__vibes.length")
    expect(
        sheet.get_by_role("menuitemradio", name="Off", exact=True)
    ).to_have_attribute("aria-checked", "true")
    sheet.get_by_role("menuitemradio", name="On", exact=True).click()
    # Picking a sub-sheet option returns to the parent More sheet with the updated value.
    expect(sheet.locator("button.opt[data-id='haptic'] .ov")).to_have_text("On")
    app.page.keyboard.press("Escape")
    expect(app.page.locator(".sheet.show")).to_have_count(0)
    return app.page.evaluate("(n) => window.__vibes.slice(n)", before)


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_haptics_are_off_by_default_and_a_hold_does_not_vibrate(
    app: AppHarness, kind: str
) -> None:
    _live(app, kind)
    assert app.page.evaluate("() => window.Cues.haptic") is False, (
        "haptics defaulted on"
    )
    assert app.page.evaluate("() => localStorage.getItem('cueHaptic')") is None

    pressed, released = _hold_and_release(app)
    assert pressed == [], "a press vibrated with haptics off"
    assert released == [], "a release vibrated with haptics off"

    _pointer(app, "pointerdown")
    _pointer(app, "pointermove", 100)
    _pointer(app, "pointerup", 100)
    assert app.page.evaluate("() => window.__vibes") == [], (
        "the vibration API was called with haptics off"
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_turning_haptics_on_in_the_menu_buzzes_the_press_and_the_release(
    app: AppHarness, kind: str
) -> None:
    _live(app, kind)
    preview = _turn_haptic_on_from_the_menu(app)
    assert _felt(preview), "switching haptics on gave no preview buzz"
    assert app.page.evaluate("() => localStorage.getItem('cueHaptic')") == "on"
    assert app.page.evaluate("() => window.Cues.haptic") is True

    app.page.evaluate("() => { window.__vibes = []; }")
    pressed, released = _hold_and_release(app)
    assert _felt(pressed), "the press did not buzz inside its pointerdown"
    assert _felt(released), "the release did not buzz inside its pointerup"
    assert _felt(app.page.evaluate("() => window.__vibes")) == _felt(pressed) + _felt(
        released
    ), "a pressed turn buzzed more than once at each end"

    app.reopen()
    assert app.page.evaluate("() => window.Cues.haptic") is True, (
        "the haptic preference did not survive a reload"
    )


def test_haptics_switched_off_again_stop_vibrating(app: AppHarness) -> None:
    _live(app)
    app.page.evaluate(
        "() => { window.Cues.haptic = true; window.Cues.haptic = false; }"
    )
    assert app.page.evaluate("() => localStorage.getItem('cueHaptic')") == "off"
    assert app.page.evaluate("() => window.Cues.buzzPress()") is False
    pressed, released = _hold_and_release(app)
    assert pressed == []
    assert released == []


def test_reduced_motion_suppresses_haptics_even_when_opted_in(app: AppHarness) -> None:
    app.page.emulate_media(reduced_motion="reduce")
    _live(app)
    _turn_haptic_on_from_the_menu(app)
    assert app.page.evaluate("() => window.Cues.haptic") is True

    pressed, released = _hold_and_release(app)
    _pointer(app, "pointerdown")
    _pointer(app, "pointermove", 100)
    _pointer(app, "pointerup", 100)
    assert pressed == []
    assert released == []
    assert _felt(app.page.evaluate("() => window.__vibes")) == [], (
        "a vibration fired under reduced motion"
    )


def _gestureless_turn_vibes(app: AppHarness) -> list[object]:
    """Open a turn the way hands-free does, with no press, and report its buzzes."""
    before = app.page.evaluate("() => window.__vibes.length")
    app.page.evaluate("() => window.Turn.capture()")
    app.page.wait_for_function("() => window.Turn.state === 'capturing'")
    app.page.evaluate("() => window.Cues.soundArrived()")
    return _felt(app.page.evaluate("(n) => window.__vibes.slice(n)", before))


def test_the_menu_preview_buzz_does_not_silence_the_next_hands_free_turn(
    app: AppHarness,
) -> None:
    _live(app)
    _turn_haptic_on_from_the_menu(app)
    assert _gestureless_turn_vibes(app), (
        "the preview buzz was taken for a press and silenced the next hands-free turn"
    )


@pytest.mark.parametrize("ending", ["slide-up", "pointercancel", "lostpointercapture"])
def test_a_press_cancelled_before_recording_does_not_silence_the_next_hands_free_turn(
    app: AppHarness, ending: str
) -> None:
    _live(app)
    app.page.evaluate("() => { window.Cues.haptic = true; }")
    assert _felt(_pointer(app, "pointerdown")), "the press did not buzz"
    if ending == "slide-up":
        _pointer(app, "pointermove", 100)
        _pointer(app, "pointerup", 100)
    else:
        _pointer(app, ending)
    assert app.page.evaluate("() => window.Turn.state") != "capturing"
    assert _gestureless_turn_vibes(app), (
        f"a press ended by {ending} before recording silenced the next hands-free turn"
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_quick_tap_does_not_buzz_release_or_silence_the_next_hands_free_turn(
    app: AppHarness, kind: str
) -> None:
    _live(app, kind)
    app.page.evaluate("() => { window.Cues.haptic = true; }")
    pressed = _pointer(app, "pointerdown")
    released = _pointer(app, "pointerup")
    assert _felt(pressed), "the press did not buzz on pointerdown"
    assert _felt(released) == [], "a quick tap cancelled before hold buzzed on pointerup"
    expect(app.page.locator("#mic")).to_have_attribute("aria-pressed", "false")
    assert _gestureless_turn_vibes(app), (
        "a quick tap cancelled before recording silenced the next hands-free turn"
    )
