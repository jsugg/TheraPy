"""The app recorded without saying so, and in hands-free it said nothing at all.

Haptics fired when a pointer was recognised, which answered "did I press it" — a
question nobody asked. The question is "is it hearing me now," and in hands-free,
where there is no press to feel, it went completely unanswered: the mic opened
and closed turns in silence.

A recording cue has to be tied to the turn, not the gesture, and it has to reach
someone who cannot feel a vibration and someone who cannot hear a tone. So every
cue carries a visual channel that is never optional, an audio channel that is off
until asked for because unexpected sound in a therapy app is intrusive, and a
haptic channel that is also off until asked for, best-effort, and, being motion,
stands down when motion is declined.

These pin that contract now that it exists.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.capture_clock_diagnostics import capture_clock_observation
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    open_ramp_microphone,
    play,
    speak_in_band,
)

pytestmark = pytest.mark.dom

CUE = "#recording-cue"


def _capturing(app: AppHarness) -> None:
    """Put the turn machine where a recording actually is, without a gesture.

    v62 shows the cue at the turn's first sound, not at capture, so this also delivers the
    first-sound signal the ledger would."""
    app.page.evaluate("() => window.Turn.capture()")
    app.page.wait_for_function("() => window.Turn.state === 'capturing'")
    app.page.evaluate("() => window.Cues.soundArrived()")


def _finish(app: AppHarness) -> None:
    """End the capture the way a released turn does, not the way a cancel does."""
    app.page.evaluate("() => window.Turn.endCapture()")


def _channels(app: AppHarness) -> dict[str, bool]:
    """What the last cue actually did, reported by the code that did it."""
    return app.page.evaluate("() => window.Cues.lastChannels")


def _spy_vibration(app: AppHarness) -> None:
    """Opt into haptics and record every vibration, so a suppressed one is a measurable absence."""
    app.page.evaluate(
        """() => {
            window.Cues.haptic = true;
            window.__vibes = [];
            navigator.vibrate = (pattern) => { window.__vibes.push(pattern); return true; };
        }""",
    )


def test_a_recording_cue_appears_when_a_turn_starts_and_clears_when_it_ends(
    app: AppHarness,
) -> None:
    """A pin: a recording cue appears while a turn is capturing.

    The whole finding in one line — the app captured audio and the surface it
    captured from looked identical whether it was listening or not.
    """
    assert not app.page.locator(CUE).is_visible(), "idle already shows a recording cue"

    _capturing(app)
    assert app.page.locator(CUE).is_visible(), "a turn started and nothing showed it"
    # The symptom the owner sees, not just the class: the dock now says it is
    # listening. Captured at the real viewport so the cue is where a thumb looks.
    app.screenshot("recording-cue-live")

    _finish(app)
    assert not app.page.locator(CUE).is_visible(), (
        "the turn ended and the recording cue stayed on"
    )


@pytest.mark.realtime_audio
def test_a_hands_free_turn_signals_its_start_and_end(app: AppHarness) -> None:
    """A pin: a hands-free turn signals its start and its end.

    This is the mode with no gesture to feel, so it is the one that most needs a
    cue, and it was the one that had none. Voice heard is a turn starting; silence
    held past the endpoint is it ending — both have to reach the surface.
    """
    open_ramp_microphone(app)
    go_live(app)
    with capture_clock_observation(
        app, "test_a_hands_free_turn_signals_its_start_and_end"
    ):
        app.page.click("#hands-free")
        app.page.wait_for_function(
            "() => document.getElementById('hands-free').getAttribute('aria-pressed') === 'true'",
        )

        # The source becomes quiet when the ramp ends. Both the onset and the
        # following silence traverse the worker's native detector.
        speak_in_band(app)
        play(app, 8000, 6000)
        app.page.wait_for_function(
            "() => window.Turn.state === 'capturing'", timeout=4000
        )
        assert app.page.locator(CUE).is_visible(), (
            "a hands-free turn started in silence"
        )

        app.page.wait_for_function(
            "() => window.Turn.state !== 'capturing'", timeout=4000
        )
        assert not app.page.locator(CUE).is_visible(), (
            "the hands-free turn ended and the cue stayed on"
        )


def test_every_recording_cue_has_a_visual_channel(app: AppHarness) -> None:
    """A pin: every recording cue has a visual channel.

    The structural guarantee: no cue is audio- or haptic-only. Someone who cannot
    hear the tone and whose phone cannot buzz still has to know it is recording.
    """
    _spy_vibration(app)
    _capturing(app)

    assert _channels(app)["visual"] is True, "a cue fired with no visual channel"
    assert app.page.locator(CUE).is_visible(), "the visual channel produced nothing"
    assert _channels(app)["audio"] is False, "audio is on by default in a therapy app"


def test_cues_respect_prefers_reduced_motion(app: AppHarness) -> None:
    """A pin: reduced motion stands the animation and haptic down, not the cue.

    Reduced motion stands the animation down and, since a vibration is motion,
    the haptic with it — but the cue is still shown, because taking motion away
    must never take the whole cue away.
    """
    app.page.emulate_media(reduced_motion="reduce")
    _spy_vibration(app)
    _capturing(app)

    assert app.page.locator(CUE).is_visible(), "reduced motion removed the cue entirely"
    animation = app.page.evaluate(
        "() => getComputedStyle(document.querySelector('#recording-cue .rec-dot')).animationName",
    )
    assert animation == "none", (
        f"the cue still animates under reduced motion: {animation}"
    )
    assert _channels(app)["haptic"] is False, "the cue vibrated under reduced motion"
    assert app.page.evaluate("() => window.__vibes.length") == 0, (
        "a vibration fired anyway"
    )


def test_without_reduced_motion_a_cue_animates_and_can_vibrate(app: AppHarness) -> None:
    """The inverse: with motion allowed, both channels are actually present.

    A cue that stood its animation and haptic down unconditionally would pass the
    reduced-motion test while doing nothing for anyone — this is what would fail
    if the suppression over-corrected.
    """
    _spy_vibration(app)
    _capturing(app)

    animation = app.page.evaluate(
        "() => getComputedStyle(document.querySelector('#recording-cue .rec-dot')).animationName",
    )
    assert animation != "none", "the cue never animates, even with motion allowed"
    assert _channels(app)["haptic"] is True, "the haptic channel never fires"
    assert app.page.evaluate("() => window.__vibes.length") > 0, (
        "no vibration was attempted"
    )


def test_a_cue_does_not_vibrate_until_haptics_are_asked_for(app: AppHarness) -> None:
    """A pin: with haptics left at their default, a turn's cues never touch the vibration API."""
    app.page.evaluate(
        """() => {
            window.__vibes = [];
            navigator.vibrate = (pattern) => { window.__vibes.push(pattern); return true; };
        }""",
    )
    _capturing(app)
    _finish(app)
    assert _channels(app)["haptic"] is False, "a cue buzzed with haptics off"
    assert app.page.evaluate("() => window.__vibes") == [], (
        "a cue vibrated with haptics off"
    )


def test_the_audio_cue_stays_off_until_it_is_asked_for(app: AppHarness) -> None:
    """A pin: the audio cue stays off until it is asked for, and remembers.

    Unexpected sound is intrusive here, so silence is the default; but a toggle
    that does not persist is one the owner sets every session, which is its own
    small cruelty.
    """
    assert app.page.evaluate("() => window.Cues.sound") is False, "audio defaulted on"

    _capturing(app)
    assert _channels(app)["audio"] is False, "audio played while switched off"
    _finish(app)

    app.page.evaluate("() => { window.Cues.sound = true; }")
    _capturing(app)
    assert _channels(app)["audio"] is True, (
        "audio stayed silent after being switched on"
    )

    app.reopen()
    assert app.page.evaluate("() => window.Cues.sound") is True, (
        "the audio preference did not survive a reload"
    )


def test_a_cancelled_turn_clears_the_recording_cue(app: AppHarness) -> None:
    """A pin: a turn cancelled out of capturing clears the recording dot.

    Releasing a hold does not always land as a clean stop. A pointer cancel, a
    lost capture, the slide-up-to-cancel gesture, the tab hidden mid-hold — every
    one of them ends the turn by *cancelling* it, which is `capturing -> idle`,
    not `capturing -> captured`. The dot means "recording now", so each of those
    has to take it down; before the fix only the exit that became a turn did, and
    the owner was left looking at a dot that said it was still listening when it
    was not.
    """
    _capturing(app)
    assert app.page.locator(CUE).is_visible(), (
        "capturing did not raise the recording cue"
    )

    # A cancel — the same transition every abandoned gesture resolves to.
    app.page.evaluate("() => window.Turn.reset()")
    app.page.wait_for_function("() => window.Turn.state === 'idle'")
    assert not app.page.locator(CUE).is_visible(), (
        "the turn was cancelled and the recording dot stayed on"
    )


def test_a_cancelled_turn_makes_no_stop_sound_or_buzz(app: AppHarness) -> None:
    """The inverse: clearing the dot on a cancel must not also punctuate it.

    A completed turn earns a closing tone and a closing buzz; a cancel earns
    neither, because nothing was said. A fix that cleared the dot by announcing
    "stop" would sound the end of a turn that never happened — so with sound on,
    a cancel still has to be silent and still.
    """
    app.page.evaluate("() => { window.Cues.sound = true; }")
    _spy_vibration(app)
    _capturing(app)
    # Forget the opening buzz; only what the cancel does is under test here.
    app.page.evaluate("() => { window.__vibes = []; }")

    app.page.evaluate("() => window.Turn.reset()")
    app.page.wait_for_function("() => window.Turn.state === 'idle'")

    assert not app.page.locator(CUE).is_visible(), "the dot survived the cancel"
    channels = _channels(app)
    assert channels["audio"] is False, "a cancel sounded the stop tone"
    assert channels["haptic"] is False, "a cancel buzzed the stop haptic"
    assert app.page.evaluate("() => window.__vibes.length") == 0, "a cancel vibrated"


def test_the_first_gesture_primes_haptics_so_the_first_hold_can_buzz(
    app: AppHarness,
) -> None:
    """A pin: the first gesture primes haptics so the first hold can buzz.

    Chrome for Android ignores navigator.vibrate() until the page has been
    activated by a completed gesture, and the turn cue fires from a 200ms hold
    timer that no longer counts as one — so the opening buzz of the very first
    turn is silently dropped, and the owner only feels the second. The fix
    exercises the API with a no-op zero pattern on the first activation, which
    unlocks it before any turn asks for a real buzz.

    Headless Chromium does not enforce the activation gate, so this pins the
    mechanism the fix depends on rather than the dropped buzz itself: the first
    gesture primes vibration, and it does so once — not on every touch.
    """
    _spy_vibration(app)
    # Nothing has exercised the vibration API yet: this is the locked state in
    # which the browser would drop the first real buzz.
    assert app.page.evaluate("() => window.__vibes.length") == 0, (
        "vibration was exercised before any gesture"
    )

    # The first completed gesture primes it with a zero pattern — imperceptible,
    # and enough to unlock the buzz the first turn will ask for.
    app.page.evaluate("() => window.dispatchEvent(new Event('keydown'))")
    primed = app.page.evaluate("() => window.__vibes.filter((p) => p === 0)")
    assert primed, "the first gesture did not prime the vibration API"

    # Once, not on every touch: a later gesture of the same kind must not re-prime.
    before = app.page.evaluate("() => window.__vibes.filter((p) => p === 0).length")
    app.page.evaluate("() => window.dispatchEvent(new Event('keydown'))")
    after = app.page.evaluate("() => window.__vibes.filter((p) => p === 0).length")
    assert after == before, "priming repeated on a later gesture instead of firing once"


def test_arming_hands_free_is_not_a_recording_cue(app: AppHarness) -> None:
    """The inverse: turning hands-free on is not the same as a turn starting.

    A cue that fired on the toggle rather than on heard voice would light up the
    moment the mode is armed and stay lit through every silence — crying wolf
    until the owner stops believing it.
    """
    app.page.click("#hands-free")
    app.page.wait_for_function(
        "() => document.getElementById('hands-free').getAttribute('aria-pressed') === 'true'",
    )

    assert app.page.evaluate("() => window.Turn.state") == "idle", (
        "arming hands-free started a turn on its own"
    )
    assert not app.page.locator(CUE).is_visible(), (
        "the cue fired on arming, not on voice"
    )


def _spy_audio_tones(app: AppHarness) -> None:
    """Count every oscillator tone created by Cues.tone()."""
    app.page.evaluate(
        """() => {
            window.__tones = [];
            const Ctx = window.AudioContext || window.webkitAudioContext;
            if (!Ctx || Ctx.prototype.__therapyToneSpied) return;
            const orig = Ctx.prototype.createOscillator;
            Ctx.prototype.createOscillator = function (...args) {
                const osc = orig.apply(this, args);
                window.__tones.push(osc);
                return osc;
            };
            Ctx.prototype.__therapyToneSpied = true;
        }""",
    )


def test_recording_sound_is_disabled_during_hands_free_and_works_outside_it(
    app: AppHarness,
) -> None:
    """Hands-free silences start/stop recording tones without mutating the preference."""
    _spy_audio_tones(app)
    _spy_vibration(app)
    app.page.evaluate("() => { window.Cues.sound = true; }")
    assert app.page.evaluate("() => window.localStorage.getItem('cueSound')") == "on"

    # Enter hands-free mode.
    app.page.click("#hands-free")
    app.page.wait_for_function(
        "() => document.getElementById('hands-free').getAttribute('aria-pressed') === 'true'",
    )

    # Start and end a turn during hands-free: zero tones, preference untouched, haptics preserved.
    _capturing(app)
    start_channels = _channels(app)
    assert start_channels["audio"] is False, "hands-free played start recording sound"
    assert start_channels["haptic"] is True, "hands-free unexpectedly muted haptics"
    assert app.page.evaluate("() => window.__tones.length") == 0

    _finish(app)
    stop_channels = _channels(app)
    assert stop_channels["audio"] is False, "hands-free played stop recording sound"
    assert app.page.evaluate("() => window.__tones.length") == 0
    assert app.page.evaluate("() => window.Cues.sound") is True
    assert app.page.evaluate("() => window.localStorage.getItem('cueSound')") == "on"

    # A turn started in hands-free that finishes as hands-free turns off stays silent too.
    _capturing(app)
    assert app.page.evaluate("() => window.__tones.length") == 0
    app.page.evaluate(
        """() => {
            document.getElementById('hands-free').setAttribute('aria-pressed', 'false');
            document.getElementById('focus-mode').hidden = true;
        }"""
    )
    _finish(app)
    assert _channels(app)["audio"] is False, (
        "completing a hands-free turn after hands-free turned off played a stop tone"
    )
    assert app.page.evaluate("() => window.__tones.length") == 0

    # Restore DOM attributes and exit hands-free via the real #focus-exit button.
    app.page.evaluate(
        """() => {
            window.Turn.reset();
            document.getElementById('hands-free').setAttribute('aria-pressed', 'true');
            document.getElementById('focus-mode').hidden = false;
        }"""
    )
    app.page.click("#focus-exit")
    app.page.wait_for_function(
        "() => document.getElementById('hands-free').getAttribute('aria-pressed') === 'false'",
    )

    # Back in normal mode: start and stop tones play as usual.
    app.page.evaluate("() => window.Turn.reset()")
    _capturing(app)
    assert _channels(app)["audio"] is True, "normal turn stayed silent after hands-free"
    assert app.page.evaluate("() => window.__tones.length") == 1

    _finish(app)
    assert _channels(app)["audio"] is True, "normal stop tone stayed silent after hands-free"
    assert app.page.evaluate("() => window.__tones.length") == 2
    assert app.page.evaluate("() => window.Cues.sound") is True
