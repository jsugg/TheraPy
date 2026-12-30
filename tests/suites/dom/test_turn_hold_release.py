"""A held turn is delivered whole, and every way it can end closes it cleanly.

A held press is one message the client captures in full and sends over the
ordered data channel as an ``audio_turn`` — ``begin``, the audio in ``chunk``s,
then ``end`` — precisely because the live media path drops whatever is spoken
before the peer connects. So the thing to pin is no longer a ``turn_hold``
release message (the server now suppresses and restores endpointing internally,
within the single ``end`` it acts on): it is that a normal hold delivers a
complete ``begin``…``end`` turn, and that every abrupt way a hold can die —
a cancelled pointer, a blurred window, a backgrounded tab — closes the turn
instead of stranding a half-open capture or a server waiting on an ``end`` that
never comes.

Teardown is a cancel by design: an interrupted hold was never finished with a
deliberate lift, so it delivers no audio and is simply re-recorded. The one
authority for that is the gesture layer, so there is exactly one outcome no
matter how many teardown signals a single interruption fires at once.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.test_capture_v62_a_composer_draft import DRAFTS_CUT, KEPT_SPY
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = pytest.mark.dom


def _closed_without_audio(app: AppHarness) -> list[str]:
    """The wire of a turn kept, not sent: v62 ends every `begin` with an empty `end`."""
    ends = [m for m in app.sent_on_every_peer() if m.get("type") == "audio_turn" and m.get("phase") == "end"]
    assert all("pcm" not in m for m in ends), ends
    return ["begin", "end"]


def _phases(app: AppHarness) -> list[str]:
    """Every audio_turn phase the client has put on the wire, in order.

    Across every peer, not the current one. A hold can end by backgrounding the
    page, which closes the peer and reconnects on the way back, and a per-peer
    reading would then race a reconnect the test itself caused — see
    `AppHarness.sent_on_every_peer`.
    """
    return [
        str(message["phase"])
        for message in app.sent_on_every_peer()
        if message.get("type") == "audio_turn"
    ]


def _holds(app: AppHarness) -> list[bool]:
    """Any turn_hold messages — the buffered path sends none; the fallback does."""
    return [
        bool(message["active"])
        for message in app.sent_on_every_peer()
        if message.get("type") == "turn_hold"
    ]


def _live(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    observe_native_capture(app)


def _press(app: AppHarness) -> None:
    """Press and hold the halo, the way the gesture layer sees a real finger."""
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1,
                clientY: 200, bubbles: true,
            }),
        )""",
    )


def _lift(app: AppHarness) -> None:
    """Let go, the ordinary way a hold ends."""
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerup", {
                pointerId: 1, isPrimary: true, button: 0, bubbles: true,
            }),
        )""",
    )


def _wait_for_phase(app: AppHarness, phase: str) -> None:
    """Block until an audio_turn of this phase has reached the channel."""
    app.page.wait_for_function(
        """(want) => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === want)""",
        arg=phase,
    )


def test_a_held_turn_is_delivered_as_one_audio_turn(app: AppHarness) -> None:
    """The ordinary path: hold, speak, lift — one begin…end turn on the wire.

    Pinned first so the teardown cases have a baseline. Nothing here is a
    turn_hold message: the buffered path replaced it, and a regression to the old
    live-and-suppress behaviour would show up as one reappearing.
    """
    _live(app)

    _press(app)
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app)
    _lift(app)
    _wait_for_phase(app, "end")

    phases = _phases(app)
    assert phases[0] == "begin", "the turn never opened"
    assert phases[-1] == "end", "the turn never closed"
    assert phases.count("begin") == 1, "the turn opened more than once"
    assert phases.count("end") == 1, "the turn closed more than once"
    assert _holds(app) == [], "the buffered path must not send turn_hold messages"


def test_the_system_taking_the_pointer_away_closes_a_held_turn_as_a_cancel(
    app: AppHarness,
) -> None:
    """A pointer the system takes back is the one abrupt end that IS a cancel.

    It is the gesture layer losing the finger, which is indistinguishable from
    the finger leaving on purpose, so the turn ends and — never having been
    finished deliberately — ships no audio. The end still reaches the wire, so
    the server is not left waiting on one that never comes.

    Observation window, both assertions: the pointercancel dispatch through the
    arrival of the closing frame the wait above blocks on.
    """
    _live(app)
    _press(app)
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app)

    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointercancel", { pointerId: 1, bubbles: true }),
        )""",
    )

    _wait_for_phase(app, "end")
    assert _phases(app) == ["begin", "end"], "the interrupted turn was not dropped"
    assert _holds(app) == [], "teardown must not fall back to turn_hold"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_losing_focus_does_not_end_a_held_turn(app: AppHarness, kind: str) -> None:
    """A blur is not a page-context end, and it is not the finger letting go.

    It fires for a notification shade, a URL-bar tap, another window taking
    focus — none of which is the owner finishing a sentence. Ending capture here
    is the mic switching itself off mid-sentence, which is the whole of the
    field defect this AC exists for.

    The proof is the release, not the absence: the hold is blurred, kept, and
    then let go normally, and the turn it delivers carries its audio. A turn the
    blur had quietly killed could not do that.

    Observation window: the blur dispatch through the deliberate release and the
    arrival of that turn's closing frame.
    """
    use_capture_kind(app, kind)
    _live(app)
    _press(app)
    _wait_for_phase(app, "begin")
    turn_id, before_blur = wait_for_capture_progress(app, nonzero=True)

    app.page.evaluate("() => window.dispatchEvent(new Event('blur'))")
    wait_for_capture_progress(
        app,
        turn_id=turn_id,
        more_than=before_blur,
    )

    assert "end" not in _phases(app), "a focus-only blur closed the held turn"

    _lift(app)
    _wait_for_phase(app, "end")
    phases = _phases(app)
    assert phases.count("begin") == 1, "the blur reopened the turn"
    assert phases.count("end") == 1, "the turn closed more than once"
    assert "chunk" in phases, "the blurred hold delivered no audio, so it was cut"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_backgrounding_a_held_turn_does_not_send_it(
    app: AppHarness,
    kind: str,
) -> None:
    """Backgrounding ends the turn without finishing it, so it is not sent.

    A page context that ends under a held gesture is not a release: committing
    the partial answers a sentence that was never finished. The ledger cuts it
    as an unreleased draft, which the page lets go: nothing more reaches the
    wire and nothing is posted.

    Observation window: the hidden dispatch through the return to visible and
    the draft leaving the store, which the waits below block on.
    """
    use_capture_kind(app, kind)
    _live(app)
    app.page.evaluate(KEPT_SPY)
    _press(app)
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app)

    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {
                configurable: true, value: true,
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }""",
    )
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {
                configurable: true, value: false,
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }""",
    )

    app.page.wait_for_function(f"() => ({DRAFTS_CUT})().length > 0")
    drafts = app.page.evaluate(DRAFTS_CUT)
    assert [d["disposition"] for d in drafts] == ["unsent-partial"], drafts
    assert len(drafts[0]["pcm"]) > 0, "the cut held none of what was said"
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0")
    app.page.wait_for_timeout(500)
    assert app.page.evaluate("() => window.__voicePosts") == [], "the backgrounded partial was posted"
    assert _phases(app) == _closed_without_audio(app), "the backgrounded partial was put on the wire"
    assert _holds(app) == [], "teardown must not fall back to turn_hold"


def test_a_cancelled_gesture_delivers_no_audio(app: AppHarness) -> None:
    """Sliding off the halo mid-hold discards the turn, however long it ran.

    The upward swipe is the deliberate cancel, and it has to beat the capture:
    audio was recorded for a third of a second before the slide, and none of it
    may leave the device.
    """
    _live(app)
    _press(app)
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app)

    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointermove", {
                pointerId: 1, clientY: 0, bubbles: true,
            }),
        )""",
    )
    _lift(app)

    _wait_for_phase(app, "end")
    assert _phases(app) == ["begin", "end"], "a cancelled hold sent its audio"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_one_interruption_closes_a_held_turn_exactly_once(
    app: AppHarness, kind: str
) -> None:
    """Teardown signals overlap, and an ordered channel is no place to shout.

    Backgrounding a tab blurs the window, tears the page context down, and can
    cancel the pointer in the same instant. Each of the three means something
    different — nothing, a context that ended, a gesture abandoned — and the
    strongest of them decides: the page went away under a hold nobody finished,
    so the recording is not sent and the wire carries no more of it. What must not
    happen is the turn being closed twice, or any of the three shipping audio
    the owner never released.

    Observation window: the three dispatches through the settle below, which is
    a real wait on the wire rather than a pause — every message any of them
    could produce is queued synchronously on dispatch.
    """
    use_capture_kind(app, kind)
    _live(app)
    _press(app)
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app)

    app.page.evaluate("() => window.dispatchEvent(new Event('blur'))")
    app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled: true } }),
        )""",
    )

    app.page.wait_for_function(
        "() => captureActive === false && captureStreamMode === 'idle'",
    )
    phases = _phases(app)
    assert phases.count("end") <= 1, "one interruption closed the turn twice"
    assert "chunk" not in phases, "an interrupted hold shipped its audio"
    assert phases == _closed_without_audio(app), f"the interruption put more on the wire: {phases}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_desktop_mouse_hold_with_upward_drift_still_sends_audio(
    app: AppHarness, kind: str
) -> None:
    """Holding with a laptop mouse/trackpad and drifting upward must NEVER cancel the recording."""
    use_capture_kind(app, kind)
    _live(app)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerdown", {
                pointerId: 1, pointerType: "mouse", isPrimary: true, button: 0, buttons: 1,
                clientY: 260, bubbles: true, cancelable: true,
            }),
        )""",
    )
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app, nonzero=True)

    # Drift mouse 200 px upward while holding — must keep recording, never cancel.
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointermove", {
                pointerId: 1, pointerType: "mouse", isPrimary: true, buttons: 1,
                clientY: 60, bubbles: true, cancelable: true,
            }),
        )""",
    )
    app.page.wait_for_timeout(150)
    assert app.page.locator("#mic").get_attribute("aria-pressed") == "true"
    assert "end" not in _phases(app), "upward mouse drift cancelled the hold mid-recording"

    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerup", {
                pointerId: 1, pointerType: "mouse", isPrimary: true, button: 0, buttons: 0,
                clientY: 60, bubbles: true, cancelable: true,
            }),
        )""",
    )
    _wait_for_phase(app, "end")
    assert "chunk" in _phases(app), "desktop hold with upward mouse drift lost its recorded audio"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_lost_pointer_capture_mid_hold_sends_recorded_audio(
    app: AppHarness, kind: str
) -> None:
    """Unexpected lostpointercapture during an active hold sends what was recorded instead of deleting it."""
    use_capture_kind(app, kind)
    _live(app)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerdown", {
                pointerId: 1, pointerType: "mouse", isPrimary: true, button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true,
            }),
        )""",
    )
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app, nonzero=True)

    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("lostpointercapture", {
                pointerId: 1, pointerType: "mouse", isPrimary: true, bubbles: true,
            }),
        )""",
    )
    _wait_for_phase(app, "end")
    assert "chunk" in _phases(app), "lostpointercapture during an active hold dropped its audio"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_computer_one_click_starts_recording_and_second_click_sends(
    app: AppHarness, kind: str
) -> None:
    """On a computer (pointer: fine), one quick mouse click latches recording and a second click sends."""
    use_capture_kind(app, kind)
    _live(app)
    mic = app.page.locator("#mic")

    mic.click()
    assert mic.get_attribute("aria-pressed") == "true"
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app, nonzero=True)
    assert "end" not in _phases(app)

    mic.click()
    _wait_for_phase(app, "end")
    assert mic.get_attribute("aria-pressed") == "false"
    assert "chunk" in _phases(app), "computer click-to-record sent no audio on second click"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_mobile_quick_tap_does_not_latch_recording(
    app: AppHarness, kind: str
) -> None:
    """On mobile (touch / coarse pointer), a quick tap never latches and shows the Hold to talk hint."""
    use_capture_kind(app, kind)
    _live(app)
    app.page.evaluate(
        """() => {
            const real = window.matchMedia.bind(window);
            window.matchMedia = query => query.includes("pointer: fine")
              ? {matches: false, media: query, addEventListener() {}, removeEventListener() {}} : real(query);
            const mic = document.getElementById("mic");
            mic.dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 7, pointerType: "touch", isPrimary: true, button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true,
            }));
            mic.dispatchEvent(new PointerEvent("pointerup", {
                pointerId: 7, pointerType: "touch", isPrimary: true, button: 0, buttons: 0,
                clientY: 200, bubbles: true, cancelable: true,
            }));
        }"""
    )
    app.page.wait_for_timeout(300)
    assert app.page.locator("#mic").get_attribute("aria-pressed") == "false"
    assert _phases(app) == []
    assert app.page.locator('.toast.show[data-notice="hold-to-talk"]').is_visible()
