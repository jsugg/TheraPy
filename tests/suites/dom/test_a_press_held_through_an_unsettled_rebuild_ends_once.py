"""A press held while the capture graph's rebuild never settles ends once, by the hold's own end.

No timeout bounds such a press (lead ruling P4 on R39 round 3): the owner releasing or cancelling
it, or the page hiding, does, whether the hold came from the dock or from the voice events. A
release ends it as a capture failure, nothing of it replayed into a later graph (lead ruling Q1,
round 4); a cancel ends it as a cancel of any hold does, with no notice. A tap is not a held press
and is not ended. Both producers: the graph that fails is the one the page picked, and its rebuild
is never let finish.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.ramp_microphone import go_live, open_ramp_microphone
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _ENDED_AS_A_CAPTURE_FAILURE,  # pyright: ignore[reportPrivateUsage]
    _held_press_outcome,  # pyright: ignore[reportPrivateUsage]
    _lift,  # pyright: ignore[reportPrivateUsage]
    _press,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


@pytest.fixture(params=CAPTURE_KIND_PARAMS)
def producer(request: pytest.FixtureRequest) -> str:
    return cast("str", request.param)


def _fail_with_an_unsettled_rebuild(app: AppHarness, producer: str) -> None:
    """Fail the live graph with a rebuild that does not settle until `__settleCaptureRebuild`,
    recording what the rebuild dock is told."""
    open_ramp_microphone(app)
    use_capture_kind(app, producer)
    go_live(app, producer)
    app.page.wait_for_function(
        "() => captureStandbyGraph !== null && captureGraphPromise === null", timeout=8_000
    )
    app.page.evaluate(
        """() => {
            closeCaptureGraph(captureStandbyGraph);
            captureStandbyGraph = null;
            const create = createCaptureGraph;
            // Pending until a test settles it: never, or with an error, or with the real build.
            createCaptureGraph = (generation) => new Promise((resolve, reject) => {
                window.__settleCaptureRebuild = (error) => error ? reject(error) : resolve(create(generation));
            });
            handleCaptureGraphFailure(captureGraph, "processor_error");
        }"""
    )
    app.page.wait_for_function(
        "() => captureGraphPromise !== null && captureGraph === null", timeout=8_000
    )
    app.page.evaluate(
        """() => {
            const effect = rebuildDock.effect;
            window.__heldPressEffects = [];
            rebuildDock.effect = (event) => {
                window.__heldPressEffects.push(event.type);
                return effect(event);
            };
        }"""
    )


def _press_through_an_unsettled_rebuild(
    app: AppHarness, producer: str, *, by_events: bool = False
) -> None:
    """Hold a press, on the rebuild dock or by the voice events, while the rebuild is pending."""
    _fail_with_an_unsettled_rebuild(app, producer)
    if by_events:
        app.page.evaluate(
            """() => document.dispatchEvent(
                new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
        )
    else:
        _press(app)
    app.page.wait_for_function("() => pendingLedgerPress?.mode === 'hold'", timeout=8_000)
    _assert_still_rebuilding(app)


def _assert_still_rebuilding(app: AppHarness) -> None:
    assert app.page.evaluate(
        "() => captureGraphPromise !== null && captureGraph === null"
    ), "the rebuild settled before the hold ended"


def _end_by_events(app: AppHarness, *, cancelled: bool) -> None:
    app.page.evaluate(
        """(cancelled) => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", {detail: {cancelled}}))""",
        cancelled,
    )


#: A cancelled hold ends as any cancelled hold does: nothing kept, no notice.
_ENDED_AS_A_CANCEL = {
    "nothingHeld": True,
    "dock": ["discarded"],
    "captureFailed": 0,
    "noSound": 0,
    "unsent": 0,
}

# The voice events carry no dock gesture: what the dock is told is not theirs to judge.
_WITHOUT_DOCK = {k: v for k, v in _ENDED_AS_A_CAPTURE_FAILURE.items() if k != "dock"}
_CANCEL_WITHOUT_DOCK = {k: v for k, v in _ENDED_AS_A_CANCEL.items() if k != "dock"}


def _outcome_without_dock(app: AppHarness) -> dict[str, object]:
    outcome = dict(_held_press_outcome(app))
    del outcome["dock"]
    return outcome


def test_a_press_released_while_its_rebuild_never_settles_ends_once(
    app: AppHarness, producer: str
) -> None:
    """Observation window: from the release, made while the rebuild is pending, through 500 ms.
    Reds when the press is still held, or when it ends with anything but one capture failure."""
    _press_through_an_unsettled_rebuild(app, producer)
    _lift(app)
    assert _held_press_outcome(app) == _ENDED_AS_A_CAPTURE_FAILURE


def test_a_press_hidden_while_its_rebuild_never_settles_ends_once(
    app: AppHarness, producer: str
) -> None:
    """Observation window: from the page hiding, while the rebuild is pending, through 500 ms.
    Reds when the press is still held, or when it ends with anything but one capture failure."""
    _press_through_an_unsettled_rebuild(app, producer)
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, get: () => true});
            Object.defineProperty(document, "visibilityState", {configurable: true,
                get: () => "hidden"});
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )
    assert _held_press_outcome(app) == _ENDED_AS_A_CAPTURE_FAILURE


def test_a_press_cancelled_while_its_rebuild_never_settles_ends_once(
    app: AppHarness, producer: str
) -> None:
    """Observation window: from the cancel, made while the rebuild is pending, through 500 ms.
    Reds when the press is still held, or when it ends with anything but one cancel."""
    _press_through_an_unsettled_rebuild(app, producer)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointercancel", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true}))"""
    )
    assert _held_press_outcome(app) == _ENDED_AS_A_CANCEL


def test_a_hold_by_the_voice_events_released_while_its_rebuild_never_settles_ends_once(
    app: AppHarness, producer: str
) -> None:
    """Observation window: from `therapy:voice-end`, sent while the rebuild is pending, through
    500 ms. Reds when the press is still held, or when it ends with anything but one capture
    failure."""
    _press_through_an_unsettled_rebuild(app, producer, by_events=True)
    _end_by_events(app, cancelled=False)
    assert _outcome_without_dock(app) == _WITHOUT_DOCK


def test_a_hold_by_the_voice_events_cancelled_while_its_rebuild_never_settles_ends_once(
    app: AppHarness, producer: str
) -> None:
    """Observation window: from a cancelling `therapy:voice-end`, sent while the rebuild is
    pending, through 500 ms. Reds when the press is still held, or when it shows any notice."""
    _press_through_an_unsettled_rebuild(app, producer, by_events=True)
    _end_by_events(app, cancelled=True)
    assert _outcome_without_dock(app) == _CANCEL_WITHOUT_DOCK


def test_a_tap_while_the_rebuild_never_settles_is_kept_for_the_next_graph(
    app: AppHarness, producer: str
) -> None:
    """Observation window: 500 ms after a tap made while the rebuild is pending. A tap is not a
    released hold: reds when it is ended rather than kept for the graph to come."""
    _fail_with_an_unsettled_rebuild(app, producer)
    app.page.evaluate(
        """() => {
            const mic = document.getElementById("mic");
            for (const type of ["pointerdown", "pointerup"]) {
                mic.dispatchEvent(new PointerEvent(type, {pointerId: 1, isPrimary: true, button: 0,
                    buttons: type === "pointerdown" ? 1 : 0, clientY: 200, bubbles: true}));
            }
        }"""
    )
    _assert_still_rebuilding(app)
    outcome = _held_press_outcome(app)
    assert app.page.evaluate("() => pendingLedgerPress?.mode") == "tap", outcome
    assert outcome == {**_ENDED_AS_A_CAPTURE_FAILURE, "nothingHeld": False, "dock": [],
                       "captureFailed": 0}, outcome


_TAP = """() => {
    const mic = document.getElementById("mic");
    for (const type of ["pointerdown", "pointerup"]) {
        mic.dispatchEvent(new PointerEvent(type, {pointerId: 1, isPrimary: true, button: 0,
            buttons: type === "pointerdown" ? 1 : 0, clientY: 200, bubbles: true}));
    }
}"""

_NOTHING_SHOWN = {**_ENDED_AS_A_CAPTURE_FAILURE, "dock": [], "captureFailed": 0}


def test_a_press_whose_page_is_hidden_by_pagehide_alone_ends_once(
    app: AppHarness, producer: str
) -> None:
    """R46 finding 10: a `pagehide` with no `visibilitychange` (a tab closing, a navigation, the
    back/forward cache) while the rebuild is pending ends the press as the hide does, once.
    Observation window: from the `pagehide` through 500 ms. Reds when the press is still held."""
    _press_through_an_unsettled_rebuild(app, producer)
    app.page.evaluate('() => window.dispatchEvent(new PageTransitionEvent("pagehide"))')
    assert _held_press_outcome(app) == _ENDED_AS_A_CAPTURE_FAILURE


def test_an_arm_that_never_became_a_turn_shows_nothing_when_the_rebuild_fails(
    app: AppHarness, producer: str
) -> None:
    """R46 finding 11: the rebuild fails while the control is pressed but not yet a hold. The arm
    never became a turn: reds when the page shows a capture failure or the dock is told one."""
    _fail_with_an_unsettled_rebuild(app, producer)
    armed = app.page.evaluate("""() => {
        document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1, clientY: 200, bubbles: true}));
        const state = {armed: pendingLedgerPress !== null, mode: pendingLedgerPress?.mode ?? null};
        window.__settleCaptureRebuild(new Error("injected rebuild failure"));
        return state;
    }""")
    assert armed == {"armed": True, "mode": None}, armed
    # The arm ends before the dock's 200 ms hold delay, so it never becomes a turn (one that does is
    # the next node's case, lead ruling Q7 on the v62 join).
    app.page.evaluate("""() => document.getElementById("mic").dispatchEvent(new PointerEvent(
        "pointercancel", {pointerId: 1, isPrimary: true, button: 0, bubbles: true}))""")
    assert _held_press_outcome(app) == _NOTHING_SHOWN


def test_a_tap_cancelled_while_the_rebuild_is_pending_shows_nothing_when_it_fails(
    app: AppHarness, producer: str
) -> None:
    """R46 finding 11: an open tap is cancelled with the hands-free control while the rebuild is
    pending, then the rebuild fails. The owner cancelled it: reds when anything is still held
    after the cancel or a capture failure is shown."""
    _fail_with_an_unsettled_rebuild(app, producer)
    app.page.evaluate(_TAP)
    assert app.page.evaluate("() => pendingLedgerPress?.mode") == "tap"
    app.page.evaluate('() => document.getElementById("hands-free").click()')
    assert app.page.evaluate("() => pendingLedgerPress") is None, "the cancelled tap is still held"
    app.page.evaluate('() => window.__settleCaptureRebuild(new Error("injected rebuild failure"))')
    outcome = _held_press_outcome(app)
    assert outcome["captureFailed"] == 0, outcome
    assert outcome["unsent"] == 0, outcome


def test_an_open_tap_is_handed_to_the_rebuilt_graph(app: AppHarness, producer: str) -> None:
    """R46 finding 11, its control: an open, uncancelled tap made while the rebuild is pending is
    handed to the graph that comes, as one promoted tap under its dock. Reds when it is ended,
    dropped or doubled."""
    _fail_with_an_unsettled_rebuild(app, producer)
    app.page.evaluate(_TAP)
    app.page.evaluate("() => window.__settleCaptureRebuild()")
    app.page.wait_for_function(
        """() => captureGraph?.ledger && !rebuildDock && !pendingLedgerPress
            && [...nativeRows.values()].some(row => row.mode === "tap" && row.promoted)""",
        timeout=8_000,
    )
    outcome = _held_press_outcome(app)
    assert app.page.evaluate("() => nativeRows.size") == 1, outcome
    assert outcome == _NOTHING_SHOWN, outcome


def test_a_hold_that_goes_on_after_its_rebuild_failed_ends_as_a_capture_failure(
    app: AppHarness, producer: str
) -> None:
    """Lead ruling Q7 on the v62 join: the rebuild fails while the control is only armed, and the
    owner keeps holding. The hold that follows finds no press held and no graph: it ends, once, as
    a capture failure. Observation window: from the release, 500 ms past the hold's promotion."""
    _fail_with_an_unsettled_rebuild(app, producer)
    app.page.evaluate("""() => {
        document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1, clientY: 200, bubbles: true}));
        window.__settleCaptureRebuild(new Error("injected rebuild failure"));
    }""")
    app.page.wait_for_timeout(400)
    _lift(app)
    assert _held_press_outcome(app) == _ENDED_AS_A_CAPTURE_FAILURE
