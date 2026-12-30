"""A press nothing was recorded from is told once, briefly, or not at all.

Real browser, real v62 app, a real pointer on `#mic`. Owner report on e87ebd492 (Android): a
quick tap on the mic, saying nothing, left "Your message didn't reach me. [Say it again]" on top
and "That voice message was not recorded. Please try again." in the chat, both for good. The
press was refused because the microphone's sender was not switched in yet (`sender_not_ready`),
which these tests stand in for by holding `micInputPolicyReady` false.
"""

from __future__ import annotations

import time
from typing import cast

import pytest

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.ramp_microphone import (
    feed_continuous_input,
    go_live,
    ledger_reasons,
    observe_ledger_reasons,
    open_ramp_microphone,
)

pytestmark = pytest.mark.dom

_FAILED = "[data-voice-capture-failed]"
_NOTICE_MS = 5_000


@pytest.fixture(params=CAPTURE_KIND_PARAMS)
def producer(request: pytest.FixtureRequest) -> str:
    return cast("str", request.param)


def _live_with_the_sender_not_ready(app: AppHarness, producer: str) -> None:
    open_ramp_microphone(app)
    use_capture_kind(app, producer)
    feed_continuous_input(app)
    go_live(app, producer)
    observe_ledger_reasons(app)
    app.page.evaluate("() => { window.micInputPolicyReady = () => false; }")


def _press(app: AppHarness, seconds: float, *, pointer_type: str = "mouse") -> None:
    if pointer_type == "touch":
        app.page.evaluate(
            """async (ms) => {
                const mic = document.getElementById("mic");
                mic.dispatchEvent(new PointerEvent("pointerdown", {
                    pointerId: 1, pointerType: "touch", isPrimary: true, button: 0, buttons: 1,
                    clientY: 200, bubbles: true, cancelable: true,
                }));
                await new Promise(resolve => setTimeout(resolve, ms));
                mic.dispatchEvent(new PointerEvent("pointerup", {
                    pointerId: 1, pointerType: "touch", isPrimary: true, button: 0, buttons: 0,
                    clientY: 200, bubbles: true, cancelable: true,
                }));
            }""",
            int(seconds * 1000),
        )
        return
    box = app.page.locator("#mic").bounding_box()
    assert box is not None
    app.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    app.page.mouse.down()
    time.sleep(seconds)
    app.page.mouse.up()


def _refused(app: AppHarness, count: int = 1) -> None:
    app.page.wait_for_function(
        """(count) => (window.__ledgerReasons ?? [])
            .filter(effect => effect.reason === 'sender_not_ready').length >= count""",
        arg=count,
        timeout=8_000,
    )


def _banner(app: AppHarness) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        app.page.evaluate("""() => ({
            status: document.getElementById('turn-status').textContent,
            retry: Boolean(document.querySelector('.turn-banner button')),
        })"""),
    )


@pytest.mark.parametrize("seconds", [0.08, 0.3])
def test_a_quick_tap_that_records_nothing_says_nothing(
    app: AppHarness, producer: str, seconds: float
) -> None:
    """Observation window: an 80 ms quick touch tap (cancels before hold) or a 300 ms brief hold
    (refused), through 500 ms after. Reds when either failure notice appears or the turn is left failed."""
    _live_with_the_sender_not_ready(app, producer)
    _press(app, seconds, pointer_type="touch" if seconds < 0.2 else "mouse")
    if seconds >= 0.2:
        _refused(app)
    app.page.wait_for_timeout(500)
    expected_reasons = [] if seconds < 0.2 else ["sender_not_ready"]
    assert [effect["reason"] for effect in ledger_reasons(app)] == expected_reasons
    assert app.page.locator(_FAILED).count() == 0
    assert _banner(app) == {"status": "", "retry": False}
    assert app.turn["state"] != "failed"


def test_a_quick_press_that_records_nothing_is_not_left_sending(
    app: AppHarness, producer: str
) -> None:
    """Let go, the press is being sent. When it turns out nothing was recorded, it no longer is."""
    open_ramp_microphone(app)
    use_capture_kind(app, producer)
    feed_continuous_input(app)
    go_live(app, producer)
    _press(app, 0.3)
    app.page.wait_for_function("() => Turn.state === 'sending'", timeout=2_000)
    app.page.evaluate("""() => applyCaptureEffect({
        type: "not-recorded", id: sendingNativeTurn, session: openSessionId, reason: "unproved_capture",
    })""")
    assert app.turn["state"] == "idle"
    assert app.page.locator(_FAILED).count() == 0


def test_a_capture_failure_is_told_once_and_the_notice_leaves(
    app: AppHarness, producer: str
) -> None:
    """Observation window: two 1.2 s holds about 2 s apart, each refused, until the notice
    leaves. Reds when the top banner repeats the chat notice, when the second failure adds a
    second notice, when the first failure's timer removes it early, or when it stays."""
    app.show_debug_notices()
    _live_with_the_sender_not_ready(app, producer)
    _press(app, 1.2)
    _refused(app)
    notice = app.page.locator(_FAILED)
    notice.wait_for(timeout=2_000)
    assert notice.inner_text().strip() == app.page.evaluate(
        "() => I18n.t('voiceCaptureFailed')"
    )
    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    assert _banner(app) == {"status": "", "retry": False}

    app.page.wait_for_timeout(1_000)
    _press(app, 1.2)
    _refused(app, 2)
    second_at = time.monotonic()
    assert notice.count() == 1
    assert _banner(app) == {"status": "", "retry": False}
    # The first notice's own deadline passes here; the second must outlive it.
    app.page.wait_for_timeout(_NOTICE_MS - 1_500)
    assert notice.count() == 1, "a stale timer removed the newer notice"
    notice.wait_for(state="detached", timeout=_NOTICE_MS + 3_000)
    assert time.monotonic() - second_at >= (_NOTICE_MS - 1_000) / 1000


def _on_the_refusal(app: AppHarness, action: str) -> None:
    """Runs `action` in the page right after the app has handled the first refusal."""
    app.page.evaluate(
        """(action) => {
            let done = false;
            captureGraph.worker.addEventListener("message", ({data}) => {
                if (done || data?.effect?.reason !== "sender_not_ready") return;
                done = true;
                setTimeout(() => { window.__refusalHandledAfterMs = performance.now() - window.__pressAt;
                    (0, eval)(action); }, 0);
            });
        }""",
        action,
    )


def _hold(app: AppHarness) -> None:
    box = app.page.locator("#mic").bounding_box()
    assert box is not None
    app.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    app.page.evaluate("() => { window.__pressAt = performance.now(); }")
    app.page.mouse.down()


@pytest.mark.parametrize(
    "action",
    [
        pytest.param(
            "document.body.dispatchEvent(new PointerEvent('pointerup',"
            " {bubbles: true, pointerId: 1, isPrimary: true}))",
            id="released-off-the-mic",
        ),
        pytest.param("resetTranscript()", id="conversation-switched"),
    ],
)
def test_a_refused_hold_that_ends_before_it_outlasts_a_tap_says_nothing(
    app: AppHarness, producer: str, action: str
) -> None:
    """Observation window: a hold refused while down; at the refusal the pointer is released on
    `document.body` (not `#mic`), or the conversation is switched; then 1 s. Reds when the
    capture-failure notice appears anyway."""
    _live_with_the_sender_not_ready(app, producer)
    _on_the_refusal(app, action)
    _hold(app)
    try:
        _refused(app)
        app.page.wait_for_function("() => window.__refusalHandledAfterMs !== undefined")
        handled_after = cast(
            "float", app.page.evaluate("() => window.__refusalHandledAfterMs")
        )
        assert handled_after < 400, (
            f"the refusal came {handled_after:.0f} ms into the hold"
        )
        app.page.wait_for_timeout(1_000)
        assert app.page.locator(_FAILED).count() == 0
    finally:
        app.page.mouse.up()
