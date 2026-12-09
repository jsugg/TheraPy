"""A microphone attach failure preserves the first held press or reports its loss."""

from os import getenv

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    WAIT_MS,
    hold,
    open_ramp_microphone,
    play,
    release,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)
from tests.suites.dom.test_v62_cover_ends_dock_gestures import press

pytestmark = pytest.mark.dom
V61 = bool(getenv("THERAPY_DOM_CAPTURE_V61"))
WORKLET = bool(getenv("THERAPY_DOM_CAPTURE_WORKLET"))

REFUSE_PROCESSOR = """window.MediaStreamTrackProcessor = function () {
    throw new Error("track processor refused");
};"""

GATE = """() => {
    const get = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    window.attachCheck = { requests: 0, faults: 0 };
    const gate = new Promise(resolve => { attachCheck.grant = resolve; });
    navigator.mediaDevices.getUserMedia = async options => {
        attachCheck.requests++;
        await gate;
        return get(options);
    };
}"""

FAIL_REBUILDS = """() => {
    closeCaptureGraph(captureStandbyGraph);
    captureStandbyGraph = null;
    createCaptureGraph = async () => {
        attachCheck.faults++;
        throw new Error("capture rebuild refused");
    };
}"""

TRACK_FIRST_ARM = """() => {
    const ledger = captureGraph.ledger;
    const input = ledger.input.bind(ledger);
    ledger.input = (event, options) => {
        if (event.type === 'arm') attachCheck.armId ??= event.id;
        if (event.type === 'promote') attachCheck.promoted = true;
        return input(event, options);
    };
}"""


def connected_with_attach_failure(app: AppHarness, *, rebuild: bool = True) -> None:
    page = app.page
    if not WORKLET:
        page.add_init_script(REFUSE_PROCESSOR)
    open_ramp_microphone(app, "worklet" if WORKLET else "mstp")
    page.evaluate(GATE)
    app.begin_conversation()
    app.open_channel()
    app.drive("connected")
    if not V61:
        page.wait_for_function("() => Boolean(captureGraph?.ledger)")
        page.evaluate(TRACK_FIRST_ARM)
    page.wait_for_function("() => Boolean(captureGraph ?? captureStandbyGraph)")
    page.evaluate("""(worklet) => {
        const graph = captureGraph ?? captureStandbyGraph;
        const attach = graph.attach.bind(graph);
        graph.attach = (...args) => {
            attachCheck.attemptedAfterPromotion = attachCheck.promoted === true;
            if (worklet) {
                attachCheck.faults++;
                throw new Error("worklet attach refused");
            }
            return attach(...args);
        };
    }""", WORKLET)
    if not rebuild:
        page.evaluate("async () => { await captureGraphPromise; }")
        page.evaluate(FAIL_REBUILDS)
    assert page.evaluate("() => attachCheck.requests") == 0


def begin_first_press(app: AppHarness, gesture: str) -> None:
    if gesture == "event":
        hold(app)
    else:
        if gesture == "dock-before-promotion":
            app.page.evaluate("""() => document.getElementById('mic').addEventListener(
                'pointerdown', attachCheck.grant, {once: true})""")
        press(app.page)
    app.page.wait_for_function("() => attachCheck.requests === 1", timeout=WAIT_MS)


def end_first_press(app: AppHarness, gesture: str) -> None:
    if gesture == "event":
        release(app)
    else:
        app.page.mouse.up()


@pytest.mark.skipif(V61, reason="v62 moves a cold press between capture ledgers")
@pytest.mark.parametrize("gesture", ["event", "dock", "dock-before-promotion"])
def test_attach_failure_first_press_outcome(app: AppHarness, gesture: str) -> None:
    connected_with_attach_failure(app)
    page = app.page
    begin_first_press(app, gesture)
    try:
        if gesture == "dock":
            page.wait_for_function("() => attachCheck.promoted === true")
        if gesture != "dock-before-promotion":
            page.evaluate("() => attachCheck.grant()")
        page.wait_for_function("() => micTrack?.readyState === 'live' && captureGraph?.kind === 'worklet'")
        for base in range(0, 24_000, 4_000):
            page.wait_for_timeout(250)
            play(app, 4_000, base)
    finally:
        end_first_press(app, gesture)
    try:
        wait_for_phase(app, "end", timeout=5000)
    finally:
        print("first press outcome", app.turn, page.evaluate("() => attachCheck"), wire_turns(app).keys())
    ((turn_id, pcm),) = wire_turns(app).items()
    assert any(pcm), "the first press sent no captured PCM"
    assert turn_id == page.evaluate("() => attachCheck.armId")
    assert page.evaluate("() => attachCheck.attemptedAfterPromotion") == (gesture != "dock-before-promotion")
    assert page.evaluate("() => attachCheck.requests") == 1
    assert page.locator("[data-voice-capture-failed]").count() == 0


@pytest.mark.skipif(V61, reason="v62 moves a cold press between capture ledgers")
def test_attach_failure_with_no_rebuild_reports_the_first_hold(app: AppHarness) -> None:
    app.show_debug_notices()
    connected_with_attach_failure(app, rebuild=False)
    page = app.page
    begin_first_press(app, "dock")
    try:
        page.wait_for_function("() => attachCheck.promoted === true")
        page.evaluate("() => attachCheck.grant()")
        page.wait_for_function("() => attachCheck.faults > 0 && voiceMicrophoneRequest === null")
    finally:
        end_first_press(app, "dock")
    page.locator("[data-voice-capture-failed]").wait_for(timeout=3000)
    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    assert page.evaluate("() => pendingLedgerPress === null && nativeRows.size === 0")
    assert not wire_turns(app)


@pytest.mark.skipif(not V61, reason="The older shell reports attach failure through its recorder")
def test_v61_attach_failure_reports_the_first_hold(app: AppHarness) -> None:
    connected_with_attach_failure(app)
    page = app.page
    begin_first_press(app, "dock")
    try:
        page.wait_for_function("() => pendingVoiceAdmission?.waitingForMicrophone")
        page.evaluate("() => attachCheck.grant()")
        page.wait_for_function("() => voiceMicrophoneRequest === null && pendingVoiceAdmission === null")
        print("v61 attach outcome", app.turn, page.evaluate("() => captureGraph?.kind ?? null"))
        assert app.turn == {"state": "failed", "reason": "not_recorded"}
    finally:
        end_first_press(app, "dock")
