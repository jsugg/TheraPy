"""The v61 dock keeps a latched recording when a second press tries to hold."""

import pytest

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import wait_for_phase
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    V61,
    _prepare,  # pyright: ignore[reportPrivateUsage]
    _turn_report,  # pyright: ignore[reportPrivateUsage]
    _type_during_hold,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    dom_browser as dom_browser,
)

pytestmark = [pytest.mark.dom, WORKLET_ONLY, pytest.mark.skipif(not V61, reason="v61 tap and hold")]


def _ack_closed_rows(app: AppHarness) -> list[object]:
    turns = [item for item in app.sent() if item["type"] == "audio_turn"]
    begins = [item["turn_id"] for item in turns if item["phase"] == "begin"]
    ends = [item["turn_id"] for item in turns if item["phase"] == "end"]
    for turn_id in ends:
        app.receive({"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
                     "acceptance": "durable_audio", "session_id": "test-session"})
    remaining = app.page.evaluate("() => ({count: unresolvedAudioTurnCount(), ids: [...audioTurnOutbox.keys()]})")
    print("Tap admission", {"begins": begins, "ends": ends, "remaining": remaining})
    assert remaining == {"count": 0, "ids": []}
    assert begins == ends
    return begins


def _hold_tap_stop(app: AppHarness) -> None:
    page = app.page
    mic = page.locator("#mic")
    page.evaluate("""() => {
        const start = window.setTimeout;
        window.__holdTimerRan = false;
        window.setTimeout = (callback, delay, ...args) => start(
            callback.name === "startHeld" ? () => { callback(); __holdTimerRan = true; } : callback,
            delay, ...args,
        );
    }""")
    mic.hover()
    page.mouse.down()
    page.wait_for_function("() => __holdTimerRan")


def test_hold_during_stalled_tap_does_not_allocate_another_turn(app: AppHarness) -> None:
    page = _prepare(app)
    mic = page.locator("#mic")
    mic.click()
    page.wait_for_function("() => captureActive && bufferedTurnMode === 'tap'")
    first = page.evaluate("() => audioTurnId")
    _type_during_hold(app, "Typed between tap and hold")
    _turn_report(app, "answering")
    _hold_tap_stop(app)
    page.wait_for_function("""(first) => __holdTimerRan && captureActive
        && (bufferedTurnMode === "tap" || audioTurnId !== first)""", arg=first)
    page.evaluate("() => captureGraph.node.port.postMessage('test:open-input')")
    page.wait_for_function("() => capturedChunks.some(chunk => chunk.length)")
    page.mouse.up()
    wait_for_phase(app, "end")
    assert _ack_closed_rows(app) == [first]

    mic.click()
    page.wait_for_function("""(first) => captureActive && bufferedTurnMode === 'tap'
        && audioTurnId !== first && capturedChunks.some(chunk => chunk.length)""", arg=first)
    second = page.evaluate("() => audioTurnId")
    mic.click()
    wait_for_phase(app, "end", 2)
    assert _ack_closed_rows(app) == [first, second]


def test_releasing_tap_stop_after_endpoint_preserves_typed_turn(app: AppHarness) -> None:
    page = _prepare(app)
    mic = page.locator("#mic")
    mic.click()
    page.wait_for_function("() => captureActive && bufferedTurnMode === 'tap'")
    page.evaluate("() => captureGraph.node.port.postMessage('test:open-input')")
    page.wait_for_function("() => capturedChunks.some(chunk => chunk.length)")

    _hold_tap_stop(app)
    page.evaluate("""() => {
        VoiceDock.setMicLevel(1);
        const read = performance.now.bind(performance);
        performance.now = () => read() + 3_000;
        try { VoiceDock.setMicLevel(0); } finally { delete performance.now; }
    }""")
    wait_for_phase(app, "end")
    _type_during_hold(app, "Typed after the tap ended")
    _turn_report(app, "answering")
    page.mouse.up()
    assert app.turn == {"state": "answering", "reason": None}
    _turn_report(app, "failed", "reply_unavailable")
    assert app.turn == {"state": "failed", "reason": "reply_unavailable"}
