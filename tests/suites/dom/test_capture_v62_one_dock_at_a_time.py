"""Exactly one dock listens on the controls at any time.

While no capture graph exists the rebuild dock holds a press and replays it into the next
graph. The graph's own dock used to be mounted beside it for as long as that press was open,
so every control answered twice: hands-free toggled on and off in one click, the tap that
should stop a turn started another, and the stale rebuild dock later swallowed the tap meant
to start the next conversation.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    PIN_WORKLET_CAPTURE,
    AppHarness,
)

pytestmark = pytest.mark.dom

LISTENER_TRACKER = """
(() => {
  const add = EventTarget.prototype.addEventListener;
  const remove = EventTarget.prototype.removeEventListener;
  const records = [];
  window.__listeners = {
    active: (target, type) => records.filter(r => r.live && r.target === target && r.type === type).length,
  };
  EventTarget.prototype.addEventListener = function (type, listener, options) {
    const record = {target: this, type, listener, capture: typeof options === "boolean" ? options : Boolean(options?.capture), live: true};
    records.push(record);
    const signal = typeof options === "object" ? options?.signal : null;
    if (signal?.aborted) record.live = false;
    else signal && add.call(signal, "abort", () => { record.live = false; }, {once: true});
    return add.call(this, type, listener, options);
  };
  EventTarget.prototype.removeEventListener = function (type, listener, options) {
    const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
    const record = records.findLast(r => r.live && r.target === this && r.type === type
      && r.listener === listener && r.capture === capture);
    if (record) record.live = false;
    return remove.call(this, type, listener, options);
  };
})();
"""

CONTROLS = [
    ["text-toggle", "click"],
    ["mic", "pointerdown"],
    ["send", "click"],
    ["text", "keydown"],
    ["hands-free", "click"],
]
ONE_EACH = {f"{element} {kind}": 1 for element, kind in CONTROLS}

HOLD_THE_GRAPH_BUILD = """() => {
    closeCaptureGraph(captureStandbyGraph);
    captureStandbyGraph = null;
    const create = createCaptureGraph;
    const gate = new Promise((resolve) => { window.__releaseGraphBuild = resolve; });
    createCaptureGraph = async (generation) => { await gate; return create(generation); };
}"""


def _open(app: AppHarness, kind: str) -> None:
    app.page.add_init_script(LISTENER_TRACKER)
    if kind == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.reopen()
    assert app.page.evaluate("() => window.__therapyCaptureKind") == kind
    app.api["/api/voice/disconnect"] = {"ok": True}


def _listeners(app: AppHarness) -> dict[str, int]:
    return app.page.evaluate(
        """(controls) => Object.fromEntries(controls.map(([id, type]) =>
            [`${id} ${type}`, window.__listeners.active(document.getElementById(id), type)]))""",
        CONTROLS,
    )


def _open_turns(app: AppHarness) -> int:
    return app.page.evaluate("() => [...nativeRows.values()].filter((row) => !row.ended).length")


def _connected(app: AppHarness) -> None:
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")


def _end(app: AppHarness) -> None:
    app.page.evaluate("() => endConversation()")
    app.page.wait_for_function("() => peerConnectionId === null", timeout=8000)


def _tap_to_start(app: AppHarness) -> None:
    asked = app.microphone_requests
    app.page.locator("#mic").click()
    app.page.wait_for_function("(n) => (window.__micAsks ?? 0) > n", arg=asked, timeout=8000)
    _connected(app)


def _set_hidden(app: AppHarness, hidden: bool) -> None:
    app.page.evaluate(
        """(hidden) => {
            Object.defineProperty(document, "hidden", {configurable: true, get: () => hidden});
            Object.defineProperty(document, "visibilityState", {configurable: true,
                get: () => hidden ? "hidden" : "visible"});
            document.dispatchEvent(new Event("visibilitychange"));
        }""",
        hidden,
    )


def _mic_centre(app: AppHarness) -> tuple[float, float]:
    # Waits until the halo is what a pointer there would hit: a message can cover it for a moment.
    app.page.locator("#mic").hover()
    box = app.page.locator("#mic").bounding_box()
    assert box is not None
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_tapping_to_start_and_stop_across_conversations_keeps_one_dock(
    app: AppHarness, kind: str
) -> None:
    _open(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    assert _listeners(app) == ONE_EACH, "after the first conversation ended"

    _tap_to_start(app)
    assert _listeners(app) == ONE_EACH, "after a tap started the next conversation"
    assert _open_turns(app) == 0, "a cold tap ended before the microphone was ready"
    hands_free = app.page.locator("#hands-free")
    hands_free.click()
    app.page.wait_for_function("() => voiceCaptureWasLive && !pushToTalk")
    app.page.locator("#focus-exit").click()
    app.page.wait_for_function("() => pushToTalk && [...nativeRows.values()].every(row => row.ended)")
    # A quick touch tap does not open a latched turn and keeps one dock.
    app.page.evaluate(
        """() => {
            const mic = document.getElementById("mic");
            for (const [type, buttons] of [["pointerdown", 1], ["pointerup", 0]]) {
                mic.dispatchEvent(new PointerEvent(type, {
                    pointerId: 1, pointerType: "touch", isPrimary: true, button: 0, buttons,
                    clientY: 200, bubbles: true, cancelable: true,
                }));
            }
        }"""
    )
    assert _listeners(app) == ONE_EACH, "after a warm quick tap"
    assert _open_turns(app) == 0, "a warm quick tap latched an open turn"

    # A warm press-and-hold opens one turn and releasing closes it, keeping one dock.
    x, y = _mic_centre(app)
    app.page.mouse.move(x, y)
    app.page.mouse.down()
    try:
        app.page.wait_for_function(
            "() => [...nativeRows.values()].some((row) => row.mode === 'hold' && !row.ended)",
            timeout=8000,
        )
        assert _listeners(app) == ONE_EACH, "while a warm hold is active"
        assert _open_turns(app) == 1
    finally:
        app.page.mouse.up()
    assert _listeners(app) == ONE_EACH, "after releasing the warm hold"
    assert _open_turns(app) == 0, "releasing the hold left an open turn"

    _end(app)
    assert _listeners(app) == ONE_EACH, "after the second conversation ended"

    _tap_to_start(app)
    assert _listeners(app) == ONE_EACH, "after a tap started the third conversation"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_hands_free_toggles_once_per_click_after_a_tap_started_the_conversation(
    app: AppHarness, kind: str
) -> None:
    _open(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    _tap_to_start(app)
    app.page.evaluate(
        """() => {
            window.__handsFree = [];
            document.addEventListener("therapy:hands-free", (e) => window.__handsFree.push(e.detail.enabled));
        }"""
    )

    app.page.locator("#hands-free").click()
    app.page.locator("#focus-exit").click()

    toggles = app.page.evaluate("() => window.__handsFree")
    assert len(toggles) == 2 and toggles[0] != toggles[1], toggles  # noqa: PT018


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_ten_ends_each_followed_by_a_tap_to_start_keep_one_dock(app: AppHarness, kind: str) -> None:
    _open(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    for cycle in range(10):
        _end(app)
        _tap_to_start(app)
        assert _listeners(app) == ONE_EACH, f"cycle {cycle}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_ten_hides_and_returns_keep_one_dock(app: AppHarness, kind: str) -> None:
    _open(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    for cycle in range(10):
        _set_hidden(app, True)
        assert app.page.evaluate("() => peerConnectionId !== null"), f"benign hide dropped peer, cycle {cycle}"
        assert _listeners(app) == ONE_EACH, f"benign hidden, cycle {cycle}"
        app.page.evaluate("() => window.dispatchEvent(new PageTransitionEvent('pagehide'))")
        app.page.wait_for_function("() => peerConnectionId === null", timeout=8000)
        assert _listeners(app) == ONE_EACH, f"pagehide, cycle {cycle}"
        _set_hidden(app, False)
        _connected(app)
        assert _listeners(app) == ONE_EACH, f"visible again, cycle {cycle}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_hold_to_start_hands_the_press_to_one_dock(app: AppHarness, kind: str) -> None:
    _open(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    x, y = _mic_centre(app)

    app.page.mouse.move(x, y)
    app.page.mouse.down()
    app.page.wait_for_function(
        "() => [...nativeRows.values()].some((row) => row.mode === 'hold' && !row.ended)",
        timeout=8000,
    )
    assert _listeners(app) == ONE_EACH, "while the hold that started the conversation is down"
    app.page.mouse.up()

    assert _open_turns(app) == 0, "letting go did not end the hold"
    assert _listeners(app) == ONE_EACH, "after the hold was released"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_press_cancelled_before_it_became_a_turn_leaves_one_dock(
    app: AppHarness, kind: str
) -> None:
    _open(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    asked = app.microphone_requests
    x, y = _mic_centre(app)

    app.page.mouse.move(x, y)
    app.page.mouse.down()
    assert app.page.evaluate("() => pendingLedgerPress !== null"), "the press never reached the dock"
    # On touch, an upward slide cancels before HOLD_MS; mouse upward drift does not cancel.
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointercancel", {pointerId: 1, isPrimary: true, bubbles: true})
        )"""
    )
    app.page.mouse.up()

    assert app.page.evaluate("() => pendingLedgerPress") is None
    assert _open_turns(app) == 0
    assert _listeners(app) == ONE_EACH, "after a cancelled press"
    app.page.wait_for_function("(n) => (window.__micAsks ?? 0) === n + 1", arg=asked)
    app.page.locator("#mic").click()
    _connected(app)
    assert app.microphone_requests == asked + 1, "the next tap requested another microphone"
    assert _listeners(app) == ONE_EACH, "after the next tap on the connection"


def test_a_tap_started_and_stopped_before_the_graph_is_built_leaves_one_dock(
    app: AppHarness,
) -> None:
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    app.page.evaluate(HOLD_THE_GRAPH_BUILD)

    # A quick tap cancels cleanly while the graph build is held; a synthetic ended turn
    # still waits for replay and leaves one dock once the graph arrives.
    app.page.locator("#mic").click()
    assert app.page.evaluate("() => pendingLedgerPress === null && captureGraph === null")
    app.page.evaluate(
        """() => {
            document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "tap"}}));
            document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
        }"""
    )
    assert app.page.evaluate("() => pendingLedgerPress?.end !== null && captureGraph === null")
    app.page.evaluate("() => window.__releaseGraphBuild()")
    app.page.wait_for_function("() => captureGraph !== null && pendingLedgerPress === null", timeout=8000)

    assert _open_turns(app) == 0
    assert _listeners(app) == ONE_EACH


def test_a_press_held_while_the_page_hides_leaves_one_dock(app: AppHarness) -> None:
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    app.page.evaluate(HOLD_THE_GRAPH_BUILD)
    x, y = _mic_centre(app)

    app.page.mouse.move(x, y)
    app.page.mouse.down()
    assert app.page.evaluate("() => pendingLedgerPress !== null"), "the press never reached the dock"
    _set_hidden(app, True)
    app.page.mouse.up()
    _set_hidden(app, False)
    app.page.evaluate("() => window.__releaseGraphBuild()")
    # The hide withdraws the press and supersedes the build it was waiting for.
    app.page.wait_for_function("() => captureStandbyGraph !== null", timeout=8000)

    assert app.page.evaluate("() => pendingLedgerPress === null && nativeRows.size === 0")
    assert app.page.locator("[data-voice-capture-failed]").count() == 0
    assert _listeners(app) == ONE_EACH


def test_a_hold_while_the_replacement_graph_cannot_be_built_ends_as_a_capture_failure(
    app: AppHarness,
) -> None:
    app.show_debug_notices()
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureStandbyGraph !== null && captureGraphPromise === null", timeout=8000
    )
    app.page.evaluate(
        """() => {
            closeCaptureGraph(captureStandbyGraph);
            captureStandbyGraph = null;
            createCaptureGraph = async () => { throw new Error("no audio graph today"); };
            captureNode.dispatchEvent(new Event("processorerror"));
        }"""
    )
    app.page.wait_for_function("() => captureGraph === null && rebuildDock !== null", timeout=8000)
    x, y = _mic_centre(app)

    app.page.mouse.move(x, y)
    app.page.mouse.down()
    app.page.wait_for_timeout(400)
    assert app.page.evaluate("() => captureGraph === null"), "the replacement graph was built after all"
    app.page.mouse.up()

    app.page.locator("[data-voice-capture-failed]").wait_for(timeout=8000)
    state = app.page.evaluate(
        """() => ({held: pendingLedgerPress, turn: Turn.state,
            pressed: document.getElementById("mic").getAttribute("aria-pressed")})"""
    )
    assert state == {"held": None, "turn": "idle", "pressed": "false"}, state
    assert _listeners(app) == ONE_EACH


def _hold_through_a_fault_of_the_graph_it_built(app: AppHarness) -> None:
    """The mstp graph is built in the press's own task; it fails before the press is promoted."""
    x, y = _mic_centre(app)
    app.page.mouse.move(x, y)
    app.page.mouse.down()
    assert app.page.evaluate("() => pendingLedgerPress !== null && captureGraph?.kind === 'mstp'")
    app.page.evaluate("() => handleCaptureGraphFailure(captureGraph, 'worker_error')")
    app.page.wait_for_timeout(450)
    app.page.mouse.up()


# Needs the track processor: opens on it (`_open(app, "mstp")`) to fail or replace its graph.
@pytest.mark.mstp
def test_a_hold_whose_graph_fails_before_promotion_and_cannot_be_rebuilt_ends_as_a_capture_failure(
    app: AppHarness,
) -> None:
    app.show_debug_notices()
    _open(app, "mstp")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    app.page.evaluate(
        """() => {
            closeCaptureGraph(captureStandbyGraph);
            captureStandbyGraph = null;
            createCaptureGraph = async () => { throw new Error("no audio graph today"); };
        }"""
    )

    _hold_through_a_fault_of_the_graph_it_built(app)

    app.page.locator("[data-voice-capture-failed]").wait_for(timeout=8000)
    state = app.page.evaluate(
        """() => ({held: pendingLedgerPress, graph: captureGraph !== null, turn: Turn.state,
            pressed: document.getElementById("mic").getAttribute("aria-pressed")})"""
    )
    assert state == {"held": None, "graph": False, "turn": "failed", "pressed": "false"}, state
    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    assert _listeners(app) == ONE_EACH


# Needs the track processor: opens on it (`_open(app, "mstp")`) to fail or replace its graph.
@pytest.mark.mstp
def test_a_hold_whose_graph_fails_before_promotion_is_replayed_into_the_rebuilt_graph(
    app: AppHarness,
) -> None:
    _open(app, "mstp")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)

    _hold_through_a_fault_of_the_graph_it_built(app)

    app.page.wait_for_function(
        """() => captureGraph?.kind === "worklet" && rebuildDock === null && pendingLedgerPress === null
            && [...nativeRows.values()].some((row) => row.mode === "hold" && row.ended)""",
        timeout=8000,
    )
    assert app.page.locator("[data-voice-capture-failed]").count() == 0
    assert _open_turns(app) == 0
    assert _listeners(app) == ONE_EACH


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_replay_the_graph_refuses_leaves_the_halo_idle(app: AppHarness, kind: str) -> None:
    _open(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    app.page.evaluate(
        """() => {
            window.__replaysRefused = 0;
            armExternalNativeGesture = () => { window.__replaysRefused += 1; return false; };
        }"""
    )
    x, y = _mic_centre(app)

    app.page.mouse.move(x, y)
    app.page.mouse.down()
    app.page.wait_for_function("() => window.__replaysRefused > 0", timeout=8000)
    state = app.page.evaluate(
        """() => ({rebuild: rebuildDock !== null, held: pendingLedgerPress,
            pressed: document.getElementById("mic").getAttribute("aria-pressed"),
            armed: document.getElementById("mic").classList.contains("armed")})"""
    )
    app.page.mouse.up()

    assert state == {"rebuild": False, "held": None, "pressed": "false", "armed": False}, state
    assert _open_turns(app) == 0
    assert _listeners(app) == ONE_EACH


def _legacy_disarm(app: AppHarness) -> None:
    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:voice-disarm'))")


def _legacy_tap(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "tap"}}));
            document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: true}}));
        }"""
    )


@pytest.mark.parametrize("clear", [_legacy_disarm, _legacy_tap], ids=["disarm", "start"])
def test_a_legacy_arm_cleared_over_a_live_graph_hands_over_to_its_dock(
    app: AppHarness, clear: Callable[[AppHarness], None]
) -> None:
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:voice-arm'))")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    assert app.page.evaluate("() => captureGraph !== null && rebuildDock !== null")

    clear(app)

    state = app.page.evaluate("() => ({rebuild: rebuildDock !== null, held: pendingLedgerPress})")
    assert state == {"rebuild": False, "held": None}, state
    assert _listeners(app) == ONE_EACH


ATTACH_FAILS_FOR = """(kinds) => {
    closeCaptureGraph(captureStandbyGraph);
    captureStandbyGraph = null;
    const create = createCaptureGraph;
    window.__attachFailures = 0;
    createCaptureGraph = async (generation) => {
        await new Promise((resolve) => setTimeout(resolve, 25));
        const graph = await create(generation);
        if (kinds.includes(graph.kind)) {
            graph.attach = () => { window.__attachFailures += 1; throw new Error("cannot take the microphone"); };
        }
        return graph;
    };
}"""


def _live_microphone_without_a_graph(app: AppHarness) -> None:
    _open(app, "mstp")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8000)
    app.page.evaluate("() => retireNativeCapture()")


# Needs the track processor: opens on it (`_open(app, "mstp")`) to fail or replace its graph.
@pytest.mark.mstp
def test_a_hold_whose_rebuilt_graph_cannot_take_the_microphone_ends_as_a_capture_failure(
    app: AppHarness,
) -> None:
    app.show_debug_notices()
    _live_microphone_without_a_graph(app)
    app.page.evaluate(ATTACH_FAILS_FOR, ["mstp", "worklet"])

    _hold_through_a_fault_of_the_graph_it_built(app)

    app.page.locator("[data-voice-capture-failed]").wait_for(timeout=8000)
    attempts = app.page.evaluate("() => window.__attachFailures")
    app.page.wait_for_timeout(500)
    state = app.page.evaluate(
        """() => ({held: pendingLedgerPress, graph: captureGraph !== null, turn: Turn.state,
            later: window.__attachFailures})"""
    )
    assert state == {"held": None, "graph": False, "turn": "failed", "later": attempts}, state
    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    assert app.page.locator("[data-voice-capture-failed]").count() == 1
    assert _listeners(app) == ONE_EACH


# Needs the track processor: opens on it (`_open(app, "mstp")`) to fail or replace its graph.
@pytest.mark.mstp
def test_a_hold_whose_track_processor_cannot_take_the_microphone_is_replayed_into_a_worklet(
    app: AppHarness,
) -> None:
    _live_microphone_without_a_graph(app)
    app.page.evaluate(ATTACH_FAILS_FOR, ["mstp"])
    app.page.evaluate("() => prepareStandbyCaptureGraph()")
    assert app.page.evaluate("() => captureStandbyGraph?.kind") == "mstp"
    x, y = _mic_centre(app)

    app.page.mouse.move(x, y)
    app.page.mouse.down()
    app.page.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && [...nativeRows.values()].some((row) => row.mode === 'hold')",
        timeout=8000,
    )
    app.page.mouse.up()

    app.page.wait_for_function("() => pendingLedgerPress === null && rebuildDock === null", timeout=8000)
    assert app.page.evaluate("() => window.__attachFailures") == 1
    assert app.page.locator("[data-voice-capture-failed]").count() == 0
    assert _open_turns(app) == 0
    assert _listeners(app) == ONE_EACH


def test_a_tap_held_for_the_next_graph_is_not_overwritten_by_another_tap(app: AppHarness) -> None:
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.locator("#hands-free").click()
    app.page.wait_for_function("() => voiceCaptureWasLive")
    app.page.locator("#focus-exit").click()
    app.page.evaluate("() => retireNativeCapture()")
    assert app.page.evaluate("""() => captureGraph === null && voiceCaptureWasLive
        && micTrack?.readyState === "live" && pushToTalk""")
    app.page.evaluate(HOLD_THE_GRAPH_BUILD)

    app.page.evaluate(
        """() => {
            document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "tap"}}));
            document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
        }"""
    )
    first = app.page.evaluate("() => pendingLedgerPress")
    assert first["mode"] == "tap" and first["end"], first  # noqa: PT018
    app.page.locator("#mic").click()
    assert app.page.evaluate("() => pendingLedgerPress?.pressUs") == first["pressUs"]
    assert app.page.locator("#mic").get_attribute("aria-pressed") == "false"
    # Refused, not silent: the owner may already be speaking into it.
    notice = app.page.locator("[data-voice-still-finishing]")
    assert notice.count() == 1
    assert notice.inner_text() == "Still finishing your last recording. Press again in a moment."
    app.page.evaluate("() => { window.__firstRefusal = document.querySelector('[data-voice-still-finishing]'); }")
    app.page.locator("#mic").click()
    assert app.page.evaluate("() => pendingLedgerPress?.pressUs") == first["pressUs"]
    assert notice.count() == 1
    assert app.page.evaluate("() => !window.__firstRefusal.isConnected")
    app.page.evaluate("""() => {
        const replay = replayLedgerPress;
        replayLedgerPress = () => {
            const replaying = pendingLedgerPress?.mode === "tap"
                && pendingLedgerPress.end && ledgerCapture(captureGraph);
            replay();
            if (!replaying) return;
            replayLedgerPress = replay;
            window.__tapAfterReplay = {
                rows: [...nativeRows.values()].map((row) => ({mode: row.mode, ended: row.ended})),
                failureNotices: document.querySelectorAll("[data-voice-capture-failed]").length,
            };
        };
        window.__releaseGraphBuild();
    }""")
    after_replay = app.page.wait_for_function(
        "() => captureGraph !== null && pendingLedgerPress === null && window.__tapAfterReplay",
        timeout=8000,
    ).json_value()
    rows = after_replay["rows"]
    assert rows == [{"mode": "tap", "ended": True}], rows
    assert after_replay["failureNotices"] == 0
    assert _listeners(app) == ONE_EACH


# Needs the track processor: opens on it (`_open(app, "mstp")`) to fail or replace its graph.
@pytest.mark.mstp
def test_a_closed_dock_leaves_the_composer_to_the_dock_that_replaced_it(app: AppHarness) -> None:
    _open(app, "mstp")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)

    result = app.page.evaluate(
        """async () => {
            const composer = document.getElementById("composer");
            rebuildDock.startTyping();
            document.getElementById("text").blur();
            resumeAudioCaptureGraph();
            const handedOver = captureGraph !== null && rebuildDock === null && composer.classList.contains("typing");
            await new Promise((resolve) => setTimeout(resolve, 0));
            return {handedOver, typing: composer.classList.contains("typing")};
        }"""
    )

    assert result == {"handedOver": True, "typing": True}, result
    assert _listeners(app) == ONE_EACH


def test_a_first_graph_that_cannot_be_built_still_leaves_one_dock(app: AppHarness) -> None:
    app.page.add_init_script(
        """(() => {
            const warn = console.warn;
            console.warn = (...args) => {
                if (String(args[0]).includes("graph warm-up failed")) window.__firstGraphFailed = true;
                warn(...args);
            };
            window.AudioContext = class extends window.AudioContext {
                constructor() { throw new DOMException("no audio context today", "NotSupportedError"); }
            };
        })()"""
    )
    app.page.add_init_script(LISTENER_TRACKER)
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.reopen()
    app.page.wait_for_function("() => window.__firstGraphFailed === true", timeout=8000)

    assert app.page.evaluate("() => captureGraph === null && rebuildDock !== null")
    assert _listeners(app) == ONE_EACH


def _hold_through_render_fault(app: AppHarness) -> None:
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    app.page.evaluate("() => prepareStandbyCaptureGraph()")
    x, y = _mic_centre(app)
    app.page.mouse.move(x, y)
    app.page.mouse.down()
    pending = app.page.evaluate("""() => {
      const graph = captureGraph;
      const pending = Boolean(pendingLedgerPress) || [...nativeRows.values()].some(row => !row.promoted);
      window.__faultedRender = graph;
      graph.ledger.renderNode.dispatchEvent(new Event("processorerror"));
      return pending;
    }""")
    assert pending, "the fault did not occur before promotion"
    app.page.wait_for_timeout(450)
    app.page.mouse.up()


def test_worklet_graph_fault_before_promotion_cannot_rebuild_fails_once(app: AppHarness) -> None:
    app.show_debug_notices()
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    app.page.evaluate("() => prepareStandbyCaptureGraph()")
    app.page.evaluate("""() => {
      createCaptureGraph = async () => {throw new Error("no audio graph today")};
    }""")
    x, y = _mic_centre(app)
    app.page.mouse.move(x, y)
    app.page.mouse.down()
    assert app.page.evaluate("() => Boolean(pendingLedgerPress) || [...nativeRows.values()].some(row => !row.promoted)")
    app.page.evaluate("() => captureGraph.ledger.renderNode.dispatchEvent(new Event('processorerror'))")
    app.page.wait_for_timeout(450)
    app.page.mouse.up()
    app.page.locator("[data-voice-capture-failed]").wait_for(timeout=8_000)
    state = app.page.evaluate("""() => ({
      held: pendingLedgerPress, graph: captureGraph !== null, turn: Turn.state,
      pressed: document.getElementById("mic").getAttribute("aria-pressed"),
    })""")
    assert state == {"held": None, "graph": False, "turn": "failed", "pressed": "false"}, state
    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    assert app.page.locator("[data-voice-capture-failed]").count() == 1
    assert _listeners(app) == ONE_EACH


def test_worklet_graph_fault_before_promotion_replays_into_rebuilt_graph(app: AppHarness) -> None:
    _hold_through_render_fault(app)
    app.page.wait_for_function("""() => captureGraph?.kind === 'worklet'
      && captureGraph !== window.__faultedRender && rebuildDock === null && pendingLedgerPress === null
      && [...nativeRows.values()].some(row => row.mode === 'hold' && row.ended)""", timeout=8_000)
    assert app.page.locator("[data-voice-capture-failed]").count() == 0
    assert _open_turns(app) == 0
    assert _listeners(app) == ONE_EACH


def test_worklet_rebuilt_graph_cannot_attach_microphone_fails_once(app: AppHarness) -> None:
    app.show_debug_notices()
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("""() => {
      retireNativeCapture();
      closeCaptureGraph(captureStandbyGraph);
      captureStandbyGraph = null;
    }""")
    app.page.evaluate(ATTACH_FAILS_FOR, ["worklet"])
    x, y = _mic_centre(app)
    app.page.mouse.move(x, y)
    app.page.mouse.down()
    app.page.wait_for_timeout(450)
    app.page.mouse.up()
    app.page.locator("[data-voice-capture-failed]").wait_for(timeout=8_000)
    attempts = app.page.evaluate("() => window.__attachFailures")
    app.page.wait_for_timeout(500)
    state = app.page.evaluate("""() => ({
      held:pendingLedgerPress, graph:captureGraph !== null, turn:Turn.state,
      later:window.__attachFailures,
    })""")
    assert state == {"held": None, "graph": False, "turn": "idle", "later": attempts}, state
    assert app.page.locator("[data-voice-capture-failed]").count() == 1
    assert _listeners(app) == ONE_EACH


def test_worklet_closed_dock_leaves_composer_to_its_replacement(app: AppHarness) -> None:
    _open(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _end(app)
    result = app.page.evaluate("""async () => {
      const composer = document.getElementById("composer");
      rebuildDock.startTyping();
      document.getElementById("text").blur();
      resumeAudioCaptureGraph();
      await activatePreparedCaptureGraph();
      const handedOver = captureGraph !== null && rebuildDock === null && composer.classList.contains("typing");
      await new Promise(resolve => setTimeout(resolve, 0));
      return {handedOver, typing:composer.classList.contains("typing")};
    }""")
    assert result == {"handedOver": True, "typing": True}, result
    assert _listeners(app) == ONE_EACH
