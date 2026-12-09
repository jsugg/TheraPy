"""One v61 dock contact owns the capture across mouse, key and touch input."""

from itertools import permutations
from typing import Literal

import pytest
from playwright.sync_api import Page

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    play,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    V61,
    _prepare,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    dom_browser as dom_browser,
)

pytestmark = [pytest.mark.dom, WORKLET_ONLY, pytest.mark.skipif(not V61, reason="v61 dock")]
Input = Literal["pointer", "keyboard", "touch"]
_INPUTS: tuple[Input, ...] = ("pointer", "keyboard", "touch")


def _setup(app: AppHarness) -> Page:
    page = _prepare(app)
    page.evaluate("""() => {
        const start = window.setTimeout;
        const clear = window.clearTimeout;
        window.__dockHolds = [];
        window.__dockArms = 0;
        document.addEventListener("therapy:voice-arm", () => { ++__dockArms; });
        window.setTimeout = (callback, delay, ...args) => {
            if (delay !== 200 || (callback.name !== "startHeld"
                && !callback.toString().includes('state.phase !== "pending-key"'))) {
                return start(callback, delay, ...args);
            }
            const id = start(() => {}, 60_000);
            __dockHolds.push({id, fire: () => callback(...args), active: true});
            return id;
        };
        window.clearTimeout = id => {
            const hold = __dockHolds.find(candidate => candidate.id === id);
            if (hold) hold.active = false;
            clear(id);
        };
    }""")
    return page


def _input(page: Page, method: Input, down: bool) -> None:
    mic = page.locator("#mic")
    if method == "touch":
        mic.evaluate("""(mic, down) => mic.dispatchEvent(new PointerEvent(down ? "pointerdown" : "pointerup", {
            pointerId: 47, pointerType: "touch", button: 0, isPrimary: true,
            bubbles: true, cancelable: true, buttons: down ? 1 : 0,
        }))""", down)
    elif method == "keyboard":
        if down:
            mic.focus()
            page.keyboard.down("Space")
        else:
            page.keyboard.up("Space")
    elif down:
        mic.hover()
        page.mouse.down()
    else:
        page.mouse.up()


def _fire_holds(page: Page, after: int = 0) -> None:
    page.evaluate("""after => __dockHolds.slice(after).forEach(hold => {
        if (!hold.active) return;
        clearTimeout(hold.id);
        hold.fire();
    })""", after)


def _phase_ids(app: AppHarness, phase: str) -> list[object]:
    return [
        message["turn_id"] for message in app.sent()
        if message.get("type") == "audio_turn" and message.get("phase") == phase
    ]


def _await_samples(app: AppHarness, mode: str) -> None:
    page = app.page
    page.wait_for_function("""mode => captureActive && bufferedTurnMode === mode
        && captureGraph?.node""", arg=mode)
    page.evaluate("() => captureGraph.node.port.postMessage('test:open-input')")
    page.wait_for_function("() => captureActive && capturedChunks.some(chunk => chunk.length)")


def _assert_closed(app: AppHarness, expected: list[object]) -> None:
    wait_for_phase(app, "end", len(expected))
    begins, ends = _phase_ids(app, "begin"), _phase_ids(app, "end")
    for turn_id in ends:
        app.receive({"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
                     "acceptance": "durable_audio", "session_id": "test-session"})
    remaining = app.page.evaluate("() => ({ids: [...audioTurnOutbox.keys()], count: unresolvedAudioTurnCount()})")
    print("Voice IDs", {"begin": begins, "end": ends, "unresolved": remaining})
    assert (begins, ends, remaining) == (expected, expected, {"ids": [], "count": 0})
    assert app.page.locator("#mic").get_attribute("aria-pressed") == "false"
    assert set(_phase_ids(app, "chunk")) == set(expected)


def _play_ramp(app: AppHarness, base: int) -> None:
    play(app, 4_000, base)
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 4_512")


def test_pointer_hold_cannot_replace_a_confirmed_keyboard_hold(app: AppHarness) -> None:
    page = _setup(app)
    _input(page, "keyboard", True)
    _fire_holds(page)
    _await_samples(app, "hold")
    first = page.evaluate("() => audioTurnId")
    _play_ramp(app, 0)

    previous = page.evaluate("() => __dockHolds.length")
    _input(page, "pointer", True)
    _fire_holds(page, previous)
    if page.evaluate("previous => __dockHolds.length > previous", previous):
        page.wait_for_function("first => captureActive && audioTurnId !== first", arg=first)
    assert _phase_ids(app, "begin") == [first]
    _input(page, "pointer", False)
    _play_ramp(app, 4_000)
    _input(page, "keyboard", False)
    _assert_closed(app, [first])
    samples = wire_turns(app)[first]
    assert_whole_ramp(samples, 0, 4_000)
    assert_whole_ramp(samples, 4_000, 4_000)


def test_tap_after_keyboard_stop_starts_a_new_recording(app: AppHarness) -> None:
    page = _setup(app)
    _input(page, "pointer", True)
    _input(page, "pointer", False)
    _await_samples(app, "tap")
    _play_ramp(app, 0)
    first, = _phase_ids(app, "begin")
    _input(page, "keyboard", True)
    _fire_holds(page)
    _input(page, "keyboard", False)
    assert page.locator("#mic").get_attribute("aria-pressed") == "false"
    _assert_closed(app, [first])

    _input(page, "pointer", True)
    _input(page, "pointer", False)
    _await_samples(app, "tap")
    second = page.evaluate("() => audioTurnId")
    assert second != first
    _input(page, "pointer", True)
    _input(page, "pointer", False)
    _assert_closed(app, [first, second])


@pytest.mark.parametrize(("owner", "other"), list(permutations(_INPUTS, 2)))
@pytest.mark.parametrize("mode", ["tap", "hold"])
def test_one_dock_contact_across_input_methods(app: AppHarness, owner: Input, other: Input, mode: str) -> None:
    page = _setup(app)
    _input(page, owner, True)
    if mode == "hold":
        _fire_holds(page)
        _await_samples(app, "hold")
    arms = page.evaluate("() => __dockArms")
    timers = page.evaluate("() => __dockHolds.length")
    original = _phase_ids(app, "begin")

    _input(page, other, True)
    _fire_holds(page, timers)
    _input(page, other, False)
    assert page.evaluate("() => __dockArms") == arms
    assert page.evaluate("() => __dockHolds.length") == timers
    assert _phase_ids(app, "begin") == original
    assert _phase_ids(app, "end") == []

    _input(page, owner, False)
    if mode == "tap":
        _await_samples(app, "tap")
        _input(page, other, True)
        _fire_holds(page)
        _input(page, other, False)
    first, = _phase_ids(app, "begin")
    _assert_closed(app, [first])

    _input(page, other, True)
    if mode == "hold":
        _fire_holds(page)
        _await_samples(app, "hold")
    _input(page, other, False)
    if mode == "tap":
        _await_samples(app, "tap")
        _input(page, owner, True)
        _input(page, owner, False)
    first_again, second = _phase_ids(app, "begin")
    assert first_again == first
    assert second != first
    _assert_closed(app, [first, second])


def test_other_key_cannot_finish_the_confirmed_keyboard_hold(app: AppHarness) -> None:
    page = _setup(app)
    _input(page, "keyboard", True)
    _fire_holds(page)
    _await_samples(app, "hold")
    first, = _phase_ids(app, "begin")

    page.keyboard.down("Enter")
    page.keyboard.up("Enter")
    assert page.evaluate("() => captureActive && bufferedTurnMode === 'hold'")
    assert _phase_ids(app, "end") == []
    _input(page, "keyboard", False)
    _assert_closed(app, [first])
