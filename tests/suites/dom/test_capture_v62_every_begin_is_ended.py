"""The v62 wire contract: every `begin` is followed by an `end` (empty if nothing was captured).

However a turn ends on the page, the server holds every reply on a connection while a durable
recording is open on it, so an opening left without its `end` holds the conversation. Each node
drives one way a turn ends and then reads what every channel the page opened carried. A channel
the test itself drops (a network loss) is exempt: nothing more can be sent on it.
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Error as PlaywrightError

from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import (
    CONTINUOUS_INPUT,
    RAMP_MICROPHONE,
    assert_judged_input_had_no_gap,
    route_judging_worker,
)
from tests.suites.dom.test_a_held_turn_before_the_mic_is_ready_is_not_lost import (
    _HELD_MICROPHONE,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_capture_v62_a_composer_draft import DRAFTS_CUT, KEPT_SPY

pytestmark = pytest.mark.dom

_OPEN_BEGINS = """() => (window.__rtc.peers || []).flatMap((peer, p) =>
  (peer.channels || []).map((channel, c) => {
    const turns = (channel.sent || []).map((raw) => {
      try { return JSON.parse(raw); } catch { return {}; }
    }).filter((m) => m.type === 'audio_turn');
    const open = new Set(turns.filter((m) => m.phase === 'begin').map((m) => m.turn_id));
    for (const m of turns) if (m.phase === 'end') open.delete(m.turn_id);
    return {peer: p, channel: c, dropped: channel.__droppedByTest === true, open: [...open],
      phases: turns.map((m) => [m.phase, String(m.turn_id).slice(0, 8)])};
  }))"""

_HELD = """() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true"""


@pytest.fixture
def v62_app(request: pytest.FixtureRequest) -> AppHarness:
    app = cast("AppHarness", request.getfixturevalue("app"))
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    return app


def _live(app: AppHarness) -> None:
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    app.page.evaluate(KEPT_SPY)


def _drafted(app: AppHarness) -> list[dict[str, object]]:
    """Wait for the ledger to cut a draft; the drafts it cut."""
    app.page.wait_for_function(f"() => ({DRAFTS_CUT})().length > 0", timeout=8_000)
    return cast("list[dict[str, object]]", app.page.evaluate(DRAFTS_CUT))


def _hold(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(_HELD, timeout=8_000)


def _end(app: AppHarness, *, cancelled: bool = False) -> None:
    app.page.evaluate(
        """(cancelled) => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", {detail: {cancelled}}))""",
        cancelled,
    )


def _speak(app: AppHarness) -> None:
    app.page.evaluate("() => { void window.__rampMic.play(8_000, 0); }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000", timeout=8_000)


def _every_begin_ended(app: AppHarness) -> None:
    """Wait until no channel the page still owns has an opening without its `end`."""
    try:
        app.page.wait_for_function(
            f"() => ({_OPEN_BEGINS})().every((c) => c.dropped || !c.open.length)",
            timeout=8_000,
        )
    except PlaywrightError:
        pass  # the assertion below names what stayed open
    channels = cast("list[dict[str, object]]", app.page.evaluate(_OPEN_BEGINS))
    unended = [c for c in channels if c["open"] and not c["dropped"]]
    assert not unended, f"a `begin` was left without its `end`: {channels}"


def _hide(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: true});
            Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )


def test_a_hold_with_no_sound_ends_its_opening_and_says_no_sound_reached_the_microphone(
    v62_app: AppHarness,
) -> None:
    """A turn with no non-zero sample is not kept or sent, and the page says no sound reached
    the microphone (spec decisions, "2026-11-26 (push-to-talk enable)", as ruled by the lead):
    the capture is given only zeros here, continuous by construction."""
    v62_app.show_debug_notices()
    route_judging_worker(v62_app)
    v62_app.page.add_init_script(f"({CONTINUOUS_INPUT})(null)")
    _live(v62_app)
    _hold(v62_app)
    # Past the app's 500 ms brief-press allowance: a shorter silent press is a tap and says nothing.
    v62_app.page.wait_for_timeout(800)
    _end(v62_app)
    assert_judged_input_had_no_gap(v62_app, "worklet")
    v62_app.page.locator("[data-voice-no-sound]").wait_for(timeout=8_000)
    _every_begin_ended(v62_app)


def test_a_cancelled_hold_ends_its_opening(v62_app: AppHarness) -> None:
    _live(v62_app)
    _hold(v62_app)
    _speak(v62_app)
    _end(v62_app, cancelled=True)
    _every_begin_ended(v62_app)


def test_a_failed_graph_mid_hold_ends_its_opening_and_letting_the_draft_go_adds_nothing(
    v62_app: AppHarness,
) -> None:
    _live(v62_app)
    _hold(v62_app)
    _speak(v62_app)
    v62_app.page.evaluate("() => captureNode.dispatchEvent(new Event('processorerror'))")
    [draft] = _drafted(v62_app)
    assert draft["disposition"] == "unsent-partial", draft["disposition"]
    _every_begin_ended(v62_app)
    before = len(v62_app.sent())
    v62_app.page.wait_for_function(
        "() => captureRecoveryStore.items().length === 0", timeout=8_000
    )
    v62_app.page.wait_for_timeout(500)
    assert not [m for m in v62_app.sent()[before:] if m.get("type") == "audio_turn"]
    assert v62_app.page.evaluate("() => window.__voicePosts") == []


def test_a_page_hidden_mid_hold_ends_its_opening(v62_app: AppHarness) -> None:
    _live(v62_app)
    _hold(v62_app)
    _speak(v62_app)
    _hide(v62_app)
    _every_begin_ended(v62_app)


def test_a_pagehide_mid_hold_ends_its_opening(v62_app: AppHarness) -> None:
    _live(v62_app)
    _hold(v62_app)
    _speak(v62_app)
    v62_app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")
    _every_begin_ended(v62_app)


def test_a_hang_up_mid_hold_ends_its_opening(v62_app: AppHarness) -> None:
    v62_app.api["/api/voice/disconnect"] = {"ok": True}
    _live(v62_app)
    _hold(v62_app)
    _speak(v62_app)
    v62_app.page.evaluate("() => { void disconnectVoice(); }")
    _every_begin_ended(v62_app)


def test_a_reconnect_mid_hold_ends_the_opening_on_the_new_channel(v62_app: AppHarness) -> None:
    _live(v62_app)
    _hold(v62_app)
    _speak(v62_app)
    before = v62_app.page.evaluate("() => window.__rtc.peers.length")
    v62_app.page.evaluate("() => { window.__rtc.channel().__droppedByTest = true; }")
    v62_app.close_channel()
    v62_app.page.evaluate("() => { startConversation().catch(observeConnectionRejection); }")
    v62_app.page.evaluate("() => window.Reconnect.stop()")
    v62_app.page.wait_for_function("(n) => window.__rtc.peers.length > n", arg=before, timeout=8_000)
    v62_app.await_connection_attempt()
    v62_app.drive("connected")
    v62_app.open_channel()
    _end(v62_app)
    _every_begin_ended(v62_app)


def test_a_press_replayed_after_a_rebuild_ends_its_opening(v62_app: AppHarness) -> None:
    _live(v62_app)
    v62_app.page.evaluate(
        """() => {
            captureNode.dispatchEvent(new Event("processorerror"));
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1, clientY: 200, bubbles: true}));
            void window.__rampMic.play(16_000, 0);
        }"""
    )
    v62_app.page.wait_for_function("() => window.__rampMic.indexNow() >= 16_000", timeout=8_000)
    v62_app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true}))"""
    )
    _drafted(v62_app)
    _every_begin_ended(v62_app)


def test_a_press_before_the_microphone_opens_ends_its_opening(v62_app: AppHarness) -> None:
    v62_app.page.add_init_script(_HELD_MICROPHONE)
    v62_app.reopen()
    v62_app.begin_conversation()
    v62_app.page.wait_for_function(
        """() => window.__rtc.latest() !== null
            && document.getElementById('controls').hidden === false""",
        timeout=8_000,
    )
    v62_app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1, clientY: 200, bubbles: true}))"""
    )
    # The press asks for the microphone and waits for it.
    v62_app.page.wait_for_function(
        "() => window.__micRequests > 0 && captureGraph?.ledger?.waitingForMicrophone", timeout=8_000
    )
    v62_app.page.evaluate("() => window.__releaseMicrophone()")
    v62_app.page.wait_for_function(_HELD, timeout=8_000)
    _speak(v62_app)
    v62_app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true}))"""
    )
    v62_app.open_channel()
    v62_app.drive("connected")
    # The turn reaches the wire first, then ends there or is kept with its card.
    v62_app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'begin')""",
        timeout=8_000,
    )
    v62_app.page.wait_for_function(
        """() => document.querySelector('[data-voice-unsent]') !== null
            || (window.__rtc.channel()?.sent || []).map(JSON.parse)
                .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        timeout=8_000,
    )
    _every_begin_ended(v62_app)


def test_opening_the_composer_mid_hold_ends_its_opening(v62_app: AppHarness) -> None:
    """Typing while still speaking cuts the words as a draft and ends their opening."""
    _live(v62_app)
    v62_app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1, clientY: 200, bubbles: true}))"""
    )
    v62_app.page.wait_for_function(_HELD, timeout=8_000)
    v62_app.page.evaluate("() => { void window.__rampMic.play(80_000, 0); }")
    v62_app.page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000", timeout=8_000)
    v62_app.page.locator("#text-toggle").click()
    try:
        v62_app.page.wait_for_function(
            f"() => ({_OPEN_BEGINS})().every((c) => !c.open.length)", timeout=2_000
        )
    except PlaywrightError:
        pass  # the assertion below names what stayed open
    assert v62_app.page.evaluate("() => window.__rampMic.indexNow() < 80_000")
    channels = cast("list[dict[str, object]]", v62_app.page.evaluate(_OPEN_BEGINS))
    assert not [c for c in channels if c["open"]], f"composer left a `begin` open: {channels}"
    _drafted(v62_app)
