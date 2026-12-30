"""A sound test is void only when the runner lost its microphone, never when the page did."""

from __future__ import annotations

from contextlib import suppress
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    MissingLiveAudio,
    go_live,
    hold,
    open_ramp_microphone,
    release,
    void_a_lost_block,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.utils.gate_void import declaration_of

pytestmark = [pytest.mark.dom, pytest.mark.mstp, pytest.mark.realtime_audio]

# The page writes the microphone to this track for its audio graph. One 10 ms frame never arrives.
_THE_PAGE_LOSES_A_FRAME = """(() => {
  const Generator = window.MediaStreamTrackGenerator;
  window.MediaStreamTrackGenerator = function (options) {
    const track = new Generator(options), real = track.writable;
    const {readable, writable} = new TransformStream({transform(frame, controller) {
      if (window.__loseAFrame) { window.__loseAFrame = false; frame.close(); }
      else controller.enqueue(frame);
    }});
    void readable.pipeTo(real).catch(() => {});
    Object.defineProperty(track, "writable", {value: writable});
    return track;
  };
})();"""

# Every consumer of the microphone misses the same 80 ms, and the ramp goes on meanwhile.
_THE_MICROPHONE_CAN_DROP = """(() => {
  const Processor = window.MediaStreamTrackProcessor;
  let first = true, from = null;
  window.MediaStreamTrackProcessor = function (options) {
    const real = new Processor(options);
    const microphone = first || window.__captureLedger.clones.includes(options.track);
    first = false;
    if (!microphone) return real;
    const readable = real.readable.pipeThrough(new TransformStream({transform(frame, controller) {
      if (window.__dropSound) from ??= frame.timestamp + 150_000;
      if (from !== null && frame.timestamp >= from && frame.timestamp < from + 80_000) frame.close();
      else controller.enqueue(frame);
    }}));
    return {readable, get discardedFrames() { return real.discardedFrames; }};
  };
})();"""

_THE_MICROPHONE_STALLS = """async () => {
  await window.__rampMic.context.suspend();
  await new Promise((resolve) => setTimeout(resolve, 60));
  await window.__rampMic.context.resume();
}"""


def _a_hold_that_is_kept(
    app: AppHarness, *, microphone: bool, page: bool, stalls_before: bool = False, drops: bool = False,
    before_release: str = "",
) -> None:
    if drops:
        app.page.add_init_script(_THE_MICROPHONE_CAN_DROP)
    if page:
        app.page.add_init_script(_THE_PAGE_LOSES_A_FRAME)
    open_ramp_microphone(app)
    go_live(app)
    if stalls_before:
        app.page.evaluate(_THE_MICROPHONE_STALLS)
        app.page.wait_for_timeout(100)
    hold(app)
    wait_for_phase(app, "begin")
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 4_000")
    if drops:
        app.page.evaluate("() => { window.__dropSound = true; }")
    elif microphone:
        app.page.evaluate(_THE_MICROPHONE_STALLS)
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000")
    if page:
        app.page.evaluate("() => { window.__loseAFrame = true; }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 12_000")
    if before_release:
        app.page.evaluate(before_release)
    release(app)
    wait_for_phase(app, "end")
    assert wire_turns(app) == {}, "precondition: the page sent the turn live"


@pytest.mark.parametrize("drops", [False, True], ids=["stalls", "drops"])
def test_a_block_the_microphone_lost_voids_the_test(app: AppHarness, drops: bool) -> None:
    _a_hold_that_is_kept(app, microphone=True, page=False, drops=drops)
    with pytest.raises(pytest.fail.Exception, match="VOID_STIMULUS") as raised:
        void_a_lost_block(app, MissingLiveAudio("test-session", wire_turn_order(app)[0]))
    declaration = declaration_of(raised.value)
    assert declaration is not None
    hole = cast("dict[str, int]", declaration.evidence["hole"])
    assert (hole["next"] == hole["after"] + 1) is not drops, hole
    assert declaration.evidence["failure"] == "my captured voice message carried no recorded audio"


def test_a_commit_after_the_first_observation_still_proves_recovery(app: AppHarness) -> None:
    _a_hold_that_is_kept(app, microphone=True, page=False, before_release="""() => {
        const store = captureRecoveryStore;
        const flush = store.flush.bind(store);
        const gate = new Promise(resolve => { window.__resumeWrite = resolve; });
        store.flush = () => gate.then(flush);
    }""")
    (turn,) = wire_turn_order(app)
    app.page.evaluate("""id => {
        const store = captureRecoveryStore;
        const items = store.items.bind(store);
        const entry = items().find(item => item.record.id === id);
        if (!entry || entry.durable) throw Error("expected an uncommitted draft");
        store.items = () => {
            store.items = items;
            window.__resumeWrite();
            return items();
        };
    }""", turn)
    with pytest.raises(pytest.fail.Exception, match="VOID_STIMULUS"):
        void_a_lost_block(app, MissingLiveAudio("test-session", turn))
    assert app.page.evaluate("id => captureRecoveryStore.items().some(e => e.durable && e.record.id === id)", turn)


@pytest.mark.parametrize("stalls_before", [False, True])
def test_a_block_the_page_lost_stays_red(app: AppHarness, stalls_before: bool) -> None:
    """Red even when the microphone did stall, but before the turn."""
    _a_hold_that_is_kept(app, microphone=False, page=True, stalls_before=stalls_before)
    # When the runner stalls the microphone here too, the rule refuses the void aloud.
    with suppress(AssertionError):
        void_a_lost_block(app, MissingLiveAudio("test-session", wire_turn_order(app)[0]))


@pytest.mark.parametrize(("harm", "reason"), [
    ("pcm.splice(start + 8_000, 160)", "the page kept what was heard as it was heard"),
    ("pcm.fill(0, start + 8_000, start + 8_160)", "the page kept what was heard as it was heard"),
    ("pcm.splice(0, start + 4_000)", "the page lost nothing else"),
])
def test_anything_else_the_page_lost_or_added_stays_red(app: AppHarness, harm: str, reason: str) -> None:
    _a_hold_that_is_kept(app, microphone=True, page=False, before_release="""() => {
        const retain = captureRecoveryStore.retain.bind(captureRecoveryStore);
        captureRecoveryStore.retain = effect => {
            const pcm = Array.from(effect.pcm);
            const start = pcm.indexOf(-1);
            if (start < 0) throw Error("missing ramp before corruption");
            __HARM__;
            return retain({...effect, pcm: new Int16Array(pcm)});
        };
    }""".replace("__HARM__", harm))
    try:
        with pytest.raises(AssertionError, match="RED, not VOID_STIMULUS") as red:
            void_a_lost_block(app, MissingLiveAudio("test-session", wire_turn_order(app)[0]))
    except pytest.fail.Exception:
        pytest.fail(f"microphone gap excused damaged recording: {harm}")
    assert '"the same recording was accepted or saved": true' in str(red.value)
    assert f'"{reason}": false' in str(red.value)


@pytest.mark.parametrize("status", [422, 202])
def test_only_an_accepted_upload_can_replace_the_released_recording(app: AppHarness, status: int) -> None:
    _a_hold_that_is_kept(app, microphone=True, page=False)
    (turn,) = wire_turn_order(app)
    failure = MissingLiveAudio("test-session", turn)
    app.page.evaluate("""() => {
        const items = captureRecoveryStore.items();
        captureRecoveryStore.items = () => items.map(entry => ({...entry, durable: false}));
    }""")
    with pytest.raises(AssertionError, match="the same recording was accepted or saved"):
        void_a_lost_block(app, failure)
    url = f"/api/sessions/test-session/voice-turns/{turn}"
    app.page.route(f"**{url}", lambda route: route.fulfill(status=status))
    app.page.evaluate("""async url => {
        const [{pcm}] = __rampMic.kept;
        captureRecoveryStore.items = () => [];
        await fetch(url, {method: 'POST', body: new Int16Array(pcm)});
    }""", url)
    if status == 202:
        with pytest.raises(pytest.fail.Exception, match="VOID_STIMULUS"):
            void_a_lost_block(app, failure)
    else:
        with pytest.raises(AssertionError, match="RED, not VOID_STIMULUS"):
            void_a_lost_block(app, failure)
