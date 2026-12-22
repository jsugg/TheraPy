"""A sound test is void only when the runner lost its microphone, never when the page did."""

from __future__ import annotations

from contextlib import suppress

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    hold,
    open_ramp_microphone,
    release,
    void_a_lost_block,
    wait_for_phase,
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

_THE_MICROPHONE_STALLS = """async () => {
  await window.__rampMic.context.suspend();
  await new Promise((resolve) => setTimeout(resolve, 60));
  await window.__rampMic.context.resume();
}"""


def _a_hold_that_is_kept(
    app: AppHarness, *, microphone: bool, page: bool, stalls_before: bool = False,
) -> None:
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
    if microphone:
        app.page.evaluate(_THE_MICROPHONE_STALLS)
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000")
    if page:
        app.page.evaluate("() => { window.__loseAFrame = true; }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 12_000")
    release(app)
    wait_for_phase(app, "end")
    assert wire_turns(app) == {}, "precondition: the page sent the turn live"


def test_a_block_the_microphone_lost_voids_the_test(app: AppHarness) -> None:
    _a_hold_that_is_kept(app, microphone=True, page=False)
    with pytest.raises(pytest.fail.Exception, match="VOID_STIMULUS") as raised:
        void_a_lost_block(app, AssertionError("the turn is not on the wire"))
    declaration = declaration_of(raised.value)
    assert declaration is not None
    assert declaration.evidence["failure"] == "the turn is not on the wire"


@pytest.mark.parametrize("stalls_before", [False, True])
def test_a_block_the_page_lost_stays_red(app: AppHarness, stalls_before: bool) -> None:
    """Red even when the microphone did stall, but before the turn."""
    _a_hold_that_is_kept(app, microphone=False, page=True, stalls_before=stalls_before)
    # When the runner stalls the microphone here too, the rule refuses the void aloud.
    with suppress(AssertionError):
        void_a_lost_block(app, AssertionError("the turn is not on the wire"))


@pytest.mark.parametrize("harm", ["pcm.splice(8_000, 160)", "pcm.fill(0, 8_000, 8_160)", "pcm.splice(0, 4_000)"])
def test_anything_else_the_page_lost_or_added_stays_red(app: AppHarness, harm: str) -> None:
    _a_hold_that_is_kept(app, microphone=True, page=False)
    app.page.evaluate(f"() => {{ const [{{pcm}}] = window.__rampMic.kept; {harm}; }}")
    with pytest.raises(AssertionError, match="RED, not VOID_STIMULUS"):
        void_a_lost_block(app, AssertionError("the turn is not on the wire"))
