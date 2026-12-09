"""A silent press is told quietly, if at all.

Real browser, real v62 app, a real pointer on `#mic`, the ramp microphone's exact zeros. Owner
report on 6d2db194b (Android): a quick tap on the mic left a five-line no-sound notice in the
chat for good. A press too short to have said anything says nothing; a held silent press gets a
one-line notice that leaves after `NO_SOUND_NOTICE_MS`.
"""

from __future__ import annotations

import time
from typing import cast

import pytest

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.ramp_microphone import (
    assert_judged_input_had_no_gap,
    feed_continuous_input,
    go_live,
    open_ramp_microphone,
    wait_for_phase,
)

pytestmark = pytest.mark.dom

_NO_SOUND = "[data-voice-no-sound]"
_NOTICE_MS = 4_000


@pytest.fixture(params=CAPTURE_KIND_PARAMS)
def producer(request: pytest.FixtureRequest) -> str:
    return cast("str", request.param)


def _live(app: AppHarness, producer: str) -> None:
    open_ramp_microphone(app)
    use_capture_kind(app, producer)
    feed_continuous_input(app)
    go_live(app, producer)


def _microphone_ran(app: AppHarness, seconds: float) -> None:
    start = app.page.evaluate("() => window.__rampMic.context.currentTime")
    app.page.wait_for_function(
        "(until) => window.__rampMic.context.currentTime >= until",
        arg=start + seconds,
        timeout=int(seconds * 1000) + 8_000,
    )


def _press(app: AppHarness, seconds: float, *, by_audio: bool) -> None:
    box = app.page.locator("#mic").bounding_box()
    assert box is not None
    app.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    app.page.mouse.down()
    if by_audio:
        _microphone_ran(app, seconds)
    else:
        time.sleep(seconds)
    app.page.mouse.up()


def _settled(app: AppHarness, ends: int) -> None:
    wait_for_phase(app, "end", count=ends)
    app.page.wait_for_function("() => !nativeRows.size", timeout=8_000)


def test_a_quick_silent_tap_shows_no_notice(app: AppHarness, producer: str) -> None:
    """Observation window: a 300 ms press (past the 200 ms hold decision) with no sound, through
    its end. Reds when any no-sound or capture-failed notice appears."""
    _live(app, producer)
    _press(app, 0.3, by_audio=False)
    assert_judged_input_had_no_gap(app, producer)
    _settled(app, 1)
    app.page.wait_for_timeout(500)
    assert app.page.locator(_NO_SOUND).count() == 0
    assert app.page.locator("[data-voice-capture-failed]").count() == 0
    assert app.page.locator("[data-voice-unsent]").count() == 0


def test_a_held_silent_press_says_so_in_one_line_and_the_notice_leaves(
    app: AppHarness, producer: str
) -> None:
    """Observation window: two 1.2 s silent holds about 2 s apart, until the notice leaves. Reds
    when the notice is not the one-line text, when the second notice does not replace the first,
    when a stale timer from the first removes the second early, or when it is still in the chat
    well after `_NOTICE_MS`."""
    app.show_debug_notices()
    _live(app, producer)
    _press(app, 1.2, by_audio=True)
    assert_judged_input_had_no_gap(app, producer)
    notice = app.page.locator(_NO_SOUND)
    notice.wait_for(timeout=8_000)
    assert notice.inner_text().strip() == "No sound heard."
    assert notice.inner_text().strip() == app.page.evaluate(
        "() => I18n.t('voiceNoSound')"
    )
    _settled(app, 1)

    app.page.wait_for_timeout(1_000)
    _press(app, 1.2, by_audio=True)
    assert_judged_input_had_no_gap(app, producer, 2)
    app.page.wait_for_function(
        f"() => document.querySelectorAll('{_NO_SOUND}').length === 1"
        " && !nativeRows.size",
        timeout=8_000,
    )
    second_at = time.monotonic()
    # The first notice's own deadline passes here; the second must outlive it.
    app.page.wait_for_timeout(_NOTICE_MS - 1_500)
    assert notice.count() == 1, "a stale timer removed the newer notice"
    notice.wait_for(state="detached", timeout=_NOTICE_MS + 3_000)
    assert time.monotonic() - second_at >= (_NOTICE_MS - 1_000) / 1000
