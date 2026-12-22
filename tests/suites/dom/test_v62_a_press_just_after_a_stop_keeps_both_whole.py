"""The live quick re-press nodes on v62's turn ledger.

`test_a_re_press_while_a_turn_is_stopping_keeps_both_whole.py` holds them for the
live client and stays unchanged. v62 differs on the wire in two ways that its
unchanged nodes cannot wait through, so these nodes take the live helpers and
assertions and change only those steps:

- v62 sends turn 2 only once turn 1 is acknowledged (`ordered-dispatch.js`), so the
  release node acknowledges turn 1 (`_settled`) before it waits for both turns to settle.
- A cancelled turn's opening closes empty on the wire on both clients, but v62 sends the
  next turn only once the server has answered that empty close, so the cancel nodes
  answer it (`_settled(cancelled=True)`, which also asserts the close is a bare begin and end). They also require the ledger to
  discard the cancelled turn exactly once.
"""

from __future__ import annotations

import json
import math
from typing import cast

import pytest

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    FRAME_SAMPLES,
    RATE,
    WAIT_MS,
    go_live,
    open_ramp_microphone,
    ramp_span,
    whole_from,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.test_a_re_press_while_a_turn_is_stopping_keeps_both_whole import (
    _CLOCK_LATE_SAMPLES,  # pyright: ignore[reportPrivateUsage]
    _assert_pressed_turns,  # pyright: ignore[reportPrivateUsage]
    _run_timeline,  # pyright: ignore[reportPrivateUsage]
    _settled,  # pyright: ignore[reportPrivateUsage]
    _two_turns,  # pyright: ignore[reportPrivateUsage]
    _uses_v62,  # pyright: ignore[reportPrivateUsage]
    _wire_phases,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


def _discarded(app: AppHarness) -> list[str]:
    return cast(
        "list[str]",
        app.page.evaluate(
            """() => window.__captureLedger.workers.flatMap(({effects}) => effects)
            .filter(({type}) => type === "discarded").map(({id}) => id)"""
        ),
    )


@pytest.mark.mstp
def test_a_press_just_after_a_release_sends_both_turns_whole(app: AppHarness) -> None:
    """Pressed again inside the stop's margin but 5 ms past the clock's width plus
    a frame, so every frame belongs to one gesture: both turns are sent whole,
    nothing lost or repeated between them."""
    open_ramp_microphone(app)
    go_live(app)
    assert _uses_v62(app)
    app.page.wait_for_function(
        """() => window.__captureLedger.workers.some(({commands}) =>
            commands.some(({cmd}) => cmd === "native-relay-clock"))""",
        timeout=WAIT_MS,
    )
    width_us = cast(
        "float",
        app.page.evaluate(
            """() => Math.min(...window.__captureLedger.workers.flatMap(({commands}) =>
                commands.filter(({cmd}) => cmd === "native-relay-clock")
                  .map(({lowerUs, upperUs}) => upperUs - lowerUs)))"""
        ),
    )
    marks = _run_timeline(app, gap_ms=math.ceil(width_us / 1000) + 10 + 5)
    settled = _settled(app, 2)
    evidence = json.dumps({"marks": marks, **settled}, sort_keys=True)
    print(f"QUICK_RE_PRESS {evidence}", flush=True)
    assert settled["drafts"] == [], f"a turn was kept unsent: {evidence}"
    measured = _two_turns(app, marks, acknowledged=True)
    _assert_pressed_turns(measured)
    last1 = cast("dict[str, int]", measured["turn1"])["last"]
    first2 = cast("dict[str, int]", measured["turn2"])["first"]
    assert first2 == last1 + 1, f"audio between the turns was dropped: {measured}"


@pytest.mark.mstp
@pytest.mark.parametrize("gap_ms", [0, 10, 50])
def test_a_press_just_after_a_cancel_sends_its_turn_whole(
    app: AppHarness, gap_ms: int
) -> None:
    """Cancelled, then pressed again: the cancelled turn owns no audio, so the
    next one is sent whole, even pressed within the clock's width of the cancel.
    It opens with at most the clock's width plus a frame before its press, so
    little of the cancelled recording can ride along."""
    open_ramp_microphone(app)
    go_live(app)
    assert _uses_v62(app)
    marks = _run_timeline(app, gap_ms=gap_ms, cancel_first=True)
    # The cancelled turn closes empty on the wire.
    settled = _settled(app, 2, cancelled=True)
    discarded = _discarded(app)
    order = wire_turn_order(app)
    turns = wire_turns(app)
    first, last, unbroken = ramp_span(turns.get(order[-1], []))
    evidence = json.dumps(
        {
            "marks": marks,
            "span": [first, last, unbroken],
            "discarded": discarded,
            **settled,
        },
        sort_keys=True,
    )
    print(f"QUICK_PRESS_AFTER_CANCEL {evidence}", flush=True)
    assert settled["drafts"] == [], f"the turn was kept unsent: {evidence}"
    cancelled, pressed = order
    assert discarded == [cancelled], (
        f"the ledger did not discard only the cancel: {evidence}"
    )
    # No PCM: the cancelled turn's opening and its empty close, exactly (R48 6).
    cancelled_wire = list(
        dict.fromkeys(
            (message.get("phase"), message.get("seq"))
            for message in app.sent_on_every_peer()
            if message.get("type") == "audio_turn"
            and message.get("turn_id") == cancelled
        )
    )
    assert cancelled_wire == [("begin", 0), ("end", 1)], (
        f"the cancelled turn's frames: {cancelled_wire} {evidence}"
    )
    assert (pressed, "end") in _wire_phases(app), evidence
    # The ramp is 1-based. The first sample after a press at N is N + 1. The cancel switched the
    # microphone off, so the press hears it from the next frame on.
    heard_from = marks["press2"] + 1 + FRAME_SAMPLES
    assert first <= heard_from, f"the turn lost words after its press: {evidence}"
    assert whole_from(turns[pressed], heard_from), f"the turn has a hole: {evidence}"
    clock = cast("list[dict[str, float]]", settled["clock"])
    width_samples = math.ceil(clock[-1]["widthUs"] * RATE / 1_000_000)
    first_frame_it_may_own = (
        marks["press2"] - width_samples - FRAME_SAMPLES + 1 - _CLOCK_LATE_SAMPLES
    )
    assert first >= first_frame_it_may_own, (
        f"the turn carries audio from before its press: {evidence}"
    )
    assert last >= marks["release2"], (
        f"the turn lost words before its release: {evidence}"
    )


@WORKLET_ONLY
def test_worklet_press_just_after_release_sends_both_whole(app: AppHarness) -> None:
    from tests.suites.dom.test_a_re_press_while_a_turn_is_stopping_keeps_both_whole import (
        test_worklet_press_just_after_release_sends_both_turns_whole as release_then_repress,
    )

    release_then_repress(app)


@WORKLET_ONLY
@pytest.mark.parametrize("gap_ms", [0, 10, 50])
def test_worklet_press_just_after_cancel_sends_whole(app: AppHarness, gap_ms: int) -> None:
    from tests.suites.dom.test_a_re_press_while_a_turn_is_stopping_keeps_both_whole import (
        test_worklet_press_just_after_cancel_sends_its_turn_whole as cancel_then_repress,
    )

    cancel_then_repress(app, gap_ms)
