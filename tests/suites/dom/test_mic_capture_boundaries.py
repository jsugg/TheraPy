"""The track-processor producer's pure rules, run in Chromium.

`mic-capture-boundaries.js` decides which microphone frames belong to a run from
capture time, never from read time, and `mic-capture-pcm.js` turns frames into
the capture format. Each case drives them with a simulated source whose true
capture clock is known, so a classification can be checked against the truth.
"""

from __future__ import annotations

import json
from typing import Final, cast

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

# A simulated 10 ms-frame source. Frame k is captured over [k*10, k*10+10) ms of
# the capture clock, which sits TRUE_OFFSET_MS behind the epoch clock; `read`
# models the worker reading it at an epoch time, and whether that read waited.
_SOURCE: Final = """
const boundaries = await import('/capture-v61/mic-capture-boundaries.js');
const TRUE_OFFSET_MS = 5_000_000;
const FRAME_MS = 10;
const captureStartMs = (k) => TRUE_OFFSET_MS + k * FRAME_MS;
const deliveredAtMs = (k) => captureStartMs(k) + FRAME_MS + 1;
const source = (options = {}) => {
  const timeline = new boundaries.SourceTimeline({
    clockEvidence: {
      lowerUs: TRUE_OFFSET_MS * 1000,
      upperUs: (TRUE_OFFSET_MS + 11) * 1000,
    },
    ...options,
  });
  return {
    timeline,
    read(k, readAtMs = deliveredAtMs(k), { waited = true, run = null } = {}) {
      const record = timeline.observeFrame(
        { timestampUs: k * FRAME_MS * 1000, durationUs: FRAME_MS * 1000,
          readAtUs: readAtMs * 1000, waited },
        k,
      );
      if (run) run.offer(record);
      return record;
    },
  };
};
const drain = (run, nowMs, into) => {
  const { emit, done } = run.advance(nowMs);
  into.push(...emit);
  return done;
};
"""


def _run(page: Page, body: str) -> dict[str, object]:
    script = f"async () => {{ {_SOURCE}\n{body} }}"
    return cast("dict[str, object]", page.evaluate(script))


def _contiguous(frames: list[int]) -> bool:
    return frames == list(range(frames[0], frames[0] + len(frames))) if frames else True


def test_the_clock_never_maps_a_frame_before_it_was_captured(static_page: Page) -> None:
    result = _run(
        static_page,
        """
        const clock = new boundaries.CaptureClock();
        const offsets = [
          (clock.setEvidence({lowerUs: 0, upperUs: 40_000}), clock.offsetUs),
          (clock.setEvidence({lowerUs: 0, upperUs: 11_500}), clock.offsetUs),
          (clock.setEvidence({lowerUs: 0, upperUs: 250_000}), clock.offsetUs),
        ];
        return { offsets, mapped: clock.map(1_030_000) };
        """,
    )
    offsets = cast("list[int]", result["offsets"])
    # The true offset here is 0: every estimate is at or above it and never grows.
    assert offsets == [40_000, 11_500, 11_500]
    assert all(offset >= 0 for offset in offsets)
    assert result["mapped"] == 1_041_500


def test_neither_a_cold_nor_a_steady_reader_can_supply_clock_evidence(
    static_page: Page,
) -> None:
    """A read pattern cannot supply the missing producer-clock lower bound."""
    result = _run(
        static_page,
        """
        const cold = source({clockEvidence:null});
        let now = deliveredAtMs(300);
        // A drain where every read happens to wait, as a busy thread can make it.
        for (let k = 0; k < 300; k += 1) cold.read(k, now += 0.5, { waited: true });
        const steady = source({clockEvidence:null});
        const anchoredAt = [];
        for (let k = 0; k < 10; k += 1) {
          steady.read(k);
          anchoredAt.push(steady.timeline.anchored);
        }
        return { cold: cold.timeline.anchored, anchoredAt };
        """,
    )
    assert result["cold"] is False
    assert result["anchoredAt"] == [False] * 10


def test_frames_captured_after_the_press_but_read_before_the_command_are_kept(
    static_page: Page,
) -> None:
    """A press lands while the reader is 2 s behind and the command arrives late."""
    result = _run(
        static_page,
        """
        const s = source();
        for (let k = 0; k < 200; k += 1) s.read(k);
        // Stalled: frames 200..419 sit in the queue; the press is at frame 250.
        // Reads and messages are separate tasks, so the start queued during the
        // stall is handled early in the drain, not after it.
        const pressMs = captureStartMs(250);
        let now = deliveredAtMs(420);
        for (let k = 200; k < 261; k += 1) s.read(k, now += 0.05, { waited: false });
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: pressMs, receivedAtMs: now,
        });
        run.bind(s.timeline);
        const emitted = [];
        drain(run, now, emitted);
        for (let k = 261; k < 421; k += 1) {
          s.read(k, now += 0.05, { waited: k % 9 === 0, run });
          drain(run, now, emitted);
        }
        for (let k = 421; k < 430; k += 1) {
          s.read(k, deliveredAtMs(k), { run });
          drain(run, deliveredAtMs(k), emitted);
        }
        return { emitted };
        """,
    )
    emitted = cast("list[int]", result["emitted"])
    assert _contiguous(emitted), emitted
    # From 100 ms before the press (frame 240), plus at most the clock's late
    # error: one frame and the delivery latency of the anchoring read.
    assert 236 <= emitted[0] <= 240, emitted[:3]
    assert emitted[-1] == 429


def test_the_start_boundary_holds_while_a_reader_is_still_behind_it(
    static_page: Page,
) -> None:
    """Frames read after the start resolved but captured before it stay out."""
    result = _run(
        static_page,
        """
        const s = source();
        for (let k = 0; k < 100; k += 1) s.read(k);
        // The press is at frame 300, but the reader stalls at frame 100 and the
        // start is resolved before the backlog in front of the press is read.
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(300), receivedAtMs: deliveredAtMs(320),
        });
        run.bind(s.timeline);
        const emitted = [];
        drain(run, deliveredAtMs(320), emitted);
        let now = deliveredAtMs(320);
        for (let k = 100; k < 330; k += 1) {
          s.read(k, now += 0.05, { waited: false, run });
          drain(run, now, emitted);
        }
        return { emitted };
        """,
    )
    emitted = cast("list[int]", result["emitted"])
    assert _contiguous(emitted), emitted
    assert 286 <= emitted[0] <= 290, emitted[:3]
    assert emitted[-1] == 329


def test_a_known_clock_preserves_the_start_through_a_cold_backlog(
    static_page: Page,
) -> None:
    """An independent bound keeps every post-margin frame despite late reads."""
    result = _run(
        static_page,
        """
        const s = source();
        // A cold worker: the first 50 frames are read 300 ms late, all at once.
        let now = deliveredAtMs(80);
        for (let k = 0; k < 50; k += 1) s.read(k, now += 0.1, { waited: false });
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(40), receivedAtMs: now,
        });
        run.bind(s.timeline);
        const emitted = [];
        // Reader delay does not postpone or alter the independent mapping.
        drain(run, now + boundaries.CONFIRMATION_TIMEOUT_MS, emitted);
        return { emitted, anchored: s.timeline.anchored };
        """,
    )
    emitted = cast("list[int]", result["emitted"])
    assert result["anchored"] is True
    assert _contiguous(emitted), emitted
    assert emitted[0] <= 30, "the bounded clock dropped audio after the margin"
    assert emitted[-1] == 49


def test_a_stop_keeps_every_frame_captured_before_it_through_a_backlog(
    static_page: Page,
) -> None:
    """Completion is proven by the data read, not by any wait during the drain."""
    result = _run(
        static_page,
        """
        const s = source();
        for (let k = 0; k < 100; k += 1) s.read(k);
        const run = new boundaries.CaptureRunWindow({
          run: 3, atMs: captureStartMs(100), receivedAtMs: deliveredAtMs(99),
        });
        run.bind(s.timeline);
        const emitted = [];
        for (let k = 100; k < 150; k += 1) {
          s.read(k, deliveredAtMs(k), { run });
          drain(run, deliveredAtMs(k), emitted);
        }
        // Released at frame 180 while the reader stalls from frame 150 to 260;
        // reads in the drain sometimes wait, as a busy worker makes them.
        const releaseMs = captureStartMs(180);
        let now = deliveredAtMs(260);
        run.requestStop({ atMs: releaseMs, receivedAtMs: now, stop: 7 });
        let done = null;
        let doneAfter = null;
        for (let k = 150; !done && k < 261; k += 1) {
          s.read(k, now += 0.05, { waited: k % 7 === 0, run });
          done = drain(run, now, emitted);
          if (done) doneAfter = k;
        }
        return { emitted, done, doneAfter };
        """,
    )
    emitted = cast("list[int]", result["emitted"])
    assert result["done"] == {"tail": "confirmed", "gaps": 0, "stop": 7}
    # Completed only once it read a frame mapped past release + 100 ms.
    assert result["doneAfter"] == 189
    assert _contiguous(emitted), emitted
    assert emitted[0] <= 100
    # Every frame captured before the release, plus at most the margin after it.
    assert 180 <= emitted[-1] <= 190, emitted[-3:]


def test_a_pending_read_never_confirms_producer_completion(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
        const s = source();
        for (let k = 0; k < 20; k += 1) s.read(k);
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(10), receivedAtMs: deliveredAtMs(19),
        });
        run.bind(s.timeline);
        const emitted = [];
        drain(run, deliveredAtMs(19), emitted);
        const stopMs = captureStartMs(20);
        run.requestStop({ atMs: stopMs, receivedAtMs: stopMs, stop: 1 });
        const due = stopMs + boundaries.BOUNDARY_MARGIN_MS + 10;
        s.timeline.observeIdle(due - 0.5);
        const early = drain(run, due + 30, emitted);
        s.timeline.observeIdle(due);
        const onTime = drain(run, due + 30, emitted);
        const bound = stopMs + boundaries.CONFIRMATION_TIMEOUT_MS;
        s.timeline.observeIdle(due, bound);
        return { early, onTime, emitted, atBound: drain(run, bound, emitted) };
        """,
    )
    assert result["early"] is None
    assert result["onTime"] is None
    assert result["atBound"] == {"tail": "unconfirmed", "gaps": 0, "stop": 1}
    assert cast("list[int]", result["emitted"])[-1] == 19


def test_a_stale_frame_then_silence_does_not_confirm_a_tail(static_page: Page) -> None:
    """P5: the read that went idle had just delivered a frame 255 ms late."""
    result = _run(
        static_page,
        """
        const s = source();
        const stopMs = captureStartMs(100);
        for (let k = 0; k < 85; k += 1) s.read(k);
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(10), receivedAtMs: deliveredAtMs(84),
        });
        run.bind(s.timeline);
        const emitted = [];
        drain(run, deliveredAtMs(84), emitted);
        run.requestStop({ atMs: stopMs, receivedAtMs: stopMs, stop: 1 });
        // Captured at T - 150, delivered at T + 105, then nothing until T + 300.
        s.read(85, stopMs + 105, { waited: true, run });
        drain(run, stopMs + 105, emitted);
        s.timeline.observeIdle(stopMs + 111);
        return { done: drain(run, stopMs + 131, emitted), last: emitted.at(-1) };
        """,
    )
    assert result["done"] is None, (
        f"an idle reader behind a stale frame confirmed: {result}"
    )


def test_slow_progress_past_the_safety_bound_does_not_end_the_tail(
    static_page: Page,
) -> None:
    """P6: the reader is still draining frames from before the release at +2 s."""
    result = _run(
        static_page,
        """
        const s = source();
        for (let k = 0; k < 100; k += 1) s.read(k);
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(50), receivedAtMs: deliveredAtMs(99),
        });
        run.bind(s.timeline);
        const emitted = [];
        drain(run, deliveredAtMs(99), emitted);
        const stopMs = captureStartMs(300);
        run.requestStop({ atMs: stopMs, receivedAtMs: stopMs, stop: 1 });
        // A slow reader: one frame every 20 ms, all of them from before the stop.
        let done = null;
        let k = 100;
        for (let now = stopMs; now <= stopMs + 2000; now += 20, k += 1) {
          s.read(k, now, { waited: false, run });
          done = drain(run, now, emitted);
          if (done) break;
        }
        return { done, lastRead: k, emitted: emitted.length };
        """,
    )
    assert result["done"] is None, f"the tail ended while its backlog drained: {result}"


def test_a_tail_that_cannot_be_confirmed_ends_at_the_safety_bound(
    static_page: Page,
) -> None:
    """The source went quiet before stop + M: idle through the bound ends the tail."""
    result = _run(
        static_page,
        """
        const s = source();
        for (let k = 0; k < 30; k += 1) s.read(k);
        const run = new boundaries.CaptureRunWindow({
          run: 2, atMs: captureStartMs(10), receivedAtMs: deliveredAtMs(29),
        });
        run.bind(s.timeline);
        const emitted = [];
        drain(run, deliveredAtMs(29), emitted);
        const receivedMs = deliveredAtMs(29) + 1;
        run.requestStop({ atMs: receivedMs, receivedAtMs: receivedMs, stop: 4 });
        const bound = receivedMs + boundaries.CONFIRMATION_TIMEOUT_MS;
        // The worker's probe: one read, first seen pending 10 ms after the stop.
        const seenMs = receivedMs + 10;
        s.timeline.observeIdle(seenMs, bound - 1);
        const before = drain(run, bound - 1, emitted);
        s.timeline.observeIdle(seenMs, bound);
        const at = drain(run, bound, emitted);
        return { before, at, emitted };
        """,
    )
    emitted = cast("list[int]", result["emitted"])
    assert result["before"] is None
    assert result["at"] == {"tail": "unconfirmed", "gaps": 0, "stop": 4}
    assert emitted[-1] == 29, "the safety bound dropped frames already read"


def test_a_reader_never_seen_idle_ends_only_at_the_hard_cap(static_page: Page) -> None:
    result = _run(
        static_page,
        """
        const s = source();
        for (let k = 0; k < 30; k += 1) s.read(k);
        const run = new boundaries.CaptureRunWindow({
          run: 2, atMs: captureStartMs(10), receivedAtMs: deliveredAtMs(29),
        });
        run.bind(s.timeline);
        const emitted = [];
        drain(run, deliveredAtMs(29), emitted);
        const receivedMs = deliveredAtMs(29) + 1;
        run.requestStop({ atMs: receivedMs, receivedAtMs: receivedMs, stop: 4 });
        const cap = receivedMs + boundaries.TAIL_HARD_CAP_MS;
        return {
          atBound: drain(run, receivedMs + boundaries.CONFIRMATION_TIMEOUT_MS, emitted),
          beforeCap: drain(run, cap - 1, emitted),
          atCap: drain(run, cap, emitted),
          emitted,
        };
        """,
    )
    assert result["atBound"] is None, (
        "a wall-time bound ended a tail with no idle proof"
    )
    assert result["beforeCap"] is None
    assert result["atCap"] == {"tail": "unconfirmed", "gaps": 0, "stop": 4}
    assert cast("list[int]", result["emitted"])[-1] == 29


def test_a_source_that_ends_completes_its_run_at_once(static_page: Page) -> None:
    result = _run(
        static_page,
        """
        const s = source();
        for (let k = 0; k < 10; k += 1) s.read(k);
        const run = new boundaries.CaptureRunWindow({
          run: 5, atMs: captureStartMs(5), receivedAtMs: deliveredAtMs(9),
        });
        run.bind(s.timeline);
        const emitted = [];
        drain(run, deliveredAtMs(9), emitted);
        run.endSource();
        const open = drain(run, deliveredAtMs(9) + 1, emitted);
        const stopMs = deliveredAtMs(9) + 2;
        run.requestStop({ atMs: stopMs, receivedAtMs: stopMs, stop: 9 });
        return { open, done: drain(run, stopMs, emitted) };
        """,
    )
    assert result["open"] is None, "a run ended without being stopped"
    assert result["done"] == {"tail": "ended", "gaps": 0, "stop": 9}


# Run 1 is released at frame 100 while the reader stalls at frame 100; run 2 is
# pressed at frame SECOND_PRESS, before the backlog drains. Each read is offered
# to both.
_SUCCESSOR: Final = """
const s = source();
for (let k = 0; k < 100; k += 1) s.read(k);
const first = new boundaries.CaptureRunWindow({
  run: 1, atMs: captureStartMs(20), receivedAtMs: deliveredAtMs(99),
});
first.bind(s.timeline);
const firstOut = [];
drain(first, deliveredAtMs(99), firstOut);
first.requestStop({ atMs: captureStartMs(100), receivedAtMs: deliveredAtMs(130), stop: 1 });
const second = new boundaries.CaptureRunWindow({
  run: 2, atMs: captureStartMs(SECOND_PRESS), receivedAtMs: deliveredAtMs(130),
});
second.follow(first);
const secondTimeline = SECOND_SOURCE ? source().timeline : s.timeline;
second.bind(secondTimeline);
const secondOut = [];
let heldWhileFirstOpen = 0;
let now = deliveredAtMs(130);
for (let k = 100; k < 200; k += 1) {
  // The backlog up to frame 130 drains at once; then the reader keeps pace.
  const readAtMs = k <= 130 ? (now += 0.05) : deliveredAtMs(k);
  const caughtUp = k > 130;
  const record = s.read(k, readAtMs, { waited: caughtUp || k % 9 === 0, run: first });
  second.offer(SECOND_SOURCE
    ? secondTimeline.observeFrame(
      { timestampUs: k * FRAME_MS * 1000, durationUs: FRAME_MS * 1000,
        readAtUs: readAtMs * 1000, waited: caughtUp },
      k,
    )
    : record);
  drain(first, readAtMs, firstOut);
  drain(second, readAtMs, secondOut);
  if (!first.complete) heldWhileFirstOpen += secondOut.length;
}
return { firstOut, secondOut, heldWhileFirstOpen, done: first.complete };
"""


def _successor(
    page: Page,
    *,
    second_press: int,
    second_source: bool,
    lower_delta_ms: int = 0,
    upper_delta_ms: int = 11,
) -> dict[str, object]:
    script = _SUCCESSOR.replace("SECOND_PRESS", str(second_press)).replace(
        "SECOND_SOURCE", "true" if second_source else "false"
    )
    evidence = f"{{clockEvidence:{{lowerUs:(TRUE_OFFSET_MS+({lower_delta_ms}))*1000,upperUs:(TRUE_OFFSET_MS+({upper_delta_ms}))*1000}}}}"
    script = script.replace("source()", "source(" + evidence + ")")
    return _run(page, script)


def _assert_first_run_whole(result: dict[str, object]) -> list[int]:
    first_out = cast("list[int]", result["firstOut"])
    assert result["done"] is True
    assert result["heldWhileFirstOpen"] == 0, (
        "the successor emitted before its predecessor"
    )
    assert _contiguous(first_out), first_out
    assert first_out[0] <= 20
    # Released at frame 100: every frame before it, plus at most the margin after it.
    assert 99 <= first_out[-1] <= 110, first_out[-3:]
    return first_out


def test_a_successor_pressed_after_the_margin_starts_at_its_own_boundary(
    static_page: Page,
) -> None:
    """Nothing between the predecessor's end and this press less M is taken."""
    result = _successor(static_page, second_press=125, second_source=False)
    first_out = _assert_first_run_whole(result)
    second_out = cast("list[int]", result["secondOut"])
    assert _contiguous(second_out), second_out
    assert second_out[0] > first_out[-1], (first_out[-3:], second_out[:3])
    # From 100 ms before the press (frame 115), less the clock's late error.
    assert 112 <= second_out[0] <= 115, second_out[:3]
    assert second_out[-1] == 199


def test_a_successor_pressed_within_the_margin_starts_right_after_its_predecessor(
    static_page: Page,
) -> None:
    """Frames neither gesture owns stay with the predecessor, inside its margin."""
    result = _successor(static_page, second_press=105, second_source=False)
    first_out = _assert_first_run_whole(result)
    second_out = cast("list[int]", result["secondOut"])
    assert first_out[-1] == 102, first_out[-3:]
    assert second_out == list(range(103, 200)), second_out[:3]


def test_review_a_quick_successor_owns_its_opening_words(static_page: Page) -> None:
    result = _successor(
        static_page, second_press=105, second_source=False,
        lower_delta_ms=0, upper_delta_ms=0,
    )
    first = cast("list[int]", result["firstOut"])
    second = cast("list[int]", result["secondOut"])
    assert first[-1] == 104, first[-10:]
    assert second == list(range(105, 200)), second[:10]


# The clock interval is 33 ms wide; the true offset is its lower end.
_WIDE_CLOCK: Final = (
    "{clockEvidence:{lowerUs:TRUE_OFFSET_MS*1000,upperUs:(TRUE_OFFSET_MS+33)*1000}}"
)


def test_a_press_after_a_cancelled_run_has_cut_keeps_every_frame_it_may_own(
    static_page: Page,
) -> None:
    """A cancel at frame 100, then a press 80 ms later that reaches the worker only
    after the cancelled run has cut: the press starts at the first frame it may
    own (frame 104 ends at 1050 ms, or as late as 1083 ms), not after the frames
    the cancelled run kept, and nothing of the cancelled run before that."""
    result = _run(
        static_page,
        f"""
        const s=source({_WIDE_CLOCK});
        for(let k=0;k<100;k++)s.read(k);
        const first=new boundaries.CaptureRunWindow({{
          run:1,atMs:captureStartMs(20),receivedAtMs:deliveredAtMs(99),
        }});
        first.bind(s.timeline);
        const a=[];
        drain(first,deliveredAtMs(99),a);
        first.requestStop({{atMs:captureStartMs(100),receivedAtMs:deliveredAtMs(100),discard:true}});
        let k=100;
        for(;!first.complete;k++){{s.read(k,deliveredAtMs(k),{{run:first}});drain(first,deliveredAtMs(k),a);}}
        const second=new boundaries.CaptureRunWindow({{
          run:2,atMs:captureStartMs(108),receivedAtMs:deliveredAtMs(k),
        }});
        second.follow({{timeline:s.timeline,lastTimestampUs:first.lastEmitted?.timestampUs??null,
          stop:first.stop,sealAtMs:first.sealAtMs}});
        second.bind(s.timeline);
        const b=[];
        let done=null;
        for(;k<200;k++){{
          s.read(k,deliveredAtMs(k),{{run:second}});
          if(k===171)second.requestStop({{atMs:captureStartMs(170),receivedAtMs:deliveredAtMs(171)}});
          done??=drain(second,deliveredAtMs(k),b);
        }}
        return {{a,b,tail:done?.tail??null}};
        """,
    )
    a = cast("list[int]", result["a"])
    b = cast("list[int]", result["b"])
    assert a[-1] >= 104, f"the cancelled run cut before the press: {result}"
    assert b[0] == 104, f"the press did not start at its first own frame: {result}"
    assert _contiguous(b), result
    assert result["tail"] == "confirmed", result


def test_a_press_after_a_kept_run_has_cut_past_it_is_not_sent_short(
    static_page: Page,
) -> None:
    """As above, but the stopped run keeps its audio (a hang-up draft): frames the
    press may own stay with that run, so the press is kept for review rather
    than sent without them."""
    result = _run(
        static_page,
        f"""
        const s=source({_WIDE_CLOCK});
        for(let k=0;k<100;k++)s.read(k);
        const first=new boundaries.CaptureRunWindow({{
          run:1,atMs:captureStartMs(20),receivedAtMs:deliveredAtMs(99),
        }});
        first.bind(s.timeline);
        const a=[];
        drain(first,deliveredAtMs(99),a);
        first.requestStop({{atMs:captureStartMs(100),receivedAtMs:deliveredAtMs(100)}});
        let k=100;
        for(;!first.complete;k++){{s.read(k,deliveredAtMs(k),{{run:first}});drain(first,deliveredAtMs(k),a);}}
        const second=new boundaries.CaptureRunWindow({{
          run:2,atMs:captureStartMs(108),receivedAtMs:deliveredAtMs(k),
        }});
        second.follow({{timeline:s.timeline,lastTimestampUs:first.lastEmitted?.timestampUs??null,
          stop:first.stop,sealAtMs:first.sealAtMs}});
        second.bind(s.timeline);
        const b=[];
        let done=null;
        for(;k<200;k++){{
          s.read(k,deliveredAtMs(k),{{run:second}});
          if(k===171)second.requestStop({{atMs:captureStartMs(170),receivedAtMs:deliveredAtMs(171)}});
          done??=drain(second,deliveredAtMs(k),b);
        }}
        return {{a,b,tail:done?.tail??null}};
        """,
    )
    a = cast("list[int]", result["a"])
    b = cast("list[int]", result["b"])
    assert a[-1] >= 104, f"the kept run cut before the press: {result}"
    assert not set(a).intersection(b), result
    assert result["tail"] == "unconfirmed", f"the press was sent short: {result}"


@pytest.mark.parametrize(
    ("gap_ms", "both_owned", "last_a"),
    [(32, True, None), (41.9, True, None), (42, False, 100), (52, False, 101)],
)
def test_a_release_splits_unless_a_frame_may_belong_to_both_presses(
    static_page: Page, gap_ms: float, both_owned: bool, last_a: int | None
) -> None:
    """Released 1 ms into frame 100, pressed `gap_ms` later. Frame 100 may be the
    released turn's; its latest end is 1043 ms, so below a 42 ms gap it may be
    the next press's too and both turns are kept for review. From 42 ms on the
    turns split with nothing lost, repeated or dropped between them."""
    result = _run(
        static_page,
        f"""
        const s=source({_WIDE_CLOCK});
        for(let k=0;k<100;k++)s.read(k);
        const first=new boundaries.CaptureRunWindow({{
          run:1,atMs:captureStartMs(20),receivedAtMs:deliveredAtMs(99),
        }});
        first.bind(s.timeline);
        const a=[],b=[];
        drain(first,deliveredAtMs(99),a);
        const stopMs=captureStartMs(100)+1;
        const pressMs=stopMs+{gap_ms};
        first.requestStop({{atMs:stopMs,receivedAtMs:deliveredAtMs(100),awaitSeal:true}});
        const second=new boundaries.CaptureRunWindow({{
          run:2,atMs:pressMs,receivedAtMs:deliveredAtMs(105),
        }});
        second.follow(first);
        second.bind(s.timeline);
        first.sealStop(pressMs);
        let aDone=null,bDone=null;
        for(let k=100;k<200;k++){{
          second.offer(s.read(k,deliveredAtMs(k),{{run:first}}));
          aDone??=drain(first,deliveredAtMs(k),a);
          if(k===171)second.requestStop({{atMs:captureStartMs(170),receivedAtMs:deliveredAtMs(171)}});
          bDone??=drain(second,deliveredAtMs(k),b);
        }}
        return {{a,b,aTail:aDone?.tail??null,bTail:bDone?.tail??null}};
        """,
    )
    a = cast("list[int]", result["a"])
    b = cast("list[int]", result["b"])
    assert not set(a).intersection(b), result
    assert 100 in a, f"the released turn lost its last frame: {result}"
    if both_owned:
        assert result["aTail"] == "unconfirmed", result
        assert result["bTail"] == "unconfirmed", result
    else:
        assert result["aTail"] == "confirmed", result
        assert result["bTail"] == "confirmed", result
        assert a[-1] == last_a, result
        assert b[0] == a[-1] + 1, f"frames between the turns were dropped: {result}"


@pytest.mark.parametrize("predecessor", ["open", "finished"])
def test_a_successor_starts_after_its_predecessors_last_frame_in_read_order(
    static_page: Page, predecessor: str
) -> None:
    """Frames 104 and 105 are stamped 1048 and 1046 ms, out of read order, and
    105 is the predecessor's last. The successor's pre-roll reaches back over
    both, yet starts at frame 106: nothing the predecessor sent is sent again."""
    result = _run(
        static_page,
        f"""
        const s=source();
        const stamp=(k)=>(k===104?1048:k===105?1046:k*FRAME_MS)*1000;
        const read=(k)=>s.timeline.observeFrame(
          {{timestampUs:stamp(k),durationUs:FRAME_MS*1000,readAtUs:deliveredAtMs(k)*1000}},k);
        for(let k=0;k<100;k++)read(k);
        const first=new boundaries.CaptureRunWindow({{
          run:1,atMs:captureStartMs(20),receivedAtMs:deliveredAtMs(99),
        }});
        first.bind(s.timeline);
        const a=[],b=[];
        drain(first,deliveredAtMs(99),a);
        first.requestStop({{atMs:captureStartMs(96),receivedAtMs:deliveredAtMs(100)}});
        const second=new boundaries.CaptureRunWindow({{
          run:2,atMs:captureStartMs(115),receivedAtMs:deliveredAtMs(100),
        }});
        const open={str(predecessor == "open").lower()};
        if(open){{second.follow(first);second.bind(s.timeline);}}
        let k=100;
        for(;!first.complete;k++){{
          const record=read(k);first.offer(record);if(open)second.offer(record);
          drain(first,deliveredAtMs(k),a);
        }}
        if(!open){{
          second.follow({{timeline:s.timeline,lastTimestampUs:first.lastEmitted?.timestampUs??null,
            stop:first.stop,sealAtMs:first.sealAtMs}});
          second.bind(s.timeline);
        }}
        for(;k<200;k++){{second.offer(read(k));drain(second,deliveredAtMs(k),b);}}
        return {{a,b}};
        """,
    )
    a = cast("list[int]", result["a"])
    b = cast("list[int]", result["b"])
    assert a[-2:] == [104, 105], f"the inversion is not at the predecessor's end: {result}"
    assert not set(a).intersection(b), f"the successor sent frames again: {result}"
    assert b[0] == 106, result


def test_a_successor_takes_the_frame_that_shares_its_predecessors_last_stamp(
    static_page: Page,
) -> None:
    """Frames 103 and 104 carry the same stamp, as Chrome on Android delivers
    them. The predecessor ends at 103 when its source goes quiet; the successor
    starts at 104, not after every frame with that stamp."""
    result = _run(
        static_page,
        """
        const s=source();
        const stamp=(k)=>(k===104?1030:k*FRAME_MS)*1000;
        const read=(k)=>s.timeline.observeFrame(
          {timestampUs:stamp(k),durationUs:FRAME_MS*1000,readAtUs:deliveredAtMs(k)*1000},k);
        for(let k=0;k<100;k++)read(k);
        const first=new boundaries.CaptureRunWindow({
          run:1,atMs:captureStartMs(20),receivedAtMs:deliveredAtMs(99),
        });
        first.bind(s.timeline);
        const a=[],b=[];
        drain(first,deliveredAtMs(99),a);
        const stopMs=captureStartMs(98);
        first.requestStop({atMs:stopMs,receivedAtMs:stopMs});
        for(let k=100;k<104;k++){first.offer(read(k));drain(first,deliveredAtMs(k),a);}
        const bound=stopMs+boundaries.CONFIRMATION_TIMEOUT_MS;
        s.timeline.observeIdle(stopMs+111,bound);
        drain(first,bound,a);
        for(let k=104;k<110;k++)read(k);
        const second=new boundaries.CaptureRunWindow({
          run:2,atMs:captureStartMs(110),receivedAtMs:bound,
        });
        second.follow({timeline:s.timeline,lastTimestampUs:first.lastEmitted?.timestampUs??null,
          lastRecord:first.lastEmitted,stop:first.stop,sealAtMs:first.sealAtMs});
        second.bind(s.timeline);
        for(let k=110;k<200;k++){second.offer(read(k));drain(second,deliveredAtMs(k),b);}
        return {a,b,complete:first.complete};
        """,
    )
    a = cast("list[int]", result["a"])
    b = cast("list[int]", result["b"])
    assert result["complete"] is True, result
    assert a[-1] == 103, result
    assert b[0] == 104, f"the successor dropped the frame sharing the stamp: {result}"



@pytest.mark.parametrize("true_upper", [False, True], ids=["true-lower", "true-upper"])
@pytest.mark.parametrize("late", [False, True], ids=["known-press", "late-command"])
def test_closure_uncertain_backlog_is_never_automatically_moved_between_turns(
    static_page: Page, true_upper: bool, late: bool,
) -> None:
    result = _run(
        static_page,
        f"""
        const s=source({{clockEvidence:{{
          lowerUs:(TRUE_OFFSET_MS+({-90 if true_upper else 0}))*1000,
          upperUs:(TRUE_OFFSET_MS+({0 if true_upper else 90}))*1000,
        }}}});
        const first=new boundaries.CaptureRunWindow({{
          run:1,atMs:captureStartMs(20),receivedAtMs:captureStartMs(90),
        }});
        for(let k=0;k<90;k++)s.read(k);
        first.bind(s.timeline);
        const a=first.advance(deliveredAtMs(90)).emit;
        first.requestStop({{atMs:captureStartMs(100),receivedAtMs:deliveredAtMs(130),awaitSeal:true}});
        const second=new boundaries.CaptureRunWindow({{
          run:2,atMs:captureStartMs(105),receivedAtMs:deliveredAtMs(130),
        }});
        if(!{str(late).lower()}){{second.follow(first);second.bind(s.timeline);}}
        for(let k=90;k<140;k++){{
          const record=s.read(k,deliveredAtMs(130),{{run:first}});
          if(!{str(late).lower()})second.offer(record);
        }}
        const beforeSeal=first.advance(deliveredAtMs(140));
        first.sealStop?.(captureStartMs(105));
        const done=first.advance(deliveredAtMs(141));
        if({str(late).lower()}){{
          second.follow({{timeline:s.timeline,stop:first.stop,sealAtMs:first.sealAtMs,
            lastTimestampUs:first.lastEmitted?.timestampUs??null}});
          second.bind(s.timeline);
        }}
        a.push(...beforeSeal.emit,...done.emit);
        const b=second.advance(deliveredAtMs(142)).emit;
        second.requestStop({{atMs:captureStartMs(130),receivedAtMs:deliveredAtMs(142)}});
        second.endSource();
        const tailB=second.advance(deliveredAtMs(143)).done?.tail??null;
        return {{a,b,tailB,early:beforeSeal.done?.tail??null,tail:done.done?.tail??beforeSeal.done?.tail??null}};
        """,
    )
    a = cast("list[int]", result["a"])
    b = cast("list[int]", result["b"])
    assert result["early"] is None, result
    assert result["tail"] == "unconfirmed", result
    assert set(range(90, 100)) <= set(a), result
    assert not set(a).intersection(b), result
    assert b, result
    assert result["tailB"] == "unconfirmed", result
    if true_upper:
        assert set(range(105, 110)) <= set(a) | set(b), result
    else:
        assert a[-1] == 99, result


def test_closure_a_stop_overtaken_by_the_reader_never_commits_the_prefix(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
        const s=source({clockEvidence:{lowerUs:TRUE_OFFSET_MS*1000,upperUs:TRUE_OFFSET_MS*1000}});
        const run=new boundaries.CaptureRunWindow({run:1,atMs:captureStartMs(20),receivedAtMs:captureStartMs(20)});
        for(let k=0;k<125;k++)s.read(k);
        run.bind(s.timeline);
        const prefix=run.advance(deliveredAtMs(125)).emit;
        run.requestStop({atMs:captureStartMs(100),receivedAtMs:deliveredAtMs(125),awaitSeal:true});
        run.sealStop(null);
        const outcome=run.advance(deliveredAtMs(125)).done;
        return {last:prefix.at(-1),tail:outcome?.tail};
        """,
    )
    assert result["last"] == 124, result
    assert result["tail"] == "unconfirmed", result

def test_a_successor_on_another_source_keeps_its_own_start(static_page: Page) -> None:
    result = _successor(static_page, second_press=125, second_source=True)
    second_out = cast("list[int]", result["secondOut"])
    assert result["heldWhileFirstOpen"] == 0
    assert _contiguous(second_out), second_out
    # From 100 ms before the press (frame 115), less the clock's late error.
    assert 112 <= second_out[0] <= 115, second_out[:3]
    assert second_out[-1] == 199


def test_late_clock_evidence_preserves_the_successor_partition(
    static_page: Page,
) -> None:
    """Records held before evidence retain their exact source/run partition."""
    result = _run(
        static_page,
        """
        const s = source({clockEvidence:null});
        const first = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(0), receivedAtMs: captureStartMs(0),
        });
        first.bind(s.timeline);
        first.requestStop({ atMs: captureStartMs(40), receivedAtMs: captureStartMs(40), stop: 1 });
        const second = new boundaries.CaptureRunWindow({
          run: 2, atMs: captureStartMs(60), receivedAtMs: captureStartMs(60),
        });
        second.follow(first);
        second.bind(s.timeline);
        const firstOut = [];
        const secondOut = [];
        // The whole queue in one burst, every read behind the one before it.
        let now = deliveredAtMs(80);
        for (let k = 0; k < 80; k += 1) {
          second.offer(s.read(k, now += 0.1, { waited: false, run: first }));
        }
        s.timeline.clock.setEvidence({lowerUs:TRUE_OFFSET_MS*1000,upperUs:(TRUE_OFFSET_MS+11)*1000});
        const bound = captureStartMs(40) + boundaries.CONFIRMATION_TIMEOUT_MS;
        s.timeline.observeIdle(now + 10, bound);
        const done = drain(first, bound, firstOut);
        drain(second, captureStartMs(60) + boundaries.CONFIRMATION_TIMEOUT_MS, secondOut);
        return { done, firstOut, secondOut, anchored: s.timeline.anchored };
        """,
    )
    first_out = cast("list[int]", result["firstOut"])
    second_out = cast("list[int]", result["secondOut"])
    assert result["anchored"] is True
    assert result["done"] == {"tail": "confirmed", "gaps": 0, "stop": 1}
    assert first_out + second_out == list(range(80)), (first_out[-3:], second_out[:3])
    assert first_out[-1] >= 40, "the predecessor lost frames before its release"
    assert second_out[0] <= 50, "the successor's words moved into its predecessor"


# Hands-free: run 1 stops at 405 ms (it keeps frames mapped to start before 505 ms,
# up to frame 49); run 2 looks back to 400 ms and its onset is at 655 ms, so run 1's last
# frame bounds run 2's first. `LATE_FRAME` is stamped 11 ms late, after the frame read
# next, as a page-rendered track stamps a frame pushed late.
_STAMP_INVERSION: Final = """
const s = source();
const stampMs = (k) => k * FRAME_MS + (k === LATE_FRAME ? 11 : 0);
const read = (k, runs) => {
  const record = s.timeline.observeFrame(
    { timestampUs: stampMs(k) * 1000, durationUs: FRAME_MS * 1000,
      readAtUs: (TRUE_OFFSET_MS + stampMs(k) + FRAME_MS + 1) * 1000, waited: true },
    k,
  );
  for (const run of runs) run.offer(record);
  return record;
};
const first = new boundaries.CaptureRunWindow({
  run: 1, atMs: captureStartMs(0), receivedAtMs: deliveredAtMs(0),
});
first.bind(s.timeline);
const firstOut = [];
const secondOut = [];
for (let k = 0; k <= 40; k += 1) {
  read(k, [first]);
  drain(first, deliveredAtMs(k), firstOut);
}
first.requestStop({ atMs: captureStartMs(40) + 5, receivedAtMs: deliveredAtMs(40), stop: 1 });
const second = new boundaries.CaptureRunWindow({
  run: 2, atMs: captureStartMs(40), pressAtMs: captureStartMs(65) + 5,
  receivedAtMs: deliveredAtMs(40),
});
second.follow(first);
second.bind(s.timeline);
for (let k = 41; k < 100; k += 1) {
  read(k, [first, second]);
  drain(first, deliveredAtMs(k), firstOut);
  drain(second, deliveredAtMs(k), secondOut);
}
return { firstOut, secondOut, done: first.complete };
"""


@pytest.mark.parametrize("late_frame", [None, 48], ids=["in-order", "inverted"])
def test_a_successor_never_repeats_its_predecessors_last_frames(
    static_page: Page, late_frame: int | None
) -> None:
    """Run 2 starts at the frame read after run 1's last, whatever the stamps' order.

    Red 2 of `parallel-reds-rca.md`: run 1 kept frames stamped ...088679 then
    ...087603, and run 2 began at the first frame stamped after run 1's last one,
    the frame before it, so both turns carried the same 320 samples.
    """
    result = _run(
        static_page,
        _STAMP_INVERSION.replace("LATE_FRAME", "null" if late_frame is None else str(late_frame)),
    )
    first_out = cast("list[int]", result["firstOut"])
    second_out = cast("list[int]", result["secondOut"])
    assert result["done"] is True
    assert first_out[-1] == 49, first_out[-3:]
    assert not set(first_out) & set(second_out), (first_out[-3:], second_out[:3])
    assert first_out + second_out == list(range(100)), (first_out[-3:], second_out[:3])


def test_a_timestamp_gap_is_counted_and_not_failed(static_page: Page) -> None:
    result = _run(
        static_page,
        """
        const s = source();
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(10), receivedAtMs: deliveredAtMs(9),
        });
        run.bind(s.timeline);
        const emitted = [];
        // A paused source: frames 20..39 never exist, then capture resumes.
        const frames = [...Array(10).keys()].map((i) => 10 + i)
          .concat([...Array(10).keys()].map((i) => 40 + i));
        for (const k of frames) {
          s.read(k, deliveredAtMs(k), { run });
          drain(run, deliveredAtMs(k), emitted);
        }
        const stopMs = captureStartMs(50);
        run.requestStop({ atMs: stopMs, receivedAtMs: stopMs, stop: 2 });
        run.endSource();
        return { emitted, done: drain(run, stopMs + 200, emitted) };
        """,
    )
    assert result["done"] == {"tail": "ended", "gaps": 1, "stop": 2}
    emitted = cast("list[int]", result["emitted"])
    assert emitted == list(range(10, 20)) + list(range(40, 50))


def test_the_run_report_names_the_frames_either_side_of_the_cut(
    static_page: Page,
) -> None:
    """The stop is at frame 50, so frame 59 is the first mapped at stop + M or past.

    Stamped 4 ms early it is kept and named last in `kept`; on time it is
    `firstCut`. A stop that arrives after 59..61 went out counts them and
    keeps the overrun draft-only.
    """
    result = _run(
        static_page,
        """
        const EARLY_FRAME = 59;
        const cutOf = ({ leadUs = 0, stopAtFrame = 50 } = {}) => {
          const s = source();
          for (let k = 0; k < 20; k += 1) s.read(k);
          const run = new boundaries.CaptureRunWindow({
            run: 1, atMs: captureStartMs(10), receivedAtMs: deliveredAtMs(19),
          });
          run.bind(s.timeline);
          const emitted = [];
          let done = null;
          for (let k = 20; !done && k < 80; k += 1) {
            const readAtMs = deliveredAtMs(k);
            run.offer(s.timeline.observeFrame({
              timestampUs: k * FRAME_MS * 1000 - (k === EARLY_FRAME ? leadUs : 0),
              durationUs: FRAME_MS * 1000, readAtUs: readAtMs * 1000, waited: true,
            }, k));
            if (k === stopAtFrame) {
              run.requestStop({
                atMs: captureStartMs(50), receivedAtMs: readAtMs, stop: 1,
              });
            }
            done = drain(run, readAtMs, emitted);
          }
          return { done, last: emitted.at(-1), cut: run.cutReport };
        };
        return {
          early: cutOf({ leadUs: 4000 }),
          onTime: cutOf(),
          lateStop: cutOf({ stopAtFrame: 62 }),
        };
        """,
    )
    # Every read lands 1 ms after its frame ends, so the clock maps each frame
    # 11 ms after its true capture start: TRUE_OFFSET_MS + 11 ms.
    offset_us = (5_000_000 + 11) * 1000

    def frame(index: int, lead_us: int = 0) -> dict[str, int]:
        timestamp_us = index * 10_000 - lead_us
        return {"timestampUs": timestamp_us, "mappedStartUs": timestamp_us + offset_us}

    early = cast("dict[str, object]", result["early"])
    on_time = cast("dict[str, object]", result["onTime"])
    late_stop = cast("dict[str, object]", result["lateStop"])
    for arm in (early, on_time):
        assert arm["done"] == {"tail": "confirmed", "gaps": 0, "stop": 1}, result
    assert late_stop["done"] == {"tail": "unconfirmed", "gaps": 0, "stop": 1}, result
    assert early["last"] == 59, result
    assert early["cut"] == {
        "offsetUs": offset_us,
        "kept": [frame(56), frame(57), frame(58), frame(59, lead_us=4000)],
        "firstCut": frame(60),
        "emittedPastStop": 0,
    }, result
    assert on_time["last"] == 58, result
    assert on_time["cut"] == {
        "offsetUs": offset_us,
        "kept": [frame(55), frame(56), frame(57), frame(58)],
        "firstCut": frame(59),
        "emittedPastStop": 0,
    }, result
    assert late_stop["last"] == 61, result
    assert late_stop["cut"] == {
        "offsetUs": offset_us,
        "kept": [frame(58), frame(59), frame(60), frame(61)],
        "firstCut": frame(62),
        "emittedPastStop": 3,
    }, result


def test_the_ring_reaches_past_every_bound_that_looks_back_into_it(
    static_page: Page,
) -> None:
    bounds = cast(
        "dict[str, int]",
        _run(
            static_page,
            """
            return {
              idleUs: boundaries.IDLE_WINDOW_MS * 1000,
              capUs: (boundaries.TAIL_HARD_CAP_MS + boundaries.BOUNDARY_MARGIN_MS) * 1000,
              ringUs: boundaries.MAX_RING_US,
            };
            """,
        ),
    )
    assert bounds["idleUs"] < bounds["ringUs"], bounds
    assert bounds["capUs"] < bounds["ringUs"], bounds


def test_the_history_ring_is_capped_without_a_reader_clock(static_page: Page) -> None:
    result = _run(
        static_page,
        """
        const windowFrames = boundaries.IDLE_WINDOW_MS / FRAME_MS;
        const capFrames = boundaries.MAX_RING_US / (FRAME_MS * 1000);
        const s = source();
        const span = () => {
          const ring = s.timeline.ring.map((record) => record.payload);
          return [ring[0], ring.at(-1), ring.length];
        };
        const caughtUpEnd = windowFrames + 400;
        for (let k = 0; k < caughtUpEnd; k += 1) s.read(k);
        const caughtUp = span();
        // A backlog that fills the ring exactly to its cap, then one frame past it.
        const backlogEnd = caughtUpEnd + capFrames - (windowFrames + 1);
        // Stalled 100 ms past the backlog's newest frame: every read in it is stale.
        let now = deliveredAtMs(backlogEnd + 10);
        for (let k = caughtUpEnd; k < backlogEnd; k += 1) {
          s.read(k, now += 0.05, { waited: false });
        }
        const backlogged = span();
        s.read(backlogEnd, now += 0.05, { waited: false });
        const capped = span();
        const freshFrame = backlogEnd + 11;
        for (let k = backlogEnd + 1; k < freshFrame; k += 1) {
          s.read(k, now += 0.05, { waited: false });
        }
        s.read(freshFrame);
        return {
          windowFrames, capFrames, caughtUpEnd, backlogEnd, freshFrame,
          caughtUp, backlogged, capped, fresh: span(),
        };
        """,
    )
    cap = cast("int", result["capFrames"])
    caught_up_end = cast("int", result["caughtUpEnd"])
    backlog_end = cast("int", result["backlogEnd"])
    fresh_frame = cast("int", result["freshFrame"])
    # Every phase keeps the full capped source-time suffix, regardless of read age.
    assert result["caughtUp"] == [caught_up_end - cap, caught_up_end - 1, cap]
    assert result["backlogged"] == [backlog_end - cap, backlog_end - 1, cap]
    assert result["capped"] == [backlog_end - cap + 1, backlog_end, cap]
    assert result["fresh"] == [fresh_frame - cap + 1, fresh_frame, cap]


def test_quantization_is_the_capture_worklets_formula(static_page: Page) -> None:
    result = cast(
        "list[int]",
        static_page.evaluate(
            """async () => {
              const { floatToPcm16 } = await import('/capture-v61/mic-capture-pcm.js');
              return Array.from(floatToPcm16(Float32Array.of(
                -2, -1, -0.5, -1 / 32768, 0, 1 / 32767, 0.5, 1, 2,
              )));
            }"""
        ),
    )
    # The worklet stores `v < 0 ? v * 0x8000 : v * 0x7fff` into an Int16Array.
    assert result == [-32768, -32768, -16384, -1, 0, 0, 16383, 32767, 32767]


def test_the_resampler_is_the_identity_at_16k_and_keeps_tones_elsewhere(
    static_page: Page,
) -> None:
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """async () => {
              const { PcmResampler } = await import('/capture-v61/mic-capture-pcm.js');
              const ramp = Int16Array.from({ length: 4000 }, (_, i) => -1 - i);
              const identity = new PcmResampler(16000);
              const parts = [identity.push(ramp.subarray(0, 160)),
                identity.push(ramp.subarray(160)), identity.flush()];
              const identical = parts.reduce((n, p) => n + p.length, 0) === ramp.length
                && parts.flatMap((p) => Array.from(p)).every((v, i) => v === ramp[i]);
              const tone = (rate, hz) => Int16Array.from(
                { length: rate },
                (_, i) => Math.round(20000 * Math.sin(2 * Math.PI * hz * i / rate)),
              );
              const convert = (rate, hz, chunk) => {
                const resampler = new PcmResampler(rate);
                const input = tone(rate, hz);
                const out = [];
                for (let i = 0; i < input.length; i += chunk) {
                  out.push(...resampler.push(input.subarray(i, i + chunk)));
                }
                out.push(...resampler.flush());
                return out;
              };
              const measure = (rate, chunk) => {
                const out = convert(rate, 1000, chunk);
                let crossings = 0;
                let worst = 0;
                for (let i = 1; i < out.length; i += 1) {
                  if (out[i - 1] <= 0 && out[i] > 0) crossings += 1;
                }
                for (let i = 1000; i < 15000; i += 1) {
                  const ideal = 20000 * Math.sin(2 * Math.PI * 1000 * i / 16000);
                  worst = Math.max(worst, Math.abs(out[i] - ideal));
                }
                return { length: out.length, crossings, worst: Math.round(worst) };
              };
              const alias = (rate) => {
                const out = convert(rate, 12000, 480);
                return Math.max(...out.slice(500, 15500).map(Math.abs));
              };
              return {
                identical,
                at48k: [measure(48000, 480), measure(48000, 1000)],
                at44k: [measure(44100, 441), measure(44100, 160)],
                alias48k: alias(48000),
                alias44k: alias(44100),
              };
            }"""
        ),
    )
    assert result["identical"] is True
    for measured in [
        *cast("list[dict[str, int]]", result["at48k"]),
        *cast("list[dict[str, int]]", result["at44k"]),
    ]:
        # One second of a 1 kHz tone: 16,000 samples, the same 1 kHz, and within
        # a couple of LSB of the ideal 16 kHz rendering whatever the frame size.
        assert measured["length"] == 16_000, measured
        assert measured["crossings"] == 999, measured
        assert measured["worst"] <= 2, measured
    # A 12 kHz tone cannot fold back into the band: below 8 kHz is all there is.
    assert cast("int", result["alias48k"]) <= 20
    assert cast("int", result["alias44k"]) <= 20


@pytest.mark.parametrize("read_every_ms", [5, 10, 20])
def test_a_cold_backlog_cannot_confirm_a_stop_from_stale_reads(
    static_page: Page, read_every_ms: int
) -> None:
    """All fifty frames predate stop, even when reading them is slow."""
    result = _run(
        static_page,
        """
        const frames = 50;
        const cadenceMs = READ_CADENCE;
        const s = source();
        const stopMs = captureStartMs(frames);
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(0), receivedAtMs: stopMs,
        });
        run.bind(s.timeline);
        run.requestStop({ atMs: stopMs, receivedAtMs: stopMs, stop: 1 });
        const emitted = [];
        let firstCompletion = null;
        let now = stopMs;
        for (let k = 0; k < frames; k += 1) {
          now = stopMs + (k + 1) * cadenceMs;
          s.read(k, now, { waited: true, run });
          const done = drain(run, now, emitted);
          if (done && firstCompletion === null) {
            firstCompletion = {
              afterRead: k + 1, done, emitted: emitted.slice(),
              anchored: s.timeline.anchored,
              offsetUs: s.timeline.clock.offsetUs,
              anchorWindow: s.timeline.anchorWindow.slice(),
              cut: run.cutReport,
            };
          }
        }
        run.endSource();
        const ended = drain(run, now + 1, emitted);
        return {
          cadenceMs, stopMs, offered: frames,
          expected: Array.from({ length: frames }, (_, k) => k),
          firstCompletion, ended, emitted,
          anchored: s.timeline.anchored, offsetUs: s.timeline.clock.offsetUs,
        };
        """.replace("READ_CADENCE", str(read_every_ms)),
    )
    print("COLD_BACKLOG_STOP " + json.dumps(result, sort_keys=True), flush=True)
    assert result["offered"] == 50, result
    assert result["firstCompletion"] is None, (
        "the tail completed from a stale clock before its pre-stop backlog "
        f"reached EOF: {result}"
    )
    assert result["emitted"] == result["expected"], result
    assert result["ended"] == {"tail": "ended", "gaps": 0, "stop": 1}, result


@pytest.mark.parametrize("worker_epoch_shift_ms", [-5_000, 5_000])
def test_explicit_clock_evidence_does_not_follow_the_reader_epoch(
    static_page: Page, worker_epoch_shift_ms: int
) -> None:
    result = _run(
        static_page,
        """
        const s = source();
        s.read(0, deliveredAtMs(0) + WORKER_SHIFT, { waited: true });
        return {
          offered: 1, workerShift: WORKER_SHIFT,
          anchored: s.timeline.anchored,
          mappedStartMs: s.timeline.mappedStartUs(s.timeline.lastRecord) / 1000,
          expectedStartMs: captureStartMs(0) + 11,
        };
        """.replace("WORKER_SHIFT", str(worker_epoch_shift_ms)),
    )
    print("EXPLICIT_CAPTURE_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    assert result["offered"] == 1, result
    assert result["anchored"] is True, result
    assert result["mappedStartMs"] == result["expectedStartMs"], result


@pytest.mark.parametrize("evidence", [None, {"lowerUs": 0, "upperUs": 500_000}])
def test_stable_waited_reads_cannot_supply_missing_or_wide_clock_authority(
    static_page: Page, evidence: dict[str, int] | None
) -> None:
    result = _run(
        static_page,
        """
        const s = source({ clockEvidence: EVIDENCE });
        for (let k = 0; k < 20; k += 1) s.read(k);
        return { offered: 20, evidence: EVIDENCE, anchored: s.timeline.anchored };
        """.replace("EVIDENCE", json.dumps(evidence)),
    )
    print("UNTRUSTED_CAPTURE_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    assert result["offered"] == 20, result
    assert result["anchored"] is False, result


def test_clock_authority_tightens_and_revokes_on_an_empty_intersection(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
        const s = source();
        s.read(0);
        const initial = s.timeline.clock.offsetUs;
        s.timeline.clock.setEvidence({
          lowerUs: (TRUE_OFFSET_MS - 2) * 1000,
          upperUs: (TRUE_OFFSET_MS + 5) * 1000,
        });
        const tighter = s.timeline.clock.offsetUs;
        const trustedBefore = s.timeline.anchored;
        s.timeline.clock.setEvidence({lowerUs: 0, upperUs: 1000});
        return { initial, tighter, trustedBefore,
          trustedAfter: s.timeline.anchored,
          expectedInitial: (TRUE_OFFSET_MS + 11) * 1000,
          expectedTighter: (TRUE_OFFSET_MS + 5) * 1000 };
        """,
    )
    print(
        "CAPTURE_CLOCK_INTERSECTION " + json.dumps(result, sort_keys=True), flush=True
    )
    assert result["initial"] == result["expectedInitial"], result
    assert result["tighter"] == result["expectedTighter"], result
    assert result["trustedBefore"] is True, result
    assert result["trustedAfter"] is False, result


def test_late_clock_authority_recovers_records_held_past_the_start_timeout(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
        const s = source({ clockEvidence: null });
        const run = new boundaries.CaptureRunWindow({
          run: 1, atMs: captureStartMs(0), receivedAtMs: captureStartMs(0),
        });
        run.bind(s.timeline);
        const emitted = [];
        for (let k = 0; k < 50; k += 1) {
          s.read(k, deliveredAtMs(k) + 3000, { run });
          drain(run, deliveredAtMs(k) + 3000, emitted);
        }
        const before = emitted.slice();
        const held = run.pending.length;
        s.timeline.clock.setEvidence({
          lowerUs: TRUE_OFFSET_MS * 1000,
          upperUs: (TRUE_OFFSET_MS + 11) * 1000,
        });
        drain(run, deliveredAtMs(50) + 3000, emitted);
        run.requestStop({atMs:captureStartMs(50),receivedAtMs:deliveredAtMs(50)+3000,stop:1});
        run.endSource();
        const ended = drain(run, deliveredAtMs(50) + 3001, emitted);
        return { offered: 50, before, held, emitted,
          expected: Array.from({length:50},(_,k)=>k), ended };
        """,
    )
    print("LATE_CAPTURE_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    assert result["offered"] == 50, result
    assert result["before"] == [], result
    assert result["held"] == 50, result
    assert result["emitted"] == result["expected"], result
    assert result["ended"] == {"tail": "ended", "gaps": 0, "stop": 1}, result


def test_revoked_clock_authority_cannot_emit_or_confirm_later_frames(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
      const s=source();
      const run=new boundaries.CaptureRunWindow({run:1,atMs:captureStartMs(0),receivedAtMs:captureStartMs(0)});
      run.bind(s.timeline);
      const emitted=[];
      for(let k=0;k<10;k++){s.read(k,deliveredAtMs(k),{run});drain(run,deliveredAtMs(k),emitted);}
      const before=emitted.slice();
      s.timeline.clock.setEvidence({lowerUs:0,upperUs:1000});
      s.read(10,deliveredAtMs(10),{run});drain(run,deliveredAtMs(10),emitted);
      const after=emitted.slice();
      run.requestStop({atMs:captureStartMs(11),receivedAtMs:deliveredAtMs(11),stop:1});
      run.endSource();
      const done=drain(run,deliveredAtMs(11)+1,emitted);
      return {before,after,emitted,done,offered:11};
    """,
    )
    print("REVOKED_CAPTURE_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    assert result["offered"] == 11, result
    assert result["before"] == list(range(10)), result
    assert result["after"] == result["before"], result
    assert result["emitted"] == result["before"], result
    assert result["done"] == {"tail": "unconfirmed", "gaps": 0, "stop": 1}, result


def test_absent_clock_eof_does_not_assign_idle_history_to_a_turn(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
      const s=source({clockEvidence:null});
      for(let k=0;k<50;k++)s.read(k);
      const run=new boundaries.CaptureRunWindow({run:1,atMs:captureStartMs(49),receivedAtMs:deliveredAtMs(49)});
      run.bind(s.timeline);
      run.requestStop({atMs:captureStartMs(50),receivedAtMs:deliveredAtMs(50),stop:1});
      run.endSource();
      const early=run.advance(deliveredAtMs(50)+1);
      const result=run.advance(deliveredAtMs(50)+11000);
      return {offered:50,held:run.pending.length,early,...result};
    """,
    )
    print("UNCLASSIFIED_CAPTURE_EOF " + json.dumps(result, sort_keys=True), flush=True)
    assert result["offered"] == result["held"] == 50, result
    assert cast("dict[str,object]", result["early"])["done"] is None, result
    assert result["emit"] == [], result
    assert result["done"] == {"tail": "unconfirmed", "gaps": 0, "stop": 1}, result


@pytest.mark.parametrize("completion", ["ended", "idle-timeout"])
def test_late_evidence_can_classify_a_stopped_source_before_the_hard_cap(
    static_page: Page, completion: str
) -> None:
    result = _run(
        static_page,
        """
      const s = source({clockEvidence:null});
      const run = new boundaries.CaptureRunWindow({run:1,atMs:captureStartMs(0),receivedAtMs:deliveredAtMs(0)});
      run.bind(s.timeline);
      for(let k=0;k<50;k++)s.read(k,deliveredAtMs(k),{run});
      const received=deliveredAtMs(50);
      run.requestStop({atMs:captureStartMs(50),receivedAtMs:received,stop:1});
      if(COMPLETION==='ended')run.endSource();
      else s.timeline.observeIdle(received,received+2001);
      const before=run.advance(received+2001);
      const held=run.pending.length;
      s.timeline.clock.setEvidence({lowerUs:TRUE_OFFSET_MS*1000,upperUs:(TRUE_OFFSET_MS+11)*1000});
      const after=run.advance(received+2500);
      return {before,held,after};
    """.replace("COMPLETION", json.dumps(completion)),
    )
    assert result["held"] == 50, result
    assert cast("dict[str,object]", result["before"])["done"] is None, result
    after = cast("dict[str,object]", result["after"])
    assert after["emit"] == list(range(50)), result
    expected = "ended" if completion == "ended" else "unconfirmed"
    assert cast("dict[str,object]", after["done"])["tail"] == expected, result


def test_clock_width_accounts_for_the_largest_observed_source_frame(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
      const timeline=new boundaries.SourceTimeline();
      timeline.observeFrame({timestampUs:0,durationUs:20000,readAtUs:30000},0);
      timeline.observeFrame({timestampUs:20000,durationUs:10000,readAtUs:40000},1);
      timeline.clock.setEvidence({lowerUs:0,upperUs:85000});
      return {frames:timeline.ring.length,anchored:timeline.anchored};
    """,
    )
    assert result["frames"] == 2, result
    assert result["anchored"] is False, result


@pytest.mark.parametrize(
    ("lower_delta_ms", "upper_delta_ms"), [(-10, 70), (-90, 0), (0, 90)]
)
def test_clock_uncertainty_cannot_extend_preroll_before_its_margin(
    static_page: Page, lower_delta_ms: int, upper_delta_ms: int
) -> None:
    result = _run(
        static_page,
        """
      const s=source({clockEvidence:{lowerUs:(TRUE_OFFSET_MS+LOWER)*1000,upperUs:(TRUE_OFFSET_MS+UPPER)*1000}});
      for(let k=0;k<80;k++)s.read(k);
      const run=new boundaries.CaptureRunWindow({run:1,atMs:captureStartMs(50),receivedAtMs:deliveredAtMs(80)});
      run.bind(s.timeline);
      const result=run.advance(deliveredAtMs(80));
      return {anchored:s.timeline.anchored,widthUs:s.timeline.clock.widthUs,emitted:result.emit,
        beforeMargin:result.emit.filter(k=>captureStartMs(k)+FRAME_MS<captureStartMs(50)-boundaries.BOUNDARY_MARGIN_MS)};
    """.replace("LOWER", str(lower_delta_ms)).replace("UPPER", str(upper_delta_ms)),
    )
    print("PREROLL_CLOCK_INTERVAL " + json.dumps(result, sort_keys=True), flush=True)
    assert result["anchored"] is True, result
    assert set(range(50, 80)) <= set(cast("list[int]", result["emitted"])), result
    assert result["beforeMargin"] == [], result


def test_a_late_start_keeps_pressed_audio_when_true_offset_is_the_upper_bound(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
      const s=source({clockEvidence:{lowerUs:(TRUE_OFFSET_MS-90)*1000,upperUs:TRUE_OFFSET_MS*1000}});
      for(let k=0;k<261;k++)s.read(k);
      const run=new boundaries.CaptureRunWindow({run:1,atMs:captureStartMs(250),receivedAtMs:deliveredAtMs(420)});
      run.bind(s.timeline);const emitted=[];
      drain(run,deliveredAtMs(420),emitted);
      for(let k=261;k<430;k++){s.read(k,deliveredAtMs(430),{run});drain(run,deliveredAtMs(430),emitted);}
      return {emitted};
    """,
    )
    emitted = cast("list[int]", result["emitted"])
    assert _contiguous(emitted), result
    assert set(range(250, 430)) <= set(emitted), result
    assert emitted[0] + 1 >= 240, result


@pytest.mark.parametrize(("lower_delta_ms", "upper_delta_ms"), [(-90, 0), (0, 90)])
@pytest.mark.parametrize("second_press", [105, 111, 113, 125])
def test_successor_partition_preserves_pressed_audio_at_both_interval_extremes(
    static_page: Page, lower_delta_ms: int, upper_delta_ms: int, second_press: int
) -> None:
    result = _successor(
        static_page,
        second_press=second_press,
        second_source=False,
        lower_delta_ms=lower_delta_ms,
        upper_delta_ms=upper_delta_ms,
    )
    first = cast("list[int]", result["firstOut"])
    second = cast("list[int]", result["secondOut"])
    print(
        "SUCCESSOR_CLOCK_EXTREMES "
        + json.dumps(
            {
                "lower": lower_delta_ms,
                "upper": upper_delta_ms,
                "press": second_press,
                "first": first,
                "second": second,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    assert result["done"] is True, result
    assert result["heldWhileFirstOpen"] == 0, result
    assert _contiguous(first), result
    assert _contiguous(second), result
    assert not set(first).intersection(second), result
    assert set(range(20, 100)) | set(range(second_press, 200)) <= set(first) | set(
        second
    ), result
    assert all(frame + 1 >= second_press - 10 for frame in second), result
    if second_press <= 111:
        assert second[0] == first[-1] + 1, result
    else:
        # With 90 ms uncertainty, these presses put the gap outside both
        # pressed windows. Do not fill it with audio before the new margin.
        assert second[0] > first[-1] + 1, result


def test_late_evidence_uses_the_lower_bound_without_losing_pressed_frames(
    static_page: Page,
) -> None:
    result = _run(
        static_page,
        """
      const s=source({clockEvidence:null});
      const run=new boundaries.CaptureRunWindow({run:1,atMs:captureStartMs(50),receivedAtMs:deliveredAtMs(80)});
      run.bind(s.timeline);
      for(let k=0;k<80;k++)s.read(k,deliveredAtMs(80)+3000,{run});
      const before=run.advance(deliveredAtMs(80)+3000);
      const held=run.pending.length;
      s.timeline.clock.setEvidence({lowerUs:(TRUE_OFFSET_MS-90)*1000,upperUs:TRUE_OFFSET_MS*1000});
      const after=run.advance(deliveredAtMs(80)+3001);
      return {before,held,after};
    """,
    )
    assert cast("dict[str,object]", result["before"])["emit"] == [], result
    assert result["held"] == 80, result
    emitted = cast("list[int]", cast("dict[str,object]", result["after"])["emit"])
    assert set(range(50, 80)) <= set(emitted), result
    assert all(frame + 1 >= 40 for frame in emitted), result
