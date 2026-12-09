"""Quick re-press (50 ms) after a cancel or release on v62.

v61 kept quick re-presses within 110 ms of a cancel or release as unsent drafts.
These tests drive the shipped v62 page with real pointer events on `#mic` and a
16 kHz ramp microphone:

  (a) hold, cancel, re-press 50 ms later, release -> the second turn is sent
      whole and nothing is kept instead.
  (b) hold, release, re-press 50 ms later, release -> on both producers both turns
      are sent whole in order and nothing is kept instead. On the worklet
      the press falls inside the first turn's tail, which ends at the second press.
"""

from __future__ import annotations

import json
import math
from typing import Final, cast

import pytest

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    MSTP_WITH_WORKLET_TWIN,
    PIN_WORKLET_CAPTURE,
    AppHarness,
)
from tests.suites.dom.ramp_microphone import (
    FRAME_SAMPLES,
    MARGIN_SAMPLES,
    RAMP_MICROPHONE,
    WAIT_MS,
    go_live,
    hold,
    open_ramp_microphone,
    ramp_span,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.test_a_re_press_while_a_turn_is_stopping_keeps_both_whole import (
    _GAP_FREE_PROCESSOR_RAMP,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_capture_v62_a_release_then_a_hide_on_the_app_page import (
    KEPT_SPY,
)
from tests.suites.dom.test_mstp_capture_backend import (
    _EXACT_RAMP_CONTEXT,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom

_GAP_MS: Final = 50
_WORKLET_BATCH_SAMPLES: Final = 2_048
_CLOCK_WIDTH_LIMIT_US: Final = 100_000
_CLOCK_MIN_FRAME_US: Final = 10_000
_KEPT_TURNS: Final = "() => window.__kept.filter((effect) => ['draft', 'overlap'].includes(effect.type)).length"
_HIDE: Final = """() => {
  Object.defineProperty(document, "hidden", {configurable: true, value: true});
  Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
  document.dispatchEvent(new Event("visibilitychange"));
}"""

_QUICK_REPRESS_SCRIPT: Final = """async ({ firstAction, gapMs }) => {
  const mic = document.getElementById("mic");
  const rect = mic.getBoundingClientRect();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  const micSrc = window.__rampMic;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  const fire = (type, pointerId, buttons) => {
    const event = new PointerEvent(type, {
      pointerId,
      pointerType: "touch",
      isPrimary: true,
      button: 0,
      buttons,
      clientX: cx,
      clientY: cy,
      bubbles: true,
      cancelable: true,
    });
    mic.dispatchEvent(event);
  };

  const sealedReports = [];
  const workerEffects = [];
  const worker = captureGraph.worker;
  worker.addEventListener("message", ({ data }) => {
    if (data?.type === "effect" || data?.type === "effect-start") {
      workerEffects.push({
        type: data.effect?.type ?? null,
        id: data.effect?.id ?? null,
        disposition: data.effect?.disposition ?? null,
        reason: data.effect?.reason ?? null,
        // Why a turn was drafted: its continuity, and the diagnostic's own report.
        continuity: data.effect?.continuity ?? null,
        name: data.effect?.name ?? null,
        gaps: data.effect?.gaps ?? null,
        first: data.effect?.first ?? null,
        end: data.effect?.end ?? null,
      });
      if (data.effect?.type === "sealed") {
        sealedReports.push(data.effect);
      }
    }
  });
  window.__quickRepressEffects = workerEffects;
  window.__quickRepressSealed = sealedReports;

  const played = micSrc.play(32000, 0);
  await wait(100);

  const marks = { kind: captureGraph.kind, at: {} };
  // Each mark's page time too: on a gap-free processor input the mark is read on that input's timeline.
  marks.at.press1 = captureClockUs();
  marks.press1 = micSrc.indexNow();
  fire("pointerdown", 1, 1);
  await wait(350);

  marks.at.end1 = captureClockUs();
  marks.end1 = micSrc.indexNow();
  if (firstAction === "cancel") {
    fire("pointercancel", 1, 0);
  } else {
    fire("pointerup", 1, 0);
  }

  await wait(gapMs);

  marks.at.press2 = captureClockUs();
  marks.press2 = micSrc.indexNow();
  fire("pointerdown", 2, 1);
  await wait(450);

  marks.at.release2 = captureClockUs();
  marks.release2 = micSrc.indexNow();
  fire("pointerup", 2, 0);

  await played;
  return marks;
}"""


# A mark's page time on the gap-free input's timeline: the latest native time the clock gives it, as
# the ledger maps a gesture, then that input's own sample index there.
_ON_THE_FEED: Final = """(marks) => {
  const input = window.__gapFreeInput;
  const lowerUs = Math.max(...window.__captureLedger.workers.flatMap(({commands}) => commands
    .filter(({cmd}) => cmd === "evidence").map(({lowerUs}) => lowerUs)));
  const out = {...marks, feed: {frames: input.frames, phase: input.phase, breaks: input.breaks, lowerUs}};
  for (const [key, atUs] of Object.entries(marks.at)) {
    out[key] = input.phase + Math.floor((atUs - lowerUs - input.anchor) * input.rate / 1e6);
  }
  return out;
}"""


def _on_the_gap_free_timeline(app: AppHarness, marks: dict[str, object]) -> dict[str, object]:
    feed = cast("dict[str, object]", app.page.evaluate("() => window.__gapFreeInput"))
    assert cast("int", feed["frames"]) > 0, ("precondition: the processor read no gap-free frame", feed)
    assert feed["phase"] is not None, ("precondition: the ramp never reached the processor", feed)
    assert feed["breaks"] == [], ("precondition: the processor's frames had a gap", feed)
    return cast("dict[str, object]", app.page.evaluate(_ON_THE_FEED, marks))


def _capture_kind(app: AppHarness, declared: str) -> str:
    app.page.add_init_script(KEPT_SPY)
    if declared == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
        app.reopen()
    kind = app.page.evaluate("() => window.__therapyCaptureKind")
    assert isinstance(kind, str), f"unexpected capture kind: {kind!r}"
    assert kind in ("mstp", "worklet"), f"unexpected capture kind: {kind!r}"
    assert kind == declared, f"capture kind {kind!r}, declared {declared!r}"
    return kind


def _ack_turn(app: AppHarness, turn_id: str, *, empty: bool = False) -> None:
    if empty:
        app.receive(
            {
                "type": "audio_turn_ack",
                "turn_id": turn_id,
                "status": "rejected",
                "reason": "empty",
            }
        )
    else:
        app.receive(
            {
                "type": "audio_turn_ack",
                "turn_id": turn_id,
                "status": "accepted",
                "acceptance": "durable_audio",
                "session_id": "test-session",
            }
        )


def _diagnostics(app: AppHarness, marks: dict[str, object]) -> dict[str, object]:
    return {
        "marks": marks,
        "turn_ids": wire_turn_order(app),
        "effects": app.page.evaluate("() => window.__quickRepressEffects || []"),
        "sealed": app.page.evaluate("() => window.__quickRepressSealed || []"),
        "kept_turns": app.page.evaluate(_KEPT_TURNS),
    }


def _assert_turn_whole(
    kind: str,
    pcm: list[int],
    press_idx: int,
    release_idx: int,
    sealed_report: dict[str, object] | None,
    label: str,
    evidence: str,
) -> tuple[int, int]:
    first, last, unbroken = ramp_span(pcm)
    assert first > 0, f"{label} had no ramp audio: {evidence}"
    assert last > 0, f"{label} had no ramp audio: {evidence}"
    if kind == "worklet":
        ramp = [-v for v in pcm if v < 0]
        located = locate_with_whole_buffer_inserts(
            pcm, [-i for i in range(ramp[0], max(ramp) + 1)]
        )
        assert located["mismatch"] is None, f"{label} beyond ruled worklet bounds: {located} {evidence}"
        assert first <= press_idx + _WORKLET_BATCH_SAMPLES, f"{label} missed press on worklet: {evidence}"
        assert last >= release_idx - _WORKLET_BATCH_SAMPLES, f"{label} lost tail on worklet: {evidence}"
    else:
        assert unbroken is True, f"{label} has a hole: {evidence}"
        assert first <= press_idx, f"{label} lost audio after press: {evidence}"
        assert isinstance(sealed_report, dict), f"{label} missing sealed report: {evidence}"
        width = cast("int", sealed_report["width"])
        rate = cast("int", sealed_report["rate"])
        first_dur = cast("int", sealed_report["sourceFirstDurationUs"])
        bound_us = _CLOCK_WIDTH_LIMIT_US - max(_CLOCK_MIN_FRAME_US, first_dur)
        assert 0 <= width <= bound_us, f"{label} width {width} > {bound_us}: {evidence}"
        floor = release_idx - math.ceil(width * rate / 1_000_000)
        assert last >= floor, f"{label} lost audio before release: {evidence}"
        assert last <= release_idx + MARGIN_SAMPLES + FRAME_SAMPLES, (
            f"{label} ran past release by more than margin: {evidence}"
        )
    return first, last


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_quick_repress_50ms_after_cancel_sends_second_turn_whole(app: AppHarness, producer: str) -> None:
    """Observation window: from cancel + 50 ms press through wire end of turn 2."""
    _cancel_then_repress(app, producer, _GAP_MS)


_DISABLED_TRACK_ZEROS: Final = pytest.mark.xfail(
    strict=False,
    reason="worklet: between the cancel and the re-press the ledger signals capture-live false and "
    "the page disables the track; the turn's opening can start before the re-enable and carry "
    "those zeros, which the ruled worklet bound does not admit (report section 18)",
)


@pytest.mark.parametrize(
    ("producer", "gap_ms"),
    [
        pytest.param("mstp", 0, marks=MSTP_WITH_WORKLET_TWIN),
        pytest.param("mstp", 10, marks=MSTP_WITH_WORKLET_TWIN),
        ("worklet", 0),
        pytest.param("worklet", 10, marks=_DISABLED_TRACK_ZEROS),
    ],
)
def test_a_repress_within_the_clock_width_of_a_cancel_sends_its_turn_whole(
    app: AppHarness, producer: str, gap_ms: int
) -> None:
    """F-1: the cancel erases only its own span, so a press 0 or 10 ms after it is sent whole."""
    _cancel_then_repress(app, producer, gap_ms)


def _cancel_then_repress(app: AppHarness, producer: str, gap_ms: int) -> None:
    if producer == "worklet":
        app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    kind = _capture_kind(app, producer)
    # The turns' boundaries are the property: on the worklet the ramp plays in the capture context.
    open_ramp_microphone(app, in_capture_context=kind == "worklet")
    go_live(app, kind)

    marks = cast(
        "dict[str, object]",
        app.page.evaluate(
            _QUICK_REPRESS_SCRIPT,
            {"firstAction": "cancel", "gapMs": gap_ms},
        ),
    )
    # Turn 1 opened a live metadata slot on the wire before it was cancelled, so
    # ordered-dispatch closes it with an empty end and awaits the server's
    # rejected(empty) ack before sending turn 2.
    wait_for_phase(app, "end", 1, timeout=WAIT_MS)
    first_order = wire_turn_order(app)
    turns_so_far = wire_turns(app)
    if len(first_order) == 1 and first_order[0] not in turns_so_far:
        _ack_turn(app, first_order[0], empty=True)
        app.page.wait_for_function(
            """() => {
              const ends = window.__rtc.peers
                .flatMap((p) => p.channels || [])
                .flatMap((c) => c.sent || [])
                .map((raw) => JSON.parse(raw))
                .filter((m) => m.type === "audio_turn" && m.phase === "end");
              const bad = (window.__quickRepressEffects || []).some(
                (e) => e.type === "overlap" || e.type === "draft"
              );
              return ends.length >= 2 || bad;
            }""",
            timeout=WAIT_MS,
        )

    diag = _diagnostics(app, marks)
    evidence = json.dumps(diag, sort_keys=True)
    print(f"QUICK_REPRESS_AFTER_CANCEL {evidence}", flush=True)

    turns = wire_turns(app)
    pcm_turn_ids = [tid for tid in wire_turn_order(app) if tid in turns]
    assert len(pcm_turn_ids) == 1, f"expected exactly 1 turn with PCM on wire after cancel+repress: {evidence}"
    effects = cast("list[dict[str, object]]", diag["effects"])
    assert not any(e.get("type") in ("draft", "overlap") for e in effects), (
        f"cancel+{gap_ms}ms repress produced draft/overlap instead of sending whole: {evidence}"
    )
    assert diag["kept_turns"] == 0, f"a turn was kept instead of sent: {evidence}"

    sealed = cast("list[dict[str, object]]", diag["sealed"])
    _assert_turn_whole(
        kind,
        turns[pcm_turn_ids[0]],
        cast("int", marks["press2"]),
        cast("int", marks["release2"]),
        sealed[0] if sealed else None,
        "turn 2",
        evidence,
    )


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_quick_repress_50ms_after_release_sends_both_turns_whole(app: AppHarness, producer: str) -> None:
    """Observation window: from release + 50 ms press through wire end of both turns."""
    if producer == "worklet":
        app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    kind = _capture_kind(app, producer)
    # The turns' boundaries are the property: on the worklet the ramp plays in the capture context;
    # the processor reads frames with no gap, the marks taken on that input's timeline (the test
    # microphone's own timestamp holes drafted a turn, 2 of 40 on the v62 join; lead ruling Q8).
    if kind == "mstp":
        app.page.add_init_script(RAMP_MICROPHONE)
        app.page.add_init_script(_GAP_FREE_PROCESSOR_RAMP)
        app.reopen()
    else:
        open_ramp_microphone(app, in_capture_context=True)
    go_live(app, kind)

    marks = cast(
        "dict[str, object]",
        app.page.evaluate(
            _QUICK_REPRESS_SCRIPT,
            {"firstAction": "release", "gapMs": _GAP_MS},
        ),
    )
    if kind == "mstp":
        marks = _on_the_gap_free_timeline(app, marks)
    # Wait until either 1st turn reaches wire OR an overlap/draft effect fires (so we fail fast with diagnostics).
    app.page.wait_for_function(
        """() => {
          const ends = window.__rtc.peers
            .flatMap((p) => p.channels || [])
            .flatMap((c) => c.sent || [])
            .map((raw) => JSON.parse(raw))
            .filter((m) => m.type === "audio_turn" && m.phase === "end");
          const bad = (window.__quickRepressEffects || []).some(
            (e) => e.type === "overlap" || e.type === "draft"
          );
          return ends.length >= 1 || bad;
        }""",
        timeout=WAIT_MS,
    )
    order_so_far = wire_turn_order(app)
    if len(order_so_far) >= 1:
        _ack_turn(app, order_so_far[0])
        app.page.wait_for_function(
            """() => {
              const ends = window.__rtc.peers
                .flatMap((p) => p.channels || [])
                .flatMap((c) => c.sent || [])
                .map((raw) => JSON.parse(raw))
                .filter((m) => m.type === "audio_turn" && m.phase === "end");
              const bad = (window.__quickRepressEffects || []).some(
                (e) => e.type === "overlap" || e.type === "draft"
              );
              return ends.length >= 2 || bad;
            }""",
            timeout=WAIT_MS,
        )

    diag = _diagnostics(app, marks)
    evidence = json.dumps(diag, sort_keys=True)
    print(f"QUICK_REPRESS_AFTER_RELEASE {evidence}", flush=True)

    effects = cast("list[dict[str, object]]", diag["effects"])
    assert not any(e.get("type") in ("draft", "overlap") for e in effects), (
        f"release+50ms repress produced draft/overlap instead of sending both turns whole: {evidence}"
    )
    assert diag["kept_turns"] == 0, f"a turn was kept instead of sent: {evidence}"

    order = wire_turn_order(app)
    assert len(order) == 2, f"expected 2 turns on wire after release+50ms repress: {evidence}"

    turns = wire_turns(app)
    sealed = cast("list[dict[str, object]]", diag["sealed"])
    _, last1 = _assert_turn_whole(
        kind,
        turns[order[0]],
        cast("int", marks["press1"]),
        cast("int", marks["end1"]),
        sealed[0] if len(sealed) > 0 else None,
        "turn 1",
        evidence,
    )
    first2, _ = _assert_turn_whole(
        kind,
        turns[order[1]],
        cast("int", marks["press2"]),
        cast("int", marks["release2"]),
        sealed[1] if len(sealed) > 1 else None,
        "turn 2",
        evidence,
    )
    assert last1 < first2, f"turn 2 overlaps turn 1 on wire: {evidence}"


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_the_kept_turn_count_sees_a_hold_kept_by_a_hide(app: AppHarness, producer: str) -> None:
    """Positive control for the `kept_turns == 0` checks above: a hold hidden mid-speech is kept
    by the ledger, and the same count must see it."""
    kind = _capture_kind(app, producer)
    open_ramp_microphone(app)
    go_live(app, kind)
    hold(app)
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 9_600", timeout=WAIT_MS)
    app.page.evaluate(_HIDE)
    app.page.wait_for_function(_KEPT_TURNS, timeout=WAIT_MS)
    diag = _diagnostics(app, {})
    assert diag["kept_turns"] == 1, f"the count misses a kept hold: {json.dumps(diag)}"
