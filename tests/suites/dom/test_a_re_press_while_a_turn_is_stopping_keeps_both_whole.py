"""A turn pressed while the last one is still stopping leaves both turns whole.

The track-processor producer answers a stop only once it has read past the
release plus its margin, and a stalled worker answers later still. Everything a
quick re-press does in that window (start, flush, cancel, a reconnect's resend,
a lifecycle flush, a lost `done`) must leave turn 1 ending at its release, turn
2 starting at its own press less the margin and never inside turn 1, and turn
1's `end` on the wire before turn 2's `begin`: the server keeps one held turn,
and a `begin` resets it. Hands-free has no press: it listens on from where the
last turn ended.

The microphone plays one 2 s index ramp across both turns, so the wire PCM says
exactly which samples each turn kept (`ramp_microphone.py`).
"""

from __future__ import annotations

import json
import math
from copy import copy
from typing import Any, Final, cast

import pytest

from tests.suites.dom.capture_endpoint_input import (
    assert_endpoint_input,
    observe_endpoint_input,
)
from tests.suites.dom.capture_input_observer import observe_capture_input
from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    PIN_WORKLET_CAPTURE,
    WORKLET_ONLY,
    AppHarness,
)
from tests.suites.dom.ledger_diag import install_ledger_diag
from tests.suites.dom.ramp_microphone import (
    CUT_SAMPLES,
    FRAME_SAMPLES,
    MARGIN_SAMPLES,
    RAMP_MICROPHONE,
    RATE,
    WAIT_MS,
    go_live,
    open_ramp_microphone,
    ramp_span,
    reconnect_mid_turn,
    route_stallable_worker,
    wait_for_phase,
    whole_from,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.render_relay import (
    RENDER_RELAY,
    frame_turn_input,
    render_end_evidence,
    render_inputs,
)
from tests.suites.dom.scheduled_render_ramp import (
    observe_scheduled_render,
    simulate_default_audio_rate,
)
from tests.suites.dom.test_capture_v62_a_release_then_a_hide_on_the_app_page import (
    KEPT_SPY,
    VoiceTurnPosts,
    assert_kept_turn_delivered,
    assert_kept_turn_let_go,
    kept_drafts,
)
from tests.suites.dom.test_device_rate_quick_repress import (
    _assert_gated_input_pcm,  # pyright: ignore[reportPrivateUsage]
    _input_span,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.worklet_capture import (
    RENDER_QUANTUM,
    assert_render_span,
    connect_worklet_ramp,
    open_worklet_ramp,
    wait_for_render_input,
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom

_RAMP_SAMPLES: Final = 32_000
# The producer's capture clock errs late by up to one frame plus delivery latency
# (`mic-capture-boundaries.js`), so a start boundary can keep up to that much more.
_CLOCK_LATE_SAMPLES: Final = 2 * FRAME_SAMPLES
# The worklet records until its audio thread takes the stop: one batch at most.
_WORKLET_BATCH_SAMPLES: Final = 2_048
# The ledger cuts a release at its clock calibration's lower bound, so a sealed cut can land early
# by the width it declares. The worker accepts at most 100 ms less one frame (at least 10 ms) of
# width (`capture-core.js`, `calibration-width`).
_CLOCK_WIDTH_LIMIT_US: Final = 100_000
_CLOCK_MIN_FRAME_US: Final = 10_000


def _release_floor(report: object, release1: int) -> int:
    """Turn 1's exact end, less the width its own sealed cut declares, within the design's bound."""
    assert isinstance(report, dict), f"turn 1 has no sealed report: {report}"
    sealed = cast("dict[str, Any]", report)
    assert sealed.get("type") == "sealed", f"turn 1 has no sealed report: {report}"
    if sealed.get("rawCapture") is not None:
        assert sealed["rawCapture"]["rate"] == sealed["rate"] == RATE
        assert any(block["delivered"] and block["present"] for block in sealed["frameClock"]["blocks"])
        assert sealed["tail"] in ("rendered", "endpoint", "stopped")
        assert sealed["width"] == (0 if sealed["tail"] == "endpoint" else _CLOCK_WIDTH_LIMIT_US)
        # The render tail adds audio after release. It cannot justify losing a whole tail before it.
        return release1 - FRAME_SAMPLES
    bound_us = _CLOCK_WIDTH_LIMIT_US - max(_CLOCK_MIN_FRAME_US, sealed["sourceFirstDurationUs"])
    assert 0 <= sealed["width"] <= bound_us, (
        f"turn 1's cut declares a width past the design's bound of {bound_us} us: {report}"
    )
    return release1 - math.ceil(sealed["width"] * sealed["rate"] / 1_000_000)

# One timeline, scheduled in the page so the gestures land where they are meant
# to: press at 100 ms, release at 1 s, re-press `gapMs` later (or as soon as turn
# 1's `done` is handled, `nextAfterDone`), release 500 ms after that. `stallMs`
# busy-loops the worker from `stallLeadMs` before release. `firstDone` holds
# ("hold") or drops ("drop") turn 1's `done` at the page; `holdBothDones` holds
# both producer replies at the page; `retouchOnly` ends at the re-press.
_TIMELINE: Final = """async ({
  mode, stallMs, stallLeadMs, gapMs, cancelNext, retouchOnly, firstDone,
  holdBothDones, nextAfterDone, cancelFirst,
}) => {
  const mic = window.__rampMic;
  const dispatch = (type, detail = {}) => document.dispatchEvent(
    new CustomEvent(type, { detail }),
  );
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const nativeAuto = captureGraph?.ledger && mode === 'hands-free';
  const detectorEdge = edge => window.__fixtureDetectorEdge(edge);
  const press = () => {
    if (mode === "hold") dispatch("therapy:voice-arm");
    return mic.indexNow();
  };
  const start = () => nativeAuto ? detectorEdge('onset') : dispatch("therapy:voice-start", { mode });
  const end = () => nativeAuto ? detectorEdge('endpoint') : dispatch("therapy:voice-end", { cancelled:false });
  const holdDone = (run, how) => {
    const worker = captureGraph.worker;
    if (captureGraph.ledger) {
      const original = captureRecoveryStore.stagePublication.bind(captureRecoveryStore);
      const held = window.__heldPublications = {
        proposals: new Set(), releasedCheckpoints: new Set(), staging: [],
      };
      const pending = new Map();
      let unblock;
      const gate = new Promise(resolve => { unblock = resolve; });
      window.__releaseHeldDones = unblock;
      worker.addEventListener("message", ({data}) => {
        if (data.type === "effect-start" && data.effect.type === "checkpoint"
            && data.effect.releaseUs !== null && data.effect.raw.pcm.length) {
          pending.set(data.id,data.effect.id);
        } else if (data.type === "effect-end" && pending.has(data.id)) {
          held.releasedCheckpoints.add(pending.get(data.id));
          pending.delete(data.id);
        }
      });
      captureRecoveryStore.stagePublication = async intent => {
        held.staging.push({id: intent.id, revision: intent.revision, at: performance.now()});
        if (run === null || run === intent.id) {
          held.proposals.add(intent.id);
          await gate;
        }
        const staged = await original(intent);
        held.staging.push({id: intent.id, staged: Boolean(staged), at: performance.now()});
        return staged;
      };
      return;
    }
    const deliver = worker.onmessage;
    window.__heldDones = [];
    window.__releaseHeldDones = () => {
      worker.onmessage = deliver;
      for (const event of window.__heldDones.splice(0)) deliver.call(worker, event);
    };
    worker.onmessage = (event) => {
      if (event.data?.done && (run === null || event.data.run === run)) {
        if (how === "hold") window.__heldDones.push(event);
        return;
      }
      deliver.call(worker, event);
    };
  };
  const marks = {};
  const played = mic.play(32000, 0);
  await wait(100);
  marks.press1 = press();
  await wait(200);
  if (window.__waitForFixtureDetectorAnchor) await window.__waitForFixtureDetectorAnchor();
  start();
  if (holdBothDones) holdDone(null, "hold");
  if (firstDone) holdDone(captureGraph.ledger ? nativeGesture : captureRun, firstDone);
  await wait(700 - stallLeadMs);
  if (stallMs) captureGraph.worker.postMessage({ cmd: "__stall", ms: stallMs });
  await wait(stallLeadMs);
  // Turn 1's run reports its tail just before its `done` is handled.
  const firstReported = new Promise(resolve => {
    if (captureGraph?.ledger) {
      const id = nativeGesture;
      const worker = captureGraph.worker;
      const sealed = ({data}) => {
        if (data.type !== 'effect' || data.effect.type !== 'sealed' || data.effect.id !== id) return;
        worker.removeEventListener('message', sealed);
        window.__firstRunReport = data.effect;
        setTimeout(resolve, 0);
      };
      worker.addEventListener('message', sealed);
    } else window.addEventListener('therapy:capture-run', event => {
      window.__firstRunReport = event.detail;
      setTimeout(resolve, 0);
    }, {once:true});
  });
  marks.release1 = mic.indexNow();
  marks.release1At = performance.now();
  if (cancelFirst) dispatch("therapy:voice-end", { cancelled: true });
  else end();
  if (nextAfterDone) await Promise.race([firstReported, wait(8000).then(() => {
    throw new Error("first capture never sealed: " + JSON.stringify(window.__ledgerDiag?.cuts));
  })]);
  else await wait(gapMs);
  if (cancelNext) {
    // The next gesture is abandoned before its turn opens, in one task.
    start();
    dispatch("therapy:voice-end", { cancelled: true });
    marks.cancelledAt = mic.indexNow();
    await played;
    return marks;
  }
  marks.press2At = performance.now();
  marks.press2 = press();
  if (retouchOnly) return marks;
  await wait(mode === "hold" ? 200 : 0);
  start();
  await wait(500);
  marks.release2 = mic.indexNow();
  end();
  await played;
  return marks;
}"""


def _open_native_ramp(app: AppHarness, *, hands_free: bool = True) -> None:
    simulate_default_audio_rate(app, RATE)
    route_stallable_worker(app)
    install_ledger_diag(app, anchor_ramp=True)
    app.page.add_init_script(RAMP_MICROPHONE)
    app.page.add_init_script(_GAP_FREE_PROCESSOR_RAMP)
    app.reopen()
    go_live(app)
    if hands_free:
        _enable_fixture_detector(app)
    # Wait for two look-back windows of input so marker startup is outside the captured span.
    app.page.wait_for_function("""handsFree => pushToTalk !== handsFree && __gapFreeInput.frames * __gapFreeInput.size
        >= AUDIO_TURN_PRE_ROLL_SAMPLES * 2 && __captureLedger.workers.some(worker =>
            worker.effects.some(effect => effect.type === "native-first-pcm"))""", arg=hands_free, timeout=WAIT_MS)


def _enable_fixture_detector(app: AppHarness) -> None:
    """The detector reports sample offsets in the ledger, independently of worker delivery lag."""
    app.page.evaluate("""timeoutMs => {
          document.dispatchEvent(new CustomEvent("therapy:hands-free", {detail: {enabled: true}}));
          const dock = captureGraph.ledger.mountDock();
          const deliver = dock.effect;
          dock.effect = effect => {
            if (effect.type !== "detector") deliver(effect);
          };
          window.__waitForFixtureDetectorAnchor = async () => {
            const worker = captureGraph.worker;
            const deadline = performance.now() + timeoutMs;
            while (!window.__rampAnchors.has(worker)) {
              if (performance.now() >= deadline) throw new Error("fixture detector ramp anchor did not arrive");
              await new Promise(resolve => setTimeout(resolve, 0));
            }
          };
          window.__fixtureDetectorEdge = edge => {
            const {source, offset} = window.__rampAnchors.get(captureGraph.worker);
            const sample = window.__rampMic.indexNow() - offset;
            deliver({type: "detector", edge, source, sample, nativeUs: Date.now() * 1000});
          };
        }""", WAIT_MS)


def _run_timeline(
    app: AppHarness,
    *,
    mode: str = "hold",
    stall_ms: int = 0,
    gap_ms: int = 250,
    cancel_next: bool = False,
    retouch_only: bool = False,
    first_done: str | None = None,
    hold_both_dones: bool = False,
    next_after_done: bool = False,
    cancel_first: bool = False,
    device_rate: int | None = None,
) -> dict[str, int]:
    return cast(
        "dict[str, int]",
        app.page.evaluate(
            _TIMELINE if device_rate is None else _TIMELINE.replace(
                "mic.indexNow()",
                "Math.round((mic.input.context.currentTime - mic.input.startedAt) * mic.input.context.sampleRate)",
            ),
            {
                "mode": mode,
                "stallMs": stall_ms,
                "stallLeadMs": 300,
                "gapMs": gap_ms,
                "cancelNext": cancel_next,
                "retouchOnly": retouch_only,
                "firstDone": first_done,
                "holdBothDones": hold_both_dones,
                "nextAfterDone": next_after_done,
                "cancelFirst": cancel_first,
            },
        ),
    )


def _wire_phases(app: AppHarness) -> list[tuple[str, str]]:
    return [
        (cast("str", message["turn_id"]), cast("str", message["phase"]))
        for message in app.sent_on_every_peer()
        if message.get("type") == "audio_turn"
    ]


def _two_turns(app: AppHarness, marks: dict[str, int], *, acknowledged: bool = False) -> dict[str, object]:
    """Measure both turns against the ramp, every value printed on failure."""
    if _uses_v62(app) and not acknowledged:
        wait_for_phase(app, "end", 1)
        _ack_first_native_turn(app)
    wait_for_phase(app, "end", 2)
    turns = wire_turns(app)
    order = wire_turn_order(app)
    phases = _wire_phases(app)
    first, second = order[0], order[1]
    span1 = ramp_span(turns.get(first, []))
    span2 = ramp_span(turns.get(second, []))
    end1 = phases.index((first, "end"))
    begin2 = phases.index((second, "begin"))
    return {
        "marks": marks,
        "turn1": {"first": span1[0], "last": span1[1], "unbroken": span1[2]},
        "turn2": {"first": span2[0], "last": span2[1], "unbroken": span2[2]},
        "end1_at": end1,
        "begin2_at": begin2,
        "turn_ids": order,
        # Turn 1's own boundary report: whether its tail was cut on an anchored clock,
        # its stop as sent and received (`stopCommand`), and the frames either side
        # of the cut (`cut`), so a red past the margin says which side moved.
        "turn1_run_report": app.page.evaluate("() => window.__firstRunReport ?? null"),
    }


def _uses_v62(app: AppHarness) -> bool:
    return app.page.evaluate("() => !!captureGraph?.ledger || !!window.__heldPublications") is True


def _ack_first_native_turn(app: AppHarness, *, empty: bool = False) -> None:
    first = wire_turn_order(app)[0]
    messages = [m for m in app.sent() if m.get("type") == "audio_turn" and m.get("turn_id") == first]
    assert messages[-1]["phase"] == "end", messages
    if empty:
        assert [(m["phase"], m["seq"]) for m in messages] == [("begin", 0), ("end", 1)], messages
        assert all("pcm" not in m for m in messages), messages
        app.receive({"type": "audio_turn_ack", "turn_id": first, "status": "rejected", "reason": "empty"})
    else:
        assert any(m.get("phase") == "chunk" and m.get("pcm") for m in messages), messages
        app.receive({"type": "audio_turn_ack", "turn_id": first, "status": "accepted",
                     "acceptance": "durable_audio", "session_id": "test-session"})


def _wait_for_native_cut_and_successor_samples(app: AppHarness) -> None:
    app.page.wait_for_function("""() => {
      const {proposals,releasedCheckpoints}=__heldPublications;
      return proposals.size===1 && [...releasedCheckpoints].some(id=>!proposals.has(id));
    }""", timeout=WAIT_MS)


def _turn_one_whole_and_first(measured: dict[str, object]) -> tuple[int, int, str]:
    """Turn 1 ends at its release and goes on the wire first; returns its last
    index, turn 2's first, and the printed evidence."""
    marks = cast("dict[str, int]", measured["marks"])
    turn1 = cast("dict[str, object]", measured["turn1"])
    turn2 = cast("dict[str, object]", measured["turn2"])
    evidence = json.dumps(measured, sort_keys=True)
    print(f"RE_PRESS_TURNS {evidence}", flush=True)
    last1 = cast("int", turn1["last"])
    first2 = cast("int", turn2["first"])
    assert turn1["unbroken"] is True, f"turn 1 has a hole: {evidence}"
    assert turn2["unbroken"] is True, f"turn 2 has a hole: {evidence}"
    # A posted turn has no sealed cut. It holds the microphone's own samples up to its release.
    floor = marks["release1"] - FRAME_SAMPLES if "posted" in turn1 else _release_floor(
        measured["turn1_run_report"], marks["release1"])
    assert last1 >= floor, (
        f"turn 1 lost words before its release: {evidence}"
    )
    assert last1 <= marks["release1"] + CUT_SAMPLES, (
        f"turn 1 ran past its release by more than the margin: {evidence}"
    )
    # The ramp is 1-based. The first sample after a press at N is N + 1.
    assert first2 <= marks["press2"] + 1, f"turn 2 lost words after its press: {evidence}"
    assert cast("int", measured["end1_at"]) < cast("int", measured["begin2_at"]), (
        f"turn 2's begin reached the wire before turn 1's end: {evidence}"
    )
    return last1, first2, evidence


def _assert_pressed_turns(measured: dict[str, object]) -> None:
    """Turn 2 holds nothing of turn 1 and nothing from before its own press less
    the margin: from the first frame ending at or after press - M, less the
    clock's late error."""
    last1, first2, evidence = _turn_one_whole_and_first(measured)
    press2 = cast("dict[str, int]", measured["marks"])["press2"]
    first_frame_in_margin = (
        press2 - MARGIN_SAMPLES - FRAME_SAMPLES + 1 - _CLOCK_LATE_SAMPLES
    )
    assert last1 < first2, f"turn 2 repeats turn 1's audio: {evidence}"
    assert first2 >= first_frame_in_margin, (
        f"turn 2 carries audio from before its press: {evidence}"
    )


def _assert_contiguous_turns(measured: dict[str, object]) -> None:
    """Hands-free: turn 2 starts with the sample after turn 1's last."""
    last1, first2, evidence = _turn_one_whole_and_first(measured)
    assert first2 == last1 + 1, f"turn 2 does not start where turn 1 ended: {evidence}"


# mstp: measures the track processor's raw microphone samples across both turns.
@pytest.mark.mstp
def test_a_re_press_under_worker_lag_keeps_both_turns_whole(app: AppHarness) -> None:
    """P1: the worker is busy for 600 ms across the release, then turn 2 begins.

    The microphone passes through that worker, so turn 2 may lack its proof. It is then posted.
    """
    route_stallable_worker(app)
    simulate_default_audio_rate(app, RATE)
    app.page.add_init_script(KEPT_SPY)
    open_ramp_microphone(app)
    posts = VoiceTurnPosts(app)
    go_live(app)
    marks = _run_timeline(app, stall_ms=600)
    wait_for_phase(app, "end", 1)
    # A first turn that was posted is empty on the channel, and the server says so. A second one
    # posted after it is delivered whole without opening there.
    first_posted = wire_turn_order(app)[0] not in wire_turns(app)
    if first_posted:
        _ack_first_native_turn(app, empty=True)
        app.page.wait_for_function("""() => __kept.filter(effect => effect.type === 'draft').length === 2
            || __rtc.channel().sent.map(raw => JSON.parse(raw)).filter(m => m.type === 'audio_turn' && m.phase === 'end')
                .length === 2""", timeout=WAIT_MS)
    drafts = kept_drafts(app)
    if first_posted and len(drafts) == 2:
        assert drafts[0]["id"] == wire_turn_order(app)[0], "the second message was finished before the first"
        measured: dict[str, object] = {"marks": marks, "turn_ids": [draft["id"] for draft in drafts],
                                       "end1_at": 0, "begin2_at": 1,
                                       "turn1_run_report": app.page.evaluate("() => window.__firstRunReport ?? null")}
    else:
        measured = _two_turns(app, marks, acknowledged=first_posted)
        drafts = kept_drafts(app)
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=WAIT_MS)
    assert [url.rsplit("/", 1)[-1].split("?")[0] for url, _ in posts.posts] == [draft["id"] for draft in drafts], (
        "the kept messages were not posted once each, in order"
    )
    for draft in drafts:
        own = copy(posts)
        own.posts = [post for post in posts.posts if draft["id"] in post[0]]
        assert_kept_turn_delivered(app, own, draft)
        first, last, unbroken = ramp_span(draft["pcm"])
        turn = f"turn{cast('list[str]', measured['turn_ids']).index(draft['id']) + 1}"
        measured[turn] = {"first": first, "last": last, "unbroken": unbroken, "posted": draft["reason"]}
    _assert_pressed_turns(measured)


# mstp: measures the track processor's raw microphone samples across both turns.
@pytest.mark.mstp
def test_a_re_press_on_a_fresh_worker_keeps_both_turns_whole(app: AppHarness) -> None:
    """Control: no lag, so turn 1 has answered its stop before turn 2's press.

    The same bounds as under lag: turn 2 starts at its own press minus the
    margin, after turn 1's last sample, and nothing after the press is lost.
    """
    route_stallable_worker(app)
    simulate_default_audio_rate(app, RATE)
    open_ramp_microphone(app)
    go_live(app)
    marks = _run_timeline(app)
    _assert_pressed_turns(_two_turns(app, marks))


@pytest.mark.parametrize("device_rate", [16_000, 44_100, 48_000])
def test_a_re_press_on_the_worklet_keeps_its_existing_bound(app: AppHarness, device_rate: int) -> None:
    """Control: the worklet stops on its audio thread and starts at the command.

    Its bound is the one it always had: turn 1 loses at most one batch before its
    release, turn 2 starts at or after turn 1's end and by its press plus one
    batch, and turn 1's `end` precedes turn 2's `begin`.
    """
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    if device_rate == RATE:
        simulate_default_audio_rate(app, device_rate)
        open_ramp_microphone(app)
    else:
        observe_capture_input(app)
        app.page.add_init_script(RAMP_MICROPHONE)
        observe_scheduled_render(app, device_rate, direct_mic=True, tap_input=True)
        app.reopen()
    go_live(app, "worklet")
    marks = _run_timeline(app, device_rate=device_rate if device_rate != RATE else None)
    measured = _two_turns(app, marks)
    if device_rate != RATE:
        _assert_device_rate_repress(app, device_rate, marks, measured)
        return
    evidence = json.dumps(measured, sort_keys=True)
    print(f"RE_PRESS_TURNS {evidence}", flush=True)
    turn1 = cast("dict[str, object]", measured["turn1"])
    turn2 = cast("dict[str, object]", measured["turn2"])
    last1 = cast("int", turn1["last"])
    first2 = cast("int", turn2["first"])
    # Whole-buffer inserts are reported, not failed (2026-10-13); anything else beyond the ruled
    # bounds reds.
    turns = wire_turns(app)
    for label, turn_id in zip(("turn 1", "turn 2"), cast("list[str]", measured["turn_ids"]), strict=False):
        pcm = turns.get(turn_id, [])
        ramp = [-value for value in pcm if value < 0]
        located = locate_with_whole_buffer_inserts(pcm, [-index for index in range(ramp[0], max(ramp) + 1)])
        assert located["mismatch"] is None, f"{label} beyond the ruled bounds: {located} {evidence}"
    assert last1 >= marks["release1"] - _WORKLET_BATCH_SAMPLES, evidence
    assert last1 < first2 <= marks["press2"] + _WORKLET_BATCH_SAMPLES, evidence
    assert cast("int", measured["end1_at"]) < cast("int", measured["begin2_at"]), (
        evidence
    )


def _assert_device_rate_repress(
    app: AppHarness, rate: int, marks: dict[str, int], measured: dict[str, Any],
) -> None:
    observed: dict[str, Any] = app.page.evaluate("""() => ({...__captureInputObservation,origin:performance.timeOrigin,
      scheduled:__rampMic.input.scheduledRamp,
      rate:__rampMic.input.context.sampleRate})""")
    assert observed["rate"] == rate
    turns = wire_turns(app)
    order = wire_turn_order(app)
    assert len(turns) == len(order) == 2, (turns.keys(), measured)
    assert not app.page.locator("[data-voice-unsent],[data-capture-overlap]").count()
    schedule = observed["scheduled"]
    previous_end = 0
    bounds: list[tuple[int, int]] = []
    for turn_id in order:
        first, end, _ = _input_span(observed, turn_id, rate, previous_end)
        epoch = next(command["frameMapping"]["sourceEpoch"] for command in observed["commands"]
                     if command["type"] == "arm" and command["id"] == turn_id)
        _assert_gated_input_pcm(app, turns[turn_id], first, end, schedule, epoch)
        assert first >= previous_end
        previous_end=end
        bounds.append((first-schedule["first"],end-schedule["first"]-1))
    batch=math.ceil(_WORKLET_BATCH_SAMPLES*rate/RATE)
    assert bounds[0][1] >= marks["release1"]-batch, (marks,bounds)
    assert bounds[0][1] < bounds[1][0] <= marks["press2"]+batch, (marks,bounds)
    assert measured["end1_at"] < measured["begin2_at"], measured


# mstp: drives hands-free through the native ledger's detector and clock evidence.
@pytest.mark.mstp
def test_consecutive_hands_free_turns_under_lag_stay_whole(app: AppHarness) -> None:
    """Hands-free: the next utterance opens while the last is still stopping."""
    _open_native_ramp(app)
    marks = _run_timeline(app, mode="hands-free", stall_ms=600)
    _assert_contiguous_turns(_two_turns(app, marks))


# mstp: measures the track processor's raw microphone samples across both turns.
@pytest.mark.mstp
def test_cancelling_the_next_gesture_keeps_the_turn_still_stopping(
    app: AppHarness,
) -> None:
    """An abandoned press cannot discard the turn whose `done` is still owed."""
    route_stallable_worker(app)
    simulate_default_audio_rate(app, RATE)
    open_ramp_microphone(app)
    go_live(app)
    # Hold delivery at the page even after the capture-boundary window has closed.
    marks = _run_timeline(app, stall_ms=600, first_done="hold", cancel_next=True)
    app.page.wait_for_function(
        """() => window.__heldPublications ? window.__heldPublications.proposals.size===1
            : window.__heldDones.length === 1""", timeout=WAIT_MS,
    )
    app.page.evaluate("() => window.__releaseHeldDones()")
    wait_for_phase(app, "end", 1)
    turns = wire_turns(app)
    order = wire_turn_order(app)
    phases = _wire_phases(app)
    measured = {
        "marks": marks,
        "turn_ids": order,
        "phases": phases,
        "spans": {turn_id: ramp_span(turns.get(turn_id, [])) for turn_id in order},
        "outbox": app.page.evaluate("() => [...audioTurnOutbox.keys()]"),
    }
    evidence = json.dumps(measured, sort_keys=True)
    print(f"RE_PRESS_CANCEL {evidence}", flush=True)
    assert len(order) == 1, f"the abandoned press put a turn on the wire: {evidence}"
    first, last, unbroken = ramp_span(turns.get(order[0], []))
    assert unbroken, evidence
    assert first <= marks["press1"] + 1, evidence
    report = app.page.evaluate("() => window.__firstRunReport ?? null")
    assert last >= _release_floor(report, marks["release1"]), (
        f"turn 1 was cut or discarded: {evidence} {report}"
    )


def _settled(app: AppHarness, count: int, *, cancelled: bool = False) -> dict[str, object]:
    """Wait until `count` turns are sent or kept unsent; what each became, the
    capture clock's evidence and every run's report."""
    if _uses_v62(app):
        wait_for_phase(app, "end", 1)
        _ack_first_native_turn(app, empty=cancelled)
    app.page.wait_for_function(
        """(count) => window.__rtc.peers
            .flatMap((peer) => peer.channels || [])
            .flatMap((channel) => channel.sent || [])
            .map((raw) => JSON.parse(raw))
            .filter((message) => message.type === "audio_turn" && message.phase === "end")
            .length + (captureGraph?.ledger ? captureRecoveryStore.items().length : unsentAudioTurnDrafts.size) >= count""",
        arg=count,
        timeout=WAIT_MS,
    )
    return {
        "drafts": app.page.evaluate("""() => captureGraph?.ledger
            ? captureRecoveryStore.items().map(({record}) => record.id) : [...unsentAudioTurnDrafts.keys()]"""),
        "wire": _wire_phases(app),
        "clock": app.page.evaluate(
            """() => window.__captureLedger.workers.flatMap(({commands}) => commands
                .filter(({cmd}) => cmd === "native-relay-clock" || cmd === "evidence")
                .map(({lowerUs, upperUs}) => ({lowerUs, upperUs, widthUs: upperUs - lowerUs})))"""
        ),
        "runs": app.page.evaluate("() => window.__captureRuns"),
    }


@pytest.mark.mstp
def test_a_press_just_after_a_release_sends_both_turns_whole(app: AppHarness) -> None:
    """Pressed again inside the stop's margin but 5 ms past the clock's width plus
    a frame, so every frame belongs to one gesture: both turns are sent whole,
    nothing lost or repeated between them."""
    open_ramp_microphone(app)
    go_live(app)
    app.page.wait_for_function(
        """() => window.__captureLedger.workers.some(({commands}) =>
            commands.some(({cmd}) => cmd === "native-relay-clock" || cmd === "evidence"))""",
        timeout=WAIT_MS,
    )
    width_us = cast(
        "float",
        app.page.evaluate(
            """() => Math.min(...window.__captureLedger.workers.flatMap(({commands}) =>
                commands.filter(({cmd}) => cmd === "native-relay-clock" || cmd === "evidence")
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
    marks = _run_timeline(app, gap_ms=gap_ms, cancel_first=True)
    # The cancelled turn closes empty on the wire.
    settled = _settled(app, 2, cancelled=True)
    order = wire_turn_order(app)
    turns = wire_turns(app)
    first, last, unbroken = ramp_span(turns.get(order[-1], []))
    evidence = json.dumps(
        {"marks": marks, "span": [first, last, unbroken], **settled}, sort_keys=True
    )
    print(f"QUICK_PRESS_AFTER_CANCEL {evidence}", flush=True)
    assert settled["drafts"] == [], f"the turn was kept unsent: {evidence}"
    cancelled, pressed = order
    assert cancelled not in turns, f"the cancelled turn sent audio: {evidence}"
    assert (pressed, "end") in _wire_phases(app), evidence
    # The cancel switched the microphone off, so the press hears it from the next frame on.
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


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_reconnect_while_a_turn_is_stopping_resends_it_before_the_next(
    app: AppHarness,
    kind: str,
) -> None:
    """A new channel replays every unconfirmed turn whole, oldest first."""
    if kind == "mstp":
        simulate_default_audio_rate(app, RATE)
    route_stallable_worker(app)
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.page.evaluate(
        """() => {
          const mic = window.__rampMic;
          window.__reconnectPlay = mic.play(32000, 0);
          const dispatch = (type, detail = {}) => document.dispatchEvent(
            new CustomEvent(type, { detail }),
          );
          window.__reconnectMarks = {};
          setTimeout(() => {
            dispatch("therapy:voice-arm");
            setTimeout(() => dispatch("therapy:voice-start", { mode: "hold" }), 200);
          }, 100);
          setTimeout(() => {
            captureGraph.worker.postMessage({ cmd: "__stall", ms: 900 });
          }, 700);
          setTimeout(() => {
            window.__reconnectMarks.release1 = mic.indexNow();
            dispatch("therapy:voice-end", { cancelled: false });
            setTimeout(() => {
              dispatch("therapy:voice-arm");
              dispatch("therapy:voice-start", { mode: "hold" });
              window.__reconnectMarks.press2 = mic.indexNow();
              }, 250);
          }, 1000);
        }"""
    )
    app.page.wait_for_function(
        "() => window.__reconnectMarks.press2 !== undefined", timeout=8_000
    )
    reconnect_mid_turn(app)
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled: false } }),
        )"""
    )
    if _uses_v62(app):
        wait_for_phase(app, "end", 1)
        _ack_first_native_turn(app)
    wait_for_phase(app, "end", 2)
    latest = cast(
        "list[dict[str, object]]",
        app.page.evaluate(
            """() => (window.__rtc.latest().channels.at(-1)?.sent || [])
              .map((raw) => JSON.parse(raw))
              .filter((message) => message.type === "audio_turn")
              .map((message) => ({ turn: message.turn_id, phase: message.phase }))"""
        ),
    )
    order = wire_turn_order(app)
    evidence = json.dumps({"order": order, "new_channel": latest}, sort_keys=True)
    print(f"RE_PRESS_RECONNECT {evidence}", flush=True)
    assert len(order) == 2, evidence
    first, second = order
    new_channel = [(entry["turn"], entry["phase"]) for entry in latest]
    assert (second, "begin") in new_channel, evidence
    assert (first, "end") in new_channel, evidence
    assert new_channel.index((first, "end")) < new_channel.index((second, "begin")), (
        f"the resend put turn 2's begin ahead of turn 1's end: {evidence}"
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_two_turns_still_stopping_both_reach_the_wire_when_the_page_goes_away(
    app: AppHarness,
    kind: str,
) -> None:
    """R1: a lifecycle flush sends the held newer turn too, after the older one."""
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.page.evaluate(
        """() => {
            window.__persisted = [];
            persistAudioTurn = (turnId) => window.__persisted.push(turnId);
            waitForAudioTurnAcknowledgement = () => new Promise(() => {});
        }"""
    )
    marks = _run_timeline(app, hold_both_dones=True)
    if _uses_v62(app):
        _wait_for_native_cut_and_successor_samples(app)
        app.page.evaluate("""() => {
          window.dispatchEvent(new PageTransitionEvent('pagehide'));
          window.__releaseHeldDones();
        }""")
        wait_for_phase(app, "end", 1)
        first = wire_turn_order(app)[0]
        saved_a = app.page.evaluate("() => captureRecoveryStore.publications()")
        assert first in [record["id"] for record in saved_a], saved_a
        _ack_first_native_turn(app)
        wait_for_phase(app, "end", 2)
        first_again, second = wire_turn_order(app)
        assert first_again == first
        phases = _wire_phases(app)
        assert (first, "end") in phases, phases
        assert (second, "end") in phases, phases
        assert phases.index((first, "end")) < phases.index((second, "begin")), phases
        saved_b = app.page.evaluate("() => captureRecoveryStore.publications()")
        assert second in [record["id"] for record in saved_b], saved_b
        assert set(wire_turns(app)) == {first, second}
        return
    app.page.wait_for_function(
        """() => window.__heldDones.length === 2
            && stoppingTurns.length === 2
            && stoppingTurns.every(record => record.chunks.some(chunk => chunk.length))""",
        timeout=WAIT_MS,
    )
    stopping = app.page.evaluate(
        """() => stoppingTurns.map((record) => ({
            kind: record.kind, held: record.heldMessages?.length ?? null,
        }))"""
    )
    assert stopping == [
        {"kind": "turn", "held": None},
        {"kind": "turn", "held": 1},
    ], f"both turns were meant to be stopping, the newer held: {stopping}"

    app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")

    phases = _wire_phases(app)
    order = wire_turn_order(app)
    persisted = cast("list[str]", app.page.evaluate("() => window.__persisted"))
    evidence = json.dumps(
        {"marks": marks, "order": order, "phases": phases, "persisted": persisted},
        sort_keys=True,
    )
    print(f"RE_PRESS_LIFECYCLE {evidence}", flush=True)
    assert len(order) == 2, f"a stopping turn never reached the wire: {evidence}"
    first, second = order
    assert (first, "end") in phases, evidence
    assert (second, "end") in phases, f"the newer turn was never closed: {evidence}"
    assert phases.index((first, "end")) < phases.index((second, "begin")), evidence
    assert set(persisted) == {first, second}, evidence


# mstp: measures the track processor's raw microphone samples across both turns.
@pytest.mark.mstp
def test_a_later_turns_done_handled_first_still_puts_both_turns_on_the_wire(
    app: AppHarness,
) -> None:
    """R1: turn 2's `done` is handled before turn 1's; both still go out whole."""
    open_ramp_microphone(app)
    go_live(app)
    marks = _run_timeline(app, first_done="hold")
    if _uses_v62(app):
        _wait_for_native_cut_and_successor_samples(app)
        assert not wire_turns(app)
        app.page.evaluate("() => window.__releaseHeldDones()")
        _assert_pressed_turns(_two_turns(app, marks))
        return
    app.page.wait_for_function(
        """() => stoppingTurns.length === 2
            && stoppingTurns[1].done === true
            && window.__heldDones.length === 1""",
        timeout=WAIT_MS,
    )
    app.page.evaluate("() => window.__releaseHeldDones()")
    _assert_pressed_turns(_two_turns(app, marks))


# mstp: measures the track processor's raw microphone samples across both turns.
@pytest.mark.mstp
def test_a_superseded_reconnect_after_a_re_touch_keeps_the_stopping_turn_whole(
    app: AppHarness,
) -> None:
    """R2: an attempt that took the new microphone is cleaned up mid-stop."""
    route_stallable_worker(app)
    open_ramp_microphone(app)
    # Start the reconnect scenario with a known ordering scope.
    app.page.wait_for_function("""() => audioTurnOutboxHydrationState === 'ready'
        && captureRuntime.hydrated""", timeout=10_000)
    go_live(app)
    app.hang("/api/offer")
    marks = _run_timeline(app, stall_ms=2_000, retouch_only=True)
    assert app.page.evaluate("""() => captureGraph?.ledger
        ? [...nativeRows.values()].filter(row => row.released).length : stoppingTurns.length""") == 1
    app.close_channel()
    app.page.evaluate(
        """() => {
            window.__previousMicTrack = micTrack;
            Reconnect.stop(); // the owner asks: a retry of the app's own opens no idle microphone
            startConversation().catch(observeConnectionRejection);
        }"""
    )
    app.page.wait_for_function(
        "() => micTrack !== null && micTrack !== window.__previousMicTrack",
        timeout=WAIT_MS,
    )
    # Superseded before it connects: its cleanup owns the microphone it took.
    app.hung.discard("/api/offer")
    app.page.evaluate("() => cancelConnectionAttempt()")
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }"
    )
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=WAIT_MS
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    wait_for_phase(app, "end", 1)
    turns = wire_turns(app)
    order = wire_turn_order(app)
    first, last, unbroken = ramp_span(turns.get(order[0], []))
    evidence = json.dumps(
        {"marks": marks, "turn1": [first, last, unbroken], "order": order},
        sort_keys=True,
    )
    print(f"RE_PRESS_FLAP {evidence}", flush=True)
    assert unbroken, evidence
    report = app.page.evaluate("() => window.__firstRunReport ?? null")
    assert last >= _release_floor(report, marks["release1"]), (
        f"turn 1 was flushed before its tail: {evidence} {report}"
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_done_that_never_comes_does_not_hold_back_the_next_turn(
    app: AppHarness,
    kind: str,
) -> None:
    """Lost done keeps turn 1 off the wire for the outbox to post whole, then releases the whole
    successor."""
    # Both turns' boundaries are the property: on the worklet the ramp plays in the capture context.
    if kind == "worklet":
        simulate_default_audio_rate(app, 16_000)
        observe_endpoint_input(app)
    app.page.add_init_script(KEPT_SPY)
    open_ramp_microphone(app, kind, in_capture_context=kind == "worklet")
    posts = VoiceTurnPosts(app)
    go_live(app, kind)
    if kind == "worklet":
        wait_for_render_input(app)
    hard_cap_ms = cast(
        "int",
        app.page.evaluate(
            "async () => (await import('/capture-v61/mic-capture-boundaries.js')).TAIL_HARD_CAP_MS"
        ),
    )
    watchdog_ms = cast("int", app.page.evaluate("() => CAPTURE_STOP_WATCHDOG_MS"))
    assert watchdog_ms > hard_cap_ms, "the page would give up before the worker does"
    app.page.evaluate("""() => {
      window.__beginDraftWitnesses=[];
      const channel=window.__rtc.channel();
      const send=channel.send.bind(channel);
      let first=null;
      channel.send=raw=>{
        const message=JSON.parse(raw);
        if(message.type==='audio_turn' && message.phase==='begin'){
          first ??= message.turn_id;
          const firstDraft=captureGraph?.ledger
            ? window.__kept.some(effect=>effect.ids.includes(first))
            : unsentAudioTurnDrafts.has(first);
          window.__beginDraftWitnesses.push({id:message.turn_id,firstDraft});
        }
        return send(raw);
      };
    }""")
    marks = _run_timeline(app, first_done="drop")
    native = _uses_v62(app)
    if native:
        wait_for_phase(app, "end", 1, timeout=watchdog_ms + 3_000)
        # The empty close must unblock a successor whose PCM is already staged.
        app.page.wait_for_function(
            "() => __heldPublications.staging.some(record=>record.staged)",
            timeout=800,
        )
        _ack_first_native_turn(app, empty=True)
        wait_for_phase(app, "end", 2)
        kept = kept_drafts(app)
        retained = [{"id": d["id"], "disposition": d["disposition"], "samples": len(d["pcm"])} for d in kept]
        evidence = {
            "drafts": retained, "wire": _wire_phases(app),
            "staging": app.page.evaluate("() => __heldPublications.staging"),
            "commands": app.page.evaluate("""() => window.__captureLedger.workers.flatMap(({commands}) =>
                commands.filter(({type}) => ['release','published','bind-session','input-barrier'].includes(type)))"""),
        }
        assert len(retained) == 1, evidence
    else:
        # The worker gives up on a tail by its hard cap; the page by that and slack.
        app.page.wait_for_function(
            """() => window.__rtc.peers
                .flatMap((peer) => peer.channels || [])
                .flatMap((channel) => channel.sent || [])
                .map((raw) => JSON.parse(raw))
                .filter((message) => message.type === "audio_turn" && message.phase === "end")
                .length >= 1 && unsentAudioTurnDrafts.size === 1""",
            timeout=watchdog_ms + 3_000,
        )
    order = wire_turn_order(app)
    assert len(order) == 2, order
    first, second = order
    app.receive({"type": "audio_turn_ack", "turn_id": second, "status": "accepted",
                 "acceptance": "durable_audio", "session_id": "test-session"})
    if native:
        [kept_first] = kept_drafts(app)
        assert_kept_turn_delivered(app, posts, kept_first)
        draft: dict[str, object] = {"turn_id": kept_first["id"], "pcm": kept_first["pcm"],
                                    "capture_unconfirmed": kept_first["disposition"] == "unsent-incomplete"}
    else:
        draft = cast("dict[str, object]", app.page.evaluate(
            """id => { const {record}=unsentAudioTurnDrafts.get(id); return {...record, pcm:Array.from(record.pcm)}; }""",
            first,
        ))
    wire = wire_turns(app)
    span1 = ramp_span(cast("list[int]", draft["pcm"]))
    span2 = ramp_span(wire.get(second, []))
    evidence = {"marks": marks, "first": span1, "second": span2, "order": order}
    print("RE_PRESS_WATCHDOG_DRAFT " + json.dumps(evidence, sort_keys=True), flush=True)
    assert draft["turn_id"] == first, evidence
    assert draft["capture_unconfirmed"] is True, evidence
    assert first not in wire, evidence
    if not native:
        assert (first, "end") not in _wire_phases(app), evidence
    assert (second, "end") in _wire_phases(app), evidence
    assert span1[2] is True, evidence
    assert span2[2] is True, evidence
    if kind == "worklet":
        assert span1[1] < span2[0], evidence
        assert_endpoint_input(app, first, cast("list[int]", draft["pcm"]), case="never-done", hold="A")
        assert_endpoint_input(app, second, wire[second], case="never-done", hold="B")
    else:
        assert (
            marks["release1"]
            <= span1[1]
            <= marks["release1"] + CUT_SAMPLES
        ), evidence
        assert span1[1] < span2[0] <= marks["press2"] + 1, evidence
        assert (
            span2[0]
            >= marks["press2"] - MARGIN_SAMPLES - FRAME_SAMPLES + 1 - _CLOCK_LATE_SAMPLES
        ), evidence
    witnesses = app.page.evaluate("() => window.__beginDraftWitnesses")
    assert witnesses == [
        {"id": first, "firstDraft": False},
        {"id": second, "firstDraft": True},
    ], witnesses


# mstp: drives hands-free through the native ledger's detector and clock evidence.
@pytest.mark.mstp
def test_hands_free_listens_on_from_where_a_lagging_turn_ended(
    app: AppHarness,
) -> None:
    """A late `done` restarts pre-roll at the prior tail, subject to the look-back."""
    _open_native_ramp(app)
    marks = _run_timeline(app, mode="hands-free", stall_ms=700, next_after_done=True)
    measured = _two_turns(app, marks)
    last1, first2, evidence = _turn_one_whole_and_first(measured)
    lookback = cast("int", app.page.evaluate("() => AUDIO_TURN_PRE_ROLL_SAMPLES"))
    cutoff = marks["press2"] - lookback
    read = app.page.evaluate("() => window.__gapFreeInput")
    edges = app.page.evaluate("() => window.__ledgerDiag.inputs.filter(i => ['arm','release'].includes(i.type))")
    print(f"HANDS_FREE_EDGES {json.dumps({'input': read, 'edges': edges})}", flush=True)
    assert read["frames"] > 0, ("precondition: the processor read no gap-free frame", read)
    assert read["phase"] is not None, ("precondition: the ramp never reached the processor", read)
    assert read["breaks"] == [], ("precondition: the processor's frames had a gap", read)
    assert first2 >= max(last1 + 1, cutoff - FRAME_SAMPLES), evidence
    assert first2 <= max(last1 + 1, cutoff + _CLOCK_LATE_SAMPLES + FRAME_SAMPLES), evidence


# After RAMP_MICROPHONE: each processor made for a clone of the microphone reads frames stamped back
# to back from its first frame, as many as the clone's own frames cover in time, so a delivery gap is
# filled rather than passed on (the push-to-talk branch's continuous input, here carrying the ramp).
# The ramp's values name their own index, so the first ramp sample delivered places the whole ramp
# on that timeline.
_GAP_FREE_PROCESSOR_RAMP: Final = """(() => {
  const ledger = window.__captureLedger;
  const state = window.__gapFreeInput = {phase: null, frames: 0, breaks: []};
  const NativeProcessor = window.MediaStreamTrackProcessor;
  window.MediaStreamTrackProcessor = function (init) {
    const real = new NativeProcessor(init);
    if (!ledger.clones.includes(init?.track)) return real;
    const reader = real.readable.getReader();
    const pending = [];
    let anchor = null;
    let count = 0;
    let lastEnd = null;
    const sample = (p) => {
      const index = state.phase === null ? 0 : p + state.phase;
      return index >= 1 && index <= 32000 ? -index / 32768 : 0;
    };
    const readable = new ReadableStream({
      async pull(controller) {
        while (!pending.length) {
          const {done, value: frame} = await reader.read();
          if (done) { controller.close(); return; }
          const {sampleRate: rate, numberOfFrames: size, timestamp} = frame;
          const data = new Float32Array(size);
          frame.copyTo(data, {planeIndex: 0, format: "f32-planar"});
          frame.close();
          anchor ??= timestamp;
          Object.assign(state, {anchor, rate, size});
          if (state.phase === null) {
            const at = data.findIndex((x) => x < 0);
            if (at >= 0) {
              const position = Math.round((timestamp - anchor) * rate / 1e6) + at;
              state.phase = Math.round(-data[at] * 32768) - position;
            }
          }
          const until = timestamp + size * 1e6 / rate;
          while (anchor + (count + size) * 1e6 / rate <= until + 1) {
            const out = new Float32Array(size);
            for (let i = 0; i < size; i += 1) out[i] = sample(count + i);
            const at = Math.round(anchor + count * 1e6 / rate);
            if (lastEnd !== null && Math.abs(at - lastEnd) > 1) state.breaks.push([lastEnd, at]);
            lastEnd = at + size * 1e6 / rate;
            pending.push(new AudioData({format: "f32-planar", sampleRate: rate, numberOfFrames: size,
              numberOfChannels: 1, timestamp: at, data: out}));
            state.frames += 1;
            count += size;
          }
        }
        controller.enqueue(pending.shift());
      },
      cancel: (reason) => reader.cancel(reason),
    // Keep pulling at the device cadence while the worker is stalled.
    }, {highWaterMark: init.maxBufferSize});
    return {readable, get discardedFrames() { return real.discardedFrames === undefined ? undefined : 0; }};
  };
})();"""


# Press at 100 ms, start 200 ms later, a worker stall from 300 ms before the
# release (or cancel) at 1 s, then `then` in the same task as the release.
_RELEASE_UNDER_LAG: Final = """async ({ stallMs, then, cancelled = false }) => {
  const mic = window.__rampMic;
  const dispatch = (type, detail = {}) => document.dispatchEvent(
    new CustomEvent(type, { detail }),
  );
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const marks = {};
  void mic.play(32000, 0);
  await wait(100);
  dispatch("therapy:voice-arm");
  marks.press1 = mic.indexNow();
  await wait(200);
  dispatch("therapy:voice-start", { mode: "hold" });
  await wait(400);
  captureGraph.worker.postMessage({ cmd: "__stall", ms: stallMs });
  await wait(300);
  marks.release1 = mic.indexNow();
  dispatch("therapy:voice-end", { cancelled });
  if (then === "hang-up") void disconnectVoice();
  return marks;
}"""


# Records each hang-up request with what the wire carried when it was sent, and
# answers it at once or, with `hold`, only when `__answerDisconnect()` is called.
_RECORD_DISCONNECTS: Final = """(hold) => {
    const realFetch = window.fetch.bind(window);
    window.__disconnectRequests = [];
    const answer = () => new Response(
        JSON.stringify({ disconnected: true }),
        { status: 200, headers: { "Content-Type": "application/json" } },
    );
    window.fetch = (input, init) => {
        const url = String(input);
        if (!url.startsWith("/api/voice/disconnect?")) return realFetch(input, init);
        const ended = window.__rtc.peers
            .flatMap((peer) => peer.channels || [])
            .flatMap((channel) => channel.sent || [])
            .map((raw) => JSON.parse(raw))
            .filter((message) => message.type === "audio_turn" && message.phase === "end")
            .map((message) => message.turn_id);
        window.__disconnectRequests.push({
            url, endTurnIds: ended, stoppingAtPost: stoppingTurns.length
              + [...nativeRows.values()].filter(row => row.released).length,
        });
        if (!hold) return Promise.resolve(answer());
        // Held like a slow server, and given up like a real fetch on its signal.
        return new Promise((resolve, reject) => {
            window.__answerDisconnect = () => resolve(answer());
            init?.signal?.addEventListener("abort", () => reject(init.signal.reason));
        });
    };
}"""

# A press as the dock makes it: arm, then a cancelable start whose admission
# the dock awaits; a refused one is never followed by an end.
# Playwright passes `null`, not `undefined`, for a missing argument: always pass
# the mode.
_PRESS: Final = """async (mode) => {
    const dispatch = (type, detail = {}) => {
        const event = new CustomEvent(type, { detail, cancelable: true });
        document.dispatchEvent(event);
        return event;
    };
    const outboxBefore = audioTurnOutbox.size;
    // Hands-free's own pre-roll may already be armed; only the press's arming counts.
    const armedBefore = captureArmRequested;
    const atPress = {
        hangingUp: disconnectAttempt !== null,
        stopping: stoppingTurns.length
          + [...nativeRows.values()].filter(row => row.released).length,
        posted: window.__disconnectRequests?.length ?? null,
    };
    if (mode === "hold") dispatch("therapy:voice-arm");
    const start = dispatch("therapy:voice-start", { mode });
    const admitted = await Promise.resolve(
        start.detail.admission ?? !start.defaultPrevented,
    );
    const refusal = {
        atPress,
        admitted: admitted === true && !start.defaultPrevented,
        prevented: start.defaultPrevented,
        bufferedTurnMode,
        captureActive,
        armedByPress: captureArmRequested && !armedBefore,
        outboxAdded: audioTurnOutbox.size - outboxBefore,
    };
    if (refusal.admitted) {
        await new Promise((resolve) => setTimeout(resolve, 300));
        dispatch("therapy:voice-end", { cancelled: false });
    }
    return refusal;
}"""

_REFUSED: Final = {
    "admitted": False,
    "prevented": True,
    "bufferedTurnMode": None,
    "captureActive": False,
    "armedByPress": False,
    "outboxAdded": 0,
}


def _record_disconnects(app: AppHarness, *, hold: bool = False) -> None:
    app.page.evaluate(_RECORD_DISCONNECTS, hold)


def _wire_audio_turn_ids(app: AppHarness) -> list[str]:
    return sorted(
        {
            cast("str", message["turn_id"])
            for message in app.sent_on_every_peer()
            if message.get("type") == "audio_turn"
        }
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_hanging_up_right_after_a_release_names_the_turn_still_stopping(
    app: AppHarness,
    kind: str,
) -> None:
    """C1: the hang-up waits for the stop, so the server holds the peer for it."""
    route_stallable_worker(app)
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    _record_disconnects(app)
    marks = cast(
        "dict[str, int]",
        app.page.evaluate(_RELEASE_UNDER_LAG, {"stallMs": 600, "then": "hang-up"}),
    )
    app.page.wait_for_function(
        "() => window.__disconnectRequests.length === 1", timeout=WAIT_MS
    )
    [request] = cast(
        "list[dict[str, object]]",
        app.page.evaluate("() => window.__disconnectRequests"),
    )
    order = wire_turn_order(app)
    named = cast(
        "list[str]",
        app.page.evaluate(
            "(url) => new URL(url, location.href).searchParams.getAll('pending_turn')",
            request["url"],
        ),
    )
    evidence = json.dumps(
        {"marks": marks, "order": order, "request": request, "named": named},
        sort_keys=True,
    )
    print(f"RE_PRESS_HANG_UP {evidence}", flush=True)
    assert len(order) == 1, evidence
    assert request["stoppingAtPost"] == 0, f"posted with a stop still owed: {evidence}"
    assert order[0] in cast("list[str]", request["endTurnIds"]), (
        f"the turn's end was not on the wire before the hang-up: {evidence}"
    )
    assert named == [order[0]], f"the hang-up did not name the turn: {evidence}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_failed_attempt_with_no_successor_releases_the_recorder_after_the_stop(
    app: AppHarness,
    kind: str,
) -> None:
    """C4: the teardown a stopping turn deferred still runs once it is answered.

    The gesture is cancelled: a completed turn would be held for delivery and its
    own reconnect would own the recorder, which is no leak.
    """
    route_stallable_worker(app)
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    native = _uses_v62(app)
    app.hang("/api/offer")
    app.page.evaluate(
        _RELEASE_UNDER_LAG, {"stallMs": 2_000, "then": None, "cancelled": True}
    )
    # A new attempt replaces the live peer on purpose, so no recovery follows it.
    app.page.evaluate(
        """() => {
            window.__previousMicTrack = micTrack;
            startConversation().catch(observeConnectionRejection);
        }"""
    )
    app.page.wait_for_function(
        "() => micTrack !== null && micTrack !== window.__previousMicTrack",
        timeout=WAIT_MS,
    )
    # The attempt that took the new microphone fails, and nothing replaces it.
    app.page.evaluate(
        """() => {
          window.__cancelledAt = performance.now();
          window.__stalledTrack = micTrack;
          Reconnect.onStalled();
          Reconnect.stop();
        }"""
    )
    # Its cleanup, which gives the microphone up, runs as the attempt unwinds.
    app.page.wait_for_function(
        """() => connectionAttempt === null && micTrack === null
            && window.__stalledTrack.readyState === "ended" """, timeout=WAIT_MS
    )
    during = app.page.evaluate(
        """native => ({
          stopping: native ? [...nativeRows.values()].filter(row => row.ended).length : stoppingTurns.length,
          graph: native ? __captureLedger.workers.some(worker => !worker.terminated
              && worker.commands.some(command => command.type === 'attach')) : captureGraph !== null,
          peers: window.__rtc.peers.length,
          cleanupMs: Math.round(performance.now() - window.__cancelledAt),
        })""", native,
    )
    print(f"RE_PRESS_FAILED_ATTEMPT_DURING {json.dumps(during)}", flush=True)
    peers = during.pop("peers")
    during.pop("cleanupMs")
    assert during == {"stopping": 1, "graph": True}, (
        f"the stop was meant to still be owed, its graph kept: {during}"
    )
    app.page.wait_for_function("""native => native ? !nativeRows.size : !stoppingTurns.length""",
                               arg=native, timeout=WAIT_MS)
    released = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
              const ledger = window.__captureLedger;
              const recorders = ledger.workers.filter((worker) =>
                worker.commands.some((command) => (command.type ?? command.cmd) === "attach"));
              return {
                successor: connectionAttempt !== null || micTrack !== null,
                peers: window.__rtc.peers.length,
                graph: captureGraph !== null,
                recorders: recorders.length,
                recordersTerminated: recorders.every((worker) => worker.terminated),
                clones: ledger.clones.length,
                clonesEnded: ledger.clones.every((clone) => clone.readyState === "ended"),
              };
            }"""
        ),
    )
    print(f"RE_PRESS_FAILED_ATTEMPT {json.dumps(released, sort_keys=True)}", flush=True)
    assert released["recorders"], f"no recorder worker was witnessed: {released}"
    assert released["clones"], f"no microphone clone was witnessed: {released}"
    assert released["successor"] is False, f"an attempt replaced it: {released}"
    assert released["peers"] == peers, f"a newer peer was built: {released}"
    assert released == {
        "successor": False,
        "peers": peers,
        "graph": False,
        "recorders": released["recorders"],
        "recordersTerminated": True,
        "clones": released["clones"],
        "clonesEnded": True,
    }, f"the recorder outlived its stop with no attempt to own it: {released}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("monitoring", [False, True], ids=["hold", "hands-free"])
def test_a_stalled_reconnect_preserves_deliberate_voice_input(
    app: AppHarness, kind: str, monitoring: bool,
) -> None:
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.hang("/api/offer")
    app.page.evaluate("""() => {
      window.__attempt = startConversation().catch(observeConnectionRejection);
    }""")
    app.page.wait_for_function("""() => connectionAttempt?.stage === "offer_request"
        && micTrack?.readyState === "live" && captureGraph?.source?.track === micTrack""", timeout=WAIT_MS)
    if monitoring:
        app.page.click("#hands-free")
        app.page.wait_for_function("() => !pushToTalk", timeout=WAIT_MS)
    else:
        app.page.locator("#mic").hover()
        app.page.mouse.down()
        app.page.wait_for_function("() => nativeRows.get(nativeGesture)?.policyAdmitted", timeout=WAIT_MS)
    try:
        assert app.page.evaluate("""async () => {
          const track = micTrack;
          Reconnect.onStalled();
          await window.__attempt;
          return !pc && !connectionAttempt && micTrack === track && track.readyState === "live"
            && captureGraph?.source?.track === track && (!pushToTalk || !!nativeGesture);
        }""")
    finally:
        if monitoring:
            app.page.click("#hands-free")
        else:
            app.page.mouse.up()


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_press_while_a_hang_up_waits_for_a_stop_is_refused(app: AppHarness, kind: str) -> None:
    """K1: the ending conversation admits no turn its hang-up could not name."""
    if kind == "mstp":
        _open_native_ramp(app, hands_free=False)
    else:
        route_stallable_worker(app)
        open_ramp_microphone(app, kind)
        go_live(app, kind)
    _record_disconnects(app)
    marks = cast(
        "dict[str, int]",
        app.page.evaluate(_RELEASE_UNDER_LAG, {"stallMs": 2_000, "then": "hang-up"}),
    )
    press = cast("dict[str, object]", app.page.evaluate(_PRESS, "hold"))
    # Turn 1 was still stopping at the press, so the hang-up was still waiting.
    assert press.pop("atPress") == {"hangingUp": True, "stopping": 1, "posted": 0}, (
        press
    )
    app.page.wait_for_function(
        "() => window.__disconnectRequests.length === 1", timeout=WAIT_MS
    )
    app.page.wait_for_function("() => disconnectAttempt === null", timeout=WAIT_MS)
    [request] = cast(
        "list[dict[str, object]]",
        app.page.evaluate("() => window.__disconnectRequests"),
    )
    named = cast(
        "list[str]",
        app.page.evaluate(
            "(url) => new URL(url, location.href).searchParams.getAll('pending_turn')",
            request["url"],
        ),
    )
    order = wire_turn_order(app)
    on_wire = _wire_audio_turn_ids(app)
    evidence = json.dumps(
        {
            "marks": marks,
            "press": press,
            "request": request,
            "named": named,
            "order": order,
            "on_wire": on_wire,
        },
        sort_keys=True,
    )
    print(f"RE_PRESS_HANG_UP_PRESS {evidence}", flush=True)
    assert press == _REFUSED, f"a turn began while the hang-up waited: {evidence}"
    assert on_wire == order[:1], f"a second turn reached the wire: {evidence}"
    assert order[0] in cast("list[str]", request["endTurnIds"]), evidence
    assert named == [order[0]], f"the hang-up did not name turn 1: {evidence}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("mode", ["hold", "hands-free"])
def test_a_press_after_the_hang_up_is_posted_is_refused(
    app: AppHarness, kind: str, mode: str
) -> None:
    """K1: once posted and until the conversation ends, no turn is admitted.

    Hands-free: the voice detector's start is the dock's same start event.
    """
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    if mode == "hands-free":
        app.page.evaluate(
            """() => document.dispatchEvent(
                new CustomEvent("therapy:hands-free", { detail: { enabled: true } }),
            )"""
        )
        app.page.wait_for_function(
            """() => captureGraph?.ledger ? !pushToTalk && !!captureGraph.source
              : captureStreamMode === 'pre-roll'""", timeout=WAIT_MS
        )
    _record_disconnects(app, hold=True)
    app.page.evaluate("() => { void disconnectVoice(); }")
    app.page.wait_for_function(
        "() => window.__disconnectRequests.length === 1", timeout=WAIT_MS
    )
    press = cast("dict[str, object]", app.page.evaluate(_PRESS, mode))
    assert press.pop("atPress") == {"hangingUp": True, "stopping": 0, "posted": 1}, (
        press
    )
    on_wire = _wire_audio_turn_ids(app)
    app.page.evaluate("() => window.__answerDisconnect()")
    app.page.wait_for_function("() => disconnectAttempt === null", timeout=WAIT_MS)
    evidence = json.dumps({"press": press, "on_wire": on_wire}, sort_keys=True)
    print(f"RE_PRESS_POSTED_HANG_UP_PRESS {evidence}", flush=True)
    assert press == _REFUSED, f"a turn began after the hang-up was posted: {evidence}"
    assert on_wire == [], f"a turn reached the wire after the hang-up: {evidence}"


# Hands-free under a lagging worker: turn 1 stopping, the voice detector opens
# turn 2 behind it, and End is pressed while turn 2 is still recording.
_HANG_UP_DURING_A_HANDS_FREE_TURN: Final = """async () => {
  const mic = window.__rampMic;
  const dispatch = (type, detail = {}) => document.dispatchEvent(
    new CustomEvent(type, { detail }),
  );
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const marks = {};
  const native = !!captureGraph?.ledger;
  const start = () => native ? window.__fixtureDetectorEdge('onset')
    : dispatch('therapy:voice-start', {mode:'hands-free'});
  const end = () => native ? window.__fixtureDetectorEdge('endpoint')
    : dispatch('therapy:voice-end', {cancelled:false});
  void mic.play(32000, 0);
  await wait(100);
  if (window.__waitForFixtureDetectorAnchor) await window.__waitForFixtureDetectorAnchor();
  start();
  await wait(400);
  // The native detector cannot observe an endpoint while the same worker is blocked reading
  // its input. Hold publication through the second onset, then stall the worker at hang-up.
  let releasePublication, publicationStarted;
  if (native && captureGraph.kind === "mstp") {
    const stage = captureRecoveryStore.stagePublication.bind(captureRecoveryStore);
    const gate = new Promise(resolve => { releasePublication = resolve; });
    publicationStarted = new Promise(resolve => {
      captureRecoveryStore.stagePublication = async intent => {
        resolve();
        await gate;
        return stage(intent);
      };
    });
  } else captureGraph.worker.postMessage({ cmd: "__stall", ms: 2000 });
  await wait(300);
  marks.release1 = mic.indexNow();
  end();
  await wait(250);
  if (publicationStarted) await Promise.race([publicationStarted, wait(8000).then(() => {
    throw Error("missing pending release: " + JSON.stringify(__ledgerDiag.cuts));
  })]);
  start();
  await wait(200);
  marks.atEnd = native ? {
    capturing: nativeRows.get(nativeGesture)?.policyAdmitted === true,
    stopping: [...nativeRows.values()].filter(row => row.released).length,
    held: Number(Boolean(nativeGesture) && !window.__rtc.channel().sent.map(JSON.parse)
      .some(message => message.type === 'audio_turn' && message.turn_id === nativeGesture)),
  } : {
    capturing: captureActive,
    stopping: stoppingTurns.length,
    held: audioTurnHeldMessages?.length ?? null,
  };
  if (releasePublication) captureGraph.worker.postMessage({cmd: "__stall", ms: 2000});
  void disconnectVoice();
  releasePublication?.();
  return marks;
}"""


# mstp: drives hands-free through the native ledger's detector and clock evidence.
@pytest.mark.mstp
def test_a_turn_still_recording_at_a_hang_up_is_kept_as_a_draft(
    app: AppHarness,
) -> None:
    """B4-1: nothing completes during the wait, so nothing reaches the wire unnamed."""
    app.page.add_init_script(KEPT_SPY)
    _open_native_ramp(app)
    posts = VoiceTurnPosts(app)
    _record_disconnects(app, hold=True)
    marks = cast(
        "dict[str, object]", app.page.evaluate(_HANG_UP_DURING_A_HANDS_FREE_TURN)
    )
    assert marks["atEnd"] == {"capturing": True, "stopping": 1, "held": 1}, marks
    app.page.wait_for_function(
        "() => window.__disconnectRequests.length === 1", timeout=WAIT_MS
    )
    # The voice detector ends turn 2 while the hang-up is in flight.
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-end", {
            detail: { cancelled: false },
        }))"""
    )
    app.page.wait_for_function(
        """() => !nativeRows.size && window.__kept.some(e => e.type === 'draft')""", timeout=WAIT_MS
    )
    on_wire_before_answer = _wire_audio_turn_ids(app)
    app.page.evaluate("() => window.__answerDisconnect()")
    app.page.wait_for_function("() => disconnectAttempt === null", timeout=WAIT_MS)
    [request] = cast(
        "list[dict[str, object]]",
        app.page.evaluate("() => window.__disconnectRequests"),
    )
    named = cast(
        "list[str]",
        app.page.evaluate(
            "(url) => new URL(url, location.href).searchParams.getAll('pending_turn')",
            request["url"],
        ),
    )
    order = wire_turn_order(app)
    drafts = kept_drafts(app)
    evidence = json.dumps(
        {
            "marks": marks,
            "request": request,
            "named": named,
            "order": order,
            "on_wire": _wire_audio_turn_ids(app),
            "on_wire_before_answer": on_wire_before_answer,
            "drafts": [draft["id"] for draft in drafts],
        },
        sort_keys=True,
    )
    print(f"RE_PRESS_HANG_UP_DRAFT {evidence}", flush=True)
    assert len(order) == 1, f"a turn reached the wire after the snapshot: {evidence}"
    assert _wire_audio_turn_ids(app) == order, evidence
    assert named == order, f"the hang-up did not name turn 1: {evidence}"
    assert order[0] in cast("list[str]", request["endTurnIds"]), evidence
    assert len(drafts) == 1, f"the turn still recording was not kept: {evidence}"
    assert drafts[0]["id"] not in order, evidence
    assert drafts[0]["pcm"], evidence
    assert_kept_turn_let_go(app, posts, drafts[0])


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_new_conversation_during_an_old_hang_up_admits_presses(
    app: AppHarness,
    kind: str,
) -> None:
    """B4-2: the refusal belongs to the peer being hung up, not to the next one."""
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    _record_disconnects(app, hold=True)
    app.page.evaluate("() => { void disconnectVoice(); }")
    app.page.wait_for_function(
        "() => window.__disconnectRequests.length === 1", timeout=WAIT_MS
    )
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }"
    )
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=WAIT_MS
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function("() => peerConnectionId !== null", timeout=WAIT_MS)
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    press = cast("dict[str, object]", app.page.evaluate(_PRESS, "hold"))
    new_peer = app.page.evaluate("() => peerConnectionId")
    app.page.evaluate("() => window.__answerDisconnect()")
    app.page.wait_for_function("() => disconnectAttempt === null", timeout=WAIT_MS)
    after = app.page.evaluate("() => peerConnectionId")
    evidence = json.dumps(
        {"press": press, "new_peer": new_peer, "after": after}, sort_keys=True
    )
    print(f"RE_PRESS_NEW_CONVERSATION {evidence}", flush=True)
    assert press.pop("atPress") == {"hangingUp": True, "stopping": 0, "posted": 1}
    assert press["admitted"] is True, f"the new conversation refused: {evidence}"
    assert after == new_peer, f"the old hang-up ended the new one: {evidence}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_hang_up_whose_request_never_answers_still_ends(app: AppHarness, kind: str) -> None:
    """B4-3: the disconnect request is bounded, so the conversation ends anyway."""
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.hang("/api/voice/disconnect")
    app.page.evaluate(
        "() => { window.__hangUpSettled = false; "
        "disconnectVoice().catch(() => {}).finally(() => "
        "{ window.__hangUpSettled = true; }); }"
    )
    app.page.wait_for_function("() => disconnectAttempt !== null", timeout=WAIT_MS)
    started = cast("float", app.page.evaluate("() => performance.now()"))
    # The bound is the client's own; waiting longer than it plus slack is a red.
    app.page.wait_for_function("() => window.__hangUpSettled === true", timeout=10_000)
    state = cast(
        "dict[str, object]",
        app.page.evaluate(
            """(started) => ({
              settledAfterMs: Math.round(performance.now() - started),
              hangingUp: disconnectAttempt !== null,
              peer: peerConnectionId,
            })""",
            started,
        ),
    )
    press = cast("dict[str, object]", app.page.evaluate(_PRESS, "hold"))
    evidence = json.dumps({"state": state, "press": press}, sort_keys=True)
    print(f"RE_PRESS_HUNG_HANG_UP {evidence}", flush=True)
    assert state["hangingUp"] is False, evidence
    assert state["peer"] is None, f"the conversation did not end: {evidence}"
    assert press["atPress"] == {"hangingUp": False, "stopping": 0, "posted": None}
    assert press["prevented"] is False, f"a press was still refused: {evidence}"


def _open_worklet_overlap(app: AppHarness, *, hands_free: bool = False, frame_tail: bool = False) -> None:
    route_stallable_worker(app)
    simulate_default_audio_rate(app, 16_000)
    if frame_tail:
        app.page.add_init_script(RENDER_RELAY)
    if hands_free:
        install_ledger_diag(app, anchor_ramp=True)
    open_worklet_ramp(app)
    connect_worklet_ramp(app)
    if hands_free:
        _enable_fixture_detector(app)


def _assert_render_pair(
    app: AppHarness, marks: dict[str, int], *, handoff: bool = False,
    hands_free: bool = False, frame_tail: bool = False, raw_endpoint_case: str | None = None,
) -> tuple[int, int]:
    measured = _two_turns(app, marks)
    print(f"WORKLET_PAIR {json.dumps(measured)}", flush=True)
    order = wire_turn_order(app)
    turns = wire_turns(app)
    assert len(order) == 2, measured
    assert set(turns) == set(order), measured
    _, left = assert_render_span(
        turns[order[0]], start=None if hands_free or raw_endpoint_case else marks["press1"],
        stop=None if raw_endpoint_case else marks["release1"], manual_tail=not hands_free,
        frame_end=render_end_evidence(app, order[0], turns[order[0]]) if frame_tail else None,
    )
    right, _ = assert_render_span(
        turns[order[1]], start=None if hands_free or frame_tail or raw_endpoint_case else marks["press2"],
        stop=None if raw_endpoint_case else marks["release2"], manual_tail=not hands_free,
        frame_end=render_end_evidence(app, order[1], turns[order[1]]) if frame_tail else None,
    )
    if raw_endpoint_case:
        assert_endpoint_input(app, order[0], turns[order[0]], case=raw_endpoint_case, hold="A")
        assert_endpoint_input(app, order[1], turns[order[1]], case=raw_endpoint_case, hold="B")
    assert cast("int", measured["begin2_at"]) > cast("int", measured["end1_at"]), measured
    assert left < right, ("duplicate speech across turns", measured)
    if frame_tail:
        first_input = cast("dict[str, int]", render_end_evidence(app, order[0], turns[order[0]]))
        second_input = cast("dict[str, int]", render_end_evidence(app, order[1], turns[order[1]]))
        assert second_input["actualFirst"] == max(second_input["pressFirst"], first_input["expected"]), (
            "second send starts outside its input ownership range", first_input, second_input,
        )
        if second_input["pressFirst"] <= first_input["expected"]:
            assert right == left + 1, ("missing speech at the split", measured)
        else:
            assert first_input["actual"] == first_input["expected"], first_input
            assert second_input["actualFirst"] == second_input["pressFirst"], second_input
    elif handoff:
        assert right == left + 1, ("missing speech at the split", measured)
    return left, right


@WORKLET_ONLY
def test_worklet_re_press_under_worker_lag_keeps_both_turns_whole(app: AppHarness) -> None:
    _open_worklet_overlap(app, frame_tail=True)
    marks = _run_timeline(app, stall_ms=600, gap_ms=50)
    _assert_render_pair(app, marks, handoff=True, frame_tail=True)


@WORKLET_ONLY
def test_worklet_re_press_on_a_fresh_worker_keeps_both_turns_whole(app: AppHarness) -> None:
    observe_endpoint_input(app)
    _open_worklet_overlap(app)
    marks = _run_timeline(app, next_after_done=True)
    identities = app.page.evaluate("""() => __captureInputObservation.edges
      .filter(e=>e.type==='therapy:voice-arm').map(e=>({id:e.id,...e.before}))""")
    assert len(identities) == 2, identities
    assert identities[0]["id"] != identities[1]["id"], identities
    for identity in ["worker", "graph", "context", "sourceObject", "node", "track", "clone"]:
        assert identities[0][identity] is not None, (identity, identities)
        assert identities[0][identity] == identities[1][identity], (identity, identities)
    _assert_render_pair(app, marks, raw_endpoint_case="fresh-worker")


@WORKLET_ONLY
def test_worklet_later_turn_ready_first_still_sends_both_in_order(app: AppHarness) -> None:
    observe_endpoint_input(app)
    _open_worklet_overlap(app)
    marks = _run_timeline(app, first_done="hold")
    _wait_for_native_cut_and_successor_samples(app)
    assert not wire_turns(app)
    app.page.evaluate("() => window.__releaseHeldDones()")
    _assert_render_pair(app, marks, raw_endpoint_case="later-ready")


@WORKLET_ONLY
def test_worklet_press_just_after_release_sends_both_turns_whole(app: AppHarness) -> None:
    _open_worklet_overlap(app, frame_tail=True)
    marks = _run_timeline(app, gap_ms=50)
    _assert_render_pair(app, marks, handoff=True, frame_tail=True)


def _assert_cancelled_successor_input(
    app: AppHarness, cancelled: str, successor: str, pcm: list[int],
) -> None:
    presses = [event["id"] for event in render_inputs(app)
               if event["type"] in ("arm", "late-input") and event["id"] != cancelled]
    assert presses == [successor], (cancelled, successor, presses)
    case = frame_turn_input(app, successor)
    assert case is not None, ("the second hold has no contiguous input through its inclusive end", successor)
    actual = render_end_evidence(app, successor, pcm)
    assert actual["proved"], actual
    assert actual["actualFirst"] == case["frameFirst"], actual
    assert actual["actual"] == case["frameEnd"], actual
    assert pcm == case["pcm"], (successor, case["frameFirst"], case["frameEnd"], len(pcm))


@WORKLET_ONLY
@pytest.mark.parametrize("gap_ms", [0, 10, 50])
def test_worklet_press_just_after_cancel_sends_its_turn_whole(app: AppHarness, gap_ms: int) -> None:
    _open_worklet_overlap(app, frame_tail=True)
    marks = _run_timeline(app, gap_ms=gap_ms, cancel_first=True)
    wait_for_phase(app, "end")
    _ack_first_native_turn(app, empty=True)
    wait_for_phase(app, "end", 2)
    cancelled, successor = wire_turn_order(app)
    turns = wire_turns(app)
    assert set(turns) == {successor}, (cancelled, turns.keys())
    assert not app.page.evaluate("() => captureRecoveryStore.items().length")
    _assert_cancelled_successor_input(app, cancelled, successor, turns[successor])
    print("CANCELLED_SUCCESSOR_INPUT", {"marks": marks, "turn": successor}, flush=True)


@WORKLET_ONLY
def test_worklet_cancelling_the_next_gesture_keeps_the_turn_still_stopping(app: AppHarness) -> None:
    _open_worklet_overlap(app, frame_tail=True)
    marks = _run_timeline(app, stall_ms=600, gap_ms=50, first_done="hold", cancel_next=True)
    app.page.wait_for_function("() => window.__heldPublications.proposals.size === 1", timeout=WAIT_MS)
    assert not wire_turns(app)
    app.page.evaluate("() => window.__releaseHeldDones()")
    wait_for_phase(app, "end")
    [first] = wire_turn_order(app)
    turns = wire_turns(app)
    assert set(turns) == {first}
    assert_render_span(turns[first], start=marks["press1"], stop=marks["release1"], manual_tail=True, frame_end=render_end_evidence(app, first, turns[first]))


@WORKLET_ONLY
def test_worklet_superseded_reconnect_after_re_touch_keeps_the_stopping_turn_whole(app: AppHarness) -> None:
    _open_worklet_overlap(app, frame_tail=True)
    app.page.wait_for_function("""() => audioTurnOutboxHydrationState === "ready"
        && captureRuntime.hydrated""", timeout=10_000)
    app.hang("/api/offer")
    marks = _run_timeline(app, stall_ms=2_000, retouch_only=True)
    assert app.page.evaluate("() => [...nativeRows.values()].filter(row => row.released).length") == 1
    app.close_channel()
    app.page.evaluate("""() => {
        window.__previousMicTrack = micTrack;
        startConversation().catch(observeConnectionRejection);
    }""")
    app.page.wait_for_function(
        "() => micTrack !== null && micTrack !== window.__previousMicTrack", timeout=WAIT_MS,
    )
    app.hung.discard("/api/offer")
    app.page.evaluate("() => cancelConnectionAttempt()")
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.page.evaluate("() => startConversation().catch(observeConnectionRejection)")
    app.page.wait_for_function(
        "count => window.__rtc.peers.length > count", arg=before, timeout=WAIT_MS,
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    wait_for_phase(app, "end")
    [first] = wire_turn_order(app)
    turns = wire_turns(app)
    assert set(turns) == {first}
    assert_render_span(turns[first], start=marks["press1"], stop=marks["release1"], manual_tail=True, frame_end=render_end_evidence(app, first, turns[first]))


@WORKLET_ONLY
def test_worklet_consecutive_hands_free_turns_under_lag_stay_whole(app: AppHarness) -> None:
    _open_worklet_overlap(app, hands_free=True)
    marks = _run_timeline(app, mode="hands-free", stall_ms=600)
    _assert_render_pair(app, marks, handoff=True, hands_free=True)


@WORKLET_ONLY
def test_worklet_hands_free_listens_on_from_where_a_lagging_turn_ended(app: AppHarness) -> None:
    _open_worklet_overlap(app, hands_free=True)
    marks = _run_timeline(app, mode="hands-free", stall_ms=700, next_after_done=True)
    last, first = _assert_render_pair(app, marks, hands_free=True)
    expected = max(last + 1, marks["press2"] - 6_400 + 1)
    assert expected - RENDER_QUANTUM <= first <= expected + RENDER_QUANTUM, (marks, last, first)


@WORKLET_ONLY
def test_worklet_turn_still_recording_at_hang_up_is_kept_as_draft(app: AppHarness) -> None:
    app.page.add_init_script(KEPT_SPY)
    _open_worklet_overlap(app, hands_free=True)
    posts = VoiceTurnPosts(app)
    _record_disconnects(app, hold=True)
    marks = cast("dict[str, object]", app.page.evaluate(_HANG_UP_DURING_A_HANDS_FREE_TURN))
    assert marks["atEnd"] == {"capturing": True, "stopping": 1, "held": 1}, marks
    app.page.wait_for_function("() => window.__disconnectRequests.length === 1", timeout=WAIT_MS)
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent("therapy:voice-end",
        {detail: {cancelled: false}}))""")
    app.page.wait_for_function("""() => !nativeRows.size
        && window.__kept.some(e => e.type === "draft")""", timeout=WAIT_MS)
    before = _wire_audio_turn_ids(app)
    app.page.evaluate("() => window.__answerDisconnect()")
    app.page.wait_for_function("() => disconnectAttempt === null", timeout=WAIT_MS)
    [request] = cast("list[dict[str, object]]", app.page.evaluate("() => window.__disconnectRequests"))
    named = app.page.evaluate(
        "url => new URL(url, location.href).searchParams.getAll('pending_turn')", request["url"],
    )
    [sent] = wire_turn_order(app)
    assert before == _wire_audio_turn_ids(app) == named == [sent]
    assert sent in cast("list[str]", request["endTurnIds"])
    [draft] = kept_drafts(app)
    assert_kept_turn_let_go(app, posts, draft)
    assert draft["type"] == "draft", draft["type"]
    assert draft["id"] != sent
    _, last = assert_render_span(wire_turns(app)[sent], stop=cast("int", marks["release1"]))
    first, _ = assert_render_span(cast("list[int]", draft["pcm"]))
    assert first == last + 1, (first, last)
