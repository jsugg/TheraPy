"""R7 (lead's rulings 2026-11-28): a released turn's microphone drain at hide.

On a hidden page a track-processor graph with a released turn keeps that turn's clone only until
the source proves it was read through what the turn needs (the ledger releases the source), with a
page timer as a backstop only. Hard boundaries cut it at once, in their own task: `pagehide`,
`freeze`, and a failure, both as the first park and after a normal one. A turn the cutoff left
without proof is an unsent draft of exactly the audio read, never sent as complete. Every clone is
stopped exactly once."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pytest

from tests.suites.dom.capture_stop_timer import assert_stop_timer, observe_stop_timer
from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    PIN_WORKLET_CAPTURE,
    WORKLET_ONLY,
    AppHarness,
)
from tests.suites.dom.ledger_diag import install_ledger_diag
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    RATE,
    WAIT_MS,
    assert_whole_ramp,
    hold,
    ramp_span,
    reconnect_mid_turn,
    route_stallable_worker,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.render_relay import (
    RENDER_RELAY,
    RESOLVED_MAPPING_JS,
    render_end_evidence,
)
from tests.suites.dom.test_mstp_capture_backend import (
    _EXACT_RAMP_CONTEXT,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.worklet_capture import (
    assert_render_span,
    connect_worklet_ramp,
    open_worklet_ramp,
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom

_OBSERVE = r"""(() => {
  window.__drain = {stops: [], effects: [], workers: []};
  const stop = MediaStreamTrack.prototype.stop;
  MediaStreamTrack.prototype.stop = function (...args) {
    window.__drain.stops.push({id: this.id, at: performance.now(), live: this.readyState === "live"});
    return Reflect.apply(stop, this, args);
  };
  const W = window.Worker;
  window.Worker = new Proxy(W, {construct(target, args) {
    const worker = Reflect.construct(target, args, target);
    window.__drain.workers.push(worker);
    worker.addEventListener("message", ({data}) => {
      const e = data?.effect;
      if (e && ["release-source", "source-ended", "publication", "sealed", "draft"].includes(e.type)) {
        window.__drain.effects.push({type: e.type, source: e.source ?? null, id: e.id ?? null, at: performance.now()});
      }
    });
    return worker;
  }});
})();"""

_HIDE = """
    Object.defineProperty(document, "hidden", {configurable: true, value: true});
    Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
    document.dispatchEvent(new Event("visibilitychange"));"""

_RELEASE = """
    document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));"""

# 50 ms at 16 kHz: above the few milliseconds the track trails the context, below any lost frame run.
_DELIVERY_LAG_SAMPLES = 800
_RENDER_QUANTUM = 128
# `PARKED_TAIL_MS` in capture-graph.js.
_PARKED_TAIL_MS = 250

_CLONE = "window.__captureLedger.clones[window.__captureLedger.clones.length - 1]"


def _held_and_released(
    app: AppHarness,
    *,
    stall_ms: int = 0,
    then: str = "",
    hide: bool = True,
    producer: str = "mstp",
    release: bool = True,
    in_capture_context: bool = False,
    on_hide: str = "",
) -> None:
    """A hold over the ramp, then (unless `release` is false) a release, then (unless `hide` is
    false) a hide, in one task, then `then`."""
    if producer == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    if in_capture_context:
        app.page.add_init_script(RAMP_IN_THE_CAPTURE_CONTEXT)
    app.page.add_init_script(_OBSERVE)
    if stall_ms:
        route_stallable_worker(app)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    assert app.page.evaluate("() => captureGraph.kind") == producer
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => { void window.__rampMic.play(24_000, 0); }")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 9_600", timeout=8_000
    )
    app.page.evaluate(
        """(stall) => {
          window.__drain.clone = CLONE;
          window.__drain.releasedAt = window.__rampMic.indexNow();
          window.__drain.parkedWorker = captureGraph.worker;
          if (stall) captureGraph.worker.postMessage({cmd: "__stall", ms: stall});
          RELEASE
          window.__drain.hiddenAt = performance.now();
          HIDE_WITNESS
          HIDE
          THEN
        }""".replace("CLONE", _CLONE)
        .replace("RELEASE", _RELEASE if release else "")
        .replace("HIDE_WITNESS", on_hide)
        .replace("HIDE", _HIDE if hide else "")
        .replace("THEN", then),
        stall_ms,
    )


def _state(app: AppHarness) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({clone: window.__drain.clone.readyState, cloneId: window.__drain.clone.id,
          stops: window.__drain.stops, effects: window.__drain.effects,
          allClones: window.__captureLedger.clones.map((c) => ({id: c.id, state: c.readyState}))})"""
        ),
    )


def _assert_each_clone_stopped_once(state: dict[str, object]) -> None:
    """Every `stop()` call counts, a repeated one on an already ended clone too."""
    stops = cast("list[dict[str, object]]", state["stops"])
    for clone in cast("list[dict[str, str]]", state["allClones"]):
        count = sum(1 for s in stops if s["id"] == clone["id"])
        assert count <= 1, ("a clone was stopped more than once", clone, state)
    drained = sum(1 for s in stops if s["id"] == state["cloneId"])
    assert drained == 1, ("the drained clone was not stopped exactly once", drained, state)


# Needs the track processor: reads its microphone clone and the clone's drain (`captureGraph.kind` is asserted).
@pytest.mark.mstp
def test_a_hidden_page_stops_the_released_turns_clone_on_the_sources_proof(
    app: AppHarness,
) -> None:
    _held_and_released(app)
    app.page.wait_for_function(
        "() => window.__drain.clone.readyState === 'ended'", timeout=5_000
    )
    state = _state(app)
    print(f"DRAIN_PROOF {json.dumps(state)}", flush=True)
    stop = next(
        s
        for s in cast("list[dict[str, object]]", state["stops"])
        if s["id"] == state["cloneId"]
    )
    # A released turn the track processor read whole proves itself by sealing: no source release
    # and no draft comes before it.
    proofs = [
        e
        for e in cast("list[dict[str, object]]", state["effects"])
        if e["type"] in ("release-source", "sealed", "draft")
    ]
    assert [e["type"] for e in proofs] == ["sealed"], (
        "the clone stopped on another proof than the turn's seal",
        state,
    )
    assert cast("float", stop["at"]) >= cast("float", proofs[0]["at"]), (
        "stopped before the source's proof",
        state,
    )
    assert cast("float", stop["at"]) - cast("float", proofs[0]["at"]) < 50, (
        "not stopped on the proof",
        state,
    )
    assert wire_turns(app), "the released turn was not sent"
    _assert_each_clone_stopped_once(state)


# Needs the track processor: reads its microphone clone and the clone's drain (`captureGraph.kind` is asserted).
@pytest.mark.mstp
@pytest.mark.parametrize("boundary", ["pagehide", "freeze"])
def test_a_hard_boundary_stops_a_draining_clone_in_its_own_task(
    app: AppHarness, boundary: str
) -> None:
    fire = (
        "window.dispatchEvent(new Event('pagehide'));"
        if boundary == "pagehide"
        else "document.dispatchEvent(new Event('freeze'));"
    )
    _held_and_released(
        app,
        stall_ms=1_500,
        then=f"window.__drain.liveBefore = window.__drain.clone.readyState; {fire}"
        " window.__drain.after = window.__drain.clone.readyState;",
    )
    result = cast(
        "dict[str, str]",
        app.page.evaluate(
            "() => ({before: window.__drain.liveBefore, after: window.__drain.after})"
        ),
    )
    assert result["before"] == "live", ("the drain never held the clone", result)
    assert result["after"] == "ended", (
        f"{boundary} did not stop the clone in its own task",
        result,
    )
    app.page.wait_for_timeout(2_000)
    _assert_each_clone_stopped_once(_state(app))


_CONVERSATION_BOUNDARIES = {
    "session-open": "document.dispatchEvent(new CustomEvent('therapy:session-open',"
    " {detail: {sessionId: 'another-session'}}));",
    "session-new": "document.dispatchEvent(new CustomEvent('therapy:session-new'));",
    "end-live": "document.dispatchEvent(new CustomEvent('therapy:session-end-live'));",
    "ended": "disconnectConversation(false, {conversationEnded: true});",
}


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("boundary", list(_CONVERSATION_BOUNDARIES))
def test_a_conversation_boundary_stops_a_draining_clone_in_its_own_task(
    app: AppHarness, boundary: str, producer: str
) -> None:
    """A switch (opening another conversation, or a new one) and an ended conversation are hard
    boundaries too: a hidden page's draining clone ends in the boundary's own task, and the turn
    it was draining is kept, sent or as a draft, never lost."""
    _held_and_released(
        app,
        stall_ms=1_500 if producer == "mstp" else 0,
        producer=producer,
        then="window.__drain.liveBefore = window.__drain.clone.readyState;"
        f" {_CONVERSATION_BOUNDARIES[boundary]}"
        " window.__drain.after = window.__drain.clone.readyState;",
    )
    result = cast(
        "dict[str, str]",
        app.page.evaluate(
            "() => ({before: window.__drain.liveBefore, after: window.__drain.after})"
        ),
    )
    assert result["before"] == "live", ("the drain never held the clone", result)
    assert result["after"] == "ended", (
        f"{boundary} did not stop the clone in its own task",
        result,
    )
    app.page.wait_for_function(
        "() => captureRecoveryStore.items().some(({record}) => record.effect.type === 'draft')"
        " || window.__drain.effects.some((e) => e.type === 'sealed')",
        timeout=10_000,
    )
    app.page.wait_for_timeout(500)
    _assert_each_clone_stopped_once(_state(app))


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_switch_on_return_sends_the_released_turn_with_its_tail(
    app: AppHarness, producer: str,
) -> None:
    app.answer_once("/api/voice/disconnect", {"ok": True})
    app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    _held_and_released(
        app, producer=producer, in_capture_context=producer == "worklet",
        then="""
          Object.defineProperty(document, "hidden", {configurable: true, value: false});
          Object.defineProperty(document, "visibilityState", {configurable: true, value: "visible"});
          document.dispatchEvent(new Event("visibilitychange"));
          document.dispatchEvent(new Event("therapy:session-new"));
          window.__drain.afterSwitch = window.__drain.clone.readyState;
        """,
    )
    assert app.page.evaluate("() => window.__drain.afterSwitch") == "live"
    app.page.wait_for_function("() => window.__rtc.peers.length > 1", timeout=WAIT_MS)
    assert app.page.evaluate("() => window.__drain.effects.some(e => e.type === 'sealed')")
    _assert_each_clone_stopped_once(_state(app))
    [pcm] = wire_turns(app).values()
    first, last, unbroken = ramp_span(pcm)
    assert first == 1
    assert unbroken
    assert last > app.page.evaluate("() => window.__drain.releasedAt")


# Needs the track processor: reads its microphone clone and the clone's drain (`captureGraph.kind` is asserted).
@pytest.mark.mstp
def test_a_failure_after_a_hide_stops_the_draining_clone_at_once(app: AppHarness) -> None:
    _held_and_released(
        app,
        stall_ms=1_500,
        then="""
      window.__drain.liveBefore = window.__drain.clone.readyState;
      window.__drain.parkedWorker.dispatchEvent(new MessageEvent('message',
        {data: {type: 'effect', effect: {type: 'fault', reason: 'command_error'}}}));
      window.__drain.after = window.__drain.clone.readyState;""",
    )
    result = cast(
        "dict[str, str]",
        app.page.evaluate("() => ({before: window.__drain.liveBefore, after: window.__drain.after})"),
    )
    assert result["before"] == "live", ("the drain never held the clone", result)
    assert result["after"] == "ended", ("the failure did not stop the clone at once", result)
    app.page.wait_for_timeout(2_000)
    _assert_each_clone_stopped_once(_state(app))


# Needs the track processor: reads its microphone clone and the clone's drain (`captureGraph.kind` is asserted).
@pytest.mark.mstp
def test_a_failure_right_after_a_release_stops_the_clone_with_the_turns_tail(app: AppHarness) -> None:
    """The released turn still owns its rendered tail, so the clone gets that long and no longer."""
    _held_and_released(
        app,
        stall_ms=1_500,
        hide=False,
        then="""
      const failedAt = performance.now();
      const stop = window.__drain.clone.stop.bind(window.__drain.clone);
      window.__drain.clone.stop = () => {
        window.__drain.stoppedAfterMs ??= performance.now() - failedAt;
        return stop();
      };
      captureGraph.worker.dispatchEvent(new MessageEvent('message',
        {data: {type: 'effect', effect: {type: 'fault', reason: 'command_error'}}}));""",
    )
    app.page.wait_for_function("() => window.__drain.clone.readyState === 'ended'", timeout=2_000)
    stopped = app.page.evaluate("() => window.__drain.stoppedAfterMs")
    assert 0 < stopped <= _PARKED_TAIL_MS + 100, f"the clone recorded {stopped:.0f} ms past the failure"
    app.page.wait_for_timeout(2_000)
    _assert_each_clone_stopped_once(_state(app))


# Needs the track processor: reads its microphone clone and the clone's drain (`captureGraph.kind` is asserted).
@pytest.mark.mstp
def test_a_draining_clone_stops_by_the_backstop_when_no_proof_comes(
    app: AppHarness, tmp_path: Path,
) -> None:
    with observe_stop_timer(app, tmp_path) as timing:
        _held_and_released(app, stall_ms=3_000)
        live_soon = app.page.evaluate("() => window.__drain.clone.readyState")
        app.page.wait_for_timeout(1_000)
        state = _state(app)
        print(
            f"DRAIN_BACKSTOP {json.dumps({'live_soon': live_soon, 'after_1s': state['clone']})}",
            flush=True,
        )
        assert live_soon == "live", ("the drain never held the clone", state)
        assert state["clone"] == "ended", (
            "no backstop: the clone outlived a second with no proof",
            state,
        )
    hidden_at = cast("float", app.page.evaluate("() => window.__drain.hiddenAt"))
    stop = next(
        s
        for s in cast("list[dict[str, object]]", state["stops"])
        if s["id"] == state["cloneId"]
    )
    held_ms = cast("float", stop["at"]) - hidden_at
    print(f"DRAIN_BACKSTOP_MS {held_ms:.1f}", flush=True)
    # The backstop is 250 ms after the hide; a timer's own lateness is allowed, a longer drain is not.
    assert 200 <= held_ms <= 400, ("the backstop is not 250 ms after the hide", held_ms)
    _assert_each_clone_stopped_once(state)
    assert_stop_timer(timing)


# Needs the track processor: reads its microphone clone and the clone's drain (`captureGraph.kind` is asserted).
@pytest.mark.mstp
def test_a_hidden_hold_with_nothing_released_stops_its_clone_at_the_hide(
    app: AppHarness, tmp_path: Path,
) -> None:
    """A held turn is read up to the hide (lead ruling Q4 on the v62 join): its clone stays past
    the hide while the worker has not read that far, and stops once it has, never later than the
    parked-tail backstop. Here the worker is stalled, so the backstop ends it."""
    with observe_stop_timer(app, tmp_path) as timing:
        _held_and_released(
            app,
            stall_ms=1_500,
            release=False,
            then="window.__drain.after = window.__drain.clone.readyState;",
        )
        after = app.page.evaluate("() => window.__drain.after")
        assert after == "live", ("the held turn was not read up to the hide", after, _state(app))
        app.page.wait_for_timeout(1_000)
        state = _state(app)
        assert state["clone"] == "ended", ("the clone outlived the backstop", state)
    hidden_at = cast("float", app.page.evaluate("() => window.__drain.hiddenAt"))
    stop = next(
        s
        for s in cast("list[dict[str, object]]", state["stops"])
        if s["id"] == state["cloneId"]
    )
    held_ms = cast("float", stop["at"]) - hidden_at
    print(f"HELD_DRAIN_MS {held_ms:.1f}", flush=True)
    # The backstop is 250 ms after the hide; a timer's own lateness is allowed, a longer drain is not.
    assert 0 < held_ms <= 400, ("the held turn's clone stopped outside the backstop", held_ms)
    _assert_each_clone_stopped_once(state)
    assert_stop_timer(timing)


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_a_turn_cut_off_before_its_proof_is_an_unsent_draft_of_exactly_what_was_read(
    app: AppHarness,
    producer: str,
) -> None:
    if producer == "worklet":
        app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    # The worklet's source ends at the cutoff, before its tail: what it rendered after would be zeros.
    # Where the draft ends is the property: on the worklet the ramp plays in the capture context.
    _held_and_released(
        app,
        stall_ms=1_500 if producer == "mstp" else 0,
        producer=producer,
        then="window.dispatchEvent(new Event('pagehide'));",
        in_capture_context=producer == "worklet",
    )
    app.page.wait_for_function(
        "() => captureRecoveryStore.items().some(({record}) => record.effect.type === 'draft')",
        timeout=10_000,
    )
    app.page.wait_for_timeout(500)
    drafts = cast(
        "list[list[int]]",
        app.page.evaluate(
            """() => captureRecoveryStore.items().filter(({record}) => record.effect.type === 'draft')
          .map(({record}) => Array.from(record.effect.pcm ?? []))"""
        ),
    )
    released_at = cast("int", app.page.evaluate("() => window.__drain.releasedAt"))
    assert not wire_turns(app), "a turn cut off before its proof was sent as complete"
    assert len(drafts) == 1, len(drafts)
    pcm = drafts[0]
    ramp = [-s for s in pcm if s < 0]
    located = locate_with_whole_buffer_inserts(
        pcm, [-i for i in range(ramp[0], ramp[-1] + 1)]
    )
    evidence = {
        "samples": len(pcm),
        "first": ramp[0],
        "last": ramp[-1],
        "released_at": released_at,
        "trailing_zeros": next(
            (n for n, s in enumerate(reversed(pcm)) if s != 0), len(pcm)
        ),
        "located": located,
    }
    print(f"CUTOFF_DRAFT {json.dumps(evidence)}", flush=True)
    assert located["mismatch"] is None, (
        "the draft is not exactly the audio read",
        evidence,
    )
    if producer == "worklet":
        # A cutoff can end the source on one quantum rendered after the clone stopped: at most one
        # whole all-zero render quantum after the last sample read (lead's ruling, 2026-11-28).
        assert evidence["trailing_zeros"] in (0, _RENDER_QUANTUM), (
            "the draft carries zeros past the audio read",
            evidence,
        )
        assert not located["inserts"], ("the draft carries zeros inside the audio read", evidence)
    else:
        assert pcm[-1] != 0, ("the draft carries zeros past the audio read", evidence)
    # Available was the ramp from its first sample to where it stood at the release; the track
    # delivers it a few milliseconds behind the context, and what was read is kept to its end.
    assert ramp[0] == 1, ("the draft lost the start of the audio", evidence)
    # A worklet turn keeps what it rendered up to the product's own tail after the release.
    tail = (
        cast("int", app.page.evaluate("() => RENDER_TAIL_MS")) * RATE // 1000
        if producer == "worklet"
        else 0
    )
    assert -tail <= released_at - ramp[-1] < _DELIVERY_LAG_SAMPLES, (
        "the draft does not reach the audio available at the release",
        evidence,
    )


def _observe_sent_tail_input(app: AppHarness) -> None:
    source = (Path(__file__).resolve().parents[3]
              / "src/therapy/server/static/capture-v62/render-worklet.js").read_text()
    before = 'out.postMessage({type: "render-batch", protocolVersion:4, sequence:++this.sequence, source: this.sourceId,'
    assert source.count(before) == 1
    source = source.replace(before, '''this.port.postMessage({type: 'harness-tail-input',
        pcm: batch.pcm.slice(0, batch.samples),
        frameBlocks: Array.from(batch.frames.slice(0, batch.filled), (firstFrame, k) => ({
          firstFrame, rawFirstFrame: batch.rawFrames?.[k] ?? null,
          length: batch.lengths[k], present: batch.present[k] === 1})), dropped: batch.dropped});
      ''' + before)
    app.page.context.route(
        "**/capture-v62/render-worklet.js",
        lambda route: route.fulfill(content_type="application/javascript", body=source),
    )
    app.page.add_init_script("""(() => {
      RESOLVED_INPUT_HELPER
      const input = window.__sentTailInput = {pcm: [], labels: [], dropped: 0, releaseMs: null, rate: null};
      const Node = window.AudioWorkletNode;
      window.AudioWorkletNode = new Proxy(Node, {construct(target, args) {
        const node = Reflect.construct(target, args);
        if (args[1] !== 'capture-render') return node;
        input.rate = args[0].sampleRate;
        input.frameBlocks = []; input.releaseFrames = null; input.receipts = [];
        input.inclusiveEnd = tailMs => {
          const blocks = input.frameBlocks;
          const mapping = resolved_mapping(input.releaseFrames, input.receipts, blocks[0]?.firstFrame);
          if (!mapping?.mappingValid) return null;
          const containing = blocks.find(b => b.firstFrame <= mapping.frameHigh && mapping.frameHigh < b.firstFrame + b.length);
          if (!containing) return null;
          const target = containing.firstFrame + containing.length + Math.ceil(input.rate * tailMs / 1000);
          let offset = 0;
          for (const block of blocks) {
            offset += block.length;
            if (block.firstFrame + block.length >= target) return {index: offset,
              frame: block.firstFrame + block.length, width: mapping.frameHigh - mapping.frameLow};
          }
          return null;
        };
        node.port.addEventListener('message', ({data}) => {
          if (data.type === 'frame-mark') input.receipts.push({...data});
          if (data.type !== 'harness-tail-input') return;
          input.pcm.push(...data.pcm);
          if (data.stamps) input.labels.push(...Array.from(data.stamps, ms => ms * 1000));
          input.frameBlocks.push(...data.frameBlocks);
          input.dropped += data.dropped;
        });
        node.port.start();
        const post = node.port.postMessage.bind(node.port);
        node.port.postMessage = (data, ...transfer) => {
          if (Number.isFinite(data.tailAtMs)) input.releaseMs = data.tailAtMs;
          if (data.releaseFrames) input.releaseFrames = data.releaseFrames;
          return post(data, ...transfer);
        };
        return node;
      }});
    })()""".replace("RESOLVED_INPUT_HELPER", RESOLVED_MAPPING_JS))

def _assert_sent_tail_input(app: AppHarness, pcm: list[int], tail_ms: int) -> int:
    """The turn ends exactly at its cut. Returns how many frames the page's release may span."""
    app.page.wait_for_function("""({pcm, tailMs}) => {
      const input = window.__sentTailInput;
      const at = pcm.findIndex(sample => sample < 0);
      const anchor = input.pcm.indexOf(pcm[at]);
      const cut = input.inclusiveEnd(tailMs);
      return at >= 0 && anchor >= at && input.pcm.length >= anchor - at + pcm.length
        && cut !== null && input.pcm.length >= cut.index;
    }""", arg={"pcm": pcm, "tailMs": tail_ms}, timeout=WAIT_MS)
    observed = app.page.evaluate("""({pcm, tailMs}) => {
      const input = window.__sentTailInput;
      const firstNegative = pcm.findIndex(sample => sample < 0);
      const first = input.pcm.indexOf(pcm[firstNegative]) - firstNegative;
      const end = first + pcm.length;
      const cut = input.inclusiveEnd(tailMs);
      return {first, end, E: cut.index, contextEnd: cut.frame, mapping: input.releaseFrames,
        width: cut.width,
        dropped: input.dropped, mismatch: pcm.findIndex((sample, i) => sample !== input.pcm[first + i])};
    }""", {"pcm": pcm, "tailMs": tail_ms})
    assert observed["dropped"] == 0, observed
    assert observed["mismatch"] == -1, observed
    assert observed["end"] == observed["E"], observed
    return cast("int", observed["width"])


def test_a_released_worklet_turn_keeps_no_more_than_the_products_tail(app: AppHarness) -> None:
    """A release with no hide: the worklet turn keeps what it rendered up to the release plus the
    product's own tail, and no further, while the microphone goes on delivering."""
    app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    _observe_sent_tail_input(app)
    _held_and_released(app, producer="worklet", hide=False, in_capture_context=True)
    wait_for_phase(app, "end")
    released_at = cast("int", app.page.evaluate("() => window.__drain.releasedAt"))
    # The turn ends at the first render quantum stamped at or after the release plus the tail.
    tail_ms = cast("int", app.page.evaluate("() => RENDER_TAIL_MS"))
    # The harness marks the quantum's first sample; the release can lie one quantum later.
    tail = (math.ceil(tail_ms * RATE / 1000 / _RENDER_QUANTUM) + 1) * _RENDER_QUANTUM
    turns = wire_turns(app)
    assert len(turns) == 1, turns.keys()
    (pcm,) = turns.values()
    ramp = [-s for s in pcm if s < 0]
    evidence = {"samples": len(pcm), "first": ramp[0] if ramp else None, "last": ramp[-1] if ramp else None,
                "released_at": released_at, "tail": tail}
    print(f"RENDER_TAIL_TURN {json.dumps(evidence)}", flush=True)
    assert ramp, ("the turn holds none of the ramp", evidence)
    # The page knows the release to a range of frames and cuts after the last of them.
    tail += _assert_sent_tail_input(app, pcm, tail_ms)
    assert ramp[-1] <= released_at + tail, ("the turn ran past the release plus the tail", evidence)


# Needs the track processor: reads its microphone clone and the clone's drain (`captureGraph.kind` is asserted).
@pytest.mark.mstp
def test_a_new_microphone_mid_hold_is_never_read_for_the_old_ones_turn(
    app: AppHarness,
) -> None:
    """The turn stays on the microphone it started on. The new one waits, unread, and at the hide
    the old one drains until the turn's proof."""
    app.page.add_init_script(RAMP_MICROPHONE)
    app.page.add_init_script(_OBSERVE)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    assert app.page.evaluate("() => captureGraph.kind") == "mstp", (
        "the drain is the track processor's"
    )
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate(
        "() => { void window.__rampMic.play(48_000, 0); window.__drain.s1 = CLONE; }".replace(
            "CLONE", _CLONE
        )
    )
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 6_400", timeout=8_000
    )
    reconnect_mid_turn(app)
    app.page.wait_for_function("() => window.__rampMic.requests === 2", timeout=8_000)
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 16_000", timeout=8_000
    )
    app.page.evaluate(
        """() => {
          document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
          HIDE
          window.__drain.newMicrophoneEnabled = micTrack.enabled;
        }""".replace("HIDE", _HIDE)
    )
    app.page.wait_for_function("() => window.__drain.s1.readyState === 'ended'", timeout=5_000)
    app.page.wait_for_timeout(500)
    state = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({s1: window.__drain.s1.id, stops: window.__drain.stops,
          clones: window.__captureLedger.clones.map((clone) => clone.id),
          newMicrophoneEnabled: window.__drain.newMicrophoneEnabled, effects: window.__drain.effects})"""
        ),
    )
    print(f"DRAIN_REPLACEMENT {json.dumps(state)}", flush=True)
    assert state["clones"] == [state["s1"]], ("the new microphone was read", state)
    assert state["newMicrophoneEnabled"] is False, ("the new microphone was left on", state)
    [stopped] = [
        cast("float", stop["at"]) for stop in cast("list[dict[str, object]]", state["stops"])
        if stop["live"] and stop["id"] == state["s1"]
    ]
    terminal = [
        cast("float", e["at"])
        for e in cast("list[dict[str, object]]", state["effects"])
        if e["type"] in ("sealed", "draft")
    ]
    assert terminal, ("the turn has no outcome", state)
    assert stopped >= terminal[0], ("the microphone was stopped before its turn's proof", state)
    assert wire_turns(app), "the turn was not sent"


def _render_drain(app: AppHarness, **kwargs: object) -> None:
    # The outbox can remove an unreleased hold before the next animation frame.
    observe_draft = """
      captureRecoveryStore.subscribe(() => {
        const drafts = captureRecoveryStore.items().filter(
          ({durable, record}) => durable && record.effect.type === 'draft');
        if (drafts.length) window.__drain.drafts = drafts.map(({record}) => record.effect);
      });
    """
    _held_and_released(
        app, producer="worklet", in_capture_context=True,
        stall_ms=cast("int", kwargs.get("stall_ms", 0)),
        then=cast("str", kwargs.get("then", "")),
        hide=cast("bool", kwargs.get("hide", True)),
        release=cast("bool", kwargs.get("release", True)),
        on_hide=observe_draft + cast("str", kwargs.get("on_hide", "")),
    )


def _render_clone_stop(app: AppHarness) -> tuple[float, dict[str, object]]:
    app.page.wait_for_function("() => window.__drain.clone.readyState === 'ended'", timeout=5_000)
    state = _state(app)
    _assert_each_clone_stopped_once(state)
    [stop] = [
        row for row in cast("list[dict[str, object]]", state["stops"])
        if row["id"] == state["cloneId"]
    ]
    hidden = cast("float", app.page.evaluate("() => window.__drain.hiddenAt"))
    return cast("float", stop["at"]) - hidden, state


def _worklet_retained_prefix(app: AppHarness) -> None:
    app.page.wait_for_function("() => window.__drain.drafts?.length", timeout=WAIT_MS)
    [pcm] = cast("list[list[int]]", app.page.evaluate("""() => window.__drain.drafts
        .map(effect => Array.from(effect.pcm ?? effect.raw?.pcm ?? []))"""))
    boundary = cast("int", app.page.evaluate("() => window.__drain.releasedAt"))
    first, last = assert_render_span(pcm)
    assert first == 1, (first, last, boundary)
    assert last >= boundary - _RENDER_QUANTUM, (first, last, boundary)
    assert not wire_turns(app)


def _pin_render_stop(
    app: AppHarness, after_quanta: int, *, report_progress: bool = False
) -> None:
    source = (Path(__file__).resolve().parents[3]
              / "src/therapy/server/static/capture-v62/render-worklet.js").read_text()
    source = RESOLVED_MAPPING_JS + "\n" + source
    source = source.replace("this.releases = [];", """this.releases = [];
    this.harnessQuanta = [];
    this.harnessReleaseFrames = null;
    this.harnessEndFrames = null;
    this.harnessReceipts = new Map();
    this.harnessStop = false;""")
    source = source.replace(
        "this.port.onmessage = ({data}) => {",
        """this.port.onmessage = ({data}) => {
      if (Number.isFinite(data.harnessHideFrame)) this.harnessHideFrame = data.harnessHideFrame;
      if (data.releaseFrames) this.harnessReleaseFrames = data.releaseFrames;
      if (data.end && data.endFrames) {
        this.harnessEndFrames = data.endFrames; data = {...data, end: false};
      }""",
    )
    source = source.replace("this.port.postMessage(receipt);", """this.harnessReceipts.set(receipt.markId, {...receipt});
      this.port.postMessage(receipt);""")
    before = "    this.releases = this.releases.filter(mapping => {"
    source = source.replace(before, """    const replies = [...this.harnessReceipts.values()];
    this.harnessReleaseFrames = resolved_mapping(this.harnessReleaseFrames, replies, this.firstPosition, this.sourceId);
    this.harnessEndFrames = resolved_mapping(this.harnessEndFrames, replies, this.firstPosition, this.sourceId);
    this.harnessStop = this.harnessEndFrames?.mappingValid === true;
    this.harnessQuanta.push({first, end: first + length});
    const releaseFrame = this.harnessReleaseFrames?.mappingValid ? this.harnessReleaseFrames.frameHigh : null;
    const releaseQuantum = releaseFrame === null ? -1
      : this.harnessQuanta.findIndex(block => block.first <= releaseFrame && releaseFrame < block.end);
    const after = this.harnessQuanta.length - releaseQuantum - 1;
    if (this.harnessStop && releaseQuantum >= 0 && after >= AFTER_QUANTA) {
      this.port.postMessage({type: 'harness-stop', releaseQuantum,
        renderedQuanta: this.harnessQuanta.length, afterQuanta: after, afterSamples: after * 128,
        hideFrame: this.harnessHideFrame, stopFrame: currentFrame + 128,
        renderedSinceHide: currentFrame + 128 - this.harnessHideFrame});
      this.endSource(); return true;
    }
""".replace("AFTER_QUANTA", str(after_quanta)) + before)
    if report_progress:
        source = source.replace(
            "const after = this.harnessQuanta.length - releaseQuantum - 1;",
            """const after = this.harnessQuanta.length - releaseQuantum - 1;
    if (releaseQuantum >= 0) this.port.postMessage({type: 'harness-progress', atMs: Date.now(),
      releaseQuantum, renderedQuanta: this.harnessQuanta.length, afterQuanta: after});""",
        )
    app.page.context.route(
        "**/capture-v62/render-worklet.js",
        lambda route: route.fulfill(content_type="application/javascript", body=source),
    )
    app.page.add_init_script("""(() => {
      const Node = window.AudioWorkletNode;
      const stop = MediaStreamTrack.prototype.stop;
      MediaStreamTrack.prototype.stop = function (...args) {
        if (this === window.__drain?.clone) {
          const context = window.__rampMic.input.context;
          window.__renderCloneStopFrame = Math.round(context.currentTime * context.sampleRate);
        }
        return Reflect.apply(stop, this, args);
      };
      window.__renderStopProof = null;
      window.__renderProgressProofs = [];
      window.AudioWorkletNode = new Proxy(Node, {construct(target, args) {
        const node = Reflect.construct(target, args);
        node.port.addEventListener('message', ({data}) => {
          if (data.type === 'harness-stop') window.__renderStopProof = data;
          if (data.type === 'harness-progress') {
            window.__renderProgressProofs.push(data);
            window.dispatchEvent(new Event('harness-render-progress'));
          }
        });
        node.port.start();
        return node;
      }});
    })()""")


@WORKLET_ONLY
@pytest.mark.parametrize("after_quanta", [12, 13], ids=["short-tail", "covered-tail"])
def test_worklet_hidden_page_stops_the_released_clone_on_render_end(
    app: AppHarness, after_quanta: int,
) -> None:
    app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    if after_quanta == 13:
        app.page.add_init_script(RENDER_RELAY)
    _pin_render_stop(app, after_quanta)
    _render_drain(app, then="window.__drain.liveBefore = window.__drain.clone.readyState;",
                  on_hide="""const context = captureGraph.ledger.renderContext;
                  const frame = Math.round(context.currentTime * context.sampleRate);
                  captureGraph.ledger.renderNode.port.postMessage({harnessHideFrame: frame});""")
    assert app.page.evaluate("() => window.__drain.liveBefore") == "live"
    elapsed, state = _render_clone_stop(app)
    wait_for_phase(app, "end")
    outcome = "draft" if after_quanta == 12 else "sealed"
    app.page.wait_for_function(
        "type => window.__drain.effects.some(e => e.type === type)", arg=outcome, timeout=WAIT_MS,
    )
    app.page.wait_for_function("() => window.__renderStopProof !== null", timeout=WAIT_MS)
    proof = app.page.evaluate("() => window.__renderStopProof")
    print("HARNESS_RENDER_STOP", proof, flush=True)
    assert proof["afterQuanta"] == after_quanta, proof
    assert proof["afterSamples"] == after_quanta * 128, proof
    assert proof["renderedQuanta"] - proof["releaseQuantum"] - 1 == after_quanta, proof
    state = _state(app)
    if outcome == "draft":
        app.page.wait_for_function("""() => captureRecoveryStore.items().some(
          ({record}) => record.effect.type === 'draft')""", timeout=WAIT_MS)
        [pcm] = cast("list[list[int]]", app.page.evaluate("""() => captureRecoveryStore.items()
          .filter(({record}) => record.effect.type === 'draft')
          .map(({record}) => Array.from(record.effect.pcm ?? []))"""))
        assert not wire_turns(app)
    else:
        [pcm] = wire_turns(app).values()
    stop = cast("int", app.page.evaluate("() => window.__drain.releasedAt"))
    turn_id = next(iter(wire_turns(app)), None)
    first, _ = assert_render_span(pcm, stop=stop, manual_tail=True,
        frame_end=render_end_evidence(app, turn_id, pcm) if after_quanta == 13 else None)
    assert first == 1, state
    assert proof["renderedSinceHide"] >= 1_344, proof
    clone_frame = app.page.evaluate("() => window.__renderCloneStopFrame")
    assert clone_frame - proof["hideFrame"] >= 1_344, (clone_frame, proof)
    assert elapsed <= 250, (elapsed, state)
    assert any(e["type"] == outcome for e in cast("list[dict[str, str]]", state["effects"])), state


@WORKLET_ONLY
@pytest.mark.parametrize("boundary", ["pagehide", "freeze"])
def test_worklet_hard_boundary_stops_the_draining_clone_in_its_task(
    app: AppHarness, boundary: str,
) -> None:
    app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    fire = (
        "window.dispatchEvent(new Event('pagehide'));"
        if boundary == "pagehide" else "document.dispatchEvent(new Event('freeze'));"
    )
    _render_drain(
        app, stall_ms=1_500,
        then=f"window.__drain.liveBefore = window.__drain.clone.readyState; {fire}"
        "window.__drain.after = window.__drain.clone.readyState;",
    )
    assert app.page.evaluate("() => window.__drain.liveBefore") == "live"
    assert app.page.evaluate("() => window.__drain.after") == "ended", _state(app)
    _worklet_retained_prefix(app)
    _assert_each_clone_stopped_once(_state(app))


@WORKLET_ONLY
@pytest.mark.parametrize("when", ["first-park", "after-a-normal-park"])
def test_worklet_render_failure_stops_the_clone_at_once(app: AppHarness, when: str) -> None:
    if when == "first-park":
        failure = "captureGraph.ledger.renderNode.dispatchEvent(new Event('processorerror'));"
    else:
        failure = """window.__drain.parkedWorker.dispatchEvent(new MessageEvent('message',
          {data:{type:'effect',effect:{type:'fault',reason:'command_error'}}}));"""
    _render_drain(
        app, stall_ms=1_500, hide=when != "first-park",
        then="window.__drain.liveBefore = window.__drain.clone.readyState;"
        + failure + "window.__drain.after = window.__drain.clone.readyState;",
    )
    assert app.page.evaluate("() => window.__drain.liveBefore") == "live"
    assert app.page.evaluate("() => window.__drain.after") == "ended", _state(app)
    _render_clone_stop(app)
    assert not wire_turns(app)


@WORKLET_ONLY
def test_worklet_draining_clone_stops_without_a_worker_reply(app: AppHarness) -> None:
    _render_drain(app, stall_ms=3_000, then="window.__drain.liveBefore = window.__drain.clone.readyState;")
    assert app.page.evaluate("() => window.__drain.liveBefore") == "live"
    elapsed, state = _render_clone_stop(app)
    assert 100 - 16 <= elapsed <= 250, ("clone still live past the render tail", elapsed, state)


@WORKLET_ONLY
def test_worklet_hidden_held_turn_stops_its_clone_and_keeps_the_prefix(app: AppHarness) -> None:
    app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    _render_drain(app, stall_ms=600, release=False)
    _worklet_retained_prefix(app)
    elapsed, state = _render_clone_stop(app)
    assert 0 < elapsed <= 250, ("clone still live after the held turn hides", elapsed, state)


@WORKLET_ONLY
def test_worklet_replacement_source_never_supplies_the_old_turn(app: AppHarness) -> None:
    app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    install_ledger_diag(app)
    open_worklet_ramp(app)
    connect_worklet_ramp(app)
    hold(app)
    wait_for_phase(app, "begin")
    app.page.evaluate("() => { void window.__rampMic.play(24_000, 0); }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 6_400", timeout=WAIT_MS)
    evidence = app.page.evaluate("""async () => {
      const graph = captureGraph;
      const original = window.__rampMic.input.track;
      const replacement = await navigator.mediaDevices.getUserMedia({audio:true});
      const current = graph.source.id;
      graph.attach(replacement);
      return {current, after: graph.source.id, originalLive: original.readyState === 'live',
        stillOriginalInput: window.__rampMic.input.track === original};
    }""")
    assert evidence == {
        "current": evidence["current"], "after": evidence["current"],
        "originalLive": True, "stillOriginalInput": True,
    }, evidence
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 9_600")
    stop = cast("dict[str, int]", app.page.evaluate("""() => {
        const stop = {sample:window.__rampMic.indexNow(), wall:Date.now()*1000};
        document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail:{cancelled:false}}));
        return stop;
    }"""))
    wait_for_phase(app, "end")
    [pcm] = wire_turns(app).values()
    _, last = assert_render_span(pcm)
    assert last >= stop["sample"] - _RENDER_QUANTUM, (last, stop)
    assert_whole_ramp(pcm, 0, last)
    stamped = app.page.evaluate("""last => {
      RESOLVED_INPUT_HELPER
      const reads = window.__ledgerDiag.reads;
      const firstSound = reads.flatMap(read => read.runs
        .filter(run => run[1] < 0)
        .map(run => ({source:read.source, offset:-run[1] - (read.first + run[0] + 1)})))[0];
      const sourceIndex = last - firstSound.offset - 1;
      const read = reads.find(read => read.source === firstSound.source
        && read.first <= sourceIndex && sourceIndex < read.first + read.n);
      const release = window.__ledgerDiag.inputs.filter(event => event.type === "release").at(-1);
      const mapping = resolved_mapping(release.frameMapping, window.__ledgerDiag.inputs);
      const pending = {pending:true, releaseUs:release.atUs, frameEpoch:read?.frameEpoch,
        releaseEpoch:mapping?.epoch, source:read?.source, sourceIndex, inclusiveEnd:null, lastContextFrame:null};
      if (!mapping?.mappingValid || !read) return pending;
      const blocks = reads.filter(row => row.source === firstSound.source && row.frameEpoch === mapping.epoch)
        .flatMap(row => {let index = row.first; return row.frameBlocks.map(block => {
          const value = {...block, first: index}; index += block.length; return value;
        });});
      const containing = blocks.find(block => block.firstFrame <= mapping.frameHigh && mapping.frameHigh < block.firstFrame + block.length);
      if (!containing) return pending;
      const target = containing.firstFrame + containing.length + Math.ceil(read.rate * 0.100);
      const end = blocks.find(block => block.firstFrame + block.length >= target);
      const lastBlock = blocks.find(block => block.first <= sourceIndex && sourceIndex < block.first + block.length);
      if (!lastBlock) return pending;
      return {lastContextFrame: lastBlock.firstFrame + sourceIndex - lastBlock.first,
        inclusiveEnd: end ? end.firstFrame + end.length : null,
        releaseUs:release.atUs, frameEpoch:read.frameEpoch, releaseEpoch:mapping.epoch,
        source:read.source, sourceIndex};
    }""".replace("RESOLVED_INPUT_HELPER", RESOLVED_MAPPING_JS), last)
    assert stamped["releaseUs"] >= stop["wall"] - 1000, (stop, stamped)
    assert stamped["source"] == evidence["current"], stamped
    assert stamped["frameEpoch"] == stamped["releaseEpoch"], stamped
    assert stamped["inclusiveEnd"] is not None, stamped
    assert stamped["lastContextFrame"] == stamped["inclusiveEnd"] - 1, (last, stop, stamped)
