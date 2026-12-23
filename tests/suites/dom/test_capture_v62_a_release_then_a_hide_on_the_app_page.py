"""A release, then the page hides: on the app page the hide parks the graph through the app's own
listener, which ends the source after the turn's tail, so the healthy released turn is sent whole,
reaching its release with no zeros after it; one the ledger cannot prove is kept and posted whole
by the outbox. A hold the hide interrupts is kept by the ledger holding everything said up to the
hide, then let go: never sent."""

from __future__ import annotations

import json
import math
import struct
from typing import Any, cast

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    MSTP_WITH_WORKLET_TWIN,
    PIN_WORKLET_CAPTURE,
    WORKLET_ONLY,
    AppHarness,
)
from tests.suites.dom.ramp_microphone import (
    FRAME_SAMPLES,
    MARGIN_SAMPLES,
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    RATE,
    wire_turns,
)
from tests.suites.dom.render_relay import (
    RENDER_RELAY,
    frame_turn_input,
    render_inputs,
    render_sources,
    resolved_mapping,
)
from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RATES,
    assert_scheduled_render_pcm,
    observe_scheduled_render,
    simulate_default_audio_rate,
)
from tests.suites.dom.test_capture_v62_a_released_turn_drains_only_on_proof import (
    _pin_render_stop,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.worklet_capture import (
    RENDER_QUANTUM,
    assert_render_span,
    connect_worklet_ramp,
    open_worklet_ramp,
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom

_CLOCK_WIDTH_LIMIT_US = 100_000
_PRESS_CLOCK_WIDTH_US = 80_000
_CLOCK_MIN_FRAME_US = 10_000

# Widens the track processor's measured clock to `widthUs`, so a press a few ms after a release
# lands inside it.
_WIDEN_NATIVE_CLOCK = """([widthUs, producer]) => {
      if (producer === "worklet") return;
      const measure = NativeCaptureClock.Provider.prototype.measure;
      NativeCaptureClock.Provider.prototype.measure = async function(...args) {
        const bounds = await Reflect.apply(measure, this, args);
        const extra = Math.max(0, (widthUs - bounds.upperUs + bounds.lowerUs) / 2);
        window.__clockWidthUs = bounds.upperUs - bounds.lowerUs + 2 * extra;
        return {...bounds, lowerUs: bounds.lowerUs - extra, upperUs: bounds.upperUs + extra};
      };
    }"""

# Records every effect the ledger hands the recovery store, before the outbox can act on it.
KEPT_SPY = """(() => {
  window.__kept = [];
  let namespace;
  Object.defineProperty(globalThis, "CaptureV62", {configurable: true, get: () => namespace, set(value) {
    namespace = value;
    const retain = value.RecoveryStore.prototype.retain;
    value.RecoveryStore.prototype.retain = function(effect) {
      window.__kept.push({id: effect.id, ids: [...(effect.ids ?? [effect.id])], type: effect.type,
        disposition: effect.disposition ?? null, reason: effect.reason ?? null, rate: effect.rate ?? null,
        session: effect.session ?? null, missing: effect.missingPcm ?? null,
        pcm: Array.from(effect.pcm ?? effect.raw?.pcm ?? [])});
      return Reflect.apply(retain, this, [effect]);
    };
  }});
})()"""

_CARDS = "[data-voice-unsent], [data-voice-kept-for], [data-voice-kept-publication], [data-capture-action]"


def kept_drafts(app: AppHarness) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", app.page.evaluate(
        "() => (window.__kept ?? []).filter((effect) => effect.type === 'draft')"))


class VoiceTurnPosts:
    """The outbox's deliveries, answered `status`."""

    def __init__(self, app: AppHarness, status: int = 202) -> None:
        self.posts: list[tuple[str, bytes]] = []
        self._status = status
        app.page.context.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.posts.append((request.url, request.post_data_buffer or b""))
        route.fulfill(status=self._status, content_type="application/json", body="{}")


def _delivered_pcm(draft: dict[str, Any]) -> bytes:
    pcm = cast("list[int]", draft["pcm"])
    for gap in reversed(cast("list[dict[str, int]]", draft["missing"] or [])):
        pcm = pcm[:gap["first"]] + pcm[gap["end"]:]
    return struct.pack(f"<{len(pcm)}h", *pcm)


def assert_kept_turn_delivered(app: AppHarness, posts: VoiceTurnPosts, draft: dict[str, Any]) -> None:
    """A released turn the ledger kept is posted once, exactly as kept, to its own conversation."""
    assert draft["disposition"] in ("unsent-incomplete", "unsent-complete"), draft["disposition"]
    assert draft["rate"] == RATE, draft["rate"]
    session = draft["session"]
    assert session, "the kept turn has no conversation"
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=8_000)
    app.page.wait_for_timeout(300)
    assert [url for url, _ in posts.posts] == [
        f"http://localhost/api/sessions/{session}/voice-turns/{draft['id']}?persona=luna&capture_mode=manual"
    ], "the kept released turn was not posted once to its conversation"
    assert posts.posts[0][1] == _delivered_pcm(draft), "what was posted is not what was kept"
    assert app.page.locator(_CARDS).count() == 0


def assert_kept_turn_let_go(app: AppHarness, posts: VoiceTurnPosts, draft: dict[str, Any]) -> None:
    """A hold the owner never released is dropped from the store and never sent."""
    assert draft["disposition"] == "unsent-partial", draft["disposition"]
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=8_000)
    app.page.wait_for_timeout(500)
    assert posts.posts == [], "a hold the owner never released was posted"
    assert app.page.locator(_CARDS).count() == 0


_HIDE = """
    Object.defineProperty(document, "hidden", {configurable: true, value: true});
    Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
    document.dispatchEvent(new Event("visibilitychange"));"""


@pytest.fixture
def v62_app(request: pytest.FixtureRequest) -> AppHarness:
    app = cast("AppHarness", request.getfixturevalue("app"))
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    app.page.add_init_script(KEPT_SPY)
    return app


def _covered_quanta(device_rate: int) -> int:
    return math.ceil(device_rate / (10 * RENDER_QUANTUM))


def _pin_release_hide(app: AppHarness, device_rate: int, *, covered: bool) -> None:
    covered_quanta = _covered_quanta(device_rate)
    after_quanta = covered_quanta if covered else covered_quanta - 1
    if device_rate != RATE:
        observe_scheduled_render(app, device_rate, direct_mic=True)
    else:
        simulate_default_audio_rate(app, device_rate)
        if covered:
            app.page.add_init_script(RENDER_RELAY)
        app.page.add_init_script(RAMP_IN_THE_CAPTURE_CONTEXT)
    _pin_render_stop(app, after_quanta, report_progress=True)
    app.page.add_init_script("""(() => {
      window.__releaseHide = {
        markRelease() {
          const context = window.__rampMic.input.context;
          this.releaseFrame = Math.round(context.currentTime * context.sampleRate);
        },
        waitForTail() {},
        waitForInputTail() {
          return new Promise((resolve, reject) => {
            const finish = error => {
              clearTimeout(timer);
              window.removeEventListener('harness-render-progress', check);
              if (error) reject(error); else resolve();
            };
            const check = () => {
              if (window.__renderProgressProofs.some(p => p.afterQuanta >= COVERED_QUANTA)) finish();
            };
            const timer = setTimeout(() => finish(Error('render clock did not advance in the task')), 750);
            window.addEventListener('harness-render-progress', check);
            check();
          });
        },
        markHide() { this.hideMs = Date.now(); },
      };
    })()""".replace("COVERED_QUANTA", str(covered_quanta)))


def _assert_release_hide_coverage(
    app: AppHarness, device_rate: int, *, covered: bool, coverage_before_hide: bool,
) -> None:
    covered_quanta = _covered_quanta(device_rate)
    if not covered:
        app.page.wait_for_function("() => window.__renderStopProof !== null", timeout=8000)
        proof = app.page.evaluate("() => window.__renderStopProof")
        assert proof["afterQuanta"] == covered_quanta - 1, proof
        assert proof["afterSamples"] == (covered_quanta - 1) * RENDER_QUANTUM, proof
    else:
        if coverage_before_hide:
            app.page.wait_for_function("""() => window.__renderProgressProofs.some(
          p => p.atMs <= window.__releaseHide.hideMs && p.afterQuanta >= COVERED_QUANTA)"""
                .replace("COVERED_QUANTA", str(covered_quanta)), timeout=8000)
            proof = app.page.evaluate("""() => window.__renderProgressProofs.filter(
          p => p.atMs <= window.__releaseHide.hideMs).at(-1)""")
            assert proof["afterQuanta"] >= covered_quanta, proof
        app.page.wait_for_function("""() => window.__renderRelay.streams.some(s => s.end
          && s.end.source === s.source && s.end.frameEpoch === s.frameEpoch
          && s.end.sourceEpoch === s.sourceEpoch)""", timeout=8000)
        inputs = render_inputs(app)
        turn_id = next(event["id"] for event in inputs if event["type"] in ("arm", "late-input"))
        case = frame_turn_input(app, cast("str", turn_id))
        assert case is not None, ("source stopped before contiguous delivery through E", turn_id)
        source = next(source for source in render_sources(app)
                      if source["source"] == case["source"] and source["frameEpoch"] == case["epoch"])
        terminal = cast("dict[str, int]", source["end"])
        assert terminal["processedThrough"] >= cast("int", case["frameEnd"]), (terminal, case)
        proof = app.page.evaluate("() => window.__renderStopProof")
        count_source = "harness"
        if proof is None:
            count_source = "relay"
            release = next(event["frameMapping"] for event in inputs
                           if event["type"] == "release" and event["id"] == turn_id)
            mapping = cast("dict[str, int]", resolved_mapping(app, release, inputs))
            frames = cast("list[int]", source["frames"])
            lengths = cast("list[int]", source["lengths"])
            release_quantum = next(i for i, (first, length) in enumerate(zip(frames, lengths, strict=True))
                                   if first <= mapping["frameHigh"] < first + length)
            proof = {"releaseQuantum": release_quantum, "renderedQuanta": len(frames),
                     "afterQuanta": len(frames) - release_quantum - 1}
        proof = cast("dict[str, Any]", {**proof, "countSource": count_source})
        wire = wire_turns(app)[cast("str", turn_id)]
        if device_rate == RATE:
            assert wire == case["pcm"], (count_source, turn_id, case)
        else:
            assert _assert_device_pcm(app, wire, "publication") == (case["frameFirst"], case["frameEnd"])
        assert proof["afterQuanta"] >= covered_quanta, proof
        app.page.evaluate("evidence => { window.__releaseHide.coverage = evidence; }", {
            "countSource": count_source, "firstFrame": case["frameFirst"],
            "E": case["frameEnd"], "sourceEnd": terminal["processedThrough"],
            "expectedSamples": len(cast("list[int]", case["pcm"])),
        })
    assert proof["renderedQuanta"] - proof["releaseQuantum"] - 1 == proof["afterQuanta"], proof
    print("RELEASE_HIDE_RENDER_COUNTS", proof, flush=True)


def _assert_device_pcm(app: AppHarness, pcm: list[int], outcome: str) -> tuple[int, int]:
    cut = cast("dict[str, int]", app.page.evaluate("""outcome => {
      const cuts = window.__captureLedger.workers.flatMap(worker => worker.effects)
        .filter(effect => effect.type === outcome);
      if (!cuts.length || cuts.some(cut => JSON.stringify(cut) !== JSON.stringify(cuts[0]))) {
        throw Error(JSON.stringify(cuts));
      }
      return cuts[0];
    }""", outcome))
    schedule = cast("dict[str, int]", app.page.evaluate("() => window.__rampMic.input.scheduledRamp"))
    return assert_scheduled_render_pcm(app, pcm, cut, schedule)


def _assert_released_ramp(app: AppHarness, pcm: list[int], *, covered: bool) -> None:
    if covered:
        coverage = cast("dict[str, int]", app.page.evaluate("() => window.__releaseHide.coverage"))
        first, end = coverage["firstFrame"], coverage["E"]
    else:
        first, end = _assert_device_pcm(app, pcm, "draft")
    schedule, release = app.page.evaluate("""() => [
      window.__rampMic.input.scheduledRamp, window.__releaseHide.releaseFrame
    ]""")
    assert first <= schedule["first"] < release <= end, (first, end, schedule, release)


def _assert_device_rate(app: AppHarness, device_rate: int) -> None:
    assert app.page.evaluate("() => captureGraph.ledger.renderContext.sampleRate") == device_rate


@pytest.mark.parametrize("device_rate", DEVICE_RATES)
@pytest.mark.parametrize(
    ("same_task", "covered"),
    [(True, False), (False, False), (True, True), (False, True)],
    ids=["same-task", "next-task", "same-task-covered", "next-task-covered"],
)
def test_a_release_then_a_hide_sends_the_turn_whole(
    v62_app: AppHarness, same_task: bool, covered: bool, device_rate: int
) -> None:
    app = v62_app
    _pin_release_hide(app, device_rate, covered=covered)
    app.reopen()
    posts = VoiceTurnPosts(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    _assert_device_rate(app, device_rate)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 9_600", timeout=8_000
    )
    released_at = cast(
        "int",
        app.page.evaluate(
            """(same) => {
            const at = window.__rampMic.indexNow();
            window.__releaseHide.markRelease();
            document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
            if (same) {
              SHORT_WAIT
              window.__releaseHide.markHide();
              HIDE
            }
            return at;
        }""".replace("HIDE", _HIDE).replace(
            "SHORT_WAIT", "window.__releaseHide.waitForTail();" if not covered else "",
        ),
            same_task,
        ),
    )
    if not same_task:
        if covered:
            app.page.evaluate(f"""async () => {{
              await window.__releaseHide.waitForInputTail(); window.__releaseHide.markHide(); {_HIDE}
            }}""")
        else:
            app.page.evaluate(f"""() => {{
              window.__releaseHide.waitForTail(); window.__releaseHide.markHide(); {_HIDE}
            }}""")
    app.page.wait_for_function(
        """() => window.__kept.some((effect) => effect.type === 'draft')
            || (window.__rtc.peers || []).some((p) => (p.channels || []).some((c) => (c.sent || [])
                 .some((raw) => { const m = JSON.parse(raw); return m.phase === 'end' && m.seq > 1; })))""",
        timeout=8_000,
    )
    sent = [sample for turn in wire_turns(app).values() for sample in turn]
    drafts = kept_drafts(app)
    _assert_release_hide_coverage(app, device_rate, covered=covered, coverage_before_hide=not same_task)
    if not covered:
        assert not sent, "the unproved turn was sent"
        assert len(drafts) == 1, len(drafts)
        assert_kept_turn_delivered(app, posts, drafts[0])
        pcm = cast("list[int]", drafts[0]["pcm"])
    else:
        assert sent, f"the healthy released turn was not sent: {len(drafts)} draft(s)"
        assert not drafts, f"the sent turn was also kept as {len(drafts)} draft(s)"
        pcm = sent
    if device_rate != RATE:
        assert covered is not None
        _assert_released_ramp(app, pcm, covered=covered)
        assert pcm[-1] != 0, "zeros after the audio were sent as complete"
        return
    ramp = [-sample for sample in pcm if sample < 0]
    last = ramp[-1] if ramp else 0
    spoken = [-index for index in range(ramp[0] if ramp else 1, last + 1)]
    located = locate_with_whole_buffer_inserts(pcm, spoken)
    evidence = {
        "sent": bool(sent),
        "released_at_ramp": released_at,
        "first_ramp": ramp[:1],
        "last_ramp": last,
        "past_release": last - released_at,
        "samples": len(pcm),
        "trailing_zeros": next(
            (n for n, s in enumerate(reversed(pcm)) if s != 0), len(pcm)
        ),
        "located": located,
    }
    print(f"RELEASE_THEN_HIDE {json.dumps(evidence)}", flush=True)
    assert located["mismatch"] is None, evidence
    assert last >= released_at, (
        "a turn sent as complete does not reach its release",
        evidence,
    )
    assert pcm[-1] != 0, ("zeros after the audio were sent as complete", evidence)


@pytest.mark.parametrize("device_rate", DEVICE_RATES)
def test_a_hide_during_a_hold_holds_everything_said_up_to_the_hide_and_is_let_go(
    v62_app: AppHarness, device_rate: int,
) -> None:
    app = v62_app
    if device_rate != RATE:
        observe_scheduled_render(app, device_rate, direct_mic=True)
    else:
        simulate_default_audio_rate(app, device_rate)
    app.reopen()
    posts = VoiceTurnPosts(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    _assert_device_rate(app, device_rate)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 9_600", timeout=8_000
    )
    hidden_at = cast(
        "int",
        app.page.evaluate(
            f"""() => {{
              const mic = window.__rampMic;
              const at = mic.indexNow();
              if (mic.input) mic.hiddenFrame = Math.round(mic.input.context.currentTime * mic.input.context.sampleRate);
              {_HIDE}
              return at;
            }}"""
        ),
    )
    app.page.wait_for_function(
        "() => window.__kept.some((effect) => effect.type === 'draft')", timeout=8_000
    )
    kept = kept_drafts(app)
    assert len(kept) == 1, len(kept)
    assert_kept_turn_let_go(app, posts, kept[0])
    drafts = [cast("list[int]", kept[0]["pcm"])]
    assert not wire_turns(app), "the interrupted hold was sent"
    if device_rate != RATE:
        first, stop = _assert_device_pcm(app, drafts[0], "draft")
        schedule = app.page.evaluate("() => window.__rampMic.input.scheduledRamp")
        hidden_frame = app.page.evaluate("() => window.__rampMic.hiddenFrame")
        assert first <= schedule["first"] < hidden_frame <= stop, (first, stop, schedule, hidden_frame)
        return
    ramp = [-sample for sample in drafts[0] if sample < 0]
    located = locate_with_whole_buffer_inserts(
        drafts[0], [-index for index in range(ramp[0], hidden_at + 1)]
    )
    evidence = {
        "hidden_at_ramp": hidden_at,
        "first_ramp": ramp[0],
        "last_ramp": ramp[-1],
        "located": located,
    }
    print(f"HIDE_DURING_HOLD {json.dumps(evidence)}", flush=True)
    assert located["mismatch"] is None, (
        "the draft lost audio said before the hide",
        evidence,
    )


@pytest.mark.parametrize("device_rate", DEVICE_RATES)
def test_a_turn_released_while_the_page_renders_no_frames_is_sent(
    v62_app: AppHarness, device_rate: int,
) -> None:
    """A visible page that renders no frames (an occluded or throttled window) still sends a
    released turn: publication does not wait on rendering."""
    app = v62_app
    if device_rate != RATE:
        observe_scheduled_render(app, device_rate, direct_mic=True)
    else:
        simulate_default_audio_rate(app, device_rate)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    _assert_device_rate(app, device_rate)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => { void window.__rampMic.play(8_000, 0); }")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 8_000 + 1_600", timeout=8_000
    )
    app.page.evaluate("() => { window.requestAnimationFrame = () => 0; }")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}))"""
    )
    app.page.wait_for_function(
        """() => document.querySelector('[data-voice-unsent]') !== null
            || (window.__rtc.channel()?.sent || []).map(JSON.parse)
                .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        timeout=15_000,
    )
    sent = [sample for turn in wire_turns(app).values() for sample in turn]
    assert sent, "the released turn was kept instead of sent"
    if device_rate != RATE:
        first, stop = _assert_device_pcm(app, sent, "publication")
        schedule = app.page.evaluate("() => window.__rampMic.input.scheduledRamp")
        assert first <= schedule["first"] < schedule["end"] <= stop, (first, stop, schedule)
        return
    located = locate_with_whole_buffer_inserts(
        sent, [-(index + 1) for index in range(8_000)]
    )
    assert located["mismatch"] is None, located


@pytest.mark.parametrize(
    ("gap_ms", "producer", "covered", "device_rate"),
    [
        pytest.param(0, "mstp", None, None, id="0-mstp", marks=MSTP_WITH_WORKLET_TWIN),
        pytest.param(46, "mstp", None, None, id="46-mstp", marks=MSTP_WITH_WORKLET_TWIN),
        pytest.param(46, "worklet", None, None, id="46-worklet"),
        *(pytest.param(0, "worklet", covered, rate, id=shape if rate == RATE else f"{shape}-{rate}")
          for covered, shape in ((False, "0-worklet"), (True, "0-worklet-covered"))
          for rate in DEVICE_RATES),
    ],
)
def test_a_release_then_a_hide_soon_after_sends_the_turn_whole(
    app: AppHarness, gap_ms: int, producer: str, covered: bool | None, device_rate: int | None
) -> None:
    """AC-10 / AC-2, the shape the e2e lane caught on the track processor (46 ms): the page hides
    right after a release. The completed turn is delivered, not kept as a draft."""
    if producer == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
        if device_rate is None:
            simulate_default_audio_rate(app, RATE)
    app.page.add_init_script(RAMP_MICROPHONE)
    app.page.add_init_script(KEPT_SPY)
    if device_rate is not None:
        assert covered is not None
        _pin_release_hide(app, device_rate, covered=covered)
    app.reopen()
    posts = VoiceTurnPosts(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    if device_rate is not None:
        _assert_device_rate(app, device_rate)
    kind = app.page.evaluate("() => captureGraph.kind")
    assert kind == producer, f"capture kind {kind!r}, declared {producer!r}"
    app.page.evaluate("""() => {
        window.__sealed = [];
        captureGraph.worker.addEventListener("message", ({data}) => {
            if ((data?.type === "effect" || data?.type === "effect-start") && data.effect?.type === "sealed") {
                window.__sealed.push(data.effect);
            }
        });
    }""")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 9_600", timeout=8_000
    )
    release_script = """async () => {
            const at = window.__rampMic.indexNow();
            document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
            await new Promise((resolve) => setTimeout(resolve, GAP));
            HIDE
            return at;
        }""".replace("GAP", str(gap_ms))
    if covered is not None:
        release_script = release_script.replace(
            "const at = window.__rampMic.indexNow();",
            "const at = window.__rampMic.indexNow(); window.__releaseHide.markRelease();",
        ).replace(
            "HIDE",
            ("await window.__releaseHide.waitForInputTail(); " if covered
             else "window.__releaseHide.waitForTail(); ") + "window.__releaseHide.markHide();" + _HIDE,
        )
    else:
        release_script = release_script.replace("HIDE", _HIDE)
    released_at = cast(
        "int", app.page.evaluate(release_script),
    )
    app.page.wait_for_function(
        """() => window.__kept.some((effect) => effect.type === 'draft')
            || (window.__rtc.peers || []).some((p) => (p.channels || []).some((c) => (c.sent || [])
                 .some((raw) => { const m = JSON.parse(raw); return m.phase === 'end' && m.seq > 1; })))""",
        timeout=8_000,
    )
    sent = [sample for turn in wire_turns(app).values() for sample in turn]
    kept = kept_drafts(app)
    drafts = [{"reason": draft["reason"], "samples": len(draft["pcm"])} for draft in kept]
    sealed = cast(
        "list[dict[str, int]]",
        app.page.evaluate(
            """() => window.__sealed.map(({width, rate, sourceFirstDurationUs, first, end}) =>
            ({width, rate, sourceFirstDurationUs, first, end}))"""
        ),
    )
    evidence = {
        "kind": kind,
        "gap_ms": gap_ms,
        "released_at_ramp": released_at,
        "sent": len(sent),
        "drafts": drafts,
        "sealed": sealed,
    }
    print(f"RELEASE_THEN_HIDE_SOON {json.dumps(evidence)}", flush=True)
    if device_rate is not None:
        assert covered is not None
        _assert_release_hide_coverage(app, device_rate, covered=covered, coverage_before_hide=True)
    if covered is False:
        assert not sent, ("the unproved turn was sent", evidence)
        assert len(drafts) == 1, evidence
        assert_kept_turn_delivered(app, posts, kept[0])
        pcm = cast("list[int]", kept[0]["pcm"])
    else:
        assert sent, ("the completed turn was not delivered", evidence)
        assert not drafts, ("the sent turn was also kept as a draft", evidence)
        pcm = sent
    if device_rate is not None and device_rate != RATE:
        assert covered is not None
        _assert_released_ramp(app, pcm, covered=covered)
        return
    ramp = [-sample for sample in pcm if sample < 0]
    located = locate_with_whole_buffer_inserts(pcm, [-index for index in range(ramp[0], ramp[-1] + 1)])
    assert located["mismatch"] is None, (located, evidence)
    if kind != "mstp":
        assert ramp[-1] >= released_at, ("the delivered turn does not reach its release", evidence)
        return
    # The track processor cuts at its clock's lower bound: early by at most the width it measured,
    # which is narrower than 100 ms, so losing the final 100 ms always fails here.
    assert len(sealed) == 1, ("the delivered turn has no sealed cut", evidence)
    width, rate = sealed[0]["width"], sealed[0]["rate"]
    bound_us = _CLOCK_WIDTH_LIMIT_US - max(_CLOCK_MIN_FRAME_US, sealed[0]["sourceFirstDurationUs"])
    assert 0 <= width <= bound_us, ("the cut's clock is wider than its bound", evidence)
    floor = released_at - math.ceil(width * rate / 1_000_000)
    assert ramp[-1] >= floor, ("the delivered turn ends before its release less the clock width", evidence)
    ceiling = released_at + MARGIN_SAMPLES + FRAME_SAMPLES
    assert ramp[-1] <= ceiling, ("the delivered turn runs past its release by more than the margin", evidence)


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("fate", ["interrupted", "cancelled"])
def test_a_press_just_after_a_release_then_a_hide_keeps_the_released_turn(
    app: AppHarness, fate: str, producer: str
) -> None:
    """Review R7 §2 on the page: A is released, B is pressed 5 ms later, then B is interrupted by a
    hide or cancelled before it. B is never sent, and must neither block A nor erase any of it: A is
    sent whole, or kept whole in a card that is shown. The track-processor clock is widened to 80 ms
    so B lands inside its width; the worklet has no native clock, so its arm only checks that A
    survives."""
    if producer == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
        simulate_default_audio_rate(app, RATE)
    app.page.add_init_script(RAMP_MICROPHONE)
    app.reopen()
    app.page.evaluate(_WIDEN_NATIVE_CLOCK, [_PRESS_CLOCK_WIDTH_US, producer])
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """(producer) => captureGraph?.ledger && captureSource !== null
            && (producer === "worklet" || window.__clockWidthUs !== undefined)""",
        arg=producer,
        timeout=8_000,
    )
    kind = app.page.evaluate("() => captureGraph.kind")
    assert kind == producer, f"capture kind {kind!r}, declared {producer!r}"
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true", timeout=8_000
    )
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 9_600", timeout=8_000)
    pressed = cast(
        "dict[str, float]",
        app.page.evaluate(
            """async (cancel) => {
            const at = window.__rampMic.indexNow();
            const releasedMs = performance.now();
            document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
            await new Promise((resolve) => setTimeout(resolve, 5));
            document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}));
            const gapUs = (performance.now() - releasedMs) * 1000;
            if (cancel) document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: true}}));
            HIDE
            return {at, gapUs, widthUs: window.__clockWidthUs};
        }""".replace("HIDE", _HIDE),
            fate == "cancelled",
        ),
    )
    released_at = int(pressed["at"])
    if producer != "worklet":
        assert pressed["gapUs"] < pressed["widthUs"], ("B was not pressed inside the clock's width", pressed)
    app.page.wait_for_function(
        """() => document.querySelector('[data-voice-unsent], [data-capture-overlap]') !== null
            || (window.__rtc.peers || []).some((p) => (p.channels || []).some((c) => (c.sent || [])
                 .some((raw) => { const m = JSON.parse(raw); return m.phase === 'end' && m.seq > 1; })))""",
        timeout=8_000,
    )
    sent = list(wire_turns(app).values())
    kept = cast(
        "list[dict[str, object]]",
        app.page.evaluate(
            """() => captureRecoveryStore.items().map(({record}) => record.effect)
            .filter((effect) => effect.type === 'draft' || effect.type === 'overlap')
            .map((effect) => ({type: effect.type, reason: effect.reason ?? null,
              pcm: effect.type === 'overlap' ? effect.parts.flatMap((part) => Array.from(part.pcm))
                : Array.from(effect.pcm ?? effect.raw?.pcm ?? [])}))"""
        ),
    )
    cards = app.page.locator("[data-voice-unsent], [data-capture-overlap]").count()
    a_audio = sent[0] if sent else (cast("list[int]", kept[0]["pcm"]) if kept else [])
    ramp = [-sample for sample in a_audio if sample < 0]
    evidence = {
        "kind": kind,
        "fate": fate,
        "released_at_ramp": released_at,
        "pressed": pressed,
        "sent": [len(turn) for turn in sent],
        "kept": [{"type": k["type"], "reason": k["reason"], "samples": len(cast("list[int]", k["pcm"]))} for k in kept],
        "cards": cards,
        "ramp": [ramp[0], ramp[-1]] if ramp else None,
    }
    print(f"PRESS_AFTER_RELEASE_THEN_HIDE {json.dumps(evidence)}", flush=True)
    assert len(sent) + len(kept) == 1, ("A has exactly one outcome and B none", evidence)
    if not sent:
        assert cards == 1, ("A was kept but its card is not shown", evidence)
    assert ramp, ("A's outcome holds none of its audio", evidence)
    located = locate_with_whole_buffer_inserts(a_audio, [-index for index in range(ramp[0], ramp[-1] + 1)])
    assert located["mismatch"] is None, (located, evidence)
    assert ramp[0] <= FRAME_SAMPLES, ("A lost its start", evidence)
    floor = released_at - math.ceil(_CLOCK_WIDTH_LIMIT_US * 16_000 / 1_000_000)
    assert ramp[-1] >= floor, ("A ends before its release less the clock's width", evidence)


@pytest.mark.mstp
def test_a_press_just_after_a_release_then_a_hang_up_sends_the_released_turn_first(
    app: AppHarness,
) -> None:
    """Review R7 §2 with an interruption that is not a hide: A is released, B is pressed 5 ms later
    inside the clock's width, then a hang-up interrupts B. The hang-up freezes input but keeps the
    source, which goes on reading for A, so B is never drafted by an end of its source: only the
    ledger's rule that an interrupted press does not contest A lets A through. A is sent whole and
    named before the hang-up posts; B is never sent. Track processor only: the worklet has no native
    clock for B to land inside (capture-graph.js starts it only for a native producer)."""
    _hang_up_behind_release(app, "mstp")


@WORKLET_ONLY
def test_worklet_press_after_release_then_hang_up_sends_released_turn_first(app: AppHarness) -> None:
    _hang_up_behind_release(app, "worklet")


def _hang_up_behind_release(app: AppHarness, producer: str) -> None:
    if producer == "worklet":
        open_worklet_ramp(app)
        connect_worklet_ramp(app)
    else:
        app.page.add_init_script(RAMP_MICROPHONE)
        app.reopen()
        app.page.evaluate(_WIDEN_NATIVE_CLOCK, [_PRESS_CLOCK_WIDTH_US, "mstp"])
        app.start_conversation()
        app.open_channel()
        app.drive("connected")
        app.page.wait_for_function(
            """() => captureGraph?.kind === "mstp" && captureSource !== null
                && window.__clockWidthUs !== undefined""",
            timeout=8_000,
        )
    app.page.evaluate("""() => {
      window.__disconnects = [];
      const realFetch = window.fetch.bind(window);
      window.fetch = (input, init) => {
        const url = String(input);
        if (!url.startsWith("/api/voice/disconnect?")) return realFetch(input, init);
        window.__disconnects.push({
          url,
          ended: window.__rtc.peers.flatMap((peer) => peer.channels || [])
            .flatMap((channel) => channel.sent || []).map((raw) => JSON.parse(raw))
            .filter((m) => m.type === "audio_turn" && m.phase === "end").map((m) => m.turn_id),
          stopping: [...nativeRows.values()].filter((row) => row.released).length,
        });
        return Promise.resolve(new Response(JSON.stringify({disconnected: true}),
          {status: 200, headers: {"Content-Type": "application/json"}}));
      };
    }""")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true", timeout=8_000
    )
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 9_600", timeout=8_000)
    pressed = cast(
        "dict[str, object]",
        app.page.evaluate(
            """async () => {
            const at = window.__rampMic.indexNow();
            const releasedMs = performance.now();
            document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
            await new Promise((resolve) => setTimeout(resolve, 5));
            document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}));
            const gapUs = (performance.now() - releasedMs) * 1000;
            const b = nativeGesture;
            void disconnectVoice();
            return {at, gapUs, widthUs: window.__clockWidthUs ?? 100_000, b, hidden: document.hidden,
              sourceAfterInterrupt: captureGraph?.source !== null && captureGraph?.source !== undefined};
        }"""
        ),
    )
    assert cast("float", pressed["gapUs"]) < cast("float", pressed["widthUs"]), (
        "B was not pressed inside the clock's width", pressed)
    assert pressed["hidden"] is False, ("the interruption was a hide", pressed)
    assert pressed["sourceAfterInterrupt"] is True, ("the interruption ended the source", pressed)
    released_at = cast("int", pressed["at"])
    app.page.wait_for_function("() => window.__disconnects.length === 1", timeout=8_000)
    sent = wire_turns(app)
    [request] = cast("list[dict[str, object]]", app.page.evaluate("() => window.__disconnects"))
    named = cast(
        "list[str]",
        app.page.evaluate(
            "(url) => new URL(url, location.href).searchParams.getAll('pending_turn')", request["url"]
        ),
    )
    a_audio: list[int] = next(iter(sent.values()), list[int]())
    ramp = [-sample for sample in a_audio if sample < 0]
    evidence = {
        "pressed": pressed,
        "sent": {turn_id: len(pcm) for turn_id, pcm in sent.items()},
        "request": request,
        "named": named,
        "ramp": [ramp[0], ramp[-1]] if ramp else None,
    }
    print(f"PRESS_AFTER_RELEASE_THEN_HANG_UP {json.dumps(evidence)}", flush=True)
    assert len(sent) == 1, ("A, and only A, is sent", evidence)
    assert pressed["b"] not in sent, ("B was sent", evidence)
    [a_id] = sent
    assert request["stopping"] == 0, ("the hang-up posted with a stop still owed", evidence)
    assert a_id in cast("list[str]", request["ended"]), ("the hang-up posted before A's end was sent", evidence)
    assert named == [a_id], ("the hang-up did not name A", evidence)
    assert ramp, ("A holds none of its audio", evidence)
    if producer == "worklet":
        first, _ = assert_render_span(a_audio, stop=released_at, manual_tail=True)
        assert first == 1, evidence
        return
    located = locate_with_whole_buffer_inserts(a_audio, [-index for index in range(ramp[0], ramp[-1] + 1)])
    assert located["mismatch"] is None, (located, evidence)
    assert ramp[0] <= FRAME_SAMPLES, ("A lost its start", evidence)
    floor = released_at - math.ceil(_CLOCK_WIDTH_LIMIT_US * 16_000 / 1_000_000)
    assert ramp[-1] >= floor, ("A ends before its release less the clock's width", evidence)
