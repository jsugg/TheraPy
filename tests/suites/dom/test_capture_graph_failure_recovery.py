"""A failed Web Audio capture graph is named and replaced without losing the next turn.

Every case injects an AudioContext or AudioWorklet failure, so the module pins the
worklet producer; the track-processor producer's failure and sticky fallback are
covered by `test_mstp_capture_backend.py`.
"""

from __future__ import annotations

import json
import math
from typing import Any, cast
from urllib.parse import urlparse

import numpy as np
import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.capture_input_observer import observe_capture_input
from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    open_ramp_microphone,
    ramp_span,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RAMP_PERIOD,
    DEVICE_RAMP_STEP,
    expected_wire_pcm,
    simulate_default_audio_rate,
)
from tests.suites.dom.voice_capture_observer import wait_until_heard
from tests.suites.dom.worklet_capture import open_worklet_ramp
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom


@pytest.fixture(autouse=True)
def worklet_capture(app: AppHarness) -> None:
    """Reopen on the AudioWorklet producer, whose failures this module injects."""
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.reopen()


def _connect(app: AppHarness) -> None:
    """Open a live conversation with the reliable capture graph attached."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => captureContext?.state === "running"
            && captureNode !== null
            && captureSource !== null""",
        timeout=8_000,
    )


def _press(app: AppHarness) -> None:
    """Press and hold the voice control."""
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1,
                clientY: 200, bubbles: true,
            }),
        )"""
    )


def _lift(app: AppHarness) -> None:
    """Release the held voice control."""
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerup", {
                pointerId: 1, isPrimary: true, button: 0, bubbles: true,
            }),
        )"""
    )


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    """Return every reliable voice-turn frame sent on the live channel."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


_SPY_RETAINED = """() => {
    const store = captureRecoveryStore;
    const retain = store.retain.bind(store);
    window.__retained = [];
    store.retain = (effect) => {
        const kept = retain(effect);
        window.__retained.push({kept, type: effect.type, id: effect.id, session: effect.session ?? null,
            disposition: effect.disposition ?? null, continuity: effect.continuity ?? null,
            reason: effect.reason ?? null, rate: effect.rate ?? null,
            missingPcm: effect.missingPcm ?? null, pcm: effect.pcm ? Array.from(effect.pcm) : []});
        return kept;
    };
}"""


def _spy_on_retained_drafts(app: AppHarness) -> None:
    """What the ledger keeps, read as it is kept: the outbox may send and drop it at once."""
    app.page.evaluate(_SPY_RETAINED)


def _retained_drafts(app: AppHarness) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", app.page.evaluate(
        "() => window.__retained.filter((effect) => effect.type === 'draft')"
    ))


class _Deliveries:
    """The outbox's posts, each accepted."""

    def __init__(self, app: AppHarness) -> None:
        self.posted: list[tuple[str, bytes]] = []
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.posted.append((urlparse(request.url).path, request.post_data_buffer or b""))
        route.fulfill(status=202, content_type="application/json", body='{"status": "accepted"}')


def _assert_sent_by_the_outbox(
    app: AppHarness, deliveries: _Deliveries, draft: dict[str, object], pcm: list[int],
) -> None:
    """Once, to its own conversation under its own id, as 16 kHz PCM of what was kept."""
    for _ in range(80):
        if deliveries.posted and not app.page.evaluate("() => captureRecoveryStore.items().length"):
            break
        app.page.wait_for_timeout(100)
    app.page.wait_for_timeout(300)
    assert len(deliveries.posted) == 1, [path for path, _ in deliveries.posted]
    path, body = deliveries.posted[0]
    session = app.page.evaluate("() => openSessionId")
    assert path == f"/api/sessions/{session}/voice-turns/{draft['id']}", path
    sent = np.frombuffer(body, dtype="<i2")
    missing = cast("list[dict[str, int]] | None", draft["missingPcm"])
    if draft["rate"] == 16_000 and not missing:
        assert sent.tolist() == pcm, "what was sent is not what was kept"
    else:
        rate = cast("int", draft["rate"])
        kept = len(pcm) - sum(gap["end"] - gap["first"] for gap in missing or [])
        assert len(sent) == round(kept * 16_000 / rate), (len(sent), kept, rate)
        assert sent.any(), "what was sent is silent"
    assert app.page.evaluate("() => captureRecoveryStore.items().length") == 0


def _wait_for_completed_turn_after(app: AppHarness, sent_before: int) -> None:
    """Wait for one later completed turn, then require that it contains PCM."""
    app.page.wait_for_function(
        """(before) => {
            const messages = (window.__rtc.channel()?.sent || [])
                .map((raw) => JSON.parse(raw))
                .filter((message) => message.type === "audio_turn")
                .slice(before);
            return messages.some((message) => message.phase === "end");
        }""",
        arg=sent_before,
        timeout=8_000,
    )
    later = _audio_turns(app)[sent_before:]
    assert any(message.get("phase") == "chunk" and message.get("pcm") for message in later)


def test_an_idle_capture_graph_failure_is_rebuilt_before_the_next_press(
    app: AppHarness,
) -> None:
    """A renderer/device error while idle cannot poison the next utterance."""
    _connect(app)
    app.page.evaluate(
        """() => {
            window.__failedCaptureContext = captureContext;
            captureContext.dispatchEvent(new Event("error"));
        }"""
    )
    app.page.wait_for_function(
        """() => captureContext !== null
            && captureContext !== window.__failedCaptureContext
            && captureNode !== null
            && captureSource !== null""",
        timeout=8_000,
    )

    sent_before = len(_audio_turns(app))
    _press(app)
    wait_until_heard(app)
    app.page.wait_for_timeout(350)
    _lift(app)

    _wait_for_completed_turn_after(app, sent_before)


def test_a_graph_failure_during_a_silent_hold_is_visible_and_not_sent_empty(
    app: AppHarness,
) -> None:
    """A dead worklet produces a retryable notice, not a completed empty turn."""
    _connect(app)
    app.page.evaluate(
        "() => captureContext.suspend()"
    )
    _press(app)
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => captureNode.dispatchEvent(new Event('processorerror'))")
    # Held past a tap, which would say nothing.
    app.page.wait_for_timeout(600)
    _lift(app)

    app.page.wait_for_function(
        "() => document.querySelector('[data-voice-capture-failed]') !== null",
        timeout=8_000,
    )
    failed_turns = _audio_turns(app)
    failed_ids = {message.get("turn_id") for message in failed_turns}
    assert len(failed_ids) == 1
    (failed_id,) = failed_ids
    # The shared dispatcher closes the abandoned opening without a sample.
    assert [(m["phase"], m["seq"]) for m in failed_turns] == [("begin", 0), ("end", 1)]
    assert all("pcm" not in message for message in failed_turns)
    app.receive({"type": "audio_turn_ack", "turn_id": failed_id,
                 "status": "rejected", "reason": "empty"})

    app.page.wait_for_function(
        """() => captureContext !== null
            && captureNode !== null
            && captureSource !== null""",
        timeout=8_000,
    )
    sent_before = len(failed_turns)
    _press(app)
    wait_until_heard(app)
    app.page.wait_for_timeout(350)
    _lift(app)

    _wait_for_completed_turn_after(app, sent_before)


def test_a_graph_failure_during_a_sampled_hold_lets_the_unfinished_fragment_go(
    app: AppHarness,
) -> None:
    """A sampled gesture the graph cut before its release is no message: the ledger keeps the
    fragment, the outbox lets it go, and nothing reaches the server."""
    _connect(app)
    _spy_on_retained_drafts(app)
    deliveries = _Deliveries(app)
    _press(app)
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true && captureGraph.level > 0",
        timeout=8_000,
    )
    failed_id = app.page.evaluate(
        "() => nativeGesture ?? externalNativeId"
    )

    app.page.evaluate("() => captureNode.dispatchEvent(new Event('processorerror'))")
    _lift(app)
    app.page.wait_for_function(
        """() => captureContext !== null
            && captureNode !== null
            && captureSource !== null""",
        timeout=8_000,
    )

    failed_messages = [
        message
        for message in _audio_turns(app)
        if message.get("turn_id") == failed_id
    ]
    assert [(m["phase"], m["seq"]) for m in failed_messages] == [("begin", 0), ("end", 1)]
    assert all("pcm" not in message for message in failed_messages)
    (draft,) = _retained_drafts(app)
    assert draft["id"] == failed_id, draft["id"]
    assert draft["disposition"] == "unsent-partial", draft["disposition"]
    assert any(cast("list[int]", draft["pcm"])), "the ledger kept no sound of the fragment"
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=5_000)
    app.page.wait_for_timeout(500)
    assert deliveries.posted == [], "a fragment the owner never finished was sent"
    assert app.page.locator("[data-voice-capture-failed]").count() == 0, (
        "the UI claimed the sampled fragment was not recorded"
    )


def test_a_hands_free_graph_failure_rebuilds_for_the_next_utterance(
    app: AppHarness,
) -> None:
    """A dead hands-free worklet cannot leave continuous listening inert."""
    _connect(app)
    app.page.evaluate("() => Companion.onMicMode('open')")
    app.page.wait_for_function(
        "() => pushToTalk === false && captureSource !== null",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => {
            window.__failedCaptureContext = captureContext;
            captureNode.dispatchEvent(new Event("processorerror"));
        }"""
    )
    app.page.wait_for_function(
        """() => captureContext !== null
            && captureContext !== window.__failedCaptureContext
            && captureNode !== null
            && captureSource !== null""",
        timeout=8_000,
    )

    sent_before = len(_audio_turns(app))
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", {
                detail: { mode: "hands-free" },
            }),
        )"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true && captureGraph.level > 0",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", {
                detail: { cancelled: false },
            }),
        )"""
    )

    _wait_for_completed_turn_after(app, sent_before)


@pytest.mark.parametrize("device_rate", [16_000, 44_100, 48_000])
def test_a_press_during_graph_rebuild_resumes_capture_after_attach(
    app: AppHarness, device_rate: int,
) -> None:
    """A turn requested while rebuilding starts when the new graph attaches."""
    observe_capture_input(app)
    if device_rate == 16_000:
        simulate_default_audio_rate(app, device_rate)
        open_ramp_microphone(app)
    else:
        open_worklet_ramp(app, device_rate=device_rate)
    _connect(app)
    _spy_on_retained_drafts(app)
    deliveries = _Deliveries(app)
    app.page.wait_for_function(
        "() => captureStandbyGraph !== null && captureGraphPromise === null",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => {
            closeCaptureGraph(captureStandbyGraph);
            captureStandbyGraph = null;
            const create = createCaptureGraph;
            window.__releaseCaptureRebuild = null;
            const rebuildGate = new Promise((resolve) => {
                window.__releaseCaptureRebuild = resolve;
            });
            const nativeCreateMediaStreamSource = AudioContext.prototype.createMediaStreamSource;
            const nativeClone = MediaStreamTrack.prototype.clone;
            const cloneOf = (window.__cloneOf = new WeakMap());
            MediaStreamTrack.prototype.clone = function (...args) {
                const clone = nativeClone.apply(this, args);
                cloneOf.set(clone, this);
                return clone;
            };
            window.__directCaptureSink = null;
            window.__directCaptureTrack = null;
            AudioContext.prototype.createMediaStreamSource = function (...args) {
                const track = args[0]?.getAudioTracks?.()[0] ?? null;
                if (this !== window.__rampMic?.context && cloneOf.get(track) === micTrack) {
                    const input = this.createGain();
                    window.__directCaptureSink = input;
                    window.__directCaptureTrack = track;
                    return input;
                }
                return nativeCreateMediaStreamSource.apply(this, args);
            };
            createCaptureGraph = async (generation) => {
                await rebuildGate;
                return create(generation);
            };
            captureNode.dispatchEvent(new Event("processorerror"));
        }"""
    )
    app.page.wait_for_function(
        """() => captureGraphPromise !== null
            && captureContext === null
            && captureUnavailable === false""",
        timeout=8_000,
    )

    _press(app)
    app.page.wait_for_function(
        """() => pendingLedgerPress?.mode === "hold" && captureNode === null""",
        timeout=8_000,
    )
    app.page.evaluate("() => window.__releaseCaptureRebuild()")
    # Past the rebuilt source's start-up padding, then the owner speaks directly into the
    # replacement capture context so Chromium's cross-context MediaStream FIFO is not in the way.
    app.page.wait_for_function(
        """() => {
          if (captureSource === null || !captureContext || !window.__directCaptureSink
              || window.__directCaptureSink.context !== captureContext) return false;
          window.__sourceAt ??= captureContext.currentTime;
          return captureContext.currentTime >= window.__sourceAt + 0.25;
        }""",
        timeout=8_000,
    )
    assert app.page.evaluate(
        """() => {
            const track = window.__directCaptureTrack;
            return [window.__cloneOf.get(track) === micTrack, track?.readyState, track?.enabled];
        }"""
    ) == [True, "live", True]
    if device_rate != 16_000:
        app.page.evaluate("""([period, step]) => {
          const sink = window.__directCaptureSink, context = sink.context;
          const samples = Math.round(context.sampleRate / 2);
          const buffer = context.createBuffer(1, samples, context.sampleRate);
          const channel = buffer.getChannelData(0);
          for(let i=0;i<samples;i++) channel[i] = -((i % period)+1)*step/32768;
          const source = context.createBufferSource(); source.buffer=buffer; source.connect(sink);
          const first = Math.round(context.currentTime*context.sampleRate)+512;
          window.__rebuiltInputSchedule={first,samples,base:0,rate:context.sampleRate};
          window.__directRampStartedAt=first/context.sampleRate;
          source.start(first/context.sampleRate);
        }""", [DEVICE_RAMP_PERIOD, DEVICE_RAMP_STEP])
    else:
        app.page.evaluate(
            """() => {
                const sink = window.__directCaptureSink;
                const ctx = sink.context;
                const buffer = ctx.createBuffer(1, 8_000, 16_000);
                const data = buffer.getChannelData(0);
                for (let i = 0; i < 8_000; i += 1) data[i] = -(i + 1) / 32768;
                const src = ctx.createBufferSource();
                src.buffer = buffer;
                src.connect(sink);
                window.__directRampStartedAt = ctx.currentTime;
                src.start();
            }"""
        )
    app.page.wait_for_function(
        """() => captureContext !== null
            && captureNode !== null
            && captureSource !== null
            && nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true && captureGraph.level > 0""",
        timeout=8_000,
    )

    app.page.wait_for_function(
        "() => Math.round((window.__directCaptureSink.context.currentTime - window.__directRampStartedAt) * 16_000) >= 8_000 + 1_600",
        timeout=8_000,
    )
    sent_before = len(_audio_turns(app))
    _lift(app)
    # v62: pressed before the rebuilt source was attached, so the turn's start was never captured:
    # it is kept as an incomplete draft holding what was captured (ruling 2026-11-25, C1), not
    # sent on the channel as complete, and the outbox sends what was captured.
    draft = _draft(app)
    pcm = cast("list[int]", draft.pop("pcm"))
    assert draft["items"] == 1, draft
    assert draft["disposition"] == "unsent-incomplete", draft
    if device_rate == 16_000:
        assert_whole_ramp(pcm, 0, 8_000)
    else:
        _assert_rebuild_draft_input(app, pcm, device_rate, direct=True)
    assert not [m for m in _audio_turns(app)[sent_before:] if m.get("phase") == "chunk"]
    _assert_sent_by_the_outbox(app, deliveries, draft, pcm)


def _assert_rebuild_draft_input(app: AppHarness, pcm: list[int], rate: int, *, direct: bool) -> None:
    observed: dict[str, Any] = app.page.evaluate("""() => ({...__captureInputObservation,
      schedule:window.__rebuiltInputSchedule ?? window.__rampMic.input.scheduledRamp})""")
    draft = next(effect for effect in reversed(observed["effects"]) if effect["type"] == "draft")
    release = next(command for command in observed["commands"]
                   if command["type"] == "release" and command["id"] == draft["id"])
    mapping = release["frameMapping"]
    reply = next(reply for reply in observed["replies"] if reply["markId"] == mapping["markId"])
    raw = [block for block in observed["raw"] if block["sourceEpoch"] == mapping["sourceEpoch"]]
    assert raw
    blocks: list[tuple[int, int, dict[str, Any]]] = []
    previous: Any = None
    for block in raw:
        first = block["stamp"] if previous is None else max(previous, block["stamp"])
        previous = first + block["length"]
        blocks.append((first, previous, block))
    containing = next(end for first, end, _ in blocks if first <= reply["frame"] < end)
    target = containing + math.ceil(rate / 10)
    end = next(end for _, end, _ in blocks if end >= target)
    selected = [(first, stop, block) for first, stop, block in blocks if stop <= end]
    expected_raw = [int(max(-1, min(1, sample)) * (32768 if sample < 0 else 32767))
                    for _, _, block in selected
                    for sample in (block["channel"] or [0] * block["length"])]
    schedule = observed["schedule"]
    assert app.page.evaluate("() => captureContext.sampleRate") == rate
    if not direct:
        assert app.page.evaluate("() => window.__rebuiltInputContext === captureContext"), observed["schedule"]
        assert app.page.evaluate("() => __rebuiltDirectInputs.filter(input => input.context === captureContext).length") == 1
        assert app.page.evaluate("() => __rebuiltDirectInputs.filter(input => input.context === captureContext).map(input => input.sources.size)") == [1]
    if direct:
        assert schedule["rate"] == rate
        assert selected[0][0] < schedule["first"], schedule
    arm = next(command for command in observed["commands"]
               if command["type"] == "arm" and command["id"] == draft["id"])
    attach = next(command for command in observed["commands"]
                  if command["type"] == "attach" and command["sourceEpoch"] == mapping["sourceEpoch"])
    assert attach["atUs"] > arm["pressUs"], (arm, attach)
    print("REBUILD_INPUT_WITNESS", json.dumps({"rate":rate,"direct":direct,
        "pressUs":arm["pressUs"],"attachUs":attach["atUs"],"first":selected[0][0],
        "end":end,"schedule":schedule}), flush=True)
    sounded = [(first+i, sample) for first, _, block in selected
               for i, sample in enumerate(block["channel"] or []) if sample != 0]
    assert sounded, "the rebuilt source supplied no sound"
    last_sound_block = next(block for first, stop, block in selected
                            if first <= schedule["first"]+schedule["samples"]-1 < stop)
    assert last_sound_block["channel"] is not None, schedule
    # The scheduled device-rate source is external to the recorder and reaches its last sample.
    for first, _, block in selected:
        if block["channel"] is None:
            continue
        expected = [-((schedule["base"] + frame - schedule["first"]) % DEVICE_RAMP_PERIOD + 1)
                    * DEVICE_RAMP_STEP if schedule["first"] <= frame < schedule["first"]+schedule["samples"] else 0
                    for frame in range(first, first+block["length"])]
        actual = [int(value*32768) for value in block["channel"]]
        assert actual == expected, (first, schedule)
    if draft.get("missingPcm"):
        assert draft["rate"] == rate
        expected = np.asarray(expected_raw, dtype=np.int16)
        tolerance = 0
    else:
        assert draft["rate"] == 16_000
        expected = expected_wire_pcm(expected_raw, rate)
        tolerance = 1
    assert len(pcm) == len(expected), (len(pcm), len(expected), end, rate)
    assert np.max(np.abs(np.asarray(pcm, dtype=np.int32) - expected)) <= tolerance
    assert draft["disposition"] == "unsent-incomplete"
    assert not wire_turns(app)


def _draft(app: AppHarness) -> dict[str, object]:
    """The drafts the ledger kept, counted, and the first of them."""
    app.page.wait_for_function(
        "() => window.__retained.some((effect) => effect.type === 'draft')", timeout=8_000,
    )
    drafts = _retained_drafts(app)
    return {**drafts[0], "items": len(drafts)}


def _hold_the_rebuild(app: AppHarness) -> None:
    """Fail the active graph and hold its rebuild until `__releaseCaptureRebuild()`; released
    with an error, the rebuild fails with it."""
    app.page.wait_for_function(
        "() => captureStandbyGraph !== null && captureGraphPromise === null",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => {
            closeCaptureGraph(captureStandbyGraph);
            captureStandbyGraph = null;
            const create = createCaptureGraph;
            const rebuildGate = new Promise((resolve) => {
                window.__releaseCaptureRebuild = resolve;
            });
            createCaptureGraph = async (generation) => {
                const failure = await rebuildGate;
                if (failure) throw failure;
                return create(generation);
            };
            captureNode.dispatchEvent(new Event("processorerror"));
        }"""
    )
    app.page.wait_for_function(
        "() => captureGraphPromise !== null && captureGraph === null",
        timeout=8_000,
    )


def _hold_the_activation(app: AppHarness) -> None:
    """Fail the active graph; its replacement is prepared but activated only on
    `__releaseCaptureActivation()`, so it can be fully loaded when it takes over."""
    app.page.wait_for_function(
        "() => captureStandbyGraph !== null && captureGraphPromise === null",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => {
            closeCaptureGraph(captureStandbyGraph);
            captureStandbyGraph = null;
            const activate = activatePreparedCaptureGraph;
            let released = false;
            const gate = new Promise((resolve) => {
                window.__releaseCaptureActivation = () => { released = true; resolve(); };
            });
            activatePreparedCaptureGraph = () => captureGraph || released ? activate()
                : prepareStandbyCaptureGraph().then(() => gate).then(() => activate());
            captureNode.dispatchEvent(new Event("processorerror"));
        }"""
    )
    app.page.wait_for_function("() => captureGraph === null", timeout=8_000)


#: A press made while no graph exists is kept for the graph to come.
_PRESS_HELD = """() => pendingLedgerPress !== null"""
_NOTHING_HELD = """() => pendingLedgerPress === null"""


def test_an_arm_withdrawn_during_a_rebuild_leaves_no_press_behind(
    app: AppHarness,
) -> None:
    """An arm withdrawn while no graph exists leaves nothing a later press could start from."""
    _connect(app)
    _hold_the_rebuild(app)
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent("therapy:voice-arm"))""")
    assert app.page.evaluate(_PRESS_HELD) is True
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent("therapy:voice-disarm"))""")
    assert app.page.evaluate(_NOTHING_HELD) is True


def test_an_arm_made_before_the_rebuilt_graph_leaves_nothing_after_its_turn(
    app: AppHarness,
) -> None:
    """The graph comes up between the arm and the start event: the turn runs, no press is left."""
    open_ramp_microphone(app)
    _connect(app)
    _hold_the_rebuild(app)
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent("therapy:voice-arm"))""")
    assert app.page.evaluate(_PRESS_HELD) is True
    app.page.evaluate("() => window.__releaseCaptureRebuild()")
    app.page.wait_for_function(
        """() => captureContext !== null && captureNode !== null && captureSource !== null""",
        timeout=8_000,
    )
    sent_before = len(_audio_turns(app))
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => window.__rampMic.play(1_600, 0)")
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}))"""
    )
    _wait_for_completed_turn_after(app, sent_before)
    app.page.wait_for_function(_NOTHING_HELD, timeout=3_000)


@pytest.mark.parametrize("device_rate", [16_000, 44_100, 48_000])
def test_a_press_during_a_rebuild_keeps_what_was_captured_and_says_it_is_incomplete(
    app: AppHarness, device_rate: int,
) -> None:
    """The graph fails and the owner presses at once, speaking. The start of what they said was
    never captured, so the turn is not sent as complete: what it captured is kept as an
    incomplete draft, and the outbox sends that."""
    observe_capture_input(app)
    if device_rate == 16_000:
        simulate_default_audio_rate(app, device_rate)
        open_ramp_microphone(app)
    else:
        open_worklet_ramp(app, device_rate=device_rate)
    _connect(app)
    _spy_on_retained_drafts(app)
    deliveries = _Deliveries(app)
    if device_rate != 16_000:
        app.page.evaluate("""([period, step]) => {
          window.__rebuiltDirectInputs=[];
          const connect = AudioBufferSourceNode.prototype.connect;
          AudioBufferSourceNode.prototype.connect = function(destination, ...args) {
            const input = __rebuiltDirectInputs.find(input => input.node === destination);
            if (input) input.sources.add(this);
            return Reflect.apply(connect, this, [destination, ...args]);
          };
          const clone = MediaStreamTrack.prototype.clone, roots = new WeakMap();
          MediaStreamTrack.prototype.clone = function(...args) {
            const copy = Reflect.apply(clone, this, args);
            roots.set(copy, roots.get(this) ?? this);
            return copy;
          };
          const create = AudioContext.prototype.createMediaStreamSource;
          AudioContext.prototype.createMediaStreamSource = function(stream) {
            const track = stream.getAudioTracks()[0];
            if (roots.get(track) !== micTrack) return Reflect.apply(create, this, [stream]);
            const node = this.createGain(), silence = this.createConstantSource();
            silence.offset.value = 0; silence.connect(node); silence.start();
            const samples = 32000, buffer = this.createBuffer(1, samples, this.sampleRate);
            const channel = buffer.getChannelData(0);
            for(let i=0;i<samples;i++) channel[i] = -((i % period)+1)*step/32768;
            const source = this.createBufferSource(); source.buffer=buffer;
            window.__rebuiltDirectInputs.push({context:this,node,source,track,sources:new Set()});
            source.connect(node);
            const first = Math.round(this.currentTime*this.sampleRate)+512;
            const schedule = {first,samples,base:0,rate:this.sampleRate};
            window.__rebuiltInputContext=this;
            window.__rebuiltInputSchedule=schedule;
            window.__rampMic.input={context:this,node,track,startedAt:first/this.sampleRate,
              scheduledRamp:schedule};
            source.start(first/this.sampleRate);
            return node;
          };
        }""", [DEVICE_RAMP_PERIOD, DEVICE_RAMP_STEP])
    app.page.evaluate(
        """(legacyInput) => {
            captureNode.dispatchEvent(new Event("processorerror"));
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1, clientY: 200, bubbles: true,
            }));
            if (legacyInput) {
                void window.__rampMic.play(32_000, 0);
            }
        }""",
        device_rate == 16_000,
    )
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 32_000 + 1_600", timeout=8_000
    )
    _lift(app)
    draft = _draft(app)
    pcm = cast("list[int]", draft.pop("pcm"))
    first, last, unbroken = ramp_span(pcm)
    evidence = {**draft, "ramp": (first, last, unbroken)}
    print(f"REBUILD_PRESS_DRAFT {evidence}", flush=True)
    assert draft["items"] == 1, evidence
    assert draft["disposition"] == "unsent-incomplete", evidence
    assert draft["continuity"] == "unconfirmed", evidence
    if device_rate != 16_000:
        _assert_rebuild_draft_input(app, pcm, device_rate, direct=False)
    else:
        # What was captured is read by the matcher ruled for the worklet's capture sink (P5).
        located = locate_with_whole_buffer_inserts(pcm, [-index for index in range(first, 32_001)])
        assert located["mismatch"] is None, f"{evidence} {json.dumps(located)}"
        assert last == 32_000, evidence
        assert first > 1, evidence
    assert wire_turns(app) == {}, "the incomplete turn was sent on the channel as complete"
    _assert_sent_by_the_outbox(app, deliveries, draft, pcm)


def test_a_hold_released_inside_a_rebuild_sends_nothing_said_after_the_release(
    app: AppHarness,
) -> None:
    """Pressed and released while no graph exists: nothing was captured, so the owner is told
    it was not recorded, and audio from after the release is in no message. The press ends at
    its release, once, as a capture failure; nothing of it is replayed into the graph that comes
    later (lead ruling Q1, round 4), and the next hold on that graph records and is sent."""
    open_ramp_microphone(app)
    _connect(app)
    _spy_on_retained_drafts(app)
    # The release times the ledger is given, read at its input.
    app.page.evaluate(
        """() => {
            const proto = Object.getPrototypeOf(captureGraph.ledger);
            const input = proto.input;
            window.__ledgerReleases = [];
            proto.input = function (event) {
                if (event.type === "release") window.__ledgerReleases.push(event.atUs);
                return input.call(this, event);
            };
        }"""
    )
    _hold_the_activation(app)
    app.page.evaluate(
        """() => {
            const effect = rebuildDock.effect;
            window.__heldPressEffects = [];
            rebuildDock.effect = (event) => {
                window.__heldPressEffects.push(event.type);
                return effect(event);
            };
        }"""
    )
    _press(app)
    app.page.wait_for_function(
        "() => pendingLedgerPress?.mode === 'hold'",
        timeout=8_000,
    )
    at_release = app.page.evaluate(
        f"""() => {{
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {{
                pointerId: 1, isPrimary: true, button: 0, bubbles: true}}));
            return ({_HELD_PRESS_OUTCOME})();
        }}"""
    )
    assert at_release == _ENDED_AS_A_CAPTURE_FAILURE, at_release
    app.page.evaluate("() => { void window.__rampMic.play(32_000, 0); }")
    app.page.wait_for_function(
        """() => (captureStandbyGraph?.node ?? captureStandbyGraph?.context) != null""",
        timeout=8_000,
    )
    app.page.evaluate("() => window.__releaseCaptureActivation()")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 32_000 + 1_600", timeout=8_000
    )
    assert _held_press_outcome(app) == _ENDED_AS_A_CAPTURE_FAILURE, "the press had a second outcome"
    releases = cast("list[float]", app.page.evaluate("() => window.__ledgerReleases"))
    assert releases == [], ("the ended press was replayed into the new graph", releases)
    sent = [sample for turn in wire_turns(app).values() for sample in turn]
    assert not sent, (
        f"{len(sent)} samples from after the release were sent as the owner's message "
        f"(ramp {ramp_span(sent)})"
    )
    kept = [sample for draft in _retained_drafts(app) for sample in cast("list[int]", draft["pcm"])]
    assert not kept, (
        f"{len(kept)} samples from after the release were kept as the owner's draft "
        f"(ramp {ramp_span(kept)})"
    )
    sent_before = len(_audio_turns(app))
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => window.__rampMic.play(1_600, 40_000)")
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}))"""
    )
    _wait_for_completed_turn_after(app, sent_before)


def test_a_press_during_a_rebuild_after_the_hang_up_is_refused_at_once(
    app: AppHarness,
) -> None:
    """A hang-up is in progress and no graph exists: the press on the control is refused in its
    own task, as the admission refuses it, not held and refused later at replay."""
    _connect(app)
    _hold_the_rebuild(app)
    app.page.evaluate(
        "() => { disconnectAttempt = {peerId: peerConnectionId, promise: new Promise(() => {})}; }"
    )
    assert app.page.evaluate("() => hangUpInProgress()") is True
    _press(app)
    state = app.page.evaluate(
        f"() => ({{nothingHeld: ({_NOTHING_HELD})(), turn: Turn.state}})"
    )
    assert state == {"nothingHeld": True, "turn": "idle"}, state


def _hold_a_press_through_the_rebuild(app: AppHarness) -> None:
    """With the rebuild held, press and hold on the rebuild dock, recording what it is told."""
    _hold_the_rebuild(app)
    app.page.evaluate(
        """() => {
            const effect = rebuildDock.effect;
            window.__heldPressEffects = [];
            rebuildDock.effect = (event) => {
                window.__heldPressEffects.push(event.type);
                return effect(event);
            };
        }"""
    )
    _press(app)
    app.page.wait_for_function("() => pendingLedgerPress?.mode === 'hold'", timeout=8_000)


#: What the owner was shown for the held press.
_HELD_PRESS_OUTCOME = """() => ({
    nothingHeld: pendingLedgerPress === null,
    dock: window.__heldPressEffects,
    captureFailed: document.querySelectorAll('[data-voice-capture-failed]').length,
    noSound: document.querySelectorAll('[data-voice-no-sound]').length,
    kept: captureRecoveryStore.items().length,
})"""

#: A hold that captured nothing ends once, as a capture failure.
_ENDED_AS_A_CAPTURE_FAILURE = {
    "nothingHeld": True,
    "dock": ["not-recorded"],
    "captureFailed": 1,
    "noSound": 0,
    "kept": 0,
}


def _held_press_outcome(app: AppHarness) -> dict[str, object]:
    app.page.wait_for_timeout(500)
    return cast("dict[str, object]", app.page.evaluate(_HELD_PRESS_OUTCOME))


def test_a_press_held_through_a_rebuild_that_fails_ends_as_a_capture_failure(
    app: AppHarness,
) -> None:
    """The graph the held press waits for cannot be built: the press ends, once, as a capture
    failure, and the dock is told so."""
    _connect(app)
    _hold_a_press_through_the_rebuild(app)
    app.page.evaluate(
        """() => {
            window.__releaseCaptureRebuild(new Error("injected build failure"));
        }"""
    )
    app.page.wait_for_function(_NOTHING_HELD, timeout=8_000)
    assert _held_press_outcome(app) == _ENDED_AS_A_CAPTURE_FAILURE


def test_a_press_held_through_a_rebuild_ends_as_a_capture_failure_when_the_page_is_hidden(
    app: AppHarness,
) -> None:
    """The page is hidden while the press waits for the graph: nothing of it was captured, so it
    ends, once, as a capture failure, not silently."""
    _connect(app)
    _hold_a_press_through_the_rebuild(app)
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, get: () => true});
            Object.defineProperty(document, "visibilityState", {configurable: true,
                get: () => "hidden"});
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )
    assert _held_press_outcome(app) == _ENDED_AS_A_CAPTURE_FAILURE


def test_a_press_held_through_a_rebuild_that_the_new_graph_refuses_ends_as_a_capture_failure(
    app: AppHarness,
) -> None:
    """A hang-up begins while the press waits, so the rebuilt graph refuses its replay: it ends,
    once, as a capture failure, not dropped."""
    _connect(app)
    _hold_a_press_through_the_rebuild(app)
    app.page.evaluate(
        """() => {
            disconnectAttempt = {peerId: peerConnectionId, promise: new Promise(() => {})};
            window.__releaseCaptureRebuild();
        }"""
    )
    app.page.wait_for_function(
        "() => captureGraph !== null && pendingLedgerPress === null", timeout=8_000
    )
    assert _held_press_outcome(app) == _ENDED_AS_A_CAPTURE_FAILURE


def test_a_dead_standby_graph_is_rebuilt_and_reported(app: AppHarness) -> None:
    """Unexpected standby closure emits failure and rebuild telemetry."""
    _connect(app)
    app.page.wait_for_function("() => captureStandbyGraph !== null", timeout=8_000)
    app.page.evaluate(
        """() => {
            window.__failedStandbyGraph = captureStandbyGraph;
            Object.defineProperty(captureStandbyGraph.context, "state", {
                configurable: true,
                value: "closed",
            });
            captureStandbyGraph.context.dispatchEvent(new Event("statechange"));
        }"""
    )
    app.page.wait_for_function(
        """() => captureStandbyGraph !== null
            && captureStandbyGraph !== window.__failedStandbyGraph""",
        timeout=8_000,
    )
    app.page.evaluate("() => telemetry.flush()")

    graph_events = [
        event
        for event in app.telemetry_events
        if event.get("name") == "audio_capture_graph"
    ]
    assert [event.get("outcome") for event in graph_events] == ["failed", "recovered"]
