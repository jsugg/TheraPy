"""Offline regression tests for the sweep 1 voice carriers."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.suites.e2e import (
    test_my_answer_is_spoken_before_my_next_words_are_heard_behind_another_conversations_voice as due_time,
)
from tests.suites.e2e import (
    test_my_message_is_confirmed_while_another_is_being_understood as overlap,
)
from tests.suites.e2e import (
    test_my_recording_survives_a_worker_killed_around_its_durable_ack as recovery,
)
from tests.suites.e2e import test_press_at_t0_delivers_exact_audio as ac1
from tests.utils.capture_boundary_probe import CAPTURE_BOUNDARY_PROBE
from tests.utils.gate_void import GATE_VOID_ATTR, VoidDeclaration


def _run_node(script: str, probe: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires Node")
    result = subprocess.run(
        [node, "-e", script, probe], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_boundary_probe_counts_v62_frames_and_keeps_the_correlated_run() -> None:
    _run_node(
        r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
class Worker {
  postMessage() { this.forwarded = (this.forwarded || 0) + 1; }
  addEventListener(type, listener) { this.listener = listener; }
  emit(data) { this.listener({data}); }
}
class AudioNode {}
class MediaStreamTrack { clone() { return new MediaStreamTrack(); } }
class HTMLElement {}
let pointerUp;
const mic = {id: "mic", dispatchEvent() {}};
const document = {getElementById: () => mic, addEventListener: (_, fn) => { pointerUp = fn; }};
const window = {
  Worker, AudioWorkletNode: class {}, AudioContext: class {}, Int16Array, Uint8Array,
  btoa, addEventListener() {}, __ac1Probe: {scenario: {started: true, pointerReleased: true}},
};
vm.runInNewContext(process.argv[1], {
  window, AudioNode, MediaStreamTrack, HTMLElement, document, PointerEvent: class {},
  performance: {now: () => 0},
});
const worker = new window.Worker("/capture-v62/mic-capture-worker.js");
worker.postMessage({type: "attach", source: "mic", readable: {}});
worker.postMessage({type: "arm", id: "turn"});
for (let i = 0; i < 15445; i++) {
  worker.postMessage({type: "native-block"});
  worker.postMessage({type: "input-barrier"});
  worker.postMessage({type: "frame-mapping"});
}
worker.postMessage({type: "frame-mapping", id: "turn"});
pointerUp({target: Object.assign(new HTMLElement(), {hidden: true}), pointerId: 71});
worker.postMessage({type: "release", id: "turn"});
worker.emit({type: "effect-start", id: 1, effect: {type: "publication", id: "turn", pcm: {length: 3}}});
worker.emit({type: "pcm", id: 1, part: 0, offset: 0, pcm: new Int16Array([1, 2, 3])});
worker.emit({type: "effect-end", id: 1});
worker.emit({type: "effect", effect: {type: "sealed", id: "turn"}});
worker.postMessage({type: "detach", source: "mic"});
const snapshot = window.__ac1CaptureBoundarySnapshot();
assert.equal(snapshot.overflow.events, 0);
assert.equal(snapshot.workerInputs["native-block"], 15445);
assert.equal(snapshot.workerInputs["input-barrier"], 15445);
assert.equal(snapshot.workerInputs["frame-mapping"], 15445);
assert.equal(worker.forwarded, 15445 * 3 + 5);
assert.equal(snapshot.nodes[0].commands.filter(e => e.command === "frame-mapping").length, 1);
assert.equal(snapshot.runs.length, 1);
assert.equal(snapshot.runs[0].sourceIdsAtStart[0], "source-1");
assert.equal(snapshot.runs[0].samples, 3);
assert.equal(snapshot.runs[0].pcm, "AQACAAMA");
assert.equal(window.__ac1CaptureBoundaryComplete(), true);
""",
        CAPTURE_BOUNDARY_PROBE,
    )


def test_ac1_timeline_keeps_room_for_tagged_frame_mapping() -> None:
    _run_node(
        r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const source = process.argv[1];
const capture = {};
const probe = {capture, ledgerTimeline: [], ledgerInputs: [], scenario: {}};
const appendBounded = (records, record) => {
  assert.ok(records.length < 256, "ledger timeline overflow");
  records.push(record);
};
const start = source.indexOf("  const observeLedgerWorker =");
const end = source.indexOf("\n  };", start) + "\n  };".length;
const captureStart = source.indexOf("    capture: {");
const captureEnd = source.indexOf("\n    },", captureStart);
const worker = {postMessage() {}};
vm.runInNewContext(
  "Object.assign(probe.capture, ({" + source.slice(captureStart, captureEnd) + "}}).capture);"
  + source.slice(start, end) + "; observeLedgerWorker(worker);",
  {probe, appendBounded, performance: {now: () => 0}, worker},
);
for (let i = 0; i < 300; i++) {
  worker.postMessage({type: "native-block"});
  worker.postMessage({type: "frame-mapping"});
  worker.postMessage({type: "input-barrier"});
}
worker.postMessage({type: "frame-mapping", id: "turn"});
assert.equal(capture.pageRead["native-block"], 300);
assert.equal(capture.pageRead["frame-mapping"], 300);
assert.equal(capture.inputBarriers, 300);
assert.equal(probe.ledgerTimeline.length, 1);
assert.equal(probe.ledgerTimeline[0].id, "turn");
""",
        ac1.AC1_PROBE,
    )


def test_ac1_observes_native_producer_pcm_in_the_worker() -> None:
    _run_node(
        r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const {pathToFileURL} = require("node:url");
const source = process.argv[1];
const probe = {workletRuns: [], ledgerTimeline: [],
  capture: {workerErrors: [], ledgerHosts: [], pageRead: {"frame-ack": 0}}};
const location = {href: pathToFileURL(process.cwd() + "/").href};
class Blob {
  constructor(parts) { this.source = parts.join(""); }
}
class ModuleURL extends URL {
  static createObjectURL(blob) {
    return "data:text/javascript;base64," + Buffer.from(blob.source).toString("base64");
  }
}
class Worker extends EventTarget {
  constructor(url) { super(); this.url = url; }
}
const start = source.indexOf("  const V62_WORKER_OBSERVER =");
const end = source.indexOf("  const observeLedgerWorker =", start);
const worker = vm.runInNewContext(source.slice(start, end) + `
  observedV62Worker(Worker, ["src/therapy/server/static/capture-v62/mic-capture-worker.js"])
`, {
  Worker, Blob, URL: ModuleURL, location, probe, performance,
  appendBounded: (rows, row) => rows.push(row), noteAppPcm() {},
  observeLedgerWorker: worker => worker,
});
globalThis.self = globalThis;
Object.defineProperty(self, "onmessage", {configurable: true,
  get() { return this.handler; }, set(handler) { this.handler = handler; }});
let ended = false;
self.postMessage = (data, transfer = []) => {
  worker.dispatchEvent(new MessageEvent("message", {data: structuredClone(data, {transfer})}));
  if (data.effect?.type === "source-ended") ended = true;
};
(async () => {
  await import(worker.url);
  const input = data => self.onmessage({data});
  let stream;
  const readable = new ReadableStream({start(controller) { stream = controller; }});
  const source = 1, frameEpoch = "frame", sourceEpoch = "source", rate = 16000;
  input({type: "attach", source, readable, nativeFrames: true, sourceMarkers: true,
    timeKind: "render", frameAnchor: 0, frameEpoch, sourceEpoch, rate, atUs: 0});
  const planes = [[0.5, 0, -0.5], [1, 2, 3].map(n => n / 2 ** 24),
    [1, 0, 2].map(n => n / 2 ** 24)];
  stream.enqueue({numberOfFrames: 3, numberOfChannels: 3, sampleRate: rate,
    copyTo(target, {planeIndex}) { target.set(planes[planeIndex]); }, close() {}});
  input({type: "native-block", source, block: {epoch: frameEpoch, sourceEpoch,
    firstFrame: 0, rawFirstFrame: 0, length: 3, present: true}});
  input({type: "native-end", source, frameEpoch, sourceEpoch, processedThrough: 3});
  await new Promise(setImmediate);
  assert.equal(ended, true, "the native reader did not drain after native-end");
  assert.equal(probe.workletRuns.length, 1, "native producer run missing");
  const [run] = probe.workletRuns;
  assert.deepEqual(Array.from(run.chunks).flatMap(chunk => Array.from(chunk)), [16383, -16384]);
  assert.equal(run.pcmMessages, 1);
  assert.equal(run.done, true);
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
        ac1.AC1_PROBE,
    )


def test_return_to_a_requires_a_post_kill_page_read_for_a() -> None:
    predicate = getattr(recovery, "_RETURNED_TO_A_JS", None)
    assert isinstance(predicate, str), "the carrier has no post-kill page-read gate"
    _run_node(
        r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const history = [{session_id: "A", __observedAt: 9},
  {session_id: "A", __observedAt: 10}, {session_id: "B", __observedAt: 11}];
const returned = vm.runInNewContext(process.argv[1], {
  window: {__returnHistory: history}, performance: {timeOrigin: 1000},
});
assert.equal(returned({session: "A", killAt: 1010}), false);
history.push({session_id: "A", __observedAt: 12});
assert.equal(returned({session: "A", killAt: 1010}), true);
""",
        predicate,
    )


@pytest.mark.parametrize(
    ("receipt_session", "row_session", "turn", "observed_at", "stored", "expected"),
    [
        ("a", "a", "u", 11.0, [("hash", 160)], True),
        ("b", "a", "u", 11.0, [("hash", 160)], False),
        ("a", "b", "u", 11.0, [("hash", 160)], False),
        ("a", "a", "v", 11.0, [("hash", 160)], False),
        ("a", "a", "u", 10.0, [("hash", 160)], False),
        ("a", "a", "u", 11.0, [("other", 160)], False),
        ("a", "a", "u", 11.0, [("hash", 159)], False),
        ("a", "a", "u", 11.0, [], False),
    ],
)
def test_one_send_needs_post_kill_receipt_and_exact_stored_audio(
    receipt_session: str,
    row_session: str,
    turn: str,
    observed_at: float,
    stored: list[tuple[object, ...]],
    expected: bool,
) -> None:
    validate = getattr(recovery, "_recording_recovered", None)
    assert callable(validate), (
        "the carrier requires a receipt plus stored audio identity"
    )
    sends = [{"session_id": "a", "sha256": "hash", "samples": 160}]
    history = [
        {
            "type": "session_detail",
            "session_id": receipt_session,
            "__observedAt": observed_at,
            "voice_intakes": [{"session_id": row_session, "turn_id": turn}],
        }
    ]
    assert (
        validate(
            sends, history, stored, session="a", turn="u", after_ms=10.0, committed=True
        )
        is expected
    )


@pytest.mark.parametrize(
    ("replay_hash", "committed", "expected"),
    [
        ("hash", False, True),
        ("other", True, False),
    ],
)
def test_resends_must_preserve_recording(
    replay_hash: str, committed: bool, expected: bool
) -> None:
    validate = getattr(recovery, "_recording_recovered", None)
    assert callable(validate), "the carrier requires whole, unchanged resends"
    sends = [
        {"session_id": "a", "sha256": digest, "samples": 160}
        for digest in ("hash", replay_hash)
    ]
    history = [
        {
            "type": "offer",
            "session_id": "a",
            "__observedAt": 11.0,
            "voice_intakes": [{"session_id": "a", "turn_id": "u"}],
        }
    ]
    assert (
        validate(
            sends,
            history,
            [("hash", 160)],
            session="a",
            turn="u",
            after_ms=10.0,
            committed=committed,
        )
        is expected
    )
    assert (
        validate(
            sends[:1],
            history,
            [("hash", 160)],
            session="a",
            turn="u",
            after_ms=10.0,
            committed=False,
        )
        is False
    )


def test_due_time_reply_outside_hold_declares_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tests.utils.gate_void.VOID_RECORD_DIR", tmp_path)
    check = getattr(due_time, "_require_boundary_preconditions", None)
    assert callable(check), (
        "the boundary must declare VOID when the hold misses the reply"
    )
    started = datetime(2026, 12, 3, tzinfo=UTC)
    ended = started + timedelta(seconds=20)

    def request(second: float) -> dict[str, object]:
        return {
            "timestamp": (started + timedelta(seconds=second)).isoformat(),
            "duration_ms": 0,
            "queue_ms": 0,
        }

    check(started, ended, request(5), request(15))
    with pytest.raises(pytest.fail.Exception) as failure:
        check(started, ended, request(21), request(22))
    declaration = getattr(failure.value, GATE_VOID_ATTR, None)
    assert isinstance(declaration, VoidDeclaration)
    assert declaration.kind == "precondition"
    assert "did not reach the slot" in declaration.reason


def test_decode_overlap_guard_preserves_one_second_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tests.utils.gate_void.VOID_RECORD_DIR", tmp_path)
    check = getattr(overlap, "_require_decode_overlap", None)
    assert callable(check), (
        "the decode overlap must be guarded before judging confirmation"
    )
    assert check(10.0, 14.0, 13.0, 0.0) == 1000.0
    with pytest.raises(pytest.fail.Exception) as failure:
        check(10.0, 14.0, 13.25, 0.0)
    declaration = getattr(failure.value, GATE_VOID_ATTR, None)
    assert isinstance(declaration, VoidDeclaration)
    assert declaration.kind == "precondition"
    assert declaration.evidence["overlap_before_heard_out_ms"] == 750.0


def test_fast_decoder_needs_more_fixture_plays() -> None:
    size = getattr(overlap, "_fixture_plays_for_decode", None)
    assert callable(size), "message 1 should use the calibrated decode speed"
    assert size(1.2, 3.4) == 8
    # Test host: 27.7 s of audio decoded in 3.47 s.
    assert size(3.47 / 27.728 * 3.4, 3.4) == 21
    assert size(0.01, 3.4) == 32


def test_decode_rate_reads_the_fastest_logged_decode(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "\n".join(
            json.dumps(record)
            for record in (
                {
                    "event.name": "voice.recording_heard_out",
                    "outcome": "success",
                    "count": 32_000,
                    "duration_ms": 1_000,
                },
                {
                    "event.name": "voice.recording_heard_out",
                    "outcome": "success",
                    "count": 160_000,
                    "duration_ms": 2_500,
                },
                {
                    "event.name": "voice.recording_heard_out",
                    "outcome": "empty",
                    "count": 160_000,
                    "duration_ms": 100,
                },
            )
        )
        + "\n"
    )
    assert overlap._fastest_decode_s_per_audio_s(log) == 0.25  # pyright: ignore[reportPrivateUsage]
    empty = tmp_path / "empty.log"
    empty.write_text("")
    assert overlap._fastest_decode_s_per_audio_s(empty) is None  # pyright: ignore[reportPrivateUsage]
