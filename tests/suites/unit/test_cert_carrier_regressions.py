"""Counterexamples from the carrier review, without browsers or external services."""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.scripts import apply_mutation
from tests.suites.e2e import (
    test_a_new_conversation_is_warm_before_the_first_press as ac1,
)
from tests.suites.e2e import (
    test_a_pending_voice_turn_does_not_survive_a_reload as ac5,
)
from tests.utils.android_notification_evidence import (
    active_answer_posts,
    answer_delivery_ms,
    delivery_in_window,
    new_answer_post,
)
from tests.utils.evidence_clock import ClockOffset
from tests.utils.server_events import JsonRecord, ServerEventCursor
from tests.utils.worker_transport_evidence import worker_transport_teardowns
from therapy.integrations.pipecat import runtime
from therapy.observability.logging import BroadJsonFormatter


class _Emitter:
    def __init__(self) -> None:
        self.handlers: dict[str, Callable[..., None]] = {}

    def on(self, event: str, callback: Callable[..., None]) -> None:
        self.handlers[event] = callback


class _Peer(_Emitter):
    connectionState = "new"

    def __init__(self) -> None:
        super().__init__()
        self.sctp = _Sctp()


class _Sctp:
    class State(Enum):
        ESTABLISHED = 4

    state = "connecting"

    def _set_state(self, state: State) -> None:
        if state == self.State.ESTABLISHED:
            self.state = "connected"

    def establish(self) -> None:
        self._set_state(self.State.ESTABLISHED)


def _emit_first_send(
    caplog: pytest.LogCaptureFixture, pc_id: str
) -> tuple[list[logging.LogRecord], list[str]]:
    peer = _Peer()
    stamp = 10.0
    writes: list[str] = []
    channel = SimpleNamespace(
        label="chat", readyState="open", on=peer.on, send=writes.append
    )
    with caplog.at_level(logging.INFO, logger="therapy.broad"):
        runtime._arm_control_plane(  # pyright: ignore[reportPrivateUsage]
            peer, pc_id=pc_id, new_session=True, clock=lambda: stamp
        )
        peer.connectionState = "connected"
        peer.handlers["connectionstatechange"]()
        stamp = 10.550
        peer.sctp.establish()
        stamp = 10.555
        peer.handlers["datachannel"](channel)
    return [
        record
        for record in caplog.records
        if getattr(record, "operation", None) == "first_data_channel_send"
    ], writes


def test_server_first_send_budget_starts_at_sctp_completion(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first_send, writes = _emit_first_send(caplog, "peer")
    timings: dict[str, object] = {}
    for record in first_send:
        name: object = getattr(record, "event_name", None)
        if isinstance(name, str):
            timings[name] = getattr(record, "duration_ms", None)
    assert writes == ['{"type":"control_ready"}']
    for name, expected in (
        ("voice.control_plane", 555.0),
        ("voice.sctp_first_send", 5.0),
    ):
        duration = timings[name]
        assert isinstance(duration, float)
        assert math.isclose(duration, expected)


def _node(instrument: str, probe: str, *arguments: str) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    return subprocess.run(
        [node, "-e", probe, instrument, *arguments],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout


def test_warming_offer_retry_joins_the_applied_answer_to_the_original_request() -> None:
    _node(ac1._INSTRUMENT, _RETRIED_OFFER)  # pyright: ignore[reportPrivateUsage]


_RETRIED_OFFER = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
let tick = 1, request = 0;
const replies = [
  {ok: false, headers: {get: () => null}, json: async () => ({detail: 'warming'})},
  {ok: true, headers: {get: () => 'trace-2'}, json: async () => ({pc_id: 'peer-2'})},
];
class Peer {
  addEventListener() {}
  async setRemoteDescription() {}
}
const window = {RTCPeerConnection: Peer, fetch: async () => replies[request++]};
vm.runInNewContext(process.argv[1], {
  window, navigator: {}, document: {addEventListener() {}}, setTimeout() {}, performance: {now: () => tick},
});
(async () => {
  window.__legStart();
  const peer = new window.RTCPeerConnection();
  tick = 10;
  await (await window.fetch('/api/offer')).json();
  tick = 20;
  const answer = await (await window.fetch('/api/offer')).json();
  tick = 30;
  await peer.setRemoteDescription(answer);
  assert.equal(window.__seg.offer_post, 10);
  assert.equal(window.__seg.offer.pcId, 'peer-2');
  assert.equal(window.__seg.offer.trace, 'trace-2');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""


def test_stranded_settlement_requires_the_targets_retry_button_within_budget() -> None:
    _node(ac5._RELOAD_RENDER_CLOCK, _STRANDED)  # pyright: ignore[reportPrivateUsage]


_STRANDED = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const window = {};
let stamp = 0, rows = [], read;
const sessionStorage = {getItem: () => JSON.stringify({turnId: 'target', deadline: 35000})};
const document = {querySelectorAll: () => rows};
class MutationObserver {
  constructor(callback) { read = callback; }
  observe() {}
}
vm.runInNewContext(process.argv[1], {
  window, document, MutationObserver, sessionStorage, Node: {TEXT_NODE: 3}, setTimeout() {},
  performance: {timeOrigin: 0, now: () => stamp},
});
const row = (retry) => ({
  dataset: {voiceUndelivered: 'true'},
  textContent: 'This message did not reach the server',
  childNodes: [{nodeType: 3, textContent: 'This message did not reach the server'}],
  querySelector: () => retry && {dataset: {voiceUndeliveredRetry: retry}},
});
stamp = 29000;
rows = [row(null)];
read();
assert.equal(window.__ac5Reading.unheard, 0);
stamp = 29500;
rows = [
  row('different'),
  {dataset: {voiceUnheard: 'true'}, textContent: 'Unheard'},
  {dataset: {voiceUnheard: 'false'}, textContent: ''},
];
read();
assert.equal(window.__ac5Reading.unheard, 1);
assert.equal(window.__ac5Reading.delivered, 0);
stamp = 31000;
rows = [row('target')];
read();
assert.equal(window.__ac5SettledAt, 31000);
"""


def test_ac5_settlement_timeout_fails_for_the_placeholder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    page = Mock(spec=Page)
    for helper in (
        "watch_the_wire",
        "start_new_conversation",
        "say_the_sentence",
        "expect",
    ):
        monkeypatch.setattr(ac5, helper, Mock())
    page.evaluate.side_effect = [
        None,  # install the transport fault
        1000,  # first pending render
        "target",
        {
            "before": "connected",
            "after": "closed",
            "turnId": "target",
            "phase": "end",
            "seq": 2,
            "pcmBytes": 1024,
        },
        1050,  # persist the turn
        "session",
        1100,  # wait for failed reconnect
        1200,  # reload
        1400,  # microphone readiness
        None,  # no recorded settlement
        1679,  # final wait starts 679 ms into the absolute window
        {
            "pending": 1,
            "stranded": 0,
            "strandedText": [],
            "strandedRetries": 0,
            "delivered": 0,
            "deliveredText": [],
            "unheard": 0,
        },
    ]

    def fail_reconnect(*_args: object, **_kwargs: object) -> None:
        page.on.call_args.args[1](SimpleNamespace(url="http://localhost/api/offer"))

    page.wait_for_event.side_effect = fail_reconnect
    page.wait_for_function.side_effect = [
        None,
        None,
        None,
        PlaywrightTimeoutError("Page.wait_for_function: Timeout 284321ms exceeded."),
    ]

    with pytest.raises(AssertionError, match="a placeholder outlived the budget") as failure:
        ac5.test_a_pending_voice_turn_resolves_within_budget_after_a_reload(
            cast("Page", page), "http://localhost", strand_transport=True
        )

    assert page.wait_for_function.call_args.kwargs == {"arg": 286_000, "timeout": 284_321}
    evidence = capsys.readouterr().out
    assert '"settled_after_pending_ms": null' in evidence
    node = apply_mutation.BY_KEY["AC-5"].carrier
    summary = f"FAILED {node}"
    reason = f" - AssertionError: {failure.value}"
    for case, output, expected in (
        ("complete", evidence + summary + reason, 0),
        ("missing-unheard", evidence.replace(', "unheard": 0', "") + summary + reason, 5),
        ("swallowed-assertion", evidence + summary, 5),
    ):
        log = tmp_path / f"{case}.log"
        log.write_text(output + "\n")
        assert apply_mutation.main(["red-check", "AC-5", str(log)]) == expected, case


def _answer_dump() -> str:
    def row(origin: str, post_ms: int) -> str:
        tag = f"p#{origin}/#1therapy-answer-available"
        return (
            f"    NotificationRecord(0x1: pkg=com.android.chrome tag={tag} key=0|chrome|1|{tag}|2: Notification)\n"
            f"      android.text=String (Your answer is ready.)\n      mUpdateTimeMs={post_ms}\n"
        )

    return (
        "  Notification List:\n"
        + row("http://localhost:9221", 29_500)
        + row("http://localhost:9222", 31_200)
    )


def test_t2_selects_the_expected_origin_before_applying_the_post_deadline() -> None:
    posts = active_answer_posts(_answer_dump(), "Your answer is ready.")
    post = new_answer_post(posts, set(), "http://localhost:9222")
    assert post is not None
    assert post.posted_ms == 31_200
    assert "localhost:9222" in post.key
    start = ClockOffset(0, 0)
    assert answer_delivery_ms(post.posted_ms, 0, device=start, server=start) == (
        31_200,
        31_201,
    )


def test_t2_server_vm_offset_cannot_make_a_late_post_look_in_budget() -> None:
    server = ClockOffset(-5_000_000_000, -5_000_000_000)
    device = ClockOffset(0, 0)
    assert answer_delivery_ms(34_000, 5_000_000_000, device=device, server=server) == (
        34_000,
        34_001,
    )


def test_ac17_keeps_only_worker_teardowns_inside_the_browser_window() -> None:
    prior: JsonRecord = {"outcome": "closed", "monotonic_ns": 899}
    during: JsonRecord = {"outcome": "closed", "monotonic_ns": 1500}
    replaced: JsonRecord = {
        "operation": "binding_changed",
        "outcome": "replaced",
        "monotonic_ns": 1600,
    }
    overlaps_end: JsonRecord = {"outcome": "closed", "monotonic_ns": 2000}
    after: JsonRecord = {"outcome": "closed", "monotonic_ns": 2101}

    # Server monotonic time runs 50 ns ahead of the host.
    inside, ambiguous = worker_transport_teardowns(
        [prior, during, replaced, overlaps_end, after],
        ClockOffset(-50, -45),
        (900, 1000),
        (1950, 2050),
    )
    assert inside == [during, replaced]
    assert ambiguous == [overlaps_end]


def test_ac1_cannot_use_another_peers_transport_marks() -> None:
    _node(ac1._INSTRUMENT, _TWO_PEERS)  # pyright: ignore[reportPrivateUsage]


_TWO_PEERS = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
let tick = 0, request = 0;
class Emitter {
  handlers = {};
  addEventListener(event, handler) { this.handlers[event] = handler; }
  fire(event) { this.handlers[event]?.(); }
}
class Peer extends Emitter {
  async setRemoteDescription() {}
  createDataChannel() { return new Emitter(); }
  ice() { this.iceConnectionState = 'connected'; this.fire('iceconnectionstatechange'); }
}
const window = {RTCPeerConnection: Peer, fetch: async () => {
  const id = ++request;
  return {ok: true, headers: {get: () => 'trace-' + id}, json: async () => ({pc_id: 'peer-' + id})};
}};
vm.runInNewContext(process.argv[1], {
  window, navigator: {}, document: {addEventListener() {}}, setTimeout() {},
  performance: {now: () => tick},
});
(async () => {
  window.__legStart();
  const peer1 = new window.RTCPeerConnection();
  const channel1 = peer1.createDataChannel('chat');
  const peer2 = new window.RTCPeerConnection();
  const channel2 = peer2.createDataChannel('chat');
  tick = 5;
  const answer1 = await (await window.fetch('/api/offer')).json();
  tick = 10;
  await peer1.setRemoteDescription(answer1);
  tick = 11;
  const answer2 = await (await window.fetch('/api/offer')).json();
  tick = 15;
  await peer2.setRemoteDescription(answer2);
  tick = 430; peer1.ice();
  tick = 450; channel1.fire('open');
  tick = 600; peer2.ice();
  tick = 620; channel2.fire('open');
  const mark = window.__seg;
  assert.equal(mark.offer_post, 5);
  const timings = [mark.negotiate, mark.ice_connected, mark.dc_open];
  assert.deepEqual(timings, mark.offer.pcId === 'peer-1' ? [10, 430, 450] : [15, 600, 620]);
  assert.equal(mark.offer.ambiguous, true);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""


def test_ac5_button_labels_cannot_settle_a_turn_before_the_error_message() -> None:
    _node(ac5._RELOAD_RENDER_CLOCK, _LABELS_ONLY)  # pyright: ignore[reportPrivateUsage]


_LABELS_ONLY = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const window = {};
let stamp = 0, rows = [], read;
const sessionStorage = {getItem: () => JSON.stringify({turnId: 'target', deadline: 35000})};
const document = {querySelectorAll: () => rows};
class MutationObserver {
  constructor(callback) { read = callback; }
  observe() {}
}
vm.runInNewContext(process.argv[1], {
  window, document, MutationObserver, sessionStorage, Node: {TEXT_NODE: 3},
  performance: {timeOrigin: 0, now: () => stamp},
});
const retry = {nodeType: 1, textContent: 'Try again', dataset: {voiceUndeliveredRetry: 'target'}};
const discard = {nodeType: 1, textContent: 'Discard'};
const row = {
  dataset: {voiceUndelivered: 'true'},
  childNodes: [retry, discard],
  get textContent() { return this.childNodes.map(child => child.textContent).join(''); },
  querySelector: () => retry,
};
stamp = 29000;
rows = [row];
read();
stamp = 31000;
row.childNodes.unshift({nodeType: 3, textContent: 'The server did not receive this turn'});
read();
assert.equal(window.__ac5SettledAt, 31000);
assert.deepEqual(Array.from(window.__ac5Reading.strandedText), ['The server did not receive this turn']);
"""


def test_ac17_brackets_the_matched_sdp_application() -> None:
    from tests.suites.e2e import (
        test_the_gap_between_the_answer_and_a_connected_peer_is_accounted_for as ac17,
    )

    _node(ac17._INSTRUMENT, _DEFERRED_ANSWER)  # pyright: ignore[reportPrivateUsage]


_DEFERRED_ANSWER = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
let tick = 0, finish;
class Peer {
  addEventListener() {}
  setRemoteDescription(desc) {
    return new Promise(resolve => { finish = () => { this.remoteDescription = desc; resolve(); }; });
  }
}
const window = {RTCPeerConnection: Peer};
vm.runInNewContext(process.argv[1], {
  window, setTimeout() {}, setInterval() { return 1; }, performance: {now: () => tick},
});
(async () => {
  const peer = new window.RTCPeerConnection();
  tick = 100;
  const applying = peer.setRemoteDescription({sdp: 'expected-sdp'});
  tick = 110;
  assert.equal(peer.remoteDescription, undefined);
  assert.equal(window.__ice.some(e => e.what === 'answer_applied'), false);
  tick = 120;
  finish();
  await applying;
  assert.equal(peer.remoteDescription.sdp, 'expected-sdp');
  const begin = window.__ice.find(e => e.what === 'answer_invoked');
  const end = window.__ice.find(e => e.what === 'answer_applied');
  assert.equal(begin.at, 100);
  assert.equal(end.at, 120);
  assert.equal(begin.answerId, end.answerId);
  assert.equal(window.__answerSDPs[end.answerId], 'expected-sdp');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""


def test_t2_clock_uncertainty_is_not_a_measured_deadline_miss() -> None:
    offset = ClockOffset(-25_000_000, 25_000_000)
    elapsed = answer_delivery_ms(29_990, 0, device=ClockOffset(0, 0), server=offset)
    assert elapsed == (29_965, 30_016)
    assert delivery_in_window(elapsed, 30_000) is None


@pytest.mark.parametrize(
    ("elapsed", "verdict"),
    [
        ((0, 30_000), True),
        ((30_001, 30_051), False),
        ((-25, -1), False),
        ((-25, 0), None),
        ((-25, 26), None),
    ],
)
def test_t2_uses_both_ends_of_the_delivery_interval(
    elapsed: tuple[float, float], verdict: bool | None
) -> None:
    assert delivery_in_window(elapsed, 30_000) is verdict


def test_ac17_worker_close_during_answer_application_is_unresolved() -> None:
    pre_answer: JsonRecord = {"outcome": "closed", "monotonic_ns": 99}
    during_application: JsonRecord = {"outcome": "closed", "monotonic_ns": 110}
    connected_window: JsonRecord = {"outcome": "closed", "monotonic_ns": 150}
    after_connect: JsonRecord = {"outcome": "closed", "monotonic_ns": 201}
    during, ambiguous = worker_transport_teardowns(
        [pre_answer, during_application, connected_window, after_connect],
        ClockOffset(0, 0),
        (100, 120),
        (200, 200),
    )
    assert during == [connected_window]
    assert ambiguous == [during_application]


class _BrowserSegmentPage:
    def __init__(self, segment: dict[str, object]) -> None:
        self.segment = segment

    def evaluate(self, script: str, _argument: object = None) -> object:
        if "const { offer, ...marks }" in script:
            return {
                name: mark for name, mark in self.segment.items() if name != "offer"
            }
        if "window.__seg.offer" in script:
            return self.segment["offer"]
        if "window.__segs[0]" in script:
            return {}
        if "getEntriesByType" in script:
            return None
        if "performance.timeOrigin" in script:
            return 0
        return []


@pytest.mark.parametrize(
    "retry", [False, True], ids=["written-5ms", "retry-peer-setup"]
)
def test_ac1_real_worker_event_and_browser_marks_pass_the_full_gate(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, retry: bool
) -> None:
    segment = cast(
        "dict[str, object]",
        json.loads(_node(ac1._INSTRUMENT, _GATE_BROWSER_SEGMENT, str(int(retry)))),  # pyright: ignore[reportPrivateUsage]
    )
    answer = cast("dict[str, str]", segment["offer"])
    assert answer["pcId"] == ("peer-2" if retry else "peer-1")
    assert segment["offer_post"] == 5
    assert segment["local_desc_set"] == (14 if retry else 4)

    first_send, _ = _emit_first_send(caplog, answer["pcId"])
    formatter = BroadJsonFormatter()
    server_log = tmp_path / "server.log"
    server_log.touch()
    with ServerEventCursor(server_log) as cursor:
        server_log.write_text(
            "\n".join(formatter.format(record) for record in first_send) + "\n"
        )
        ac1._gate_connect_segments(  # pyright: ignore[reportPrivateUsage]
            cast("Page", _BrowserSegmentPage(segment)), 1, None, cursor, label="first"
        )
    assert segment["selected_offer_post"] == (15 if retry else 5)


_GATE_BROWSER_SEGMENT = r"""
const vm = require('node:vm');
const retry = process.argv[2] === '1';
let tick = 1, request = 0;
class Emitter {
  handlers = {};
  addEventListener(event, handler) { this.handlers[event] = handler; }
  fire(event) { this.handlers[event]?.(); }
}
class Peer extends Emitter {
  async setRemoteDescription() {}
  async createOffer() { return {}; }
  async setLocalDescription() {}
  createDataChannel() { return new Emitter(); }
  addTransceiver() {}
  ice() { this.iceConnectionState = 'connected'; this.fire('iceconnectionstatechange'); }
}
const window = {RTCPeerConnection: Peer, fetch: async () => {
  const id = ++request;
  return {
    ok: !retry || id === 2,
    headers: {get: () => 'trace-' + id},
    json: async () => ({pc_id: 'peer-' + id}),
  };
}};
vm.runInNewContext(process.argv[1], {
  window, navigator: {}, document: {addEventListener() {}}, setTimeout() {},
  performance: {now: () => tick},
});
async function send(from, to) {
  tick = from;
  const peer = new window.RTCPeerConnection();
  const dc = peer.createDataChannel('chat');
  peer.addTransceiver('audio');
  const offer = await peer.createOffer();
  tick = to - 1;
  await peer.setLocalDescription(offer);
  tick = to;
  const response = await window.fetch('/api/offer');
  const answer = await response.json();
  if (response.ok) {
    tick = to + 1;
    await peer.setRemoteDescription(answer);
    tick = 30; peer.ice();
    tick = 40; dc.fire('open');
    tick = 45; window.__mark('capture_ready');
    tick = 50; window.__mark('listening');
  }
}
(async () => {
  window.__legStart();
  await send(2, 5);
  if (retry) await send(11, 15);
  console.log(JSON.stringify(window.__seg));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
