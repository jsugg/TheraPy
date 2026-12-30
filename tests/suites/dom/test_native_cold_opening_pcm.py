"""A native cold hold retains speech buffered before its first PCM notification."""

import struct
from os import getenv
from pathlib import Path

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    play,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_typed_chat_without_microphone import (
    _open_chat,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = [
    pytest.mark.dom,
    pytest.mark.mstp,
    pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 native cold opening"),
]


_HOLD_FIRST_PCM = """(() => {
    let released = false;
    const pending = [];
    window.__releaseColdPcm = () => {
        released = true;
        for (const deliver of pending.splice(0)) deliver();
    };
    window.Worker = new Proxy(window.Worker, {
        construct(target, args) {
            const worker = Reflect.construct(target, args, target);
            if (!String(args[0]).includes('mic-capture-worker.js')) return worker;
            const add = worker.addEventListener.bind(worker);
            worker.addEventListener = (type, listener, options) => add(type, type === 'message'
                ? event => {
                    if (event.data?.effect?.type === 'native-first-pcm' && !released) {
                        window.__coldPcmHeld = true;
                        pending.push(() => listener.call(worker, event));
                    } else listener.call(worker, event);
                } : listener, options);
            return worker;
        },
    });
})()"""


def test_the_first_hold_keeps_speech_buffered_before_the_live_notification(app: AppHarness) -> None:
    app.page.add_init_script(_HOLD_FIRST_PCM)
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    _open_chat(app)
    page = app.page
    page.wait_for_function("() => captureGraph?.ledger?.renderNode && captureGraph.kind === 'mstp'")
    page.evaluate(RAMP_MICROPHONE)
    page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)
    page.evaluate("""() => {
        const worker = captureGraph.worker;
        worker.addEventListener('message', event => {
            const effect = event.data?.effect;
            if (effect?.type === 'level') {
                window.__coldRampHadSignal ||= effect.level > 0;
                window.__coldRampLevel = effect.level;
            }
        });
    }""")
    page.locator("#mic").hover()
    page.mouse.down()
    try:
        page.wait_for_function("() => window.__coldPcmHeld === true")
        play(app, 3_200, 0)
        page.wait_for_function("() => window.__coldRampHadSignal && window.__coldRampLevel === 0")
        expect(page.get_by_text("Starting microphone…", exact=True)).to_be_visible()
        expect(page.locator("#recording-cue")).to_be_hidden()
        assert page.evaluate("() => nativeRows.size") == 0
        page.evaluate("() => __releaseColdPcm()")
        page.wait_for_function("() => Turn.state === Turn.STATES.CAPTURING")
        page.evaluate("() => { window.__coldRampHadSignal = false; }")
        play(app, 3_200, 3_200)
        page.wait_for_function("() => window.__coldRampHadSignal && window.__coldRampLevel === 0")
    finally:
        page.mouse.up()
    page.wait_for_function("""() => (window.__rtc.channel()?.sent || [])
        .map(message => JSON.parse(message)).some(message => message.type === 'audio_turn' && message.phase === 'end')""",
        timeout=8_000)
    turns = wire_turns(app)
    assert len(turns) == 1
    (pcm,) = turns.values()
    first = locate_with_whole_buffer_inserts(pcm, [-index for index in range(1, 3_201)])
    second = locate_with_whole_buffer_inserts(pcm, [-index for index in range(3_201, 6_401)])
    print("Buffered cold native hold", len(pcm), first, second)
    assert first["mismatch"] is None, first
    assert second["mismatch"] is None, second
    assert 0 <= first["location"] < first["location"] + 3_200 <= second["location"]
    assert all(sample == 0 for sample in pcm[first["location"] + 3_200:second["location"]])
    assert len(app.offers) == 1


def test_the_first_cold_hold_recovers_a_leading_200ms_source_gap_in_chromium(app: AppHarness) -> None:
    """When the relay drops its initial 200 ms before the first rendered block on a cold hold,
    the browser recovers the full leading 200 ms from the raw tail instead of clipping it."""
    core_path = Path(__file__).resolve().parents[3] / "src/therapy/server/static/capture-v62/capture-core.js"
    source = core_path.read_text()
    anchor = "          await writer.write(audio);"
    assert source.count(anchor) == 1
    # Drop the first 200 ms (3200 samples = 20 relay blocks) at writer.write without touching
    # tail.chunks, replicating a real Chromium relay startup drop (sourceGap=3200 on block 0).
    patched = source.replace(
        anchor,
        "          if (relay.written < 3200) { audio.close(); } else { await writer.write(audio); }",
    )
    app.page.context.route(
        "**/capture-v62/capture-core.js",
        lambda route: route.fulfill(status=200, content_type="text/javascript", body=patched),
    )
    uploaded: list[bytes] = []

    def accept_upload(route: Route) -> None:
        uploaded.append(route.request.post_data_buffer or b"")
        route.fulfill(status=202, content_type="application/json", body='{"status":"accepted"}')

    app.page.context.route("**/api/sessions/*/voice-turns/*", accept_upload)
    app.page.add_init_script("""(() => {
        window.__retainedDrafts = [];
        window.__firstRampReady = false;
        window.Worker = new Proxy(window.Worker, {
            construct(target, args) {
                const worker = Reflect.construct(target, args, target);
                if (!String(args[0]).includes('mic-capture-worker.js')) return worker;
                worker.addEventListener('message', event => {
                    const eff = event.data?.effect;
                    if (eff?.type === 'draft' || eff?.type === 'publication') {
                        window.__retainedDrafts.push({
                            type: eff.type, id: eff.id, reason: eff.reason ?? null,
                            missingPcm: eff.missingPcm ?? null,
                            coldPrefixSamples: eff.coldPrefixSamples ?? 0,
                        });
                    }
                });
                return worker;
            },
        });
    })()""")
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    _open_chat(app)
    app.receive({
        "type": "session",
        "session_id": "test-session",
        "turns": [],
        "resumed": False,
        "voice_intakes": [],
        "capabilities": ["voice_turn_upload_v1"],
    })
    page = app.page
    page.wait_for_function("() => captureGraph?.ledger?.renderNode && captureGraph.kind === 'mstp'")
    page.evaluate(RAMP_MICROPHONE)
    page.evaluate("""() => {
        // Start playing the opening ramp 30 ms after getUserMedia resolves (strictly after
        // microphoneGrantedUs and MediaStreamTrackProcessor attach, while still well inside the
        // dropped 200 ms / 3200-sample cold relay prefix).
        const origGum = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async (...args) => {
            const stream = await origGum(...args);
            setTimeout(() => {
                void window.__rampMic.play(6_400, 0).then(() => { window.__firstRampReady = true; });
            }, 30);
            return stream;
        };
    }""")
    page.locator("#mic").hover()
    page.mouse.down()
    try:
        page.wait_for_function("() => Turn.state === Turn.STATES.CAPTURING", timeout=8_000)
        page.wait_for_function("() => window.__firstRampReady === true", timeout=8_000)
        play(app, 3_200, 6_400)
        page.wait_for_timeout(200)
    finally:
        page.mouse.up()
    page.wait_for_function(
        "() => window.__retainedDrafts.length >= 1",
        timeout=10_000,
    )
    # Wait for HTTP upload of the published cold turn (with full recovered 200 ms prefix).
    deadline_ms = 8_000
    waited = 0
    while not uploaded and waited < deadline_ms:
        page.wait_for_timeout(100)
        waited += 100
    assert len(uploaded) == 1, f"expected 1 uploaded turn WAV/PCM, got {len(uploaded)}"
    raw_bytes = uploaded[0]
    pcm = list(struct.unpack(f"<{len(raw_bytes) // 2}h", raw_bytes))
    # Samples 1..6400 started 30 ms after gUM resolution (inside the 200 ms dropped relay prefix).
    opening = locate_with_whole_buffer_inserts(pcm, [-index for index in range(1, 6_401)])
    second = locate_with_whole_buffer_inserts(pcm, [-index for index in range(6_401, 9_601)])
    print("Cold native hold with 200 ms leading sourceGap", len(pcm), opening, second)
    assert opening["mismatch"] is None, opening
    assert second["mismatch"] is None, second
    assert 0 <= opening["location"] < opening["location"] + 6_400 <= second["location"]
    outcomes = page.evaluate("() => window.__retainedDrafts")
    assert outcomes
    assert outcomes[0]["type"] == "publication", outcomes
    assert outcomes[0]["coldPrefixSamples"] >= 2_400, outcomes


def test_repeated_websocket_send_exceptions_bound_reconnect_and_fall_back_in_chromium(app: AppHarness) -> None:
    """When WebSocket.send throws synchronously on turn_begin/turn_resume after hello,
    the browser excludes the failing turn and backs off instead of storming reconnects,
    and still delivers the held recording via the fallback path."""
    app.page.add_init_script("""(() => {
        const stats = window.__wsStormStats = {sockets: 0, hellos: 0, turnBegins: 0};
        window.WebSocket = class FakeFailingStreamSocket extends EventTarget {
            static CONNECTING = 0;
            static OPEN = 1;
            static CLOSING = 2;
            static CLOSED = 3;
            constructor(url) {
                super();
                this.url = url;
                this.readyState = 0;
                this.bufferedAmount = 0;
                stats.sockets += 1;
                setTimeout(() => {
                    if (this.readyState !== 0) return;
                    this.readyState = 1;
                    this.onopen?.();
                }, 5);
            }
            send(data) {
                if (typeof data !== 'string') return;
                const msg = JSON.parse(data);
                if (msg.type === 'hello') {
                    stats.hellos += 1;
                    setTimeout(() => {
                        if (this.readyState !== 1) return;
                        this.onmessage?.({data: JSON.stringify({
                            type: 'hello', version: 1,
                            capabilities: ['voice_stream_v2', 'voice_stream_v2_meta'],
                        })});
                    }, 5);
                    return;
                }
                if (msg.type === 'turn_begin' || msg.type === 'turn_resume') {
                    stats.turnBegins += 1;
                    throw new Error('injected synchronous send failure');
                }
            }
            close(code = 1000) {
                if (this.readyState === 3) return;
                this.readyState = 3;
                this.onclose?.({code});
            }
        };
    })()""")
    # Negotiate voice_stream_v2 on a stored canonical session (wire validation requires 32 hex chars).
    canonical_session = "a" * 32
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": canonical_session}
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    _open_chat(app)
    app.receive({
        "type": "session",
        "session_id": canonical_session,
        "turns": [],
        "resumed": True,
        "voice_intakes": [],
        "capabilities": ["voice_stream_v2", "voice_stream_v2_meta"],
    })
    page = app.page
    page.wait_for_function("() => window.__wsStormStats.hellos >= 1", timeout=5_000)
    page.wait_for_function("() => captureGraph?.ledger?.renderNode && captureGraph.kind === 'mstp'")
    page.evaluate(RAMP_MICROPHONE)
    page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)
    page.locator("#mic").hover()
    page.mouse.down()
    try:
        page.wait_for_function("() => Turn.state === Turn.STATES.CAPTURING", timeout=8_000)
        play(app, 4_800, 0)
        # Hold for 1.5 s: on unfixed code this loops every ~110 ms (>10 turn_begins).
        page.wait_for_timeout(1_500)
    finally:
        page.mouse.up()
    page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map(message => JSON.parse(message))
            .some(message => message.type === 'audio_turn' && message.phase === 'end')""",
        timeout=10_000,
    )
    stats = page.evaluate("() => window.__wsStormStats")
    print("WS send exception stats", stats)
    assert stats["turnBegins"] == 1, f"expected single attempt before exclusion, got {stats}"
    assert stats["sockets"] <= 2, f"expected bounded reconnects (<=2), got {stats}"
    turns = wire_turns(app)
    assert len(turns) == 1
    (pcm,) = turns.values()
    located = locate_with_whole_buffer_inserts(pcm, [-index for index in range(1, 4_801)])
    assert located["mismatch"] is None, located
