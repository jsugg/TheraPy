"""Hands-free speech on v62 goes only to the capture ledger, never to the live sender.

Field defect (2026-12-10, Android, capture-v62): the live sender carried the microphone whenever no
hands-free turn was open, so the server's live VAD heard the 1.0-1.8 s every turn spent in onset
confirmation, answered it as an unnamed turn, and then got the real turn as well. Noise the local
detectors rejected streamed to it too. Each test reads what a real receiving peer decodes."""

from __future__ import annotations

import math
import wave
from os import getenv
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page

from tests.suites.dom.harness import CAPTURE_KINDS, AppHarness
from tests.suites.dom.ramp_microphone import wire_turn_order, wire_turns
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_handsfree_silero_vad import (
    _uploads,  # pyright: ignore[reportPrivateUsage]
    with_app_headers,
)
from tests.suites.dom.test_v61_refused_hands_free_rtp import CONNECT_AUDIO_PEERS
from tests.suites.dom.v61_recorder_input import connect_from_text, setup

pytestmark = [
    pytest.mark.dom,
    pytest.mark.ac1_native_rtc,
    pytest.mark.neural_vad,
    pytest.mark.skipif(
        bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 capture ledger"
    ),
]

_SPEECH = Path(__file__).resolve().parents[2] / "data/audio/one_sentence_16k.wav"

#: What the receiving peer decodes. Silence decodes to exact zeros; the speech clip is about
#: -18 dBFS RMS, so anything above -70 dBFS in a 20 ms window is microphone audio.
_LEAK_DB = -70.0

_OBSERVE = """async () => {
    const watch = window.__rtp = {phase: 'idle', attaches: [], held: [], peaks: {}, windows: {},
        disabled: []};
    const sender = audioPeers.sender;
    const replace = sender.replaceTrack.bind(sender);
    sender.replaceTrack = track => {
        if (track) watch.attaches.push(watch.phase);
        return replace(track);
    };
    const stream = new MediaStream([audioPeers.remote.getReceivers()[0].track]);
    const element = document.createElement('audio');
    element.srcObject = stream;
    element.muted = true;
    document.body.append(element);
    await element.play();
    const context = new AudioContext();
    const analyser = context.createAnalyser();
    analyser.fftSize = 1024;
    const mute = context.createGain();
    mute.gain.value = 0;
    context.createMediaStreamSource(stream).connect(analyser).connect(mute)
        .connect(context.destination);
    await context.resume();
    const samples = new Float32Array(analyser.fftSize);
    window.__rtpMeter = setInterval(() => {
        if (sender.track && !watch.held.includes(watch.phase)) watch.held.push(watch.phase);
        analyser.getFloatTimeDomainData(samples);
        let sum = 0;
        for (const v of samples) sum += v * v;
        const db = sum ? 10 * Math.log10(sum / samples.length) : -Infinity;
        const phase = watch.phase;
        watch.windows[phase] = (watch.windows[phase] ?? 0) + 1;
        if (!(watch.peaks[phase] >= db)) watch.peaks[phase] = db;
    }, 10);
    // The local capture owns the whole microphone between turns: its track stays on.
    window.__rtpTrackCheck = setInterval(() => {
        if (!pushToTalk && micTrack && !micTrack.enabled && micInputPolicyReady()
            && !watch.disabled.includes(watch.phase)) {
            watch.disabled.push(watch.phase);
        }
    }, 25);
    window.__effects = [];
    window.__states = [];
    const applied = window.applyGraphEffect;
    window.applyGraphEffect = (graph, effect) => {
        if (effect.type === 'detector' || effect.type === 'diagnostic') __effects.push(effect);
        return applied(graph, effect);
    };
    Turn.subscribe(() => __states.push(Turn.state));
    window.__playPcm = pcm => {
        const mic = window.__rampMic;
        return mic.context.resume().then(() => new Promise(resolve => {
            const buffer = mic.context.createBuffer(1, pcm.length, 16000);
            const data = buffer.getChannelData(0);
            for (let i = 0; i < pcm.length; i++) {
                data[i] = pcm[i] < 0 ? (pcm[i] - 0.5) / 32768 : (pcm[i] + 0.5) / 32767;
            }
            const source = mic.context.createBufferSource();
            source.buffer = buffer;
            source.connect(mic.destination);
            source.onended = () => resolve(true);
            source.start();
        }));
    };
}"""


def _speech() -> list[int]:
    with wave.open(str(_SPEECH)) as clip:
        frames = clip.readframes(clip.getnframes())
    return [
        int.from_bytes(frames[i : i + 2], "little", signed=True)
        for i in range(0, len(frames), 2)
    ]


def _open(app: AppHarness, kind: str) -> Page:
    app.page.context.route("**/*", with_app_headers([]))
    p = setup(app, kind)
    if kind == "worklet":
        simulate_default_audio_rate(app, 16_000)
    p.reload()
    p.evaluate(CONNECT_AUDIO_PEERS)
    p.evaluate(_OBSERVE)
    connect_from_text(app, kind)
    assert p.evaluate("() => Boolean(captureGraph?.ledger)")
    return p


def _phase(p: Page, phase: str) -> None:
    p.evaluate("(phase) => { __rtp.phase = phase; }", phase)


def _hands_free(p: Page) -> None:
    _phase(p, "hands-free-on")
    p.locator("#hands-free").click()
    p.wait_for_function("() => !pushToTalk && micInputPolicyReady()")
    p.wait_for_function(
        "() => __effects.some(e => e.name === 'capture.vad' && e.state !== undefined)",
        timeout=30_000,
    )
    assert p.evaluate("() => audioPeers.remote.connectionState") == "connected"
    _phase(p, "idle")
    p.wait_for_timeout(500)


def _assert_nothing_reached_the_receiver(p: Page, kind: str) -> None:
    watch = cast("dict[str, object]", p.evaluate("() => __rtp"))
    print(f"receiver on {kind}: {watch}")
    peaks = cast("dict[str, float | None]", watch["peaks"])
    leaked = {
        phase: db for phase, db in peaks.items() if db is not None and db > _LEAK_DB
    }
    assert not leaked, (
        f"the live receiver decoded microphone audio on {kind}: {leaked} dBFS"
    )
    assert watch["attaches"] == [], (
        f"the microphone was put on the live sender: {watch['attaches']}"
    )
    assert watch["held"] == [], (
        f"the live sender held the microphone during {watch['held']}"
    )
    assert watch["disabled"] == [], (
        f"the microphone track went off while hands-free listened: {watch['disabled']}"
    )


def _said(speech: list[int]) -> list[int]:
    first = next(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    last = max(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    return speech[first : last + 1]


def _speak_once(app: AppHarness, kind: str, initial: int) -> None:
    """The clip opens one hands-free turn and reaches the durable path whole."""
    p = app.page
    uploaded = _uploads(app)
    speech = _speech()
    _phase(p, "speech")
    p.evaluate("pcm => __playPcm(pcm)", speech)
    p.wait_for_function("() => Turn.state === 'capturing'", timeout=8000)
    _phase(p, "capture")
    p.wait_for_function("() => Turn.state !== 'capturing'", timeout=10_000)
    _phase(p, "after")
    said = _said(speech)
    turns: dict[str, list[int]] = {}
    for _ in range(40):
        turns = wire_turns(app) | uploaded
        if len(wire_turn_order(app)) > initial and any(
            len(turns.get(turn, [])) >= len(said)
            for turn in wire_turn_order(app)[initial:]
        ):
            break
        p.wait_for_timeout(250)
    p.wait_for_timeout(1000)
    order = wire_turn_order(app)
    assert len(order) == initial + 1, f"{len(order) - initial} turns for one utterance"
    pcm = (wire_turns(app) | uploaded)[order[-1]]
    at = next(
        (i for i in range(len(pcm) - len(said) + 1) if pcm[i : i + len(said)] == said),
        None,
    )
    if kind == "mstp":
        assert at is not None, (
            "the durable turn lost part of the speech, or its samples changed"
        )
    else:
        # The render producer reads the microphone through a second context; the clip arrives
        # resampled there, so its samples are checked by level and span, not identity.
        level = math.sqrt(sum(v * v for v in pcm) / max(1, len(pcm))) / 32768
        assert len(pcm) >= len(said), (
            f"the durable turn is {len(pcm)} samples for {len(said)}"
        )
        assert level > 0.05, f"the durable turn is near silent ({level:.4f} RMS)"


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_hands_free_speech_reaches_only_the_durable_turn(
    app: AppHarness, kind: str
) -> None:
    p = _open(app, kind)
    initial = len(wire_turn_order(app))
    _hands_free(p)
    _speak_once(app, kind, initial)
    p.evaluate("() => { clearInterval(__rtpMeter); clearInterval(__rtpTrackCheck); }")
    _assert_nothing_reached_the_receiver(p, kind)
    onsets = p.evaluate("() => __effects.filter(e => e.edge === 'onset').length")
    assert onsets == 1


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_rejected_sound_never_reaches_the_live_receiver(
    app: AppHarness, kind: str
) -> None:
    p = _open(app, kind)
    initial = len(wire_turn_order(app))
    _hands_free(p)
    hum = [round(8192 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(24000)]
    clap = [round(20000 * math.sin(i * 2.7) * math.exp(-i / 300)) for i in range(1600)]
    _phase(p, "hum")
    p.evaluate("pcm => __playPcm(pcm)", hum)
    p.wait_for_timeout(300)
    _phase(p, "clap")
    p.evaluate("pcm => __playPcm(pcm)", clap)
    p.wait_for_timeout(500)
    _phase(p, "reply")
    p.evaluate("() => { Turn.send(); Turn.report(Turn.STATES.ANSWERING); }")
    p.wait_for_function("() => replyPlaying === true")
    quiet = [round(v / 4) for v in hum]
    p.evaluate("pcm => __playPcm(pcm)", quiet)
    p.wait_for_timeout(1800)
    p.evaluate("() => Turn.complete()")
    _phase(p, "after")
    p.wait_for_timeout(500)
    p.evaluate("() => { clearInterval(__rtpMeter); clearInterval(__rtpTrackCheck); }")
    _assert_nothing_reached_the_receiver(p, kind)
    assert (
        p.evaluate(
            "() => __effects.filter(e => e.type === 'detector' && e.edge === 'onset')"
        )
        == []
    )
    assert "capturing" not in p.evaluate("() => __states")
    assert len(wire_turn_order(app)) == initial


@pytest.mark.mstp
def test_the_producer_fallback_keeps_hands_free_off_the_live_sender(
    app: AppHarness,
) -> None:
    p = _open(app, "mstp")
    initial = len(wire_turn_order(app))
    _hands_free(p)
    _phase(p, "fallback")
    p.evaluate("() => handleCaptureGraphFailure(captureGraph, 'processor_error')")
    p.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureSource !== null && micInputPolicyReady()",
        timeout=8000,
    )
    p.wait_for_function(
        "() => __effects.filter(e => e.name === 'capture.vad' && e.state !== undefined).length >= 2",
        timeout=30_000,
    )
    _phase(p, "idle")
    p.wait_for_timeout(500)
    _speak_once(app, "worklet", initial)
    p.evaluate("() => { clearInterval(__rtpMeter); clearInterval(__rtpTrackCheck); }")
    _assert_nothing_reached_the_receiver(p, "mstp -> worklet")


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_hands_free_turned_on_before_the_microphone_never_goes_live(
    app: AppHarness, kind: str
) -> None:
    app.page.context.route("**/*", with_app_headers([]))
    p = setup(app, kind)
    if kind == "worklet":
        simulate_default_audio_rate(app, 16_000)
    p.reload()
    p.evaluate(CONNECT_AUDIO_PEERS)
    p.evaluate(_OBSERVE)
    p.locator("#text-toggle").click()
    p.locator("#text").fill("Hello")
    p.locator("#text").press("Enter")
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    assert p.evaluate("() => micTrack") is None
    initial = len(wire_turn_order(app))
    _hands_free(p)
    p.wait_for_function(
        "(kind) => captureGraph?.kind === kind && captureSource !== null",
        arg=kind,
        timeout=8000,
    )
    _speak_once(app, kind, initial)
    p.evaluate("() => { clearInterval(__rtpMeter); clearInterval(__rtpTrackCheck); }")
    _assert_nothing_reached_the_receiver(p, kind)


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_a_peer_reconnect_keeps_hands_free_off_the_live_sender(
    app: AppHarness, kind: str
) -> None:
    p = _open(app, kind)
    _hands_free(p)
    _phase(p, "reconnect")
    before = p.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    p.evaluate("() => { startConversation().catch(observeConnectionRejection); }")
    p.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=8000
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    p.wait_for_function(
        "(kind) => captureGraph?.kind === kind && captureSource !== null && micInputPolicyReady()",
        arg=kind,
        timeout=8000,
    )
    _phase(p, "idle")
    p.wait_for_timeout(500)
    _speak_once(app, kind, len(wire_turn_order(app)))
    p.evaluate("() => { clearInterval(__rtpMeter); clearInterval(__rtpTrackCheck); }")
    _assert_nothing_reached_the_receiver(p, kind)


@pytest.mark.mstp
def test_a_slow_rebuild_keeps_hands_free_off_the_live_sender(app: AppHarness) -> None:
    """A phone builds the replacement graph slowly, and a peer answer reconciles the sender both
    in the task after the failure and while the graph is still being built."""
    p = _open(app, "mstp")
    initial = len(wire_turn_order(app))
    _hands_free(p)
    _phase(p, "fallback")
    p.evaluate("""() => {
        const build = createCaptureGraph;
        createCaptureGraph = async generation => {
            await new Promise(resolve => setTimeout(resolve, 1500));
            return build(generation);
        };
        handleCaptureGraphFailure(captureGraph, 'processor_error');
        return new Promise(resolve => queueMicrotask(() => {
            void reconcileMicInputPolicy();
            resolve();
        }));
    }""")
    p.wait_for_function("() => captureGraphPromise !== null && captureGraph === null")
    _phase(p, "rebuilding")
    before = p.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    p.evaluate("() => { startConversation().catch(observeConnectionRejection); }")
    p.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=8000
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    assert p.evaluate("() => captureGraph === null"), (
        "the rebuild finished before the reconnect"
    )
    p.evaluate(
        "() => __playPcm(Array.from({length: 8000}, (_, i) => Math.round(8000 * Math.sin(i / 3))))"
    )
    p.wait_for_timeout(300)
    p.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureSource !== null && micInputPolicyReady()",
        timeout=8000,
    )
    p.wait_for_function(
        "() => __effects.filter(e => e.name === 'capture.vad' && e.state !== undefined).length >= 2",
        timeout=30_000,
    )
    _phase(p, "idle")
    p.wait_for_timeout(500)
    _speak_once(app, "worklet", initial)
    p.evaluate("() => { clearInterval(__rtpMeter); clearInterval(__rtpTrackCheck); }")
    _assert_nothing_reached_the_receiver(p, "slow mstp -> worklet")


@pytest.mark.mstp
def test_hands_free_goes_live_only_while_no_graph_can_be_built(app: AppHarness) -> None:
    """The fallback path: with no capture graph to record it, hands-free speech is heard on the
    live sender; once a graph is built again, it leaves the sender."""
    p = _open(app, "mstp")
    initial = len(wire_turn_order(app))
    _hands_free(p)
    _phase(p, "unavailable")
    p.evaluate("""() => {
        closeCaptureGraph(captureStandbyGraph);
        captureStandbyGraph = null;
        window.__build = createCaptureGraph;
        createCaptureGraph = async () => { throw new Error('no audio graph today'); };
        handleCaptureGraphFailure(captureGraph, 'processor_error');
    }""")
    p.wait_for_function(
        """() => captureGraph === null && captureGraphPromise === null
            && audioPeers.sender.track === micTrack && micTrack.enabled""",
        timeout=8000,
    )
    p.evaluate("pcm => __playPcm(pcm)", _speech()[:16000])
    p.wait_for_timeout(1200)
    live = cast("float", p.evaluate("() => __rtp.peaks.unavailable"))
    assert live > -40, f"the live fallback carried no speech ({live} dBFS)"

    _phase(p, "rebuilt")
    p.evaluate("() => { createCaptureGraph = __build; prepareStandbyWhenQuiet(); }")
    p.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureSource !== null && micInputPolicyReady()",
        timeout=8000,
    )
    assert p.evaluate("() => audioPeers.sender.track") is None, (
        "the rebuilt graph left the live sender on"
    )
    p.wait_for_function(
        "() => __effects.filter(e => e.name === 'capture.vad' && e.state !== undefined).length >= 2",
        timeout=30_000,
    )
    p.evaluate("""() => {
        for (const key of ['attaches', 'held']) {
            __rtp[key] = __rtp[key].filter(phase => !['unavailable', 'rebuilt'].includes(phase));
        }
        delete __rtp.peaks.unavailable;
        delete __rtp.peaks.rebuilt;
    }""")
    _phase(p, "idle")
    p.wait_for_timeout(500)
    _speak_once(app, "worklet", initial)
    p.evaluate("() => { clearInterval(__rtpMeter); clearInterval(__rtpTrackCheck); }")
    _assert_nothing_reached_the_receiver(p, "rebuilt worklet")
