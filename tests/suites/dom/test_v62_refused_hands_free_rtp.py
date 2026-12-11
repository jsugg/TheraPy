"""Capacity refusal keeps the whole utterance off the receiver on both v62 producers. The slots are
held by released turns the server cannot take yet; one it then accepts frees a slot."""

import math
from typing import cast

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.capture_input_observer import observe_capture_input
from tests.suites.dom.device_repress_input import observe_device_source
from tests.suites.dom.harness import CAPTURE_KINDS, AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    decode_speech_band,
    play,
    speak_in_band,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.render_relay import render_sources
from tests.suites.dom.scheduled_render_ramp import (
    assert_scheduled_render_pcm,
    input_audibility,
    simulate_default_audio_rate,
)
from tests.suites.dom.test_v61_refused_hands_free_rtp import CONNECT_AUDIO_PEERS
from tests.suites.dom.v61_recorder_input import connect_from_text, setup

pytestmark = [pytest.mark.dom, pytest.mark.ac1_native_rtc]

_OBSERVE_RECEIVER = """async () => {
    const stream = new MediaStream([audioPeers.remote.getReceivers()[0].track]);
    const element = document.createElement('audio');
    element.srcObject = stream;
    element.muted = true;
    document.body.append(element);
    await element.play();
    const context = new AudioContext();
    const analyser = context.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0;
    const mute = context.createGain();
    mute.gain.value = 0;
    context.createMediaStreamSource(stream).connect(analyser).connect(mute)
        .connect(context.destination);
    await context.resume();
    const samples = new Float32Array(analyser.frequencyBinCount);
    const bin = Math.round(997 * analyser.fftSize / context.sampleRate);
    window.remoteAudio = {refusals: 0, measured: 0, bandDb: -150};
    window.receiverMeter = setInterval(() => {
        if (!window.refusedTone || performance.now() - window.refusedAt < 200) return;
        analyser.getFloatFrequencyData(samples);
        remoteAudio.bandDb = Math.max(remoteAudio.bandDb, ...samples.slice(bin - 1, bin + 2));
        remoteAudio.measured++;
    }, 20);
    const apply = applyNativeInput;
    applyNativeInput = (graph, event) => {
        const result = apply(graph, event);
        if (event.type === 'arm' && event.mode === 'auto' && result?.type === 'cancel') {
            remoteAudio.refusals++;
            if (remoteAudio.refusals === 1) {
                window.refusedAt = performance.now();
                window.refusedTone = true;
                speech.frequency.value = 997;
            }
        }
        return result;
    };
}"""


# Released turns an earlier page kept, which the server cannot take yet: they hold every slot.
_SEED_RELEASED = """async () => {
    const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
    const database = await openRecoveryDatabase();
    await new Promise((resolve, reject) => {
        const tx = database.transaction('records', 'readwrite');
        for (let i = 0; i < 16; i++) {
            const id = `capacity-${i}`, pcm = Int16Array.from({length: 1600}, (_, k) => k % 64 - 32 || 1);
            tx.objectStore('records').put({id, ids: [id], owner: 'an-earlier-page', session: 'kept-session',
                createdAt: Date.now() - 60_000, draftPcmVersion: 1,
                effect: {type: 'draft', id, owner: 'an-earlier-page', session: 'kept-session', first: 0,
                    end: pcm.length, disposition: 'unsent-complete', granted: true, rate: 16000, pcm}});
        }
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error);
    });
    database.close();
}"""


class _UnavailableServer:
    """Answers every kept delivery 503 until a turn is let through."""

    def __init__(self, app: AppHarness) -> None:
        self.accept: set[str] = set()
        self.posted: list[str] = []
        app.page.context.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        turn = request.url.rsplit("/", 1)[-1]
        self.posted.append(turn)
        route.fulfill(status=202 if turn in self.accept else 503, content_type="application/json", body="{}")


def _fill_recovery_slots(app: AppHarness) -> _UnavailableServer:
    server = _UnavailableServer(app)
    app.page.evaluate(_SEED_RELEASED)
    return server


def _slots_are_full(app: AppHarness, server: _UnavailableServer) -> None:
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 16")
    assert app.page.evaluate("unresolvedAudioTurnCount()") == 16
    every = {f"capacity-{i}" for i in range(16)}
    for _ in range(50):
        if set(server.posted) == every:
            break
        app.page.wait_for_timeout(100)
    assert set(server.posted) == every, "a kept released turn was never offered to the server"


def _free_a_slot(app: AppHarness, server: _UnavailableServer) -> None:
    server.accept.add("capacity-0")
    app.page.evaluate("() => window.dispatchEvent(new Event('online'))")
    app.page.wait_for_function("() => unresolvedAudioTurnCount() === 15")
    assert server.posted.count("capacity-0") >= 2


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_v62_refused_utterance_stays_off_the_receiver_when_a_slot_frees(
    app: AppHarness, kind: str
) -> None:
    p = setup(app, kind)
    if kind == "worklet":
        simulate_default_audio_rate(app, 16_000)
    server = _fill_recovery_slots(app)
    p.reload()
    p.evaluate(CONNECT_AUDIO_PEERS)
    connect_from_text(app, kind)
    assert p.evaluate("() => Boolean(captureGraph?.ledger)")
    _slots_are_full(app, server)
    initial = len(wire_turn_order(app))
    p.locator("#hands-free").click()
    p.wait_for_function(
        """() => !pushToTalk && micTrack?.enabled && micInputPolicyReady()
            && audioPeers.sender.track === null && audioPeers.remote.connectionState === 'connected'"""
    )
    p.evaluate(_OBSERVE_RECEIVER)
    p.evaluate("""() => {
        const speech = __rampMic.context.createOscillator();
        const volume = __rampMic.context.createGain();
        volume.gain.value = 0.35;
        speech.frequency.value = 440;
        speech.connect(volume).connect(__rampMic.destination);
        speech.start();
        window.speech = speech;
    }""")
    p.wait_for_function(
        "() => remoteAudio.refusals > 0 && !!document.querySelector('[data-voice-storage-full]')"
    )
    p.wait_for_timeout(300)
    _free_a_slot(app, server)
    p.wait_for_timeout(650)
    p.evaluate("speech.stop()")
    p.wait_for_timeout(350)
    result = cast("dict[str, float]", p.evaluate("remoteAudio"))
    p.evaluate("clearInterval(receiverMeter)")
    print(f"v62 receiver during refused speech on {kind}: {result}")
    assert result["measured"] >= 30
    assert result["bandDb"] < -65, (
        f"receiver decoded the refused tone at {result['bandDb']:.1f} dB"
    )
    assert result["refusals"] == 1
    assert len(wire_turn_order(app)) == initial

    p.wait_for_function(
        "() => !handsFreeRefusalHeld() && micInputPolicyReady() && audioPeers.sender.track === null",
        timeout=4000,
    )
    speak_in_band(app)
    play(app, 3200, 7500)
    wait_for_phase(app, "begin", initial + 1)
    wait_for_phase(app, "end", initial + 1)
    assert len(wire_turn_order(app)) == initial + 1
    pcm = decode_speech_band(wire_turns(app)[wire_turn_order(app)[-1]])
    if kind == "mstp":
        assert_whole_ramp(pcm, 7500, 3200)
    else:
        assert -7501 in pcm, "the next utterance lost its start"
        assert -10700 in pcm, "the next utterance lost its end"


@pytest.mark.parametrize("device_rate", [44_100, 48_000])
def test_device_rate_refusal_keeps_the_next_auto_utterance_whole(
    app: AppHarness, device_rate: int,
) -> None:
    p = setup(app, "worklet")
    observe_capture_input(app)
    observe_device_source(app, device_rate)
    server = _fill_recovery_slots(app)
    p.reload()
    p.evaluate(CONNECT_AUDIO_PEERS)
    connect_from_text(app, "worklet")
    p.wait_for_function("() => Number.isFinite(__rampMic.input?.audibility?.through)")
    assert p.evaluate("() => __rampMic.input.context.sampleRate") == device_rate
    _slots_are_full(app, server)
    initial = len(wire_turn_order(app))
    p.locator("#hands-free").click()
    p.wait_for_function(
        """() => !pushToTalk && micTrack?.enabled && micInputPolicyReady()
            && audioPeers.sender.track === null && audioPeers.remote.connectionState === 'connected'"""
    )
    p.evaluate(_OBSERVE_RECEIVER)
    p.evaluate("""() => {
      const make = (context, destination) => {
        const speech = context.createOscillator(), volume = context.createGain();
        volume.gain.value = 0.35;
        speech.frequency.value = 440;
        speech.connect(volume).connect(destination);
        speech.start();
        return speech;
      };
      window.speech = make(__rampMic.context, __rampMic.destination);
      window.captureSpeech = make(__rampMic.input.context, __rampMic.input.node);
      const apply = applyNativeInput;
      applyNativeInput = (graph,event) => {
        const result = apply(graph,event);
        if (event.type === 'arm' && event.mode === 'auto' && result?.type === 'cancel')
          captureSpeech.frequency.value = 997;
        return result;
      };
    }""")
    p.wait_for_function(
        "() => remoteAudio.refusals > 0 && !!document.querySelector('[data-voice-storage-full]')"
    )
    p.wait_for_timeout(300)
    _free_a_slot(app, server)
    p.wait_for_timeout(650)
    p.evaluate("() => { speech.stop(); captureSpeech.stop(); }")
    p.wait_for_timeout(350)
    result = p.evaluate("remoteAudio")
    p.evaluate("clearInterval(receiverMeter)")
    assert result["measured"] >= 30
    assert result["bandDb"] < -65, (
        f"receiver decoded the refused tone at {result['bandDb']:.1f} dB"
    )
    assert result["refusals"] == 1
    assert len(wire_turn_order(app)) == initial

    p.wait_for_function(
        "() => !handsFreeRefusalHeld() && micInputPolicyReady() && audioPeers.sender.track === null",
        timeout=4000,
    )
    play(app, 3200, 7500)
    schedule = p.evaluate("() => __rampMic.input.scheduledRamp")
    wait_for_phase(app, "begin", initial + 1)
    wait_for_phase(app, "end", initial + 1)
    order = wire_turn_order(app)
    assert len(order) == initial + 1
    assert not p.locator("[data-capture-overlap]").count()
    assert p.evaluate("unresolvedAudioTurnCount()") == 16
    unplanned = p.evaluate("""() => captureRecoveryStore.items()
      .map(({record}) => record.effect)
      .filter(effect => effect.type === 'overlap'
        || effect.type === 'draft' && !effect.id.startsWith('capacity-'))
      .map(effect => ({type:effect.type,id:effect.id}))""")
    assert not unplanned, unplanned
    [source] = render_sources(app)
    frames = cast("list[int]", source["frames"])
    lengths = cast("list[int]", source["lengths"])
    positions = [frame + i for frame, length in zip(frames, lengths, strict=True)
                 for i in range(length)]
    expected_raw = [-((schedule["base"] + frame - schedule["first"]) % 64 + 1) * 256
                    if schedule["first"] <= frame < schedule["end"] else 0 for frame in positions]
    # The detector's 50 ms windows over its 180 Hz high-passed copy: a turn opens at the first
    # window at the idle threshold and ends 1.2 s after the last one at three quarters of it.
    width = round(device_rate / 20)
    alpha = 1 / (1 + 2 * math.pi * 180 / device_rate)
    speech: list[float] = []
    x0, y0 = 0.0, 0.0
    for v in expected_raw:
        y0 = alpha * (y0 + v / 32768 - x0)
        x0 = v / 32768
        speech.append(y0)
    levels = [math.sqrt(sum(y * y for y in speech[i:i + width]) / width)
              for i in range(0, len(speech) - width + 1, width)]
    voiced = [i for i, level in enumerate(levels) if level >= 0.055]
    heard = [i for i, level in enumerate(levels) if level >= 0.055 * 0.75]
    assert voiced
    assert voiced[:3] == list(range(voiced[0], voiced[0] + 3))
    onset = (voiced[0] + 1) * width
    first = onset - round(0.4 * device_rate)
    end = (heard[-1] + 1) * width + round(1.2 * device_rate)
    assert 0 <= first < end <= len(expected_raw)
    assert positions[first:end] == list(range(positions[first], positions[end - 1] + 1))
    assert positions[first] <= schedule["first"] < schedule["end"] <= positions[end - 1] + 1
    assert cast("list[int]", source["pcm"])[first:end] == expected_raw[first:end]
    effects = p.evaluate("() => __captureInputObservation.effects")
    detector = [e for e in effects if e.get("type") == "detector" and e.get("source") == source["source"]]
    assert any(e.get("edge") == "onset" and e.get("sample") == onset for e in detector), detector
    assert any(e.get("edge") == "endpoint" and e.get("sample") == end for e in detector), detector
    audibility = input_audibility(app, positions[first], positions[end - 1] + 1)
    assert_scheduled_render_pcm(
        app, wire_turns(app)[order[-1]], {"source": cast("int", source["source"]), "first": first, "end": end},
        schedule, audibility=audibility,
    )
