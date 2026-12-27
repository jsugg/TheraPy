"""A full recovery queue must keep refused speech off the live media route."""

import pytest

from tests.suites.dom.harness import CAPTURE_KINDS, AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    play,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.v61_recorder_input import aim, connect_from_text, setup

pytestmark = [pytest.mark.dom, pytest.mark.ac1_native_rtc, pytest.mark.usefixtures("v61_shell")]

# Only the audio sender is native. The ordinary DOM fixture still handles
# application signaling and lets us read the framed turns on its data channel.
CONNECT_AUDIO_PEERS = """async () => {
    const local = new __AC1_NATIVE_RTC({iceServers: []});
    const remote = new __AC1_NATIVE_RTC({iceServers: []});
    const {sender} = local.addTransceiver('audio', {direction: 'sendrecv'});
    const exchange = async (from, to, description) => {
        await from.setLocalDescription(description);
        if (from.iceGatheringState !== 'complete') {
            await new Promise(resolve => from.addEventListener('icegatheringstatechange', () => {
                if (from.iceGatheringState === 'complete') resolve();
            }));
        }
        await to.setRemoteDescription(from.localDescription);
    };
    await exchange(local, remote, await local.createOffer());
    await exchange(remote, local, await remote.createAnswer());
    const prototype = RTCPeerConnection.prototype;
    const add = prototype.addTransceiver;
    prototype.addTransceiver = function (...args) {
        const transceiver = add.apply(this, args);
        if (args[0] === 'audio') {
            this.senders[this.senders.indexOf(transceiver.sender)] = sender;
            transceiver.sender = sender;
        }
        return transceiver;
    };
    window.audioPeers = {local, remote, sender};
}"""

OBSERVE_REMOTE = """async () => {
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
    // Cutting the sound that preceded the refusal clicks at the receiver for
    // about 140 ms; the reviewer's receiver also read from 200 ms on.
    const meter = setInterval(() => {
        if (!window.refusedTone || performance.now() - window.refusedAt < 200) return;
        analyser.getFloatFrequencyData(samples);
        remoteAudio.bandDb = Math.max(remoteAudio.bandDb, ...samples.slice(bin - 1, bin + 2));
        remoteAudio.measured++;
    }, 20);
    document.addEventListener('therapy:voice-start', event => {
        if (event.detail.mode !== 'hands-free') return;
        Promise.resolve(event.detail.admission).then(allowed => {
            if (allowed) return;
            remoteAudio.refusals++;
            if (remoteAudio.refusals !== 1) return;
            window.refusedAt = performance.now();
            window.refusedTone = true;
            speech.frequency.value = 997;
        });
    });
    window.stopReceiverMeter = () => clearInterval(meter);
}"""


def fill_recovery_slots(app: AppHarness) -> None:
    p = app.page
    aim(p)
    for count in range(1, 17):
        p.mouse.down()
        p.mouse.up()
        wait_for_phase(app, "begin", count)
        play(app, 640, 1000)
        p.mouse.down()
        p.mouse.up()
        wait_for_phase(app, "end", count)
    assert p.evaluate("unresolvedAudioTurnCount()") == 16


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_refused_utterance_stays_off_rtp_even_after_a_slot_frees(app: AppHarness, kind: str) -> None:
    p = setup(app, kind)
    p.reload()
    p.evaluate(CONNECT_AUDIO_PEERS)
    connect_from_text(app, kind)
    fill_recovery_slots(app)
    initial = len(wire_turn_order(app))
    p.locator("#hands-free").click()
    p.wait_for_function(
        "() => audioPeers.sender.track?.enabled && audioPeers.remote.connectionState === 'connected'"
    )
    p.evaluate(OBSERVE_REMOTE)
    p.evaluate("""() => {
        const {context} = __rampMic;
        const speech = context.createOscillator();
        const volume = context.createGain();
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
    p.locator("[data-voice-unsent-discard]").first.evaluate("el => el.click()")
    p.wait_for_function("() => unresolvedAudioTurnCount() === 15 || captureActive")
    p.wait_for_timeout(650)
    p.evaluate("speech.stop()")
    p.wait_for_timeout(350)
    result = p.evaluate("remoteAudio")
    p.evaluate("stopReceiverMeter()")
    print(f"Receiver during refused speech on {kind}: {result}")
    assert result["measured"] >= 30
    assert result["bandDb"] < -65, (
        f"receiver decoded the refused tone at {result['bandDb']:.1f} dB"
    )
    assert result["refusals"] == 1
    assert len(wire_turn_order(app)) == initial

    p.wait_for_function("() => audioPeers.sender.track?.enabled", timeout=4000)
    play(app, 3200, 7500)
    wait_for_phase(app, "begin", initial + 1)
    wait_for_phase(app, "end", initial + 1)
    assert len(wire_turn_order(app)) == initial + 1
    pcm = wire_turns(app)[wire_turn_order(app)[-1]]
    if kind == "mstp":
        assert_whole_ramp(pcm, 7500, 3200)
    else:
        # The worklet records zeros while the live sender detaches at the start
        # of every hands-free turn, refused before or not.
        assert -7501 in pcm, "the next utterance lost its start"
        assert -10700 in pcm, "the next utterance lost its end"
