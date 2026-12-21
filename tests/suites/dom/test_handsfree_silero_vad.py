"""Hands-free on the neural VAD, as the owner gets it: the model loads only when hands-free is
turned on, a steady hum does not open a turn, and real speech does, recorded from before its
first sound, sample for sample."""

from __future__ import annotations

import math
import mimetypes
import wave
from pathlib import Path
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    open_ramp_microphone,
    wait_for_phase,
    wire_turns,
)
from therapy.server.browser_headers import SECURITY_HEADERS

pytestmark = [pytest.mark.dom, pytest.mark.neural_vad]

_STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"
_SPEECH = Path(__file__).resolve().parents[2] / "data/audio/one_sentence_16k.wav"
_VAD = (
    "/vendor/vad/ort.wasm.min.mjs",
    "/vendor/vad/ort-wasm-simd-threaded.mjs",
    "/vendor/vad/ort-wasm-simd-threaded.wasm",
    "/vendor/vad/silero_vad_v6.onnx",
)

#: PCM16 played into the ramp microphone's 16 kHz destination, as floats the capture quantizer
#: maps back to the same samples; effects every capture graph reports, kept in order.
_PLAYER = """
window.__playPcm = pcm => {
  const mic = window.__rampMic;
  return mic.context.resume().then(() => new Promise(resolve => {
    const buffer = mic.context.createBuffer(1, pcm.length, 16000);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] < 0 ? pcm[i] / 32768 : (pcm[i] + 0.5) / 32767;
    const source = mic.context.createBufferSource();
    source.buffer = buffer;
    source.connect(mic.destination);
    source.onended = () => resolve(true);
    source.start();
  }));
};
window.__effects = [];
window.__states = [];
const applied = window.applyGraphEffect;
window.applyGraphEffect = (graph, effect) => {
  if (graph === captureGraph && (effect.type === "detector" || effect.type === "diagnostic")) __effects.push(effect);
  return applied(graph, effect);
};
Turn.subscribe(() => __states.push(Turn.state));
"""


def _speech() -> list[int]:
    with wave.open(str(_SPEECH)) as clip:
        frames = clip.readframes(clip.getnframes())
    return [
        int.from_bytes(frames[i : i + 2], "little", signed=True)
        for i in range(0, len(frames), 2)
    ]


def with_app_headers(served: list[str]):
    """The worker script and the VAD assets with the server's own headers, its CSP included."""

    def serve(route: Route) -> None:
        path = urlparse(route.request.url).path
        if path != "/capture-v62/mic-capture-worker.js" and not path.startswith(
            "/vendor/vad/"
        ):
            route.fallback()
            return
        served.append(path)
        target = _STATIC / path.lstrip("/")
        route.fulfill(
            status=200,
            headers={
                **dict(SECURITY_HEADERS),
                "content-type": mimetypes.guess_type(target.name)[0]
                or "application/octet-stream",
            },
            body=target.read_bytes(),
        )

    return serve


@pytest.mark.realtime_audio
def test_hands_free_loads_the_vad_and_opens_only_on_speech(app: AppHarness) -> None:
    served: list[str] = []
    app.page.context.route("**/*", with_app_headers(served))
    open_ramp_microphone(app)
    go_live(app)
    p = app.page
    p.evaluate(_PLAYER)
    assert p.evaluate("() => pushToTalk") is True
    p.wait_for_timeout(1500)
    assert [path for path in served if path.startswith("/vendor/")] == [], (
        "push-to-talk fetched the hands-free VAD"
    )

    p.click("#hands-free")
    p.wait_for_function(
        "() => __effects.some(e => e.name === 'capture.vad' && e.state !== undefined)",
        timeout=30_000,
    )
    states = p.evaluate(
        "() => __effects.filter(e => e.name === 'capture.vad').map(e => e.state)"
    )
    assert states == ["ready"], states
    assert set(_VAD) <= set(served), served

    # A steady hum is loud, in the speech band and sustained: the energy detector would open on it.
    hum = [round(8192 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(24000)]
    p.evaluate("pcm => __playPcm(pcm)", hum)
    p.wait_for_timeout(1500)
    assert p.evaluate("() => __effects.filter(e => e.type === 'detector')") == []
    assert "capturing" not in p.evaluate("() => __states")

    speech = _speech()
    p.evaluate("pcm => __playPcm(pcm)", speech)
    p.wait_for_function("() => Turn.state === 'capturing'", timeout=8000)
    p.wait_for_function("() => Turn.state !== 'capturing'", timeout=8000)
    onsets = p.evaluate("() => __effects.filter(e => e.edge === 'onset').length")
    assert onsets == 1

    first = next(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    last = max(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    said = speech[first : last + 1]
    turns: dict[str, list[int]] = {}
    for _ in range(40):
        turns = wire_turns(app)
        if any(len(pcm) >= len(said) for pcm in turns.values()):
            break
        p.wait_for_timeout(250)
    assert len(turns) == 1, {turn: len(pcm) for turn, pcm in turns.items()}
    (pcm,) = turns.values()
    at = next(
        (i for i in range(len(pcm) - len(said) + 1) if pcm[i : i + len(said)] == said),
        None,
    )
    assert at is not None, "the turn lost the speech's opening, or its samples changed"
    assert all(abs(v) <= 0.01 * 32768 for v in pcm[:at]), (
        "the turn starts inside the hum"
    )
    assert not [
        m
        for m in app.console_messages
        if "content security policy" in str(m["text"]).lower()
        or "wasm" in str(m["text"]).lower()
    ]


@pytest.mark.realtime_audio
def test_quiet_first_utterance_survives_a_silent_reply_track(app: AppHarness) -> None:
    app.page.context.route("**/*", with_app_headers([]))
    open_ramp_microphone(app)
    go_live(app)
    p = app.page
    p.evaluate(_PLAYER)
    p.evaluate("() => window.__rtc.deliverReplyTrack()")
    p.wait_for_function("() => !botAudio.paused && !botAudioIsAudible()")
    p.click("#hands-free")
    p.wait_for_function(
        "() => __effects.some(e => e.name === 'capture.vad' && e.state === 'ready')",
        timeout=30_000,
    )
    p.click("#speaker")
    p.click("#speaker")
    p.wait_for_function("() => !botAudio.muted")

    speech = [round(v / 8) for v in _speech()]
    p.evaluate("pcm => __playPcm(pcm)", speech)
    p.wait_for_function("() => Turn.state === 'capturing'", timeout=8000)
    assert p.evaluate("() => __effects.filter(e => e.edge === 'onset').length") == 1
    p.wait_for_function("() => Turn.state !== 'capturing'", timeout=8000)
    wait_for_phase(app, "end", timeout=20_000)
    (pcm,) = wire_turns(app).values()
    first = next(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    last = max(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    said = speech[first : last + 1]
    at = next(i for i, v in enumerate(pcm) if abs(v) > 0.01 * 32768)
    assert pcm[at : at + len(said)] == said
