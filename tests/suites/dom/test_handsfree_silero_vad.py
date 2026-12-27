"""Hands-free on the neural VAD, as the owner gets it: the model loads only when hands-free is
turned on, a steady hum does not open a turn, and real speech does, recorded from before its
first sound, sample for sample."""

from __future__ import annotations

import math
import mimetypes
import wave
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    open_ramp_microphone,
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
    for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] < 0 ? (pcm[i] - 0.5) / 32768 : (pcm[i] + 0.5) / 32767;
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


def _uploads(app: AppHarness) -> dict[str, list[int]]:
    """What the page uploads: a message it noticed a loss in goes this way, not by the channel."""
    uploaded: dict[str, list[int]] = {}

    def accept(route: Route) -> None:
        turn = urlparse(route.request.url).path.rsplit("/", 1)[-1]
        uploaded[turn] = np.frombuffer(route.request.post_data_buffer or b"", "<i2").tolist()
        route.fulfill(status=202, content_type="application/json", body="{}")

    app.page.route("**/api/sessions/*/voice-turns/*", accept)
    return uploaded


def _received(app: AppHarness, uploaded: dict[str, list[int]], length: int) -> dict[str, list[int]]:
    """The server's messages by either way, once one of them is at least `length` samples long."""
    turns: dict[str, list[int]] = {}
    for _ in range(40):
        turns = wire_turns(app) | uploaded
        if any(len(pcm) >= length for pcm in turns.values()):
            break
        app.page.wait_for_timeout(250)
    return turns


@pytest.mark.realtime_audio
def test_hands_free_loads_the_vad_and_opens_only_on_speech(app: AppHarness) -> None:
    served: list[str] = []
    app.page.context.route("**/*", with_app_headers(served))
    uploaded = _uploads(app)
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
    turns = _received(app, uploaded, len(said))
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
    uploaded = _uploads(app)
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
    p.locator("#speaker").evaluate("el => el.click()")
    p.locator("#speaker").evaluate("el => el.click()")
    p.wait_for_function("() => !botAudio.muted")

    speech = [round(v / 8) for v in _speech()]
    p.evaluate("pcm => __playPcm(pcm)", speech)
    p.wait_for_function("() => Turn.state === 'capturing'", timeout=8000)
    assert p.evaluate("() => __effects.filter(e => e.edge === 'onset').length") == 1
    p.wait_for_function("() => Turn.state !== 'capturing'", timeout=8000)
    first = next(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    last = max(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    said = speech[first : last + 1]
    (pcm,) = _received(app, uploaded, len(said)).values()
    at = next(i for i, v in enumerate(pcm) if abs(v) > 0.01 * 32768)
    assert pcm[at : at + len(said)] == said


#: The shipped capture worker, whose 30th loud 10 ms block never reaches the audio thread, as when
#: a busy device drops one.
_LOSES_A_BLOCK = """
const write = WritableStreamDefaultWriter.prototype.write;
let loud = 0;
WritableStreamDefaultWriter.prototype.write = function (frame) {
  if (frame instanceof AudioData) {
    const pcm = new Float32Array(frame.numberOfFrames);
    frame.copyTo(pcm, {planeIndex: 0, format: "f32-planar"});
    if (pcm.some(x => Math.abs(x) > 0.05) && ++loud === 30) {
      frame.close();
      self.postMessage({type: "__lost"});
      return Promise.resolve();
    }
  }
  return write.call(this, frame);
};
"""


@pytest.mark.realtime_audio
def test_a_block_the_audio_thread_loses_is_still_in_the_message(app: AppHarness) -> None:
    """Reddening value: 10 ms cut out of what was said, which plays back as a click."""

    def losing(route: Route) -> None:
        path = urlparse(route.request.url).path
        route.fulfill(status=200, content_type="text/javascript",
                      body=f'import "{path}?shipped";\n{_LOSES_A_BLOCK}')

    app.page.context.route("**/*", with_app_headers([]))
    app.page.context.route(lambda url: url.endswith("/mic-capture-worker.js"), losing)
    uploaded = _uploads(app)
    open_ramp_microphone(app)
    go_live(app)
    p = app.page
    p.evaluate(_PLAYER)
    p.evaluate("""() => captureGraph.worker.addEventListener("message", ({data}) => {
      if (data?.type === "__lost") window.__lost = true;
    })""")
    p.click("#hands-free")
    p.wait_for_function(
        "() => __effects.some(e => e.name === 'capture.vad' && e.state === 'ready')",
        timeout=30_000,
    )
    speech = _speech()
    p.evaluate("pcm => __playPcm(pcm)", speech)
    p.wait_for_function("() => Turn.state === 'capturing'", timeout=8000)
    p.wait_for_function("() => Turn.state !== 'capturing'", timeout=8000)
    assert p.evaluate("() => window.__lost") is True
    first = next(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    last = max(i for i, v in enumerate(speech) if abs(v) > 0.01 * 32768)
    said = speech[first : last + 1]
    (pcm,) = _received(app, uploaded, len(said)).values()
    at = next(i for i, v in enumerate(pcm) if abs(v) > 0.01 * 32768)
    assert pcm[at : at + len(said)] == said
