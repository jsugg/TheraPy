"""Check stored native PCM against an independent reader of the input track."""

import base64
import io
import os
import shlex
import subprocess
import tempfile
import wave
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
from numpy.typing import NDArray
from playwright.sync_api import BrowserType, Page, expect

from tests.utils import container_files, current_chrome
from tests.utils.isolated_server import _SCRATCH_ROOT, _serve_isolated

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.only_browser("chromium"),
    pytest.mark.skipif(
        not hasattr(os, "sched_getaffinity"), reason="Requires Linux CPU affinity"
    ),
]

_TRACK_RATE = 48_000
_STORED_RATE = 16_000
_HOLD_MS = 6_000
_HOLDS = 2
_MIC = """(() => {
  const context = new AudioContext({sampleRate:48000});
  const microphone = context.createMediaStreamDestination();
  const ramp = context.createBuffer(1,48000,48000);
  const samples = ramp.getChannelData(0);
  for (let i=0;i<samples.length;i++) samples[i]=(-5000-22000*i/48000)/32768;
  const driver = context.createBufferSource();
  driver.buffer = ramp;
  driver.loop = true;
  driver.connect(microphone);
  driver.start();
  navigator.mediaDevices.getUserMedia = async () => {
    await context.resume();
    return new MediaStream([microphone.stream.getAudioTracks()[0].clone()]);
  };
})()"""

_OPEN_WITNESS = """async () => {
  const track = captureGraph.source.track.clone();
  track.enabled = true;
  const readable = new MediaStreamTrackProcessor({track,maxBufferSize:128}).readable;
  const code = `
    const pcm = new Int16Array(48000 * 20);
    let written = 0;
    self.onmessage = async ({data}) => {
      if (data === 'stop') {
        const recorded = pcm.slice(0,written).buffer;
        postMessage(recorded,[recorded]);
        return;
      }
      const reader = data.getReader();
      for (;;) {
        const {done,value:frame} = await reader.read();
        if (done) return;
        try {
          if (frame.sampleRate !== 48000 || written + frame.numberOfFrames > pcm.length) {
            throw Error('unexpected input witness format or length');
          }
          const samples = new Float32Array(frame.numberOfFrames);
          frame.copyTo(samples,{format:'f32-planar',planeIndex:0});
          for (let i=0;i<samples.length;i++) pcm[written+i] = samples[i] * 32768;
          if (!written) postMessage('ready');
          written += samples.length;
        } finally { frame.close(); }
      }
    };
  `;
  const url = URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
  const worker = new Worker(url);
  URL.revokeObjectURL(url);
  const reply = () => new Promise((resolve,reject) => {
    const timer = setTimeout(() => reject(Error('no reply from input witness')),5000);
    worker.onmessage = ({data}) => { clearTimeout(timer); resolve(data); };
    worker.onerror = error => { clearTimeout(timer); reject(Error(error.message)); };
  });
  const opened = reply();
  worker.postMessage(readable,[readable]);
  if (await opened !== 'ready') throw Error('input witness has no PCM');
  window.__readInputWitness = async () => {
    const received = reply();
    worker.postMessage('stop');
    const bytes = new Uint8Array(await received);
    worker.terminate();
    track.stop();
    let text = '';
    for (let i=0;i<bytes.length;i+=8192) text += String.fromCharCode(...bytes.subarray(i,i+8192));
    return btoa(text);
  };
}"""


@pytest.fixture
def native_archive_server() -> Iterator[tuple[str, Path]]:
    _SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    data = Path(tempfile.mkdtemp(prefix="native-continuity-", dir=_SCRATCH_ROOT))
    archives = data / "wavs"
    archives.mkdir()
    for server in _serve_isolated(
        data, wait_for_voice_gateway=True, held_turn_dump_dir=archives
    ):
        yield server, archives


type Spans = list[tuple[float, float]]


def _continuity(
    pcm: NDArray[np.int16], rate: int
) -> tuple[NDArray[np.intp], Spans, Spans]:
    samples = pcm.astype(np.int32)
    active = np.flatnonzero(np.abs(samples) > 64)
    assert active.size
    start, stop = int(active[0]), int(active[-1])
    margin = round(rate * 0.004)
    crossings = np.flatnonzero(
        np.diff(np.abs(samples) <= 8, prepend=False, append=False)
    ).reshape(-1, 2)
    fills = [
        (float(a) * 1000 / rate, float(b - a) * 1000 / rate)
        for a, b in crossings
        if b - a >= margin and start + margin < a and b < stop - margin
    ]
    peaks = 1 + np.flatnonzero((samples[:-1] < -18000) & (np.diff(samples) > 9000))
    peaks = peaks[(peaks > start + margin) & (peaks < stop - margin)]
    edge = round(rate * 0.002)
    reset = peaks[
        (samples[peaks - edge] < -18000)
        & (samples[peaks + edge] < -1800)
        & (samples[peaks + edge] > -11000)
    ]
    assert reset.size
    reset = reset[np.r_[True, np.diff(reset) > edge]]
    reset_ms = reset * 1000 / rate
    assert reset.size >= 4
    changes = [
        (float(a), float(b - a))
        for a, b in zip(reset_ms, reset_ms[1:], strict=False)
        if abs(b - a - 1000) > 0.125
    ]
    return reset, fills, changes


def _extra_spans(output: Spans, witness: Spans, shift: float, width_ms: float) -> Spans:
    unmatched = witness.copy()
    extra: Spans = []
    for at, length in output:
        index = next(
            (
                i
                for i, (other, other_length) in enumerate(unmatched)
                if abs(at - shift - other) < 35
                and abs(length - other_length) < width_ms
            ),
            None,
        )
        if index is None:
            extra.append((at, length))
        else:
            unmatched.pop(index)
    return extra


def _assert_native_continuity(archive: Path, witness: bytes) -> None:
    with wave.open(io.BytesIO(container_files.read_bytes(archive)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == _STORED_RATE
        recorded = wav.readframes(wav.getnframes())
    output = np.frombuffer(recorded, dtype="<i2")
    raw = np.frombuffer(witness, dtype="<i2")
    assert output.size >= _STORED_RATE * 5.9
    output_resets, output_fills, output_cycles = _continuity(output, _STORED_RATE)
    input_resets, input_fills, input_cycles = _continuity(raw, _TRACK_RATE)
    shift = float(output_resets[0]) * 1000 / _STORED_RATE
    shift -= float(input_resets[0]) * 1000 / _TRACK_RATE
    shift -= 1000 * round(shift / 1000)
    assert abs(shift) < 450
    unexpected_fills = _extra_spans(output_fills, input_fills, shift, 4)
    unexpected_cycles = _extra_spans(output_cycles, input_cycles, shift, 2)
    assert unexpected_fills == [], (archive, unexpected_fills, input_fills)
    assert unexpected_cycles == [], (archive, unexpected_cycles, input_cycles)
    # Trim filter ringing at ramp resets and at the recording edges. The ramp
    # changes by 220 LSB per 10 ms, well above the alignment tolerance.
    margin = 64
    phase = np.arange(_STORED_RATE)
    input_starts = input_resets[:-1][np.abs(np.diff(input_resets) - _TRACK_RATE) <= 6]
    assert input_starts.size
    witness_phase = np.median(
        raw[input_starts[:, None] + phase * (_TRACK_RATE // _STORED_RATE)], axis=0
    )
    active = np.flatnonzero(np.abs(output.astype(np.int32)) > 64)
    signal_start = int(active[0]) + margin
    signal_end = int(active[-1]) + 1 - margin
    anchors = np.r_[
        output_resets[0] - _STORED_RATE, output_resets, output_resets[-1] + _STORED_RATE
    ]
    for start, stop in zip(anchors, anchors[1:], strict=False):
        if abs(stop - start - _STORED_RATE) > 2:
            continue  # A changed cycle must already match a witness change above.
        first = max(start + margin, signal_start)
        end = min(stop - margin, signal_end)
        if first >= end:
            continue
        difference = np.abs(
            output[first:end] - witness_phase[first - start : end - start]
        )
        worst = int(difference.argmax())
        assert difference[worst] <= 48, (archive, int(first + worst), difference[worst])


def _store_hold(
    page: Page, server: str, archives: Path, cpu: int
) -> tuple[Path, bytes]:
    page.add_init_script(_MIC)
    page.goto(server + "/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text("listening", timeout=30_000)
    page.wait_for_function(
        """() => captureGraph?.kind === 'mstp' && captureGraph.source
      && captureGraph.ledger.renderNode?.numberOfOutputs === 2""",
        timeout=8_000,
    )
    page.evaluate(_OPEN_WITNESS)
    before = set(archives.glob("*.wav"))
    box = page.locator("#mic").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    with ExitStack() as cleanup:
        for _ in range(3):
            hog = subprocess.Popen(
                ["taskset", "-c", str(cpu), "sh", "-c", "while :; do :; done"]
            )
            cleanup.callback(hog.wait)
            cleanup.callback(hog.terminate)
        page.mouse.down()
        page.wait_for_timeout(_HOLD_MS)
        page.mouse.up()
    assert page.evaluate("() => captureGraph?.kind") == "mstp"
    deadline = monotonic() + 8
    while monotonic() < deadline:
        if (
            set(archives.glob("*.wav")) - before
            or page.locator("[data-voice-unsent]").count()
        ):
            break
        page.wait_for_timeout(50)
    files = set(archives.glob("*.wav")) - before
    assert len(files) == 1, page.locator("#chat").inner_text()
    assert page.locator("[data-voice-unsent]").count() == 0
    return files.pop(), base64.b64decode(page.evaluate("() => __readInputWitness()"))


def test_chromium_native_stores_continuous_pcm(
    browser_type: BrowserType, native_archive_server: tuple[str, Path], tmp_path: Path
) -> None:
    """Two six-second holds take about 35 s including server setup."""
    server, archives = native_archive_server
    cpu = max(os.sched_getaffinity(0))
    executable = (
        current_chrome.executable()
        if current_chrome.requested()
        else Path(browser_type.executable_path)
    )
    wrapper = tmp_path / "chrome-pinned"
    wrapper.write_text(
        f'#!/bin/sh\nexec taskset -c {cpu} {shlex.quote(str(executable))} "$@"\n'
    )
    wrapper.chmod(0o700)
    browser = browser_type.launch(
        executable_path=wrapper,
        args=[
            "--autoplay-policy=no-user-gesture-required",
            "--disable-audio-output",
        ],
    )
    try:
        current_chrome.confirm(browser)
        for _ in range(_HOLDS):
            context = browser.new_context(
                service_workers="block", permissions=["microphone"]
            )
            try:
                archive, witness = _store_hold(
                    context.new_page(), server, archives, cpu
                )
                _assert_native_continuity(archive, witness)
            finally:
                context.close()
    finally:
        browser.close()
