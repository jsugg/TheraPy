"""The shipped Firefox recorder must send a proved push-to-talk turn."""

import io
import tempfile
import wave
from collections.abc import Iterator
from pathlib import Path
from time import monotonic
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from playwright.sync_api import Page, Route, expect

from tests.utils import container_files
from tests.utils.isolated_server import _SCRATCH_ROOT, _serve_isolated
from tests.utils.type_contracts import PointerDispatcher

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.only_browser("firefox"),
    pytest.mark.block_service_worker,
]

_RATE = 16_000
_INPUT_PROBE = """
(() => {
  const Native = AudioContext;
  window.AudioContext = class extends Native {
    constructor(options) {
      // Headless output can select 44.1 kHz. Model a 48 kHz default device
      // while keeping any explicit rate the product asks for observable.
      super(FORCED_RATE ? {...options, sampleRate: 16000} : {sampleRate: 48000, ...options});
    }
  };
  const NativeNode = AudioWorkletNode;
  window.__firefoxInput = [];
  window.AudioWorkletNode = class extends NativeNode {
    constructor(context, name, options) {
      super(context, name, options);
      if (name !== 'capture-render') return;
      this.port.addEventListener('message', ({data}) => {
        if (data.type === 'test-firefox-input') __firefoxInput.push(data);
      });
    }
  };
})()
"""
_INPUT_TAP = """
      if (this.batcher && this.sourceEpoch) {
        const channel = inputs[0]?.[0];
        this.port.postMessage({type:'test-firefox-input', sourceEpoch:this.sourceEpoch,
          first, length, channel:channel ? Array.from(channel) : null});
      }
"""


@pytest.fixture
def firefox_pcm_server() -> Iterator[tuple[str, Path]]:
    _SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    data = Path(tempfile.mkdtemp(prefix="firefox-pcm-", dir=_SCRATCH_ROOT))
    wavs = data / "wavs"
    wavs.mkdir()
    for server in _serve_isolated(
        data, wait_for_voice_gateway=True, held_turn_dump_dir=wavs
    ):
        yield server, wavs


@pytest.mark.parametrize(
    "capture_rate", [_RATE, 48_000], ids=["forced-16k", "default-48k"]
)
def test_firefox_push_to_talk_stores_proved_pcm(
    page: Page, firefox_pcm_server: tuple[str, Path], capture_rate: int
) -> None:
    """Witness source frames at worklet input and compare the entire server WAV."""
    server, wavs = firefox_pcm_server

    def tap_worklet(route: Route) -> None:
        response = route.fetch()
        source = response.text()
        anchor = "    this.blocks.push({first, end: first + length});"
        assert source.count(anchor) == 1
        route.fulfill(
            response=response, body=source.replace(anchor, _INPUT_TAP + anchor)
        )

    page.route("**/capture-v62/render-worklet.js", tap_worklet)
    try:
        _check_recording(page, server, wavs, capture_rate)
    finally:
        page.unroute_all(behavior="wait")


def _reference_pcm(samples: list[int], rate: int) -> NDArray[np.int16]:
    if rate == _RATE:
        return np.asarray(samples, dtype=np.int16)
    assert rate == 48_000
    # The 3:1 conversion has one filter phase. Convolve the whole witnessed
    # signal with a DC-normalized 7.2 kHz Blackman-windowed low-pass.
    cutoff = 0.3
    radius = 54
    offsets = np.arange(-radius, radius + 1)
    kernel = np.sinc(cutoff * offsets) * np.blackman(2 * radius + 1)
    filtered = cast(NDArray[np.float64], np.convolve(samples, kernel / kernel.sum(), mode="same"))
    count = round(len(samples) / 3)
    return np.clip(np.floor(filtered[: 3 * count : 3] + 0.5), -32768, 32767).astype(
        np.int16
    )


def _check_recording(page: Page, server: str, wavs: Path, capture_rate: int) -> None:
    page.add_init_script(
        _INPUT_PROBE.replace(
            "FORCED_RATE", "true" if capture_rate == _RATE else "false"
        )
    )
    page.goto(server + "/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text("listening", timeout=30_000)
    warm_mic = page.locator("#mic")
    warm_pointer: dict[str, object] = {"pointerId": 71, "pointerType": "mouse", "isPrimary": True, "button": 0, "buttons": 1}
    cast(PointerDispatcher, warm_mic).dispatch_event("pointerdown", warm_pointer)
    page.wait_for_function("() => voiceCaptureWasLive && nativeRows.size === 1", timeout=8_000)
    cast(PointerDispatcher, warm_mic).dispatch_event("pointercancel", {**warm_pointer, "buttons": 0})
    page.wait_for_function("() => nativeRows.size === 0 && micTrack?.readyState === 'live'", timeout=8_000)
    expect(warm_mic).to_have_attribute("aria-pressed", "false")
    assert not list(wavs.glob("*.wav"))
    page.evaluate("() => { performance.clearMarks('capture.frame_mapping'); __firefoxInput.length = 0; }")
    page.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && __firefoxInput.some(b => b.channel === null || b.channel.every(value => value === 0))",
        timeout=8_000,
    )
    mic = page.locator("#mic").bounding_box()
    assert mic is not None
    page.mouse.move(mic["x"] + mic["width"] / 2, mic["y"] + mic["height"] / 2)
    page.mouse.down()
    page.wait_for_function(
        """minimum => __firefoxInput.filter(b => b.channel?.some(value => value !== 0)).length >= minimum""",
        arg=(capture_rate * 400 + 127_999) // 128_000,
        timeout=5_000,
    )
    page.mouse.up()

    deadline = monotonic() + 8
    while monotonic() < deadline and not list(wavs.glob("*.wav")):
        if page.locator("[data-voice-unsent]").count():
            break
        page.wait_for_timeout(50)
    archives = list(wavs.glob("*.wav"))
    assert len(archives) == 1, page.locator("#chat").inner_text()
    (archive,) = archives
    assert page.locator("[data-voice-unsent]").count() == 0

    observed = page.evaluate("""() => ({
      mappings:performance.getEntriesByName('capture.frame_mapping').map(entry => entry.detail),
      blocks:__firefoxInput,
    })""")
    press = next(
        m for m in observed["mappings"] if m["type"] == "arm" and m["mappingValid"]
    )
    release = next(
        m for m in observed["mappings"] if m["type"] == "release" and m["mappingValid"]
    )
    blocks = [
        b
        for b in observed["blocks"]
        if b["sourceEpoch"] == press["sourceEpoch"] and b["first"] >= press["frameLow"]
    ]
    first_present = next(i for i, b in enumerate(blocks) if b["channel"] is not None)
    opening_frames = sum(b["length"] for b in blocks[:first_present])
    assert press["rate"] == capture_rate
    assert 0 <= opening_frames <= capture_rate * 0.050
    release_block = next(
        b
        for b in blocks
        if b["first"] <= release["frameHigh"] < b["first"] + b["length"]
    )
    tail_target = release_block["first"] + release_block["length"] + capture_rate // 10
    final = next(
        i for i, b in enumerate(blocks) if b["first"] + b["length"] >= tail_target
    )
    selected = blocks[first_present : final + 1]
    assert all(b["channel"] is not None for b in selected)
    assert all(
        a["first"] + a["length"] == b["first"]
        for a, b in zip(selected, selected[1:], strict=False)
    )
    expected = [
        int(max(-1, min(1, value)) * (32768 if value < 0 else 32767))
        for block in selected
        for value in block["channel"]
    ]
    reference = _reference_pcm(expected, capture_rate)
    with wave.open(io.BytesIO(container_files.read_bytes(archive)), "rb") as recording:
        assert recording.getframerate() == _RATE
        assert recording.getsampwidth() == 2
        assert recording.getnchannels() == 1
        pcm = recording.readframes(recording.getnframes())
    stored = np.frombuffer(pcm, dtype="<i2")
    assert stored.size == reference.size
    error = np.abs(stored.astype(np.int32) - reference)
    worst = int(error.argmax())
    assert error[worst] <= (0 if capture_rate == _RATE else 1), (
        worst,
        int(stored[worst]),
        int(reference[worst]),
    )
