"""The instrumented native reader's tap, read by the navigation oracle, indexes samples as the ledger stores them."""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.suites.dom.capture_input_observer import (
    instrument_native_capture_core,
    native_storage_pcm,
)

pytestmark = pytest.mark.unit

_STATIC = Path(__file__).parents[3] / "src/therapy/server/static"
_STALL = 448
_PRESS = 1000

# Option 1's render track before the relay's first block: WebAudio fills it with frames whose
# source marker is 0. The press and the publication both fall after it.
_SCENARIO = r"""
const [coreUrl] = process.argv.slice(1);
const taps = [], effects = [], payload = [];
globalThis.self = {postMessage: message => taps.push(message)};
const {createCaptureCore} = await import(coreUrl);
const MOD = 2 ** 24, STALL = Number(process.env.STALL), PRESS = Number(process.env.PRESS);
const tag = index => (index % MOD + 1) / MOD;
let input;
const core = createCaptureCore({host: 'test', post(message) {
  if (message.type === 'effect' || message.type === 'effect-start') effects.push(message.effect);
  if (message.type === 'pcm') { payload.push(...message.pcm); core.receive({type: 'pcm-accepted', id: message.id}); }
}});
const send = event => core.receive(event);
send({type: 'attach', source: 1, epoch: 'e', timeKind: 'render', nativeFrames: true, sourceMarkers: true,
  frameEpoch: 'f', sourceEpoch: 's', frameAnchor: 0, rate: 16000, tailUs: 100000, atUs: 0,
  readable: new ReadableStream({start(controller) { input = controller; }})});
const mark = (id, frame) => ({epoch: 'f', sourceEpoch: 's', markId: id, frameLow: frame, frameHigh: frame,
  lowerKnown: true, mappingValid: true});
send({type: 'arm', id: 'A', mode: 'hold', owner: 'o', session: 's', pressUs: 100000, deliveredUs: 100000,
  frameMapping: mark('arm', PRESS)});
send({type: 'promote', id: 'A'});
send({type: 'policy', id: 'A', granted: true});
send({type: 'release', id: 'A', atUs: 200000, frameMapping: mark('release', 3000)});
send({type: 'input-barrier', atUs: 500000});
const frames = STALL + 5000;
const pcm = Float32Array.from({length: frames}, (_, i) => i < STALL ? 0 : -(i - STALL + 1) / 32768);
const sources = Float32Array.from({length: frames}, (_, i) => i < STALL ? 0 : tag(i - STALL));
const settle = () => new Promise(setImmediate);
for (let first = 0; first < frames; first += 128) send({type: 'native-block', source: 1,
  block: {epoch: 'f', sourceEpoch: 's', firstFrame: first, rawFirstFrame: first, length: 128, present: true}});
for (let first = 0; first < frames; first += 160) {
  const end = Math.min(first + 160, frames);
  const planes = [pcm.slice(first, end), Float32Array.from({length: end - first}, (_, i) => tag(first + i)),
    sources.slice(first, end)];
  input.enqueue({sampleRate: 16000, numberOfChannels: 3, numberOfFrames: end - first, timestamp: first * 62.5,
    copyTo(channel, {planeIndex}) { channel.set(planes[planeIndex]); }, close() {}});
  await settle();
}
input.close();
await settle();
const publication = effects.find(effect => effect.type === 'publication');
process.stdout.write(JSON.stringify({taps: taps.filter(t => t.type === 'fixture-native-input'),
  first: publication?.first ?? null, end: publication?.end ?? null, payload}), () => process.exit(0));
"""


def _run(tmp_path: Path) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    static = tmp_path / "static"
    for version in ("capture-v61", "capture-v62"):
        shutil.copytree(_STATIC / version, static / version)
    core = static / "capture-v62/capture-core.js"
    core.write_text(instrument_native_capture_core(core.read_text()))
    result = subprocess.run(
        [node, "--input-type=module", "-e", _SCENARIO, core.as_uri()],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env={
            "STALL": str(_STALL),
            "PRESS": str(_PRESS),
            "PATH": str(Path(node).parent),
        },
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return json.loads(result.stdout)


def test_a_native_publication_sits_at_its_storage_index_in_the_tapped_input(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path)
    first, end, payload = run["first"], run["end"], run["payload"]
    assert first is not None, run["first"]
    assert end is not None, run["end"]
    assert len(payload) == end - first
    delivered = native_storage_pcm(run["taps"])
    offset = delivered.index(payload[0]) - first
    assert offset == 0, {"offset": offset, "first": first}
    assert payload == delivered[first:end]
    assert first == _PRESS - _STALL
