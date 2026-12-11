import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_CORE = Path(__file__).parents[3] / "src/therapy/server/static/capture-v62/capture-core.js"

_RUN = r"""
import {MessageChannel} from 'node:worker_threads';
const [url, rateText, originText] = process.argv.slice(1);
const rate=Number(rateText), origin=Number(originText), width=Math.round(rate/20);
const {createCaptureCore}=await import(url);
const effects=[];
const core=createCaptureCore({host:'test',post(message){
  if(message.type==='effect')effects.push(message.effect);
}});
const {port1,port2}=new MessageChannel();
core.receive({type:'attach',source:1,epoch:'e',timeKind:'render',rate,port:port1,
  frameEpoch:'f',sourceEpoch:'s',tailUs:100000,atUs:0});
let sequence=0;
for(let first=0;first<87*width;first+=128){
  const pcm=Int16Array.from({length:128},(_,i)=>
    first+i>=59*width && first+i<62*width ? Math.round(8192*Math.sin(2*Math.PI*440*(first+i)/rate)):0);
  port1.onmessage({data:{type:'render-batch',protocolVersion:4,sequence:++sequence,
    pcm,samples:128,filled:1,frames:Float64Array.of(origin+first),
    lengths:Uint32Array.of(128),present:Uint8Array.of(1),frameEpoch:'f',sourceEpoch:'s'}});
}
core.receive({type:'detach',source:1});
port2.close();
console.log(JSON.stringify({rate,origin,width,detector:effects.filter(e=>e.type==='detector'),
  faults:effects.filter(e=>e.type==='fault')}));
"""


@pytest.mark.parametrize(("rate", "origin"), [(16000, 0), (44100, 256), (48000, 1536)])
def test_quiet_endpoint_uses_the_first_complete_sample_window(rate: int, origin: int) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    result = subprocess.run(
        [node, "--input-type=module", "-e", _RUN, _CORE.as_uri(), str(rate), str(origin)],
        capture_output=True, text=True, check=False, timeout=20,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    observed = json.loads(result.stdout)
    print("ENDPOINT_SAMPLE_BOUNDARY", observed)
    assert not observed["faults"], observed
    onset, endpoint = observed["detector"]
    assert onset["edge"] == "onset", observed
    assert onset["sample"] == 60 * observed["width"], observed
    if rate == 48000:
        assert onset["nativeUs"] == 3029333.3333333335, observed
    assert endpoint["edge"] == "endpoint", observed
    assert endpoint["sample"] == 86 * observed["width"], observed
    if rate == 48000:
        assert endpoint["nativeUs"] == 4329333.333333334, observed
