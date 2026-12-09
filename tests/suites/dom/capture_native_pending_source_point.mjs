import assert from 'node:assert/strict';
import {test} from 'node:test';
import {NativeFrameAssembler} from '../../../src/therapy/server/static/capture-v62/native-frame-marker.js';
const MOD=2**24;
const tags=(first,length)=>Float32Array.from({length},(_,i)=>((first+i)%MOD+1)/MOD);
for(const anchor of [0,8192])for(const delay of [0,160,480,1600]){
  test(`pending source point at ${delay} frames after anchor ${anchor} is a read-only copy`,()=>{
    let reads=0;
    const adapter=new NativeFrameAssembler({frameEpoch:'f',sourceEpoch:'s',anchor,sourceAnchor:0,onRead(){reads++;}});
    assert.equal(typeof adapter.sourcePoint,'function');
    assert.equal(adapter.sourcePoint(),undefined,'an attach hint establishes no source/frame pair');
    if(delay)adapter.push(new Float32Array(delay),tags(anchor,delay),new Float32Array(delay));
    assert.equal(adapter.sourcePoint(),undefined,'padding alone establishes no source/frame pair');
    adapter.push(Float32Array.of(0.5),tags(anchor+delay,1),tags(0,1));
    const pending=adapter.pendingSamples,point=adapter.sourcePoint();
    assert.deepEqual(point,{frame:anchor+delay,sourceSample:0});
    point.frame=-1;point.sourceSample=-1;
    assert.deepEqual(adapter.sourcePoint(),{frame:anchor+delay,sourceSample:0});
    assert.equal(adapter.pendingSamples,pending);
    assert.equal(reads,0,'queries neither drain nor publish a partial quantum');
  });
}
