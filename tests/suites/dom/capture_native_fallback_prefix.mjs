import assert from 'node:assert/strict';
import {test} from 'node:test';
import {NativeFrameAssembler} from '../../../src/therapy/server/static/capture-v62/native-frame-marker.js';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';

function capturePrefix({relay=false,absentPrefix=true,lateAbsent=false,rawMarkedPrefix=false}){
  const ledger=new TurnLedger(),effects=[],blocks=[],blockSize=128;
  const put=event=>effects.push(...ledger.accept(event));
  const mark=frame=>(frame+1)/2**24;
  put({type:'attach',source:1,timeKind:'render',frameEpoch:'page',sourceEpoch:'microphone',
    epoch:'owner',rate:16000,tailUs:100000,atUs:0,nativeFrames:true,...(relay?{relayTimeOriginUs:0}:{})});
  const assembler=new NativeFrameAssembler({frameEpoch:'page',sourceEpoch:'microphone',anchor:0,sourceAnchor:relay?0:null,
    onRead(channel,frameBlocks){
      blocks.push(...frameBlocks.map(({firstFrame,present})=>({firstFrame,present})));
      put({type:'read',source:1,rate:16000,pcm:Int16Array.from(channel,sample=>sample*32768),
        frameEpoch:'page',sourceEpoch:'microphone',frameBlocks});
    },
    onPadding:blocks=>put({type:'frame-padding',source:1,frameEpoch:'page',sourceEpoch:'microphone',blocks})});
  const raw=[];
  if(relay)put({type:'native-raw-span',source:1,first:0,end:rawMarkedPrefix||!absentPrefix?1152:768,
    timestampUs:absentPrefix&&!rawMarkedPrefix?24000:0,clockEndUs:72000,rate:16000,losses:[],timestampRealm:'page',realmTransitions:0,
    observedUs:72000,readAtUs:72000});
  for(let n=0;n<9;n++){
    const firstFrame=n*blockSize,present=(!absentPrefix||n>=3)&&(!lateAbsent||n!==6);
    assembler.block({epoch:'page',sourceEpoch:'microphone',firstFrame,rawFirstFrame:firstFrame,length:blockSize,present});
    const pcm=Float32Array.from({length:blockSize},(_,i)=>present&&n>=5?-(firstFrame+i-639)/32768:0);
    raw.push(...Int16Array.from(pcm,sample=>sample*32768));
    assembler.push(pcm,Float32Array.from({length:blockSize},(_,i)=>mark(firstFrame+i)),
      relay?Float32Array.from({length:blockSize},(_,i)=>rawMarkedPrefix?mark(firstFrame+i):present?mark(firstFrame+i-(absentPrefix?384:0)):0):null);
  }
  put({type:'arm',id:'voice',owner:'owner',session:'session',mode:'auto',pressUs:40000,deliveredUs:48000,pressSample:relay&&!rawMarkedPrefix?256:640});
  put({type:'promote',id:'voice'});put({type:'policy',id:'voice',granted:true});
  put({type:'release',id:'voice',atUs:72000,releaseSample:relay&&!rawMarkedPrefix?768:1152});
  return {effects,blocks,raw};
}

for(const relay of [false,true]){
  test(`F15-3 ${relay?'relayed control':'unrelayed two-channel fallback'} excludes pre-input absent blocks`,()=>{
    const {effects,blocks,raw}=capturePrefix({relay});
    const publication=effects.find(effect=>effect.type==='publication');
    assert.ok(publication,'an intact spoken take publishes after the absent prefix');
    assert.equal(effects.some(effect=>effect.type==='draft'),false,'pre-input absence is not an owned loss');
    assert.equal(publication.first,relay?0:384);assert.equal(publication.end,relay?768:1152);
    assert.deepEqual(Array.from(publication.pcm),raw.slice(384),'all first-present zero PCM and speech stay exact');
    assert.deepEqual(Array.from(publication.pcm.slice(0,256)),Array(256).fill(0),'present silence belongs to the take');
    assert.deepEqual(blocks[relay?0:3],{firstFrame:384,present:true});
  });
}

test('F15-3 unrelayed fallback retains absent blocks after present liveness as loss',()=>{
  const {effects,raw}=capturePrefix({lateAbsent:true});
  assert.equal(effects.some(effect=>effect.type==='publication'),false,'a post-liveness absence cannot publish cleanly');
  const draft=effects.find(effect=>effect.type==='draft');assert.ok(draft);
  assert.equal(draft.reason,'producer_drop');assert.equal(draft.continuity,'unconfirmed');
  assert.equal(draft.first,384);assert.equal(draft.end,1152);
  assert.deepEqual(draft.missingPcm,[{first:384,end:512}],'only the later absent block is counted as owned loss');
  assert.deepEqual(Array.from(draft.pcm),raw.slice(384));
});

test('F15-3 unrelayed fallback with present input from attach keeps its full silent look-back',()=>{
  const {effects,raw}=capturePrefix({absentPrefix:false});
  const publication=effects.find(effect=>effect.type==='publication');assert.ok(publication);
  assert.equal(publication.first,0);assert.equal(publication.end,1152);
  assert.deepEqual(Array.from(publication.pcm),raw,'presence is independent of sample amplitude');
});


test('F16 relayed raw source with positive markers keeps owned absent-prefix loss',()=>{
  const {effects,raw}=capturePrefix({relay:true,rawMarkedPrefix:true});
  const draft=effects.find(effect=>effect.type==='draft');assert.ok(draft);
  assert.equal(effects.some(effect=>effect.type==='publication'),false);
  assert.equal(draft.reason,'producer_drop');assert.equal(draft.first,0);assert.equal(draft.end,1152);
  assert.equal(draft.rawCapture.rate,16000,'the ledger has the raw relay as well as source markers');
  assert.deepEqual(draft.missingPcm,[{first:0,end:384}]);
  assert.deepEqual(Array.from(draft.pcm),raw);
});
