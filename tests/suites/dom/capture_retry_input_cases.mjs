import {readFileSync} from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import {pathToFileURL} from 'node:url';

const directory=path.resolve(process.argv[2]??'src/therapy/server/static/capture-v62');
const {TurnLedger}=await import(pathToFileURL(path.join(directory,'turn-ledger.js')));
const epoch={source:1,frameEpoch:'C',sourceEpoch:'S'};
const mapping=(frameLow,frameHigh=frameLow)=>({epoch:'C',sourceEpoch:'S',frameLow,frameHigh,lowerKnown:true,mappingValid:true});
const serialize=effect=>JSON.parse(JSON.stringify(effect,(_key,value)=>ArrayBuffer.isView(value)?Array.from(value):value));

function bus() {
  const ledger=new TurnLedger(),effects=[],input=[];let Processor,now=0;
  const scope={currentFrame:0,AudioWorkletProcessor:class {constructor(){this.port={postMessage(){}};}},registerProcessor:(_,Class)=>{Processor=Class;}};
  vm.runInNewContext(readFileSync(path.join(directory,'render-batcher.js'),'utf8').replace(/^export /gm,'')+'\n'
    +readFileSync(path.join(directory,'render-worklet.js'),'utf8').replace(/^import .*$/m,''),scope);
  const worker=new Processor();
  function feed(type,fields={}) {
    for(const effect of ledger.accept({type,...fields})){
      effects.push(effect);
      if(effect.type==='publication')feed('published',{id:effect.id,revision:effect.revision});
    }
  }
  const receiver={postMessage(batch){
    if(batch.type==='render-end'){feed('eof',{source:1,dropped:batch.dropped});return;}
    if(batch.type!=='render-batch')return;
    feed('read',{...epoch,rate:16000,pcm:Int16Array.from(batch.pcm.subarray(0,batch.samples)),dropped:batch.dropped,
      frameBlocks:Array.from(batch.frames.subarray(0,batch.filled),(firstFrame,i)=>({firstFrame,rawFirstFrame:batch.rawFrames[i],length:batch.lengths[i],present:!!batch.present[i]}))});
    worker.batcher.giveBack(batch);
  }};
  worker.port.onmessage({data:{port:receiver,...epoch,tailMs:100}});
  feed('attach',{...epoch,epoch:'E',atUs:0,timeKind:'render',tailUs:100000});
  for(now=8;now<=1400;now+=8){
    if(now===400){feed('arm',{id:'A',owner:'O',session:'s',mode:'hold',pressUs:400000,deliveredUs:400000,frameMapping:mapping(6144,6272)});feed('promote',{id:'A'});feed('policy',{id:'A',granted:true});}
    if(now===1000)feed('release',{id:'A',atUs:1000000,frameMapping:mapping(15744,15872)});
    const absent=now>600&&now<=760,firstFrame=now*16-128;
    // Each present frame carries its own position: -(frame+1), and a genuine zero every 97th frame.
    const channel=absent?null:Float32Array.from({length:128},(_,i)=>(firstFrame+i)%97===0?0:-(firstFrame+i+1)/32768);
    // Record the actual present bus before the batcher can fill absent callbacks.
    if(channel)input.push({firstFrame,pcm:Array.from(channel,value=>value*32768)});
    scope.currentFrame=firstFrame;worker.process(channel?[[channel]]:[[]]);
  }
  worker.port.onmessage({data:{end:true,source:1}});feed('input-barrier',{atUs:2000000});
  const stored=effects.find(effect=>effect.type==='draft');
  const expected=input.filter(block=>block.firstFrame>=6144&&block.firstFrame<17664).flatMap(block=>block.pcm);
  return {name:'absent-middle-bus',effects:[serialize(stored)],expected,missingCallbacks:20};
}

function checkpoint(kind) {
  const ledger=new TurnLedger(),snapshots=[];let frame=0;
  function feed(type,fields={}) {
    for(const effect of ledger.accept({type,...fields}))if(effect.type==='checkpoint'){
      snapshots.push(serialize(effect));feed('checkpoint-ack',{id:effect.id,checkpointRevision:effect.revision,committed:true});
    }
  }
  function read(raw=frame){const firstFrame=frame;frame+=128;feed('read',{...epoch,rate:16000,
    pcm:Int16Array.from({length:128},(_,i)=>(firstFrame+i)%30000+1),frameBlocks:[{firstFrame,rawFirstFrame:raw,length:128,present:true}]});}
  const to=end=>{while(frame<end)read();};
  feed('attach',{...epoch,epoch:'E',atUs:0,timeKind:'render',tailUs:100000});
  const press=kind==='wide'?7680:2048;
  to(press);feed('arm',{id:'A',owner:'O',session:'s',mode:'hold',pressUs:press*62.5,deliveredUs:press*62.5,
    frameMapping:mapping(kind==='wide'?0:press-128,press)});feed('promote',{id:'A'});feed('policy',{id:'A',granted:true});
  to(press+896);
  if(['pending','failed'].includes(kind))read(frame-128);
  feed('checkpoint',{id:'A',atUs:frame*62.5});
  if(kind==='failed'){read(frame-128);feed('checkpoint',{id:'A',atUs:frame*62.5});}
  return {name:kind,effects:snapshots,expectedRetry:kind==='proved'};
}
process.stdout.write(JSON.stringify([bus(),...['wide','pending','failed','proved'].map(checkpoint)]));
