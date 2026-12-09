import {readFileSync} from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import {pathToFileURL} from 'node:url';

const directory=path.resolve(process.argv[2]??'src/therapy/server/static/capture-v62');
const {FrameClock}=await import(pathToFileURL(path.join(directory,'frame-clock.js')));
const {TurnLedger}=await import(pathToFileURL(path.join(directory,'turn-ledger.js')));
const moduleSource=readFileSync(path.join(directory,'render-batcher.js'),'utf8').replace(/^export /gm,'')+'\n'
  +readFileSync(path.join(directory,'render-worklet.js'),'utf8').replace(/^import .*$/m,'');

function run({name,pressMs,onlyFirst=false,firstZero=false,running=false,bulk=false}) {
  const ledger=new TurnLedger(),clock=new FrameClock({epoch:'C',rate:16000});
  const events=[],blocks=[],mappings=[],delayed=[];
  let now=0,Processor,initialPress;
  const scope={sampleRate:16000,currentFrame:0,
    AudioWorkletProcessor:class {constructor(){this.port={postMessage:message=>page(message)};}},
    registerProcessor:(_,Class)=>{Processor=Class;}};
  vm.runInNewContext(moduleSource,scope);
  const worklet=new Processor();
  function send(type,fields={}) {
    const effects=ledger.accept({type,...fields});
    for(const effect of effects){
      if(['sound','draft','not-recorded','publication','sealed','discarded'].includes(effect.type))events.push(effect);
      if(effect.type==='publication')send('published',{id:effect.id,revision:effect.revision});
    }
  }
  function page(message) {
    if(message.type==='render-frame')clock.observeBlock({...message,arrivedMs:now});
    if(message.type==='frame-mark'){
      const mapping=clock.receipt({...message,arrivedMs:now});
      mappings.push(structuredClone(mapping));
      send('frame-mapping',{markId:message.markId,frameMapping:mapping});
    }
  }
  const receiver={postMessage(batch){
    if(batch.type!=='render-batch')return;
    const input={source:1,rate:16000,frameEpoch:'C',sourceEpoch:'S',pcm:Int16Array.from(batch.pcm.subarray(0,batch.samples)),
      frameBlocks:Array.from(batch.frames.subarray(0,batch.filled),(firstFrame,i)=>({firstFrame,rawFirstFrame:batch.rawFrames[i],length:batch.lengths[i],present:!!batch.present[i]}))};
    if(bulk)delayed.push(input);else send('read',input);
    worklet.batcher.giveBack(batch);
  }};
  send('attach',{source:1,epoch:'E',atUs:20000,timeKind:'render',frameEpoch:'C',sourceEpoch:'S',tailUs:100000});
  worklet.port.onmessage({data:{port:receiver,source:1,frameEpoch:'C',sourceEpoch:'S',tailMs:100}});
  function key(type,ms){
    now=ms;
    const mapping=clock.map(ms,{markId:type,sourceEpoch:'S',postedMs:ms});
    if(type==='arm')initialPress=structuredClone(mapping);
    send(type,{id:'A',owner:'O',session:'s',pressUs:pressMs*1000,deliveredUs:pressMs*1000,atUs:ms*1000,mode:'hold',frameMapping:structuredClone(mapping)});
    if(type==='arm'){send('promote',{id:'A'});send('policy',{id:'A',granted:true});}
    worklet.port.onmessage({data:{frameMark:{epoch:'C',sourceEpoch:'S',markId:type},flush:true,...(type==='release'?{releaseFrames:mapping}:{})}});
  }
  function process(first){
    now=first/16;scope.currentFrame=first;
    const channel=Float32Array.from({length:128},(_,i)=>{
      const position=first+i;
      if(onlyFirst)return position>=4096&&position<4176?.5:0;
      return position>=(running?384:firstZero?4224:4096)&&position<10240?.5:0;
    });
    // This record precedes the batcher and contains only the independently generated input.
    blocks.push({first,length:channel.length,pcm:Array.from(channel,value=>Math.trunc(value<0?value*32768:value*32767))});
    worklet.process([[channel]]);
  }
  if(running){process(384);process(512);}
  key('arm',pressMs);
  if(onlyFirst)key('release',255);
  const first=running?640:4096;
  for(let frame=first;frame<=(onlyFirst?8192:14336);frame+=128){
    if(!onlyFirst&&frame===10240)key('release',640);
    process(frame);
  }
  worklet.port.onmessage({data:{end:true,source:1}});
  for(const input of delayed)send('read',input);
  send('input-barrier',{atUs:1000000});send('eof',{source:1});send('deadline',{id:'A',atUs:12000000});
  const expectedFirst=running?512:4096,expectedEnd=onlyFirst?5888:12032;
  const expected=blocks.filter(block=>block.first>=expectedFirst&&block.first<expectedEnd).flatMap(block=>block.pcm);
  const terminals=events.filter(effect=>['sealed','draft','not-recorded','discarded'].includes(effect.type)).map(effect=>{
    const publication=effect.type==='sealed'?events.find(row=>row.type==='publication'&&['id','revision','first','end','source'].every(key=>row[key]===effect[key])):null;
    return {type:effect.type,reason:effect.reason??null,first:effect.first??null,end:effect.end??null,
      publicationMatched:effect.type==='sealed'?!!publication:null,pcm:Array.from(effect.pcm??publication?.pcm??[])};
  });
  return {name,bulk,pressMs,releaseMs:onlyFirst?255:640,inputDelayFrames:onlyFirst?96:0,firstProcessFrame:running?384:4096,
    initialPress,mappings,expectedFirst,expectedEnd,expected,deliveredSpeech:expected.filter(Boolean).length,terminals,
    expectedKind:!firstZero&&!running&&pressMs===40?'draft':'sealed'};
}
const rows=[];
for(const bulk of [false,true])for(const spec of [
  {name:'only-speech-late',pressMs:40,onlyFirst:true},
  {name:'only-speech-fast',pressMs:250,onlyFirst:true},
  {name:'sounded-start-late',pressMs:40},
  {name:'sounded-start-fast',pressMs:250},
  {name:'silent-first-start-late',pressMs:40,firstZero:true},
  {name:'already-running',pressMs:40,running:true},
])rows.push(run({...spec,bulk,name:spec.name+(bulk?'-batched':'-direct')}));

function sourceEpochCase(name, {first, bindFrame, release, sourceAtPress, sourceAtRelease, last=first+4096, expectedEnd}) {
  const ledger = new TurnLedger();
  const clock = new FrameClock({epoch:'C',rate:16000});
  const raw = [], effects = [], receipts = [];
  let frame, Processor, workletAttached = false;
  const scope = {sampleRate:16000,currentFrame:0,
    AudioWorkletProcessor:class {constructor(){this.port={postMessage:message=>observe(message)};}},
    registerProcessor:(_,Class)=>{Processor=Class;}};
  vm.runInNewContext(moduleSource,scope);
  const worklet = new Processor({processorOptions:{frameEpoch:'C',sampleRate:16000}});

  function send(type, fields = {}) {
    for (const effect of ledger.accept({type,...fields})) {
      effects.push(effect);
      if (effect.type === 'publication') send('published',{id:effect.id,revision:effect.revision});
    }
  }
  function observe(message) {
    if (message.type === 'render-frame') clock.observeBlock({...message,arrivedMs:frame/16});
    if (message.type === 'frame-mark') {
      const mapping = clock.receipt({...message,arrivedMs:frame/16});
      receipts.push(mapping);
      send('frame-mapping',{markId:mapping.markId,frameMapping:mapping});
    }
  }
  const receiver = {postMessage(batch) {
    if (batch.type !== 'render-batch') return;
    const pcm = Int16Array.from(batch.pcm.slice(0,batch.samples));
    const frameBlocks = Array.from(batch.frames.slice(0,batch.filled),(firstFrame,i)=>({
      firstFrame,rawFirstFrame:batch.rawFrames[i],present:!!batch.present[i],length:batch.lengths[i],
    }));
    send('read',{source:1,frameEpoch:'C',sourceEpoch:'S',rate:16000,pcm,frameBlocks});
    worklet.batcher.giveBack(batch);
  }};
  function attachWorklet() {
    worklet.port.onmessage({data:{port:receiver,source:1,sourceEpoch:'S',frameEpoch:'C',tailMs:100}});
    workletAttached = true;
  }
  function bind() {
    send('attach',{source:1,epoch:'E',atUs:bindFrame*62.5,timeKind:'render',sourceEpoch:'S',frameEpoch:'C',tailUs:100000});
    if (!workletAttached) attachWorklet();
  }
  function gesture(type, atFrame, sourceEpoch) {
    const mapping = clock.map(atFrame/16,{markId:type,sourceEpoch,postedMs:atFrame/16});
    send(type,{id:'A',owner:'O',session:'s',mode:'hold',pressUs:240000,deliveredUs:240000,
      atUs:atFrame*62.5,frameMapping:structuredClone(mapping)});
    if (type === 'arm') {send('promote',{id:'A'});send('policy',{id:'A',granted:true});}
    worklet.port.onmessage({data:{sourceEpoch,frameMark:{markId:type,epoch:'C',sourceEpoch},flush:true,
      ...(type === 'release' ? {releaseFrames:mapping} : {})}});
  }

  if (sourceAtPress) attachWorklet();
  for (frame = sourceAtPress ? 3840 : 3584; frame <= last; frame += 128) {
    if (frame === 3840) gesture('arm',3840,sourceAtPress);
    if (frame === Math.ceil(release/128)*128) gesture('release',release,sourceAtRelease);
    if (frame === Math.ceil(bindFrame/128)*128) bind();
    if (workletAttached && frame < first) continue;
    scope.currentFrame = frame;
    if (frame < first) {worklet.process([[]]);continue;}
    const channel = Float32Array.from({length:128},(_,i)=>sourceAtRelease
      ? frame === first && i < 80 ? -(700+i)/32768 : 0
      : -.25-(i+frame)%79/256);
    raw.push(...Array.from(channel,value=>Math.trunc(value*32768)));
    worklet.process([[channel]]);
  }
  worklet.port.onmessage({data:{end:true,source:1,sourceEpoch:'S'}});
  send('input-barrier',{atUs:1000000});send('eof',{source:1});
  send('deadline',{id:'A',atUs:release*62.5+11000000});
  const publications = effects.filter(effect=>effect.type === 'publication');
  const terminals = effects.filter(effect=>['draft','not-recorded','sealed'].includes(effect.type));
  const terminal = terminals[0];
  const publication = publications.find(effect=>terminal && ['id','revision','first','end'].every(key=>effect[key] === terminal[key]));
  return {name,first,release,bindFrame,releaseReceipt:receipts.find(mark=>mark.markId === 'release'),
    deliveredSamples:raw.length,deliveredSpeech:raw.filter(Boolean).length,
    expected:raw.slice(0,expectedEnd-first),publicationCount:publications.length,
    draftSamples:effects.filter(effect=>effect.type === 'draft').reduce((total,e)=>total+(e.pcm?.length??e.raw?.pcm?.length??0),0),
    exactOwnInput:!!terminal?.pcm?.length && terminal.pcm.every((value,i)=>value===raw[(terminal.first??0)+i]),
    terminals:terminals.map(effect=>({type:effect.type,reason:effect.reason??null,first:effect.first??null,end:effect.end??null})),
    kept:Array.from(terminal?.pcm??publication?.pcm??[])};
}

rows.push(sourceEpochCase('released-in-null-epoch',{
  first:9728, bindFrame:9728, release:4080, sourceAtPress:null, sourceAtRelease:null,
  expectedEnd:9728,
}));
rows.push(sourceEpochCase('same-source-delayed-bind',{
  first:4096, bindFrame:4088, release:4080, sourceAtPress:'S', sourceAtRelease:'S',
  expectedEnd:5888,
}));
rows.push(sourceEpochCase('source-attached-during-hold',{
  first:4096, bindFrame:3968, release:6400, sourceAtPress:null, sourceAtRelease:'S',
  last:8064, expectedEnd:8192,
}));
process.stdout.write(JSON.stringify(rows));
