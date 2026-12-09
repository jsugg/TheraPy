import assert from 'node:assert/strict';
import path from 'node:path';
const {TurnLedger}=await import(path.resolve(process.argv[2]??'src/therapy/server/static/capture-v62/turn-ledger.js'));
const identity={source:1,frameEpoch:'C',sourceEpoch:'S'};
const mapping=(frameLow,frameHigh)=>({epoch:'C',sourceEpoch:'S',frameLow,frameHigh,lowerKnown:true,mappingValid:true});
const start=1920,cap=start+32768,release=cap-1792;
const tags=(a,b)=>Int16Array.from({length:b-a},(_,i)=>(a+i)%30000+1);
const serialize=x=>JSON.parse(JSON.stringify(x,(_,v)=>ArrayBuffer.isView(v)?Array.from(v):v));
function run(schedule){
 const ledger=new TurnLedger(),effects=[];let firstFrame=0;
 const emit=(type,fields={})=>{
  for(const effect of ledger.accept({type,...fields})){
   if(effect.type==='publication')emit('published',{id:'A',revision:effect.revision});
   if(['not-recorded','sealed','draft','publication','checkpoint'].includes(effect.type))effects.push(effect);
  }
 };
 function read(skew=0){
  const frame=firstFrame;firstFrame+=128;
  emit('read',{...identity,rate:16000,pcm:tags(frame,firstFrame),
    frameBlocks:[{length:128,firstFrame:frame,rawFirstFrame:frame-skew,present:true}]});
 }
 emit('attach',{...identity,epoch:'E',atUs:0,timeKind:'render',tailUs:100000});
 while(firstFrame<2048)read();
 emit('arm',{id:'A',owner:'O',session:'s',mode:'hold',pressUs:128000,deliveredUs:128000,frameMapping:mapping(start,2048)});
 emit('promote',{id:'A'});emit('policy',{id:'A',granted:true});
 while(firstFrame<release)read();
 if(schedule==='send')emit('release',{id:'A',atUs:release*62.5,frameMapping:mapping(release-128,release)});
 while(firstFrame<cap)read();
 if(schedule!=='control')read(128);
 if(schedule==='send')emit('input-barrier',{atUs:4000000});
 else emit('checkpoint',{id:'A',atUs:firstFrame*62.5});
 const chosen=effects.find(e=>e.type===(schedule==='send'?'publication':'checkpoint'));
 assert(chosen,schedule);
 assert.deepEqual(chosen.pcm??chosen.raw.pcm,tags(start,cap));
 return {schedule,start,end:cap,fault:schedule==='control'?null:cap,checkedAt:firstFrame,publication:chosen.type==='publication'?[chosen.first,chosen.end]:null,safe:chosen.safe??null,effects:[serialize(chosen)]};
}
process.stdout.write(JSON.stringify(['control','checkpoint','send'].map(run)));
