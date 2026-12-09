import path from 'node:path';
import {pathToFileURL} from 'node:url';
const directory=path.resolve(process.argv[2]??'src/therapy/server/static/capture-v62');
const {TurnLedger}=await import(pathToFileURL(path.join(directory,'turn-ledger.js')));
const terminal=new Set(['sealed','draft','overlap','discarded','not-recorded','refused']);
const epoch={source:1,frameEpoch:'C',sourceEpoch:'S'};
function run(name,{end=9728,zero=false,lateCancel=false}) {
  const ledger=new TurnLedger(),effects=[],throws=[],queue=[];let sequence=0,now=0;
  const plan=(at,label,fn)=>queue.push({at,label,fn,order:++sequence});
  function send(type,fields={}){
    const found=ledger.accept({type,...fields});
    for(const effect of found){
      effects.push({...effect,at:now});
      if(effect.type==='publication')send('published',{id:effect.id,revision:effect.revision});
    }
  }
  function key(id,type,frame,invalid=false){
    const markId=id+type,low=frame-128;
    const pending={epoch:'C',sourceEpoch:'S',markId,frameLow:low,lowerKnown:true,mappingValid:false,mappingPending:true};
    plan(frame,type+' '+id,()=>{
      send(type,{id,owner:'o',session:'s',mode:'hold',pressUs:frame*62.5,deliveredUs:frame*62.5,atUs:frame*62.5,frameMapping:pending});
      if(type==='arm'){send('promote',{id});send('policy',{id,granted:true});}
    });
    plan(frame+1,'mapping '+markId,()=>send('frame-mapping',{markId,frameMapping:{...pending,mappingPending:false,
      ...(invalid?{reason:'frame-pair-inconsistent'}:{mappingValid:true,frameHigh:frame})}}));
  }
  send('attach',{...epoch,epoch:'E',timeKind:'render',tailUs:100000,atUs:0});
  key('A','arm',2048);key('A','release',4096,true);key('B','arm',4224,true);key('B','release',7168);
  for(let firstFrame=0;firstFrame<end;firstFrame+=128)plan(firstFrame+128,'read',()=>send('read',{...epoch,rate:16000,
    pcm:Int16Array.from({length:128},(_,i)=>zero?0:1+(17*(firstFrame+i)+73)%29957),
    frameBlocks:[{firstFrame,rawFirstFrame:firstFrame,length:128,present:true}]}));
  plan(end+2,'EOF',()=>send('eof',{...epoch,processedThrough:end}));
  for(const [id,delta] of [['A',0],['B',1]]){
    plan(190000+delta,'hard deadline '+id,()=>send('deadline',{id,atUs:now*62.5}));
    plan(380000+delta,'proposal deadline '+id,()=>{
      const proposal=effects.findLast(effect=>effect.type==='publication'&&effect.id===id);
      if(proposal)send('proposal-deadline',{id,proposalRevision:proposal.revision,atUs:now*62.5});
    });
  }
  if(lateCancel)plan(400000,'stale cancel B',()=>send('cancel',{id:'B',atUs:now*62.5}));
  while(queue.length){
    queue.sort((a,b)=>a.at-b.at||a.order-b.order);const event=queue.shift();now=event.at;
    try{event.fn();}catch(error){throws.push({event:event.label,at:now,error:String(error)});}
  }
  const outcomes=Object.fromEntries(['A','B'].map(id=>[id,effects.filter(effect=>terminal.has(effect.type)&&(effect.ids??[effect.id]).includes(id)).map(effect=>({type:effect.type,at:effect.at}))]));
  const sent=new Set(),duplicates=[];
  for(const effect of effects.filter(effect=>effect.type==='sealed')){
    for(let i=effect.first;i<effect.end;i++){
      const position=effect.source+':'+i;
      if(sent.has(position))duplicates.push(position);sent.add(position);
    }
  }
  return {name,throws,outcomes,duplicateSentSamples:duplicates,eofFrame:end,hardDeadline:190001,proposalDeadline:380001};
}
process.stdout.write(JSON.stringify([
  run('unmapped-pair-EOF-before-tail',{end:7424}),
  run('unmapped-silent-pair-EOF',{zero:true}),
  run('unmapped-sounded-pair-stale-cancel',{lateCancel:true}),
]));
