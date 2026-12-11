(() => {
  function input(TurnLedger) {
    const ledger=new TurnLedger(), effects=[], samples=[];
    const epoch='unknown-card-input', sourceEpoch='unknown-card-source';
    let frame=0, mark=0;
    const send=(type, data={}) => {
      const out=ledger.accept({type,...data});
      effects.push(...out);
      for(const e of out) if(e.type==='publication') send('published',{id:e.id,revision:e.revision});
      return out;
    };
    const mapped=(type,id,at,pending=false) => {
      const mapping={epoch,sourceEpoch,markId:`card-mark:${++mark}`,rate:16000,blockFrames:128,
        mappingValid:!pending,mappingPending:pending,frameLow:at*16,frameHigh:pending?undefined:at*16};
      send(type,{id,...(type==='arm'?{pressUs:at*1000,deliveredUs:at*1000,owner:'o',session:'s',mode:'hold'}:{atUs:at*1000}),frameMapping:mapping});
      return mapping;
    };
    const feed=until => {
      while(frame<until*16) {
        const pcm=Int16Array.from({length:128},(_,i)=>1+(frame+i)%29999);
        samples.push(...pcm);
        send('read',{source:1,rate:16000,frameEpoch:epoch,sourceEpoch,
          frameBlocks:[{firstFrame:frame,length:128,present:true}],pcm});
        frame+=128;
      }
    };
    const arm=(id,at,pending=false) => {
      const mapping=mapped('arm',id,at,pending);
      send('promote',{id});send('policy',{id,granted:true});return mapping;
    };
    const exact=(part,first,end) => {
      if(!part || part.first!==first || part.end!==end || part.pcm.length!==end-first
        || !part.pcm.every((v,i)=>v===samples[first+i])) throw Error(`Card input PCM differs from [${first},${end})`);
    };
    const card=(i) => {
      const start=800+i*800, a=`A${i}`,b=`B${i}`;
      feed(start);arm(a,start);feed(start+200);
      const end=mapped('release',a,start+200,true);
      const press=arm(b,start+205,true);
      for(const mapping of [end,press]) send('frame-mapping',{markId:mapping.markId,
        frameMapping:{...mapping,mappingPending:false,mappingValid:false,reason:'test-unbracketed'}});
      feed(start+440);mapped('release',b,start+440);feed(start+640);
      send('input-barrier',{atUs:(start+700)*1000});
      send('deadline',{id:a,atUs:(start+700)*1000});
      const cards=effects.filter(e=>e.type==='overlap'&&e.ids.includes(a));
      if(cards.length!==1 || cards[0].ids.join(',')!==`${a},${b}`) throw Error('Both unmapped ownership bounds need one card');
      const result=cards[0], first=start*16;
      const release=(start+440)*16;
      const containing=Math.floor(release/128)*128;
      const limit=Math.ceil((containing+128+1600)/128)*128;
      let next=first, contested=false;
      for(const part of result.parts) {
        if(part.first!==next || !part.candidates.length || part.candidates.some(id=>id!==a&&id!==b))
          throw Error('Unknown card candidates or union are wrong');
        contested ||= part.candidates.includes(a)&&part.candidates.includes(b);
        exact(part,next,part.end);next=part.end;
      }
      if(next!==limit || !contested) throw Error('Unknown card must carry its inclusive input union once');
      if(effects.some(e=>e.id===a||e.id===b ? ['publication','sealed','draft','not-recorded'].includes(e.type):false))
        throw Error('Unknown card is the only audio outcome for each hold');
      return result;
    };
    const ninth=() => {
      feed(7200);arm('ninth',7200);feed(7600);mapped('release','ninth',7600);feed(7856);
      send('input-barrier',{atUs:7900000});
      const rows=effects.filter(e=>e.id==='ninth');
      const publication=rows.find(e=>e.type==='publication'),sealed=rows.find(e=>e.type==='sealed');
      if(!publication||!sealed||rows.filter(e=>e.type==='publication').length!==1
        || [publication.id,publication.revision,publication.first,publication.end].join(',')
          !==[sealed.id,sealed.revision,sealed.first,sealed.end].join(',')) throw Error('Later hold must seal its own publication');
      exact(publication,115200,123392);
      return {ninth:rows.map(e=>e.type),exact:true};
    };
    send('attach',{source:1,epoch:'e',atUs:0,timeKind:'render',frameEpoch:epoch,sourceEpoch,rate:16000,tailUs:100000});
    const released = id => {
      const before=effects.length;
      mapped('arm',id,frame/16);
      if(!effects.slice(before).some(e=>e.type==='armed'&&e.id===id))
        throw Error(`Released quarantine still refuses ${id}`);
      mapped('cancel',id,frame/16);
    };
    return {send,effects,card,ninth,released};
  }
  return {
    capacity(TurnLedger) {
      const source=input(TurnLedger);
      for(let i=0;i<8;i++)source.card(i);
      return {cards:8,...source.ninth()};
    },
    async discard({TurnLedger,CaptureRuntime,RecoveryStore}) {
      const source=input(TurnLedger),store=new RecoveryStore(),route=()=>({owner:'o',session:'s'});
      const runtime=new CaptureRuntime({store,route,legacy:Promise.resolve([]),onEffect(){}});
      const listeners=new Set();
      const worker={addEventListener(type,callback){if(type==='message')listeners.add(callback);},
        removeEventListener(type,callback){listeners.delete(callback);},postMessage(event){
          // capture-core owns enable-checkpoints; the ledger does not receive it.
          if(event.type!=='enable-checkpoints')source.send(event.type,event);
        },terminate(){}};
      const post=effect=>{for(const listener of listeners)listener({data:{type:'effect',effect}});};
      let discarded=0;const cardChecks=[];
      try {
        await runtime.ready;runtime.graph({worker,admit:()=>true,requestFrame(){}});post({type:'ready'});
        for(let i=0;i<8;i++) {
          const card=source.card(i);cardChecks.push({ids:card.ids,exact:true});post(card);
          const kept=store.items()[0];
          if(kept){
            store.discard(kept.record.id);if(!store.items().length)discarded++;await store.flush();
            // A page never reuses a hold id; re-arm publicly proves its quarantine was lifted.
            for(const id of card.ids)source.released(id);
          }
        }
        return {discarded,cardChecks,...source.ninth()};
      } finally {runtime.close();store.close();}
    },
  };
})()
