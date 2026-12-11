(TurnLedger, name, {frameClock = true} = {}) => {
  const cases = {
  "N3 worklet drop on the quantum at release + T": {
    "lagUs": 40000,
    "attachUs": 0,
    "pressUs": 800000,
    "releaseUs": 1200000,
    "exit": "release",
    "end": "none",
    "endUs": 0,
    "successor": null,
    "drop": {
      "atUs": 1260000,
      "quanta": 3,
      "atEnd": false
    }
  },
  "R48-7 worklet forward render step before the release": {
    "lagUs": 0,
    "attachUs": 0,
    "pressUs": 800000,
    "releaseUs": 1000000,
    "exit": "release",
    "end": "none",
    "endUs": 0,
    "successor": null,
    "jump": {
      "atUs": 992000,
      "ms": 120
    }
  },
  "seed 1:9": {
    "lagUs": 10000,
    "attachUs": 0,
    "pressUs": 800000,
    "exit": "release",
    "releaseUs": 1200000,
    "jump": {
      "atUs": 1000000,
      "ms": 31
    },
    "end": "none",
    "endUs": 1600000,
    "successor": {
      "gapMs": 60,
      "holdMs": 100
    },
    "quiet": [
      [
        1290000,
        1000000000000
      ]
    ]
  },
  "seed 3:135": {
    "lagUs": 40000,
    "attachUs": 0,
    "pressUs": 800000,
    "exit": "release",
    "releaseUs": 1200000,
    "drop": {
      "atUs": 1260000,
      "quanta": 3,
      "atEnd": false
    },
    "end": "none",
    "endUs": 1190000,
    "successor": null
  },
  "seed 3:165": {
    "lagUs": 0,
    "attachUs": 0,
    "pressUs": 800000,
    "exit": "release",
    "releaseUs": 1000000,
    "drop": {
      "atUs": 800000,
      "quanta": 3,
      "atEnd": false
    },
    "end": "eof",
    "endUs": 800000,
    "successor": null
  },
  "seed 3:262": {
    "lagUs": 4000,
    "attachUs": 200000,
    "pressUs": 800000,
    "exit": "hide",
    "releaseUs": 1000000,
    "drop": {
      "atUs": 900000,
      "quanta": 1,
      "atEnd": false
    },
    "end": "none",
    "endUs": 1000000,
    "successor": {
      "gapMs": 60,
      "holdMs": 230
    },
    "quiet": [
      [
        0,
        1090000
      ]
    ]
  },
  "seed 3:271": {
    "lagUs": 0,
    "attachUs": 0,
    "pressUs": 800000,
    "exit": "release",
    "releaseUs": 1000000,
    "drop": {
      "atUs": 900000,
      "quanta": 1,
      "atEnd": true
    },
    "end": "eof",
    "endUs": 800000,
    "successor": null
  },
  "seed 3:304": {
    "lagUs": 0,
    "attachUs": 80000,
    "pressUs": 800000,
    "exit": "release",
    "releaseUs": 1000000,
    "end": "eof",
    "endUs": 800000,
    "successor": null
  }
};
  const s = cases[name];
  if (!s) throw Error('unknown physical frame input');
  const ledger = new TurnLedger(), input = [], positions = [], effects = [], queue = [];
  const holds = [{id:'A',p:s.pressUs,r:s.releaseUs,exit:s.exit}];
  if (s.successor && s.exit !== 'hide') holds.push({id:'B',p:s.releaseUs+s.successor.gapMs*1000,
    r:s.releaseUs+(s.successor.gapMs+s.successor.holdMs)*1000,exit:'release'});
  const mapping = us => ({epoch:'eight-physical',rate:16000,mappingValid:true,
    frameLow:Math.floor(us/62.5),frameHigh:Math.ceil(us/62.5),widthFrames:Math.ceil(us/62.5)-Math.floor(us/62.5),blockFrames:128});
  let revision=0;
  const send = (type, data={}) => {
    const e={type,...data};
    if (['arm','release','interrupt','draft','cancel'].includes(type)) e.revision=++revision;
    const key=type==='arm'?data.pressUs:data.atUs;
    if (frameClock && Number.isFinite(key)) e.frameMapping=mapping(key);
    const out=ledger.accept(e); effects.push(...out);
    for (const effect of out) if (effect.type==='publication') send('published',{id:effect.id,revision:effect.revision});
  };
  const at=(t,run)=>queue.push({t,run,order:queue.length});
  at(s.attachUs,()=>send('attach',{source:1,epoch:'eight',atUs:s.attachUs,timeKind:'render',tailUs:100000,
    ...(frameClock?{frameEpoch:'eight-physical'}:{})}));
  for (const h of holds) {
    at(h.p,()=>{send('arm',{id:h.id,owner:'physical-owner',session:'physical-session',mode:'hold',pressUs:h.p,deliveredUs:h.p});
      send('promote',{id:h.id});send('policy',{id:h.id,granted:true});});
    at(h.r,()=>send(h.exit==='hide'?'interrupt':h.exit,{id:h.id,atUs:h.r}));
  }
  let pendingDrops=0;
  const end=s.end==='eof'?s.endUs:Infinity;
  const feedUntil=Math.max(...holds.map(h=>h.r))+700000;
  for (let cap=Math.ceil(s.attachUs/8000)*8000;cap<Math.min(end,feedUntil);cap+=8000) {
    const first=Math.round(cap/62.5), contextFrame=Math.round((cap+s.lagUs)/62.5);
    const lost=s.drop && cap>=s.drop.atUs && cap<s.drop.atUs+s.drop.quanta*8000;
    at(cap+8000+s.lagUs,()=>{
      if (lost) {
        pendingDrops++;
        if(frameClock)send('frame-gap',{source:1,frameEpoch:'eight-physical',firstFrame:contextFrame,length:128});
        return;
      }
      const pcm=Int16Array.from({length:128},(_,i)=>
        (s.quiet??[]).some(([a,b])=>(first+i)*62.5>=a && (first+i)*62.5<b)?0:(first+i)%30000+1);
      input.push(...pcm);positions.push(...Array.from({length:128},(_,i)=>first+i));
      const step=s.jump && cap>=s.jump.atUs?s.jump.ms*1000:0;
      send('read',{source:1,rate:16000,pcm,dropped:pendingDrops,...(frameClock?
        {frameEpoch:'eight-physical',frameBlocks:[{firstFrame:contextFrame,length:128,present:true}]}:
        {renderUs:[cap+8000+s.lagUs+step]})});
      pendingDrops=0;
    });
  }
  if(s.end==='eof')at(end+s.lagUs+8002,()=>send('eof',{source:1,dropped:pendingDrops}));
  for(const e of queue.sort((a,b)=>a.t-b.t || a.order-b.order))e.run();
  send('input-barrier',{atUs:9000000});
  for(const h of holds)send('deadline',{id:h.id,atUs:12000000});
  const terminal=effects.filter(e=>['sealed','draft','overlap','not-recorded'].includes(e.type));
  for(const e of effects)for(const part of e.parts??(e.raw?[e.raw]:e.pcm?[e]:[])) {
    if(part.pcm.length!==part.end-part.first)throw Error('physical payload length');
    for(let i=part.first;i<part.end;i++)if(part.pcm[i-part.first]!==input[i])throw Error('physical input PCM differs at '+i);
  }
  return {terminal,effects,input,positions,holds};
}
