(TurnLedger) => {
  const ledger=new TurnLedger(), effects=[];
  const send=event=>effects.push(...ledger.accept(event));
  const labels=[0,10000,20000,20000,30000,40000,50000,60000,60000,73000,80000,89000,100000,100000,110000,121000,130000,140000,140000,150000,161000,173000,179000,180000,191000,199000,209000,222000,222000,232000,239000,251000,260000,260000,270000,280000,290000,301000,301000,310000,324000,329000,342000,342000,350000,362000,371000,380000,380000,390000,400000,410000,424000,424000,430000,441000,449000,460000,460000,471000,483000,493000,499000,500000,512000,520000,531000,539000,539000,549000,560000,570000,580000,580000,589000,599000,610000,620000,620000,630000,640000,649000,659000,659000,670000,680000,690000,700000,700000,714000,720000,729000,742000,742000,749000,759000,772000,780000,780000,792000,800000,809000,820000,820000,829000,839000,849000,860000,860000,873000,880000,890000,900000,900000,909000,922000,929000,939000,939000,950000,960000,972000,980000,980000,990000,1000000,1009000,1022000,1022000,1030000,1041000,1050000,1060000,1060000];
  const input=new Int16Array(17152);
  for(const [first,value,count,step] of [[0,0,736,0],[736,-481,960,-1],[1696,0,160,0],[1856,-1441,15296,-1]]) {
    for(let i=0;i<count;i++)input[first+i]=value+i*step;
  }
  for(const event of [{"type":"attach","discardedFrames":null,"atUs":-3500,"epoch":"E","timeKind":"render","tailUs":100000,"engine":"chromium","rate":16000,"baseLatencyUs":10000,"inputLatencyUs":10000,"source":1},{"type":"arm","id":"A","mode":"manual","pressUs":-4200.25,"deliveredUs":-4200.25,"owner":"owner","session":"S","revision":1},{"type":"promote","id":"A","mode":"hold","revision":2},{"type":"policy","id":"A","granted":true,"atUs":-2800,"revision":3}])send(event);
  for(let q=0;q<labels.length;q++) {
    if(q*128===14464)send({type:"interrupt",atUs:953699.75,physicalFrame:q*128,revision:4});
    send({type:"read",source:1,rate:16000,renderUs:[labels[q]],pcm:input.slice(q*128,(q+1)*128),dropped:0});
  }
  send({type:"eof",source:1,dropped:0});
  const laterSamples=new Set(input.subarray(16256));
  const noLaterAudio=(value,path)=>{
    if(!value || typeof value!=="object")return;
    for(const [key,child] of Object.entries(value)) {
      if(key==="pcm" && child && Array.from(child).some(sample=>laterSamples.has(sample))) {
        throw Error(`Later delivered audio [16256,17152) entered an outcome at ${path}.pcm`);
      }
      if(key!=="pcm")noLaterAudio(child,`${path}.${key}`);
    }
  };
  for(const [i,effect] of effects.entries())noLaterAudio(effect,`effects[${i}](${effect.type}:${effect.id})`);
  const draft=effects.find(e=>e.type==="draft"&&e.id==="A");
  if(!draft || draft.first!==0 || draft.end!==16256 || draft.pcm.length!==16256
    || !draft.pcm.every((sample,i)=>sample===input[i])) {
    throw Error(`Indexed stopped trace needs [0,16256), got [${draft?.first},${draft?.end})`);
  }
  if(draft.overrunBoundUs!==112000)throw Error(`Unexpected bound ${draft.overrunBoundUs}`);
}
