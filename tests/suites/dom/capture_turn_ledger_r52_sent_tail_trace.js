(TurnLedger) => {
  const ledger = new TurnLedger(), effects = [], input = [], labels = [];
  const events = [{"type":"attach","discardedFrames":null,"atUs":0.0,"epoch":"E","timeKind":"render","tailUs":100000,"engine":"chromium","rate":16000,"baseLatencyUs":10000,"inputLatencyUs":10000,"microphoneDeliveredUs":-3799.75,"source":1},{"type":"bind-session","owner":"O","session":"S","revision":1},{"type":"arm","id":"A","mode":"manual","pressUs":40800.25,"deliveredUs":40900.25,"owner":"O","session":"S","revision":2},{"type":"promote","id":"A","mode":"hold","revision":3},{"type":"policy","id":"A","granted":true,"atUs":42300.25,"revision":4},{"type":"read","source":1,"rate":16000,"renderUs":[-99.75,9900.25,19900.25,19900.25,28900.25,39900.25,48900.25],"dropped":0,"samples":896},{"type":"read","source":1,"rate":16000,"renderUs":[59900.25,59900.25,69900.25,80900.25,88900.25,99900.25,100900.25,109900.25,119900.25,130900.25,139900.25,139900.25,149900.25,158900.25,171900.25,179900.25],"dropped":0,"samples":2048},{"type":"read","source":1,"rate":16000,"renderUs":[179900.25,189900.25,199900.25,209900.25,219900.25,219900.25,229900.25,240900.25,249900.25,259900.25,259900.25,268900.25,278900.25,288900.25,298900.25,299900.25],"dropped":0,"samples":2048},{"type":"read","source":1,"rate":16000,"renderUs":[308900.25,319900.25,328900.25,339900.25,339900.25,348900.25,358900.25,369900.25,378900.25,378900.25,390900.25,399900.25,409900.25,419900.25,419900.25,429900.25],"dropped":0,"samples":2048},{"type":"read","source":1,"rate":16000,"renderUs":[439900.25,449900.25,459900.25,459900.25,469900.25,479900.25,489900.25,498900.25,498900.25,511900.25,519900.25,528900.25,539900.25,539900.25,549900.25,560900.25],"dropped":0,"samples":2048},{"type":"release","id":"A","atUs":682900.25,"revision":5},{"type":"read","source":1,"rate":16000,"renderUs":[569900.25,579900.25,579900.25,589900.25,599900.25,609900.25,619900.25,619900.25,629900.25,639900.25,651900.25,659900.25,659900.25,670900.25,683900.25],"dropped":0,"samples":1920},{"type":"input-barrier","atUs":787800.5},{"type":"read","source":1,"rate":16000,"renderUs":[691900.25,699900.25,699900.25,711900.25,719900.25,730900.25,741900.25,741900.25,749900.25,759900.25,769900.25,779900.25,779900.25,791900.25],"dropped":0,"samples":1792}];
  for (const event of events) {
    if (event.type === "read") {
      const first = input.length;
      event.pcm = Int16Array.from({length: event.samples}, (_, i) => first + i < 1152 ? 0 : -(first + i - 1151));
      labels.push(...event.renderUs);
      input.push(...event.pcm);
      delete event.samples;
    }
    effects.push(...ledger.accept(event));
  }
  const release = events.find(e => e.type === "release").atUs;
  const run = [];
  for (const label of labels) run.push(run.length ? Math.min(label, run.at(-1) + 8000) : label);
  if (labels.findIndex(t => t >= release) * 128 !== 10880
    || run.findIndex(t => t >= release) * 128 !== 11008) throw Error("The two release mappings moved");
  const sent = effects.find(e => e.type === "publication" && e.id === "A");
  if (!sent || sent.first !== 652 || sent.end !== 12672 || sent.pcm.length !== 12020
    || !sent.pcm.every((sample, i) => sample === input[652 + i])) {
    throw Error(`Indexed sent trace needs [652,12672), got [${sent?.first},${sent?.end})`);
  }
  effects.push(...ledger.accept({type: "published", id: "A", revision: sent.revision}));
  if (!effects.some(e => e.type === "sealed" && e.id === "A") || effects.some(e => e.type === "draft")) {
    throw Error("The trace did not settle as one sent turn");
  }
}
