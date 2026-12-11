(TurnLedger, following) => {
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept(event));
  send({type: "attach", source: 1, atUs: 0, epoch: "E", timeKind: "render", tailUs: 100000});
  for (let q = 0; q <= 125 + following; q++) {
    if (q === 10) {
      send({type: "arm", id: "A", owner: "O", session: "S", mode: "manual", pressUs: 80000, deliveredUs: 80000});
      send({type: "promote", id: "A", mode: "hold"});
      send({type: "policy", id: "A", granted: true});
    }
    if (q === 125) send({type: "interrupt", atUs: 1000000});
    send({type: "read", source: 1, rate: 16000, pcm: new Int16Array(128), renderUs: [q * 8000], dropped: 0});
  }
  send({type: "eof", source: 1, dropped: 0});
  const outcomes = effects.filter(e => ["not-recorded", "draft", "publication", "overlap"].includes(e.type));
  const reason = following === 13 ? "no_sound" : "unproved_capture";
  if (outcomes.length !== 1 || outcomes[0].type !== "not-recorded" || outcomes[0].id !== "A" || outcomes[0].reason !== reason) {
    throw Error(`Following quanta ${following}: ${JSON.stringify(outcomes)}`);
  }
}
