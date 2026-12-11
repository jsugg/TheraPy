(TurnLedger) => {
  const ledger = new TurnLedger();
  const effects = [];
  const send = (type, data = {}) => {
    const out = ledger.accept({type, ...data});
    effects.push(...out);
    for (const e of out) if (e.type === "check-discard-counter") {
      send("discard-counter", {...e, source: 1, discardedFrames: 0, atUs: 1300000, type: "discard-counter"});
    }
  };
  send("attach", {source: 1, epoch: "E", atUs: 0, discardedFrames: 0});
  send("evidence", {lowerUs: 0, upperUs: 40000});
  for (let t = 0; t < 990; t += 10) {
    if (t === 800) {
      send("arm", {id: "A", pressUs: 800000, deliveredUs: 800000, owner: "O", session: "S", mode: "hold"});
      send("promote", {id: "A"});
      send("policy", {id: "A", granted: true});
    }
    send("read", {source: 1, rate: 16000, timestampUs: (t - 8) * 1000,
      pcm: Int16Array.from({length: 160}, (_, i) => t * 16 + i + 1)});
  }
  send("release", {id: "A", atUs: 1000000});
  send("eof", {source: 1});
  send("input-barrier", {atUs: 1300000});
  send("deadline", {id: "A", atUs: 12000000});
  if (effects.some(e => e.type === "publication")) throw new Error("An earliest-only cut was published");
  const proposals = effects.filter(e => e.type === "draft");
  const pcm = proposals[0]?.pcm;
  if (proposals.length !== 1 || proposals[0].id !== "A" || pcm.length !== 3552
    || !pcm.every((sample, i) => sample === 12289 + i)) {
    throw new Error(JSON.stringify(effects.filter(e => ["draft", "publication", "not-recorded"].includes(e.type))
      .map(e => [e.type, e.id, e.first, e.end])));
  }
}
