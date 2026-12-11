(TurnLedger, path) => {
  const ledger = new TurnLedger();
  const effects = [];
  const input = [];
  const send = (type, fields = {}) => effects.push(...ledger.accept({type, ...fields}));
  const feed = (from, to) => {
    for (let t = from; t < to; t += 8000) {
      const first = input.length;
      const pcm = Int16Array.from({length: 128}, (_, i) => -(first + i + 1));
      input.push(...pcm);
      send("read", {source: 1, rate: 16000, pcm, renderUs: [t + 8000], physicalBlocks:[{firstFrame:t/62.5,length:128,present:true}], dropped: 0});
    }
  };
  const arm = (id, pressUs) => {
    send("arm", {id, owner: "O", session: "S", mode: "manual", pressUs, deliveredUs: pressUs});
    send("promote", {id, mode: "hold"});
    send("policy", {id, granted: true});
  };
  send("attach", {source: 1, epoch: "E", atUs: 0, timeKind: "render", tailUs: 100000});
  feed(0, 800000);
  arm("A", 800000);
  feed(800000, 1000000);
  send(path === "park" ? "interrupt" : "release", {id: "A", atUs: 1000000});
  feed(1000000, 1096000);
  if (path === "successor") arm("B", 1102000);
  feed(1096000, 1104000);
  send(path === "park" ? "eof" : "fault", {source: 1, atUs: 1104000, reason: "processor_error"});
  const a = effects.find(e => e.type === "draft" && e.id === "A");
  // frameFixtureLedger, capture_frame_fixture_input.js:17-21, maps these declared moments exactly.
  const end = path === "successor" ? 1102000 / 62.5 : 17664;
  const check = (effect, first, end) => {
    if (!effect || effect.first !== first || effect.end !== end
      || effect.pcm.length !== end - first || !effect.pcm.every((v, i) => v === input[first + i])) {
      throw new Error(`Indexed draft needs [${first}, ${end}), got [${effect?.first}, ${effect?.end})`);
    }
  };
  check(a, path === "successor" ? 800000 / 62.5 : 12800, end);
  if (a.overrunBoundUs !== 108000) throw new Error(`Expected T plus quantum, got ${a.overrunBoundUs}`);
  if (path === "successor") {
    const b = effects.find(e => e.type === "draft" && e.id === "B");
    check(b, end, 17664);
    if (a.pcm.some(sample => b.pcm.includes(sample))) throw new Error("Successor shares a sample with A");
  }
}
