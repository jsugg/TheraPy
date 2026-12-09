(TurnLedger, name) => {
  const ledger = new TurnLedger();
  const effects = [], input = [];
  const send = (type, fields = {}) => effects.push(...ledger.accept({type, ...fields}));
  const read = (pcm, label, dropped = 0) => {
    input.push(...pcm);
    send("read", {source: 1, rate: 16000, pcm, renderUs: [label], dropped});
  };
  if (name === "reference-109200") {
    const labelsMs = [0, 0, 9, 19, 29, 39, 39, 49, 59, 69, 80, 80, 89, 99, 109, 119, 119, 129, 139, 149, 159, 159, 169, 179, 189, 199, 199, 209, 219, 229, 239, 239, 249, 259, 269, 279, 279, 289, 299, 309, 319, 319, 330, 339, 349, 359, 359, 369, 379, 389, 399, 399, 409, 419, 430, 439, 439, 449, 460, 469, 479, 479, 489, 499, 510, 519, 519, 529, 540, 549, 560, 560, 569, 580, 589, 599, 599, 609, 620, 629, 639, 639, 650, 660, 669, 679, 679, 690, 700, 710, 720, 720, 730, 739, 749, 762, 762, 770, 779, 789, 802, 802, 809, 820, 829, 839, 839, 850, 859, 869, 879, 879, 889, 899, 909, 919, 919, 929, 939, 950, 959, 959, 969, 979, 989, 1000, 1000, 1009, 1019, 1029, 1039, 1039, 1050];
    send("attach", {source: 1, epoch: "E", atUs: 99.75, timeKind: "render", tailUs: 100000});
    send("arm", {id: "A", owner: "O", session: "S", mode: "manual", pressUs: -99.75, deliveredUs: -99.75});
    send("promote", {id: "A", mode: "hold"});
    send("policy", {id: "A", granted: true, atUs: 400});
    for (let q = 0; q < labelsMs.length; q++) {
      if (q * 128 === 14464) send("interrupt", {atUs: 940800,physicalFrame:q*128});
      const pcm = Int16Array.from({length: 128}, (_, j) => {
        const i = q * 128 + j;
        return i < 416 || (i >= 576 && i < 736) ? 0 : i < 576 ? 191 - i : 351 - i;
      });
      read(pcm, labelsMs[q] * 1000);
    }
  } else if (name === "stopped-loss") {
    send("attach", {source: 1, epoch: "E", atUs: 0, timeKind: "render", tailUs: 100000});
    for (let t = 0; t < 1000000; t += 8000) {
      if (t === 800000) {
        send("arm", {id: "A", owner: "O", session: "S", mode: "manual", pressUs: t, deliveredUs: t});
        send("promote", {id: "A", mode: "hold"});
        send("policy", {id: "A", granted: true});
      }
      const first = input.length;
      read(Int16Array.from({length: 128}, (_, i) => -(first + i + 1)), t + 8000);
    }
    send("release", {id: "A", atUs: 1200000});
    const first = input.length;
    read(Int16Array.from({length: 128}, (_, i) => -(first + i + 1)), 1608000, 75);
  } else {
    send("attach", {source: 1, epoch: "E", atUs: 0, timeKind: "render", tailUs: 100000});
    for (let t = 0; t < 1120000; t += 8000) {
      if (t === 800000) {
        send("arm", {id: "A", owner: "O", session: "S", mode: "manual", pressUs: t, deliveredUs: t});
        send("promote", {id: "A", mode: "hold"});
        send("policy", {id: "A", granted: true});
      }
      if (t === 1000000) send(name === "disposition-sent" ? "release" : "interrupt", {id: "A", atUs: t});
      const first = input.length;
      const lag = name === "thirteen-quantum-cap" ? Math.min(12000, Math.max(0, (t - 992000) / 8)) : 0;
      read(Int16Array.from({length: 128}, (_, i) => -(first + i + 1)), t + 8000 - lag);
    }
  }
  if (name === "disposition-sent") send("input-barrier", {atUs: 1200000});
  send("eof", {source: 1, dropped: 0});
  const draft = effects.find(e => e.type === (name === "disposition-sent" ? "publication" : "draft") && e.id === "A");
  const first = name === "reference-109200" ? 0 : 12800;
  const end = name === "reference-109200" ? 16256 : name === "stopped-loss" ? 16000 : 17792;
  if (!draft || draft.first !== first || draft.end !== end
    || draft.pcm.length !== end - first || !draft.pcm.every((v, i) => v === input[first + i])) {
    throw Error(`Indexed trace draft needs [${first}, ${end}), got [${draft?.first}, ${draft?.end})`);
  }
  if (name === "disposition-sent") {
    send("published", {id: "A", revision: draft.revision});
    if (!effects.some(e => e.type === "sealed" && e.id === "A") || effects.some(e => e.type === "draft")) {
      throw Error("The sent control did not settle as one sent turn");
    }
  }
  if (name !== "disposition-sent"
    && draft.overrunBoundUs !== 112000) {
    throw Error(`Unexpected trace draft bound ${draft.overrunBoundUs}`);
  }
}
