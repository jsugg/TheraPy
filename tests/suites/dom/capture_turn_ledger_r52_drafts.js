(TurnLedger, which) => {
  const coarse = which === "coarse";
  const checkpoint = which === "cutoff-checkpoint";
  const ledger = new TurnLedger();
  const effects = [];
  const samples = [];
  const id = "A";
  const source = 1;
  const firstUs = coarse ? 0 : 90000;
  const lowerUs = coarse ? 0 : -20000;
  const upperUs = coarse ? 200000 : 0;
  const pressUs = coarse ? 800000 : 100000;
  const releaseUs = coarse ? 1000000 : 180000;

  function send(type, fields = {}) {
    effects.push(...ledger.accept({type, ...fields}));
  }

  function feed(from, to) {
    for (let timestampUs = from; timestampUs < to; timestampUs += 10000) {
      const pcm = Int16Array.from({length: 160}, (_, i) => {
        if (coarse) return samples.length + i + 1;
        const n = (timestampUs - 106000) * 16 / 1000 + i;
        return n >= 0 && n < 320 ? -(n + 1) : 0;
      });
      samples.push(...pcm);
      send("read", {source, timestampUs, rate: 16000, pcm});
    }
  }

  function assertPcm(effect, first, end, label) {
    if (!effect || effect.pcm.length !== end - first
      || !effect.pcm.every((sample, i) => sample === samples[first + i])) {
      const ramp = effect?.pcm.find(v => v < 0);
      throw new Error(`${label} needs indexed input [${first}, ${end}), got [${effect?.first}, ${effect?.end}) starting ramp ${ramp}`);
    }
  }

  function labelReplay() {
    const render = which.startsWith("render-");
    const transient = which === "native-transient";
    const long = which === "native-long";
    const lasting = which === "render-lasting" || which === "render-lasting-edge";
    const burst = which === "native-burst";
    const longHide = which === "render-long-hide";
    const earlyStep = which === "native-early-step";
    const shortRise = which === "native-short-rise";
    const openRise = which === "native-open-rise";
    const step = render ? 8000 : 10000;

    function frame(atUs, n = step * 16 / 1000, shift = 0, dropped = 0) {
      const pcm = Int16Array.from({length: n}, (_, i) => samples.length + i + 1);
      samples.push(...pcm);
      send("read", {source, rate: 16000, pcm, dropped, ...(render
        ? {renderUs: [atUs + step + shift], physicalBlocks:Array.from({length:Math.ceil(n/128)},(_,q)=>({firstFrame:atUs/62.5+q*128,length:Math.min(128,n-q*128),present:true}))} : {timestampUs: atUs + shift})});
    }

    function fill(from, to, shift = 0) {
      for (let t = from; t < to; t += step) frame(t, undefined, shift);
    }

    send("attach", {source, epoch: "E", atUs: 0, timeKind: render ? "render" : "native", tailUs: 100000});
    if (!render) send("evidence", {lowerUs: 0, upperUs: transient ? 120000 : 0});
    fill(0, 800000, earlyStep ? -8000 : 0);
    send("arm", {id, owner: "O", session: "S", mode: "hold", pressUs: 800000, deliveredUs: 800000});
    send("promote", {id});
    send("policy", {id, granted: true});
    let end;
    if (shortRise) {
      fill(800000, 900000);
      fill(980000, 1000000);
      send("release", {id, atUs: 1000000});
      end = 14720;
    } else if (openRise) {
      fill(800000, 830000);
      fill(830000, 860000, 25000);
      send("deadline", {id, atUs: 860000});
      fill(860000, 1000000, 25000);
      end = 13680;
    } else if (which === "render-release-drop") {
      fill(800000, 1000000);
      send("release", {id, atUs: 1200000});
      frame(1600000, 128, 0, 75);
      send("input-barrier", {atUs: 1700000});
      if (!effects.some(e => e.id === id && e.type === "draft")) {
        throw new Error("A released turn with a known missing tail did not draft");
      }
      end = 16000;
    } else if (render) {
      const edge = which === "render-lasting-edge";
      fill(800000, 904000);
      fill(904000, 1000000, lasting && !edge ? 40000 : 0);
      send(lasting && !edge || longHide ? "interrupt" : "release", {id, atUs: 1000000});
      if (edge) fill(1000000, 1016000);
      fill(edge ? 1016000 : 1000000, edge ? 1048000 : lasting ? 1040000 : longHide ? 1704000 : 1072000,
        lasting ? 40000 : 0);
      if (longHide) send("deadline", {id, atUs: 12000000});
      end = edge ? 16768 : lasting ? 16640 : longHide ? 17792 : 17152;
    } else if (earlyStep) {
      for (let t = 800000; t < 1500000; t += step) {
        if (t === 1200000) send("draft", {id, atUs: t});
        frame(t, undefined, 13000);
      }
      end = 19648;
    } else if (burst) {
      for (let t = 800000; t < 1120000; t += step) {
        if (t === 1000000) send("interrupt", {atUs: t});
        frame(t, undefined, (t >= 900000 ? 33000 : 0) - (t / step % 2 ? 8000 : 0));
      }
      end = 16448;
    } else {
      fill(800000, long ? 990000 : 980000);
      send("draft", {id, atUs: 1000000});
      if (transient) {
        frame(980000, 160, 75000);
        frame(990000);
        frame(1000000, 80);
        end = 16080;
      } else if (long) {
        frame(990000, 1600, 53000);
        end = 17440;
      } else {
        frame(980000, 160, 60000);
        fill(990000, 1120000, 22000);
        end = 16320;
      }
    }
    send("eof", {source});
    send("input-barrier", {atUs: 1500000});
    const draft = effects.find(e => e.type === "draft" && e.id === id);
    assertPcm(draft, render ? 12800 : transient ? 10880 : 12800, end, "Draft across label evidence");
    const bound = shortRise ? 20000 : render ? longHide || which === "render-release-drop" ? 112000 : 108000 : undefined;
    if (draft.overrunBoundUs !== bound) {
      throw new Error(`Draft expected label bound ${bound}, got ${draft.overrunBoundUs}`);
    }
  }

  if (which.startsWith("native-") || which.startsWith("render-")) return labelReplay();

  send("attach", {source, epoch: "E", atUs: firstUs});
  send("evidence", {lowerUs, upperUs});
  feed(firstUs, pressUs);
  send("arm", {id, owner: "O", session: "S", mode: "hold", pressUs, deliveredUs: pressUs});
  send("promote", {id});
  send("policy", {id, granted: true});
  feed(pressUs, releaseUs);
  if (checkpoint) send("checkpoint", {id, atUs: releaseUs});
  send("release", {id, atUs: releaseUs});
  if (coarse) feed(releaseUs, 1080000);
  else send("interrupt", {atUs: releaseUs});
  send("eof", {source});
  if (coarse) send("input-barrier", {atUs: releaseUs + 300000});
  send("idle-deadline", {id, source, atUs: releaseUs + 2000000});
  send("deadline", {id, atUs: releaseUs + 11000000});

  const draft = effects.find(e => e.type === "draft" && e.id === id);
  assertPcm(draft, coarse ? 9600 : 160, coarse ? 16320 : 1440, "Released draft");
  const bound = upperUs - lowerUs + 20000;
  if (draft.overrunBoundUs !== bound) {
    throw new Error(`Released draft expected bound ${bound}, got ${draft.overrunBoundUs}`);
  }
  if (checkpoint) {
    const written = effects.find(e => e.type === "checkpoint" && e.id === id);
    assertPcm(written?.raw, 480, 1440, "Retry-safe checkpoint");
    if (written.safe?.first !== 480 || written.safe.end !== 1440) {
      throw new Error("The checkpoint retry span changed");
    }
  }
}
