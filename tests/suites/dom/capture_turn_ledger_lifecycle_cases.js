({
  deadlineReceipt(createCaptureCore, render, {successor = "cancel"} = {}) {
    const names = ["performance", "setTimeout", "clearTimeout"];
    const original = names.map(name => [name, Object.getOwnPropertyDescriptor(globalThis, name)]);
    const timers = new Map();
    let timeout = 0;
    let now = 0;
    Object.defineProperties(globalThis, {
      performance: {configurable: true, value: {timeOrigin: 0, now: () => now}},
      setTimeout: {configurable: true, value: (callback, ms) => {
        timers.set(++timeout, {callback, due: now + Math.max(1, ms)});
        return timeout;
      }},
      clearTimeout: {configurable: true, value: id => timers.delete(id)},
    });
    try {
      const effects = [];
      const transfers = new Map();
      const packets = [];
      const core = createCaptureCore({host: "test", post(message) {
        switch (message.type) {
          case "effect":
            effects.push({...message.effect, at: now});
            break;
          case "effect-start":
            transfers.set(message.id, {effect: message.effect, pcm: []});
            break;
          case "pcm":
            for (const value of message.pcm) transfers.get(message.id).pcm.push(value);
            packets.push(message.id);
            break;
          case "effect-end": {
            const {effect, pcm} = transfers.get(message.id);
            effects.push({...effect, pcm, at: now});
            transfers.delete(message.id);
            break;
          }
        }
      }});
      const inputs = [];
      const receive = core.receive;
      core.receive = event => {
        inputs.push({...event, at: now, ...(event.pcm ? {pcm: Array.from(event.pcm)} : {})});
        receive(event);
      };
      const drain = () => {
        while (packets.length) core.receive({type: "pcm-accepted", id: packets.shift()});
      };
      const reach = target => {
        for (;;) {
          const next = [...timers].sort((a, b) => a[1].due - b[1].due)[0];
          if (!next || next[1].due > target) break;
          const [id, {callback, due}] = next;
          now = due;
          timers.delete(id);
          callback();
          drain();
        }
        now = target;
      };
      const send = (type, props) => {
        core.receive({type, ...props});
        drain();
      };
      const arm = (id, t) => {
        send("arm", {id, pressUs: t * 1000, deliveredUs: t * 1000, owner: "o", session: "s", mode: "hold"});
        send("promote", {id});
        send("policy", {id, granted: true});
      };
      // Keep the source open. Reads below supply the already converted indexed PCM.
      const producer = render ? {port: {}, rate: 16_000}
        : {readable: new ReadableStream()};
      send("attach", {source: 1, epoch: "e", atUs: 0, tailUs: 100_000,
        timeKind: render ? "render" : "native", ...producer});
      if (!render) send("evidence", {lowerUs: 0, upperUs: 0});
      const step = render ? 8 : 10;
      const lag = render ? 40 : 0;
      let t = 0;
      const feed = until => {
        for (; t < until; t += step) {
          reach(t);
          send("read", {source: 1, rate: 16_000,
            pcm: Int16Array.from({length: step * 16}, (_, i) => t * 16 + i + 1),
            ...(render ? {renderUs: [(t + step + lag) * 1000]} : {timestampUs: t * 1000})});
        }
      };
      feed(800);
      reach(800);
      arm("A", 800);
      feed(1000);
      reach(1000);
      send("release", {id: "A", atUs: 1_000_000});
      reach(1005);
      arm("B", 1005);
      // The first quantum/frame after release is delivered after B's arm.
      t = 1008;
      if (!render) t = 1010;
      send("read", {source: 1, rate: 16_000,
        pcm: Int16Array.from({length: step * 16}, (_, i) => 16001 + i),
        ...(render ? {renderUs: [(1000 + step + lag) * 1000]} : {timestampUs: 1_000_000})});
      feed(1200);
      reach(1200);
      send("input-barrier", {atUs: 1_200_000});
      if (successor === "on-time-release") {
        feed(1240);reach(1240);
        send("release", {id:"B",atUs:1_240_000});
        feed(1504);send("input-barrier",{atUs:1_504_000});
      } else if (successor === "release") feed(1504);
      reach(12000);
      const atDeadline = effects.slice();
      if (successor !== "cancel") {
        // B released at 1240 ms; its end command reaches the worker after A's deadline.
        reach(12100);
        if (successor === "release") send("release", {id: "B", atUs: 1_240_000});
        send("input-barrier", {atUs: 12_100_000});
        for (const proposal of effects.filter(e => e.type === "publication" && e.id === "B"))
          send("published", {id: proposal.id, revision: proposal.revision});
      } else {
        reach(12100);
        send("cancel", {id: "B", atUs: 12_100_000});
      }
      send("eof", {source: 1});
      // Allow the maximum transport deferral without injecting another deadline event.
      reach(37_100);
      const proposals = effects.filter(e => e.id === "A" && e.type === "publication");
      const outcomes = effects.filter(e => e.id === "A"
        && ["sealed", "draft", "overlap", "not-recorded", "discarded"].includes(e.type));
      const intact = effect => effect.pcm.length === effect.end - effect.first
        && effect.pcm.every((sample, i) => sample === effect.first + i + 1);
      return {
        inputs, effects, atDeadline,
        proposals: proposals.map(e => ({at: e.at, first: e.first, end: e.end, exact: intact(e)})),
        outcomes: outcomes.map(e => ({type: e.type, at: e.at, end: e.end, exact: Boolean(e.pcm && intact(e))})),
        faults: effects.filter(e => e.type === "fault").map(e => e.reason),
      };
    } finally {
      for (const [name, descriptor] of original) {
        Object.defineProperty(globalThis, name, descriptor);
      }
    }
  },

  async discardCards({render, TurnLedger, CaptureRuntime, RecoveryStore}) {
    const store = new RecoveryStore();
    const route = () => ({owner: "o", session: "s"});
    const runtime = new CaptureRuntime({store, route, legacy: Promise.resolve([]), onEffect() {}});
    const listeners = new Set();
    const ledger = new TurnLedger();
    const effects = [];
    const samples = [];
    const send = (type, props) => {
      const out = ledger.accept({type, ...props});
      effects.push(...out);
      for (const e of out) if (e.type === "publication") send("published", {id: e.id, revision: e.revision});
      return out;
    };
    const worker = {
      addEventListener(type, callback) { if (type === "message") listeners.add(callback); },
      removeEventListener(type, callback) { if (type === "message") listeners.delete(callback); },
      postMessage({type, ...event}) {
        if (type !== "enable-checkpoints") send(type, event);
      },
      terminate() {},
    };
    const post = effect => {
      for (const listener of listeners) listener({data: {type: "effect", effect}});
    };
    const step = render ? 8 : 10;
    let at = 0;
    let discarded = 0;
    const cardChecks = [];
    const feed = (until, dropAt) => {
      for (; at < until; at += step) {
        if (dropAt !== undefined && at >= dropAt && at < dropAt + (render ? 8 : 40)) continue;
        const pcm = Int16Array.from({length: step * 16}, (_, i) => (at * 16 + i) % 30_000 + 1);
        for (const sample of pcm) samples.push(sample);
        send("read", {source: 1, rate: 16_000, pcm, ...(render
          ? {renderUs: [(at + step) * 1000], dropped: at === dropAt + 8 ? 1 : 0}
          : {timestampUs: at * 1000})});
      }
    };
    const arm = (id, t) => {
      send("arm", {id, pressUs: t * 1000, deliveredUs: t * 1000, owner: "o", session: "s", mode: "hold"});
      send("promote", {id});
      send("policy", {id, granted: true});
    };
    const release = (id, t) => send("release", {id, atUs: t * 1000});
    try {
      await runtime.ready;
      runtime.graph({worker, admit: () => true, requestFrame() {}});
      post({type: "ready"});
      send("attach", {source: 1, epoch: "e", atUs: 0, tailUs: 100_000, timeKind: render ? "render" : "native"});
      if (!render) send("evidence", {lowerUs: 0, upperUs: 24_000});
      for (let i = 0; i < 8; i++) {
        const start = 800 + i * 800;
        const a = `A${i}`, b = `B${i}`;
        feed(start);
        arm(a, start);
        feed(start + 200);
        release(a, start + 200);
        arm(b, start + 205);
        feed(start + 440, start + (render ? 304 : 310));
        release(b, start + 440);
        feed(start + 640);
        const out = send("input-barrier", {atUs: (start + 700) * 1000});
        const card = out.find(e => e.type === "overlap");
        if (!card) {
          cardChecks.push({ids: [], exact: false});
          continue;
        }
        cardChecks.push({ids: card.ids, exact: card.parts.every(part =>
          part.pcm.length === part.end - part.first && part.pcm.every((value, j) => value === samples[part.first + j]))});
        post(card);
        const kept = store.items()[0];
        if (kept) {
          store.discard(kept.record.id);
          if (!store.items().length) discarded++;
          await store.flush();
        }
      }
      feed(7200);
      arm("ninth", 7200);
      feed(7600);
      release("ninth", 7600);
      feed(7856);
      send("input-barrier", {atUs: 7_900_000});
      send("eof", {source: 1});
      const ninth = effects.filter(e => e.id === "ninth");
      return {discarded, cardChecks, ninth: ninth.map(e => e.type), exact: ninth
        .filter(e => e.type === "publication").every(e =>
          e.pcm.length === e.end - e.first && e.pcm.every((value, j) => value === samples[e.first + j]))};
    } finally {
      runtime.close();
      store.close();
    }
  },
})
