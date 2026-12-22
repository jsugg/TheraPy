/* A released recording may be its owner's only copy. Limit new admissions; never evict that copy. */
(() => {
  "use strict";
  const bases = ["therapy-voice-outbox", "therapy-voice-protected-drafts", "therapy-voice-capture-v62"];
  const gate = window.TherapyAccountGate;
  const minuteBytes = 16000 * 2 * 60;
  const queueBytes = 3 * 10 * minuteBytes;
  let account, generation, cleared = false, hooks;
  let headroom = Infinity;
  let reading;
  const ready = Promise.resolve(gate?.accountReady).then(id => {
    account = id ?? null;
    generation = gate?.ownerGeneration ?? "original";
    return account;
  });

  function current() {
    return !cleared && (!gate || (gate.accountId === account && (gate.ownerGeneration ?? "original") === generation));
  }

  function name(base, id) {
    if (!id) return base;
    const epoch = gate?.ownerGeneration;
    return base + ":" + id + (epoch && epoch !== "original" ? ":" + epoch : "");
  }

  function refresh() {
    if (reading) return reading;
    reading = Promise.resolve().then(() => navigator.storage?.estimate?.()).then(estimate => {
      if (Number.isFinite(estimate?.quota) && Number.isFinite(estimate.usage)) {
        headroom = Math.max(0, estimate.quota - estimate.usage);
      }
    }).catch(() => {}).finally(() => { reading = null; });
    return reading;
  }

  function recordingBytes(record) {
    if (record?.pcm) return record.pcm.byteLength;
    let total = 0;
    for (const {pcm} of record?.messages ?? []) {
      if (pcm) total += pcm.length * 3 / 4 - (pcm.endsWith("==") ? 2 : pcm.endsWith("=") ? 1 : 0);
    }
    return total;
  }

  function bytes(outbox, drafts) {
    let total = 0;
    for (const {record} of drafts.values()) total += recordingBytes(record);
    for (const [id, entry] of outbox) if (!drafts.has(id)) total += recordingBytes(entry);
    return total;
  }

  function full(bytes) {
    return headroom < minuteBytes || bytes >= Math.min(queueBytes, (headroom + bytes) / 10);
  }

  function trim() {
    if (hooks?.listening()) return;
    void window.TranscriptCache?.purge();
    navigator.serviceWorker?.controller?.postMessage({type: "trim_public_cache"});
  }

  async function names(id) {
    const scoped = bases.map(base => id ? base + ":" + id : base);
    if (indexedDB.databases) {
      const all = await indexedDB.databases();
      return all.map(db => db.name).filter(key => scoped.some(base =>
        key === base || (id && key?.startsWith(base + ":"))));
    }
    return [...new Set([...scoped, ...bases.map(base => name(base, id))])];
  }

  function hasAudio(databaseName) {
    return new Promise(resolve => {
      const request = indexedDB.open(databaseName);
      request.onupgradeneeded = () => { request.transaction.abort(); resolve(false); };
      request.onerror = request.onblocked = () => resolve(true);
      request.onsuccess = () => {
        const db = request.result;
        const stores = [...db.objectStoreNames].filter(key => !["revocations", "first_renders"].includes(key));
        if (!stores.length) { db.close(); resolve(false); return; }
        const tx = db.transaction(stores);
        const counts = stores.map(key => tx.objectStore(key).count());
        tx.oncomplete = () => resolve(counts.some(count => count.result));
        tx.onabort = () => resolve(true);
        db.close();
      };
    });
  }

  window.voiceHasUnsentRecordings = async () => {
    const id = await ready;
    if (hooks?.pending()) return true;
    try {
      for (const key of await names(id)) if (await hasAudio(key)) return true;
      return false;
    } catch { return true; }
  };

  window.clearSignedOutRecordings = async id => {
    if ((await ready) !== id) return;
    cleared = true;
    await hooks?.close();
    if (!window.indexedDB) return;
    await Promise.all((await names(id)).map(key => new Promise((resolve, reject) => {
      const request = indexedDB.deleteDatabase(key);
      request.onsuccess = () => resolve();
      request.onerror = () => reject(request.error);
      request.onblocked = () => reject(new Error("Voice storage is open in another tab"));
    })));
  };

  window.VoiceStorage = {
    name, current, refresh, bytes, full, trim,
    attach(callbacks) { hooks = callbacks; },
    async reset() {
      document.dispatchEvent(new Event("therapy:data-reset"));
      await window.clearSignedOutRecordings(await ready);
    },
  };
  void refresh();
  window.addEventListener("pageshow", refresh);
  document.addEventListener("therapy:voice-end", refresh);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) void refresh();
  });
})();
