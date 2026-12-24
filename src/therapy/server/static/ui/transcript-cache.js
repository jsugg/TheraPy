/* Only a fresh server match can reuse a tail. The key never leaves this unlocked page. */
(() => {
  "use strict";
  const gate = window.TherapyAccountGate;
  const fields = new Set(["id", "session_id", "ts", "role", "modality", "language", "text",
    "client_turn_id", "retry_user_turn_id", "covered_by_reply", "answers_turn_id", "presentation_seq",
    "has_audio", "peaks", "audio_duration_ms", "safety_action"]);
  const channel = typeof BroadcastChannel === "function" ? new BroadcastChannel("therapy-view") : null;
  let recent = null;
  let active, shared = false, account = gate?.accountId;
  const encoder = new TextEncoder();

  function preference(name) {
    if (!gate || gate.accountId === null) return name;
    return gate.accountId ? "acct:" + gate.accountId + ":" + name : null;
  }

  window.AccountPrefs = {
    get(name) {
      const key = preference(name);
      try { return key ? localStorage.getItem(key) : null; } catch { return null; }
    },
    set(name, value) {
      const key = preference(name);
      try { if (key) localStorage.setItem(key, value); } catch { /* Keep the in-page preference. */ }
    },
  };

  const DEVICE_PREFERENCES = ["archivedSessions", "replyLanguage", "memoryNoteSeen"];

  // Earlier versions kept these for the whole device. They stay until sign-out,
  // so a device put back on such a version still finds them.
  function adoptDevicePreferences() {
    if (!gate?.accountId) return;
    try {
      for (const name of DEVICE_PREFERENCES) {
        const value = localStorage.getItem(name);
        const key = preference(name);
        if (value !== null && localStorage.getItem(key) === null) localStorage.setItem(key, value);
      }
    } catch { /* Storage can be disabled or full. */ }
  }

  function sweep(owner) {
    try {
      for (const key of Object.keys(localStorage)) {
        if (key.startsWith("transcript:")
            || (owner && (DEVICE_PREFERENCES.includes(key) || key.startsWith("acct:" + owner + ":") || key === "avatar:" + owner
              || key.startsWith("memory.translateVisits:" + owner + ":")))) localStorage.removeItem(key);
      }
    } catch { /* Storage can be disabled. */ }
  }
  sweep();
  adoptDevicePreferences();

  // One origin-wide slot bounds growth across accounts. A purge advances the
  // fence in the same transaction, so even a suspended tab cannot write back.
  function transact(action) {
    return new Promise((resolve, reject) => {
      const open = indexedDB.open("therapy-transcript-cache", 1);
      open.onupgradeneeded = () => open.result.createObjectStore("view");
      open.onerror = open.onblocked = reject;
      open.onsuccess = () => {
        const db = open.result;
        const tx = db.transaction("view", "readwrite");
        const store = tx.objectStore("view");
        const fence = store.get("fence");
        let result;
        fence.onsuccess = () => { result = action(store, fence.result || 0); };
        tx.oncomplete = () => resolve(result);
        tx.onabort = reject;
        db.close();
      };
    });
  }

  function purge() {
    active = null;
    channel?.postMessage("clear");
    return transact((store, fence) => {
      store.delete("encrypted");
      store.put(fence + 1, "fence");
    }).catch(() => {});
  }

  function eligible() {
    return gate?.signedIn && gate.accountId && gate.ownerGeneration && !shared && !document.hidden
      && !document.documentElement.classList.contains("therapy-covered") && window.crypto?.subtle;
  }

  function current(view) {
    return view && active === view && eligible() && gate.accountId === view.account
      && gate.ownerGeneration === view.generation;
  }

  async function unlock(view) {
    const slot = transact((store, fence) => ({ fence, row: store.get("encrypted") }));
    view.restored = slot.then(({row}) => row.result ? view.ready : null).catch(() => {});
    const [saved, response, space] = await Promise.all([slot,
      fetch("/api/auth/transcript-cache", { cache: "no-store" }),
      navigator.storage?.estimate?.().catch(() => null)]);
    if (!current(view)) return;
    const body = response.ok ? await response.json() : null;
    if (!current(view)) return;
    if (!body?.key || body.account_id !== view.account || body.owner_generation !== view.generation
        || space?.quota - space?.usage < 250 * 1024 ** 2 || space?.usage > 100 * 1024 ** 2) {
      return purge();
    }
    const raw = atob(body.key.replace(/-/g, "+").replace(/_/g, "/"));
    const key = await crypto.subtle.importKey("raw", Uint8Array.from(raw, c => c.charCodeAt(0)),
      "AES-GCM", false, ["encrypt", "decrypt"]);
    if (!current(view)) return;
    view.fence = saved.fence;
    view.key = key;
    const row = saved.row.result;
    if (row) {
      try {
        const bytes = await crypto.subtle.decrypt({ name: "AES-GCM", iv: row.iv }, key, row.data);
        if (current(view)) view.entries = JSON.parse(new TextDecoder().decode(bytes));
      } catch {
        if (current(view)) await transact((store, fence) => {
          if (fence === view.fence && current(view)) store.delete("encrypted");
        });
      }
    }
  }

  function start() {
    if (!eligible()) return null;
    if (!current(active)) {
      const view = active = {account: gate.accountId, generation: gate.ownerGeneration, entries: [], revision: 0};
      view.ready = unlock(view).catch(() => { if (current(view)) active = null; });
    }
    return active;
  }

  async function save(view) {
    const revision = ++view.revision;
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const data = await crypto.subtle.encrypt({ name: "AES-GCM", iv }, view.key,
      encoder.encode(JSON.stringify(view.entries)));
    if (!current(view) || view.revision !== revision) return;
    await transact((store, fence) => {
      if (fence === view.fence && current(view) && view.revision === revision) store.put({iv, data}, "encrypted");
    });
  }

  async function remember(detail, view = start()) {
    if (!view || !detail?.session?.id || !/^[a-f0-9]{64}$/.test(detail.tail_digest)
        || detail.owner_generation !== view.generation || !Array.isArray(detail.turns)) return;
    await view.ready;
    if (!current(view) || !view.key) return;
    const id = detail.session.id;
    if (recent && !recent.includes(id)) return;
    if (view.entries.some(e => e.id === id && e.digest === detail.tail_digest)) return;
    const entry = { id, digest: detail.tail_digest, turns: detail.turns.map(turn =>
      Object.fromEntries(Object.entries(turn).filter(([field]) => fields.has(field)))) };
    view.entries = view.entries.filter(e => e.id !== id);
    if (entry.turns.length <= 40 && encoder.encode(JSON.stringify(entry)).length <= 150 * 1024) {
      view.entries.unshift(entry);
    }
    view.entries.splice(3);
    try { await save(view); } catch { if (current(view)) await purge(); }
  }

  async function warm(previous, landingId) {
    const view = start();
    if (!view) return;
    await view.ready;
    const ids = [...new Set(previous)].filter(id => typeof id === "string" && id !== landingId).slice(0, 2);
    const wanted = [landingId, ...ids].filter(Boolean);
    if (!current(view) || !view.key) return;
    recent = wanted;
    const kept = view.entries.filter(e => wanted.includes(e.id));
    if (kept.length !== view.entries.length) {
      view.entries = kept;
      try { await save(view); } catch { return; }
    }
    for (const id of ids) {
      if (!current(view)) return;
      if (view.entries.some(e => e.id === id)) continue;
      try {
        const detail = await readSessionTail(id);
        if (current(view) && detail.session?.id === id) await remember(detail, view);
      } catch { /* A failed prefetch cannot affect the open conversation. */ }
    }
  }

  window.TranscriptCache = {
    remember, warm, purge,
    async prepareLanding(signal) {
      if (document.documentElement.classList.contains("therapy-covered")) await waitForPageUncovered(signal);
      const view = start();
      // An empty slot needs no key to read from the server. Bound the wait for a saved one.
      if (view) await Promise.race([view.restored, new Promise(resolve => setTimeout(resolve, 250))]);
    },
    opened(id) {
      if (id && recent) recent = [id, ...recent.filter(old => old !== id)].slice(0, 3);
    },
    async ended(id) {
      const view = start();
      if (!view || (recent && !recent.includes(id))) return;
      await view.ready;
      if (!current(view) || !view.key) return;
      try {
        const detail = await readSessionTail(id);
        if (current(view) && detail.session?.id === id) await remember(detail, view);
      } catch { /* The finalizer may still be writing the last turn. */ }
    },
    headers() {
      const view = start();
      return {"X-Therapy-Tail": view?.entries.map(e => e.digest).join(",") || "1"};
    },
    hydrate(detail) {
      if (!current(active) || detail.owner_generation !== active.generation) return null;
      const entry = active.entries.find(e => e.id === detail.session?.id && e.digest === detail.tail_digest);
      return entry ? {...detail, turns: entry.turns} : null;
    },
  };

  const forget = () => { active = null; };
  if (channel) channel.onmessage = forget;
  document.addEventListener("therapy:covered", forget);
  window.addEventListener("pagehide", forget);
  document.addEventListener("therapy:uncovered", start);
  document.addEventListener("therapy:session-deleted", event => {
    recent = recent?.filter(id => id !== event.detail?.sessionId) ?? null;
    void purge();
  });
  document.addEventListener("therapy:data-reset", () => { recent = null; sweep(account); void purge(); });
  document.addEventListener("therapy:device-sharing", event => {
    shared = event.detail.shared;
    if (shared) void purge();
  });
  document.addEventListener("therapy:account-changed", () => {
    if (account && account !== gate?.accountId) {
      if (gate?.accountId) sweep(account);
      void purge();
    }
    recent = null;
    account = gate?.accountId;
    shared = false;
    sweep();
    adoptDevicePreferences();
  });
  document.addEventListener("therapy:signed-out", event => sweep(event.detail.accountId));
  start();
})();
