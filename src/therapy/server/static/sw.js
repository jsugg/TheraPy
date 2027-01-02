/* Minimal service worker: app-shell cache for installability. The live
 * conversation (WebRTC, /api/*) is never cached. Shell fetches carry a
 * timeout: a hung server (wedged Docker VM) must degrade to the cached
 * shell in seconds, not spin forever. */
const CACHE = "therapy-shell-v117";
const MANIFEST_VERSION = CACHE.slice("therapy-shell-".length);
const MANIFEST_HEADER = "X-Therapy-Shell-Manifest";
const ASSET_DIGESTS = null;
const PUSH_TYPES = {};
// Immutable hands-free VAD runtime and model (/vendor/vad/) keep their own cache
// bucket so shell updates do not force phones to re-download ~16 MB.
const VENDOR_CACHE = "therapy-vendor-vad-v1";
let vendorRequests = 0;
const SHELL = [
  "/", "/ui/tokens.css", "/styles.css", "/ui/i18n.js", "/ui/dates.js",
  "/ui/sheet.js", "/ui/toast.js", "/ui/app-update.js", "/ui/conversation-settings.js", "/ui/presentation-receipts.js",
  "/ui/sessions.js", "/ui/memory.js",
  "/ui/transport.js", "/ui/reconnect.js", "/ui/turn.js", "/ui/cues.js",
  "/ui/constellation.js",
  "/ui/voice-dock.js", "/ui/voice-wave.js",
  "/ui/profile.js", "/ui/answer-ownership.js", "/ui/transcript-cache.js", "/ui/voice-storage.js",
  "/ui/media-session.js",
  "/ui/crisis-contacts-bundle.js", "/ui/crisis-resources.js",
  "/app.js", "/companion.js", "/mic-capture-worklet.js", "/mic-capture-worker.js",
  "/mic-capture-boundaries.js", "/mic-capture-pcm.js", "/mic-capture-clock.js", "/manifest.webmanifest",
  // Keep the original protocol and imports available to tabs opened before the update.
  "/capture-v61/mic-capture-worker.js", "/capture-v61/mic-capture-boundaries.js",
  "/capture-v61/mic-capture-pcm.js",
  // The v62 shell and every module it can load (`test_capture_v62_shell_is_precached.py`).
  "/capture-v62/bootstrap.js", "/capture-v62/app.js", "/capture-v62/i18n.js", "/capture-v62/turn.js",
  "/capture-v62/mic-capture-clock.js", "/capture-v62/capture-runtime.js",
  "/capture-v62/capture-graph.js", "/capture-v62/frame-clock.js", "/capture-v62/capture-session.js", "/capture-v62/input-journal.js",
  "/capture-v62/mic-capture-worker.js", "/capture-v62/capture-core.js", "/capture-v62/native-frame-marker.js",
  "/capture-v62/capture-page-host.js", "/capture-v62/turn-ledger.js",
  "/capture-v62/ordered-dispatch.js", "/capture-v62/pcm-transfer.js", "/capture-v62/capture-pcm.js",
  "/capture-v62/stream-wire.js", "/capture-v62/voice-stream-transport.js",
  "/capture-v62/recovery-store.js", "/capture-v62/voice-outbox.js", "/capture-v62/voice-dock.js",
  "/capture-v62/worklet-dock.js", "/capture-v62/render-worklet.js", "/capture-v62/render-batcher.js",
  "/capture-v62/silero-vad.js",
  "/ui/fonts/inter-latin.woff2", "/ui/fonts/inter-latin-ext.woff2",
  "/ui/fonts/newsreader-latin.woff2", "/ui/fonts/newsreader-latin-ext.woff2",
  "/icon.svg", "/icon-192.png", "/icon-512.png", "/icon-maskable-192.png", "/icon-maskable-512.png",
  "/apple-touch-icon.png", "/notification-badge.png",
  // Keep either saved companion available on the first offline load.
  "/avatars/index.json", "/avatars/luna/manifest.json",
  "/avatars/luna/portrait.webp", "/avatars/luna/portrait-sm.webp",
  "/avatars/luna/portrait-holiday.webp", "/avatars/luna/portrait-sm-holiday.webp",
  "/avatars/luna/portrait-birthday.webp", "/avatars/luna/portrait-sm-birthday.webp",
  "/avatars/luna/portrait-dog.webp", "/avatars/luna/portrait-sm-dog.webp",
  "/avatars/luna/portrait-dog-holiday.webp", "/avatars/luna/portrait-sm-dog-holiday.webp",
  "/avatars/luna/portrait-dog-birthday.webp", "/avatars/luna/portrait-sm-dog-birthday.webp",
  "/avatars/nico/manifest.json", "/avatars/nico/portrait.webp", "/avatars/nico/portrait-sm.webp",
  "/avatars/nico/portrait-holiday.webp", "/avatars/nico/portrait-sm-holiday.webp",
  "/avatars/nico/portrait-birthday.webp", "/avatars/nico/portrait-sm-birthday.webp",
  "/avatars/nico/portrait-dog.webp", "/avatars/nico/portrait-sm-dog.webp",
  "/avatars/nico/portrait-dog-holiday.webp", "/avatars/nico/portrait-sm-dog-holiday.webp",
  "/avatars/nico/portrait-dog-birthday.webp", "/avatars/nico/portrait-sm-dog-birthday.webp",
];
// Served only when accounts are enabled; precached when present (200) and skipped on 404.
const OPTIONAL_SHELL = ["/ui/account-gate.js", "/signin.html", "/ui/signin.js", "/ui/owner-accounts.js"];
const FETCH_TIMEOUT_MS = 8000;
// Four downloads sharing a 512 kbit/s connection can take 33s for the largest script.
const PRECACHE_CONCURRENCY = 4;
const PRECACHE_TIMEOUT_MS = 60000;
// The hands-free VAD runtime and model (/vendor/vad/, about 16 MB) load on first use and are
// cached as they pass; on a slow phone link they need far longer than the shell does.
const VENDOR_FETCH_TIMEOUT_MS = 120000;
const SHELL_FETCH_REPORT_MS = 30000;
const SHELL_FETCH_REPORT_CAP = 10000;
let shellFetchCounts = { success: 0, error: 0 };
let shellFetchTimer = null;
let shellFallbackActive = false;

function postTelemetry(event) {
  // Events stay content-free; the controlled page owns validation and delivery.
  // A push normally wakes this worker with NO open window — in that case fall
  // back to one direct bounded POST (single event, no SW-side queue, no
  // retries) so the diagnostic is not silently lost.
  return self.clients.matchAll({ type: "window", includeUncontrolled: true })
    .then((clients) => {
      if (clients.length === 0) {
        return fetch("/api/telemetry/client", {
          signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ schema_version: 1, events: [event] }),
        }).then(() => undefined, () => undefined);
      }
      for (const client of clients) client.postMessage({ type: "telemetry", event });
    });
}

async function reportWaitUntil(promise) {
  // Completion of each waitUntil'd handler is observable through its own
  // terminal lifecycle event (installed/activated/shown/...); this hook makes
  // the REJECTION leg observable with the bounded "failed" outcome.
  try {
    return await promise;
  } catch (error) {
    await postTelemetry({ name: "sw_lifecycle", outcome: "failed" }).catch(() => {});
    throw error;
  }
}

function waitUntilWithTelemetry(event, promise) {
  event.waitUntil(reportWaitUntil(promise));
}

function reportShellFetches() {
  shellFetchTimer = null;
  const counts = shellFetchCounts;
  shellFetchCounts = { success: 0, error: 0 };
  for (const outcome of ["success", "error"]) {
    if (counts[outcome] > 0) {
      void postTelemetry({
        name: "shell_fetch", outcome, dropped_events: counts[outcome],
      }).catch(() => {});
    }
  }
}

function countShellFetch(outcome) {
  shellFetchCounts[outcome] = Math.min(
    SHELL_FETCH_REPORT_CAP, shellFetchCounts[outcome] + 1,
  );
  if (shellFetchCounts.success + shellFetchCounts.error >= SHELL_FETCH_REPORT_CAP) {
    if (shellFetchTimer !== null) clearTimeout(shellFetchTimer);
    reportShellFetches();
  } else if (shellFetchTimer === null) {
    shellFetchTimer = setTimeout(reportShellFetches, SHELL_FETCH_REPORT_MS);
  }
}

const pageVersions = new Map();
let retiringCaches = [];
let cachesRetiredOnce;

function matchesManifest(response) {
  return response?.headers.get(MANIFEST_HEADER) === MANIFEST_VERSION;
}

async function responseDigest(response) {
  const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", await response.clone().arrayBuffer()));
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function verifiedFile(cache, path, version) {
  const digest = ASSET_DIGESTS?.[path];
  if (!digest) return null;
  try {
    const file = await cache.match(path);
    if (file?.status === 200 && file.headers.get(MANIFEST_HEADER) === version &&
        await responseDigest(file) === digest) return file;
  } catch {
    // An evicted or unreadable entry is a cache miss.
  }
  return null;
}

async function precache(cache, url, optional, previous) {
  if (ASSET_DIGESTS && optional && !Object.hasOwn(ASSET_DIGESTS, url)) return;
  for (const [version, source] of previous) {
    const file = await verifiedFile(source, url, version);
    if (!file) continue;
    const headers = new Headers(file.headers);
    headers.set(MANIFEST_HEADER, MANIFEST_VERSION);
    headers.delete("Content-Encoding");
    headers.delete("Content-Length");
    await cache.put(url, new Response(file.body, { headers }));
    return;
  }
  const response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(PRECACHE_TIMEOUT_MS) });
  if (optional && response.status === 404) return;
  if (!response.ok || !matchesManifest(response)) {
    throw new Error("Shell manifest mismatch for " + url);
  }
  if (ASSET_DIGESTS && await responseDigest(response) !== ASSET_DIGESTS[url]) {
    throw new Error("Shell asset digest mismatch for " + url);
  }
  await cache.put(url, response);
}

const windows = () => self.clients.matchAll({ type: "window", includeUncontrolled: true });
const oldShell = key => key.startsWith("therapy-shell-") && key !== CACHE;
const retirementCandidates = async () => (await caches.keys()).filter(key =>
  oldShell(key) || (key.startsWith("therapy-vendor-vad-") && key !== VENDOR_CACHE));

function recoverRetiringCaches() {
  if (cachesRetiredOnce) return cachesRetiredOnce;
  const registration = self.registration;
  const active = registration.active;
  if (registration.installing || registration.waiting) return;
  return cachesRetiredOnce = retirementCandidates().then((keys) => {
    // A successor may have started filling its own cache during the scan.
    if (registration.installing || registration.waiting || registration.active !== active) {
      cachesRetiredOnce = undefined;
      return false;
    }
    retiringCaches = keys;
    return true;
  });
}

async function retireOlderCaches(clients, waiting = null, waitingVersion = null) {
  const { registration } = self;
  const keys = waiting ? await retirementCandidates() : retiringCaches;
  if (registration.installing || (registration.waiting ?? null) !== waiting) return;
  const ids = new Set(clients.map((client) => client.id));
  for (const id of pageVersions.keys()) {
    if (!ids.has(id)) pageVersions.delete(id);
  }
  if (clients.some(client => !pageVersions.has(client.id))) return;
  const used = new Set(pageVersions.values());
  const allCurrent = [...used].every(version => version === CACHE);
  const unused = keys.filter(key => key !== waitingVersion && !used.has(key) &&
    (oldShell(key) || allCurrent));
  await Promise.all(unused.map(key => caches.delete(key)));
  retiringCaches = retiringCaches.filter(key => !unused.includes(key));
}

self.addEventListener("install", (event) => {
  waitUntilWithTelemetry(event, (async () => {
    const cacheNames = await caches.keys();
    const cache = await caches.open(CACHE);
    const previous = [];
    if (ASSET_DIGESTS) {
      for (const key of cacheNames.reverse()) {
        if (/^therapy-shell-[a-f0-9]{64}$/.test(key)) {
          previous.push([key.slice("therapy-shell-".length), await caches.open(key)]);
        }
      }
    }
    const urls = [...SHELL, ...OPTIONAL_SHELL];
    let next = 0;
    async function download() {
      while (next < urls.length) {
        const index = next++;
        try {
          await precache(cache, urls[index], index >= SHELL.length, previous);
        } catch (error) {
          next = urls.length;
          throw error;
        }
      }
    }
    const downloads = Array.from({ length: PRECACHE_CONCURRENCY }, download);
    try {
      await Promise.all(downloads);
    } catch (error) {
      // Let in-flight writes finish before removing an incomplete release.
      await Promise.allSettled(downloads);
      if (!cacheNames.includes(CACHE)) await caches.delete(CACHE);
      throw error;
    }
    const existing = (await caches.keys()).filter(oldShell);
    // Activation can happen after the last window closes. Leave one notice in the new shell.
    if (self.registration.active && existing.length) {
      await cache.put("/.therapy-updated", new Response("")).catch(() => {});
    }
    // Legacy clients cannot request a waiting worker's activation.
    if (existing.length > 0 && existing.every((key) => /^therapy-shell-v\d+$/.test(key))) {
      await self.skipWaiting();
    }
    await postTelemetry({ name: "sw_lifecycle", outcome: "installed" }).catch(() => {});
  })());
});

self.addEventListener("activate", (event) => {
  waitUntilWithTelemetry(event, (async () => {
    const clients = await windows();
    if (await recoverRetiringCaches() && retiringCaches.length === 0) await self.clients.claim();
    await retireOlderCaches(clients);
    for (const client of clients) client.postMessage({ type: "sw_activated", version: CACHE });
    await postTelemetry({ name: "sw_lifecycle", outcome: "activated" }).catch(() => {});
  })());
});

self.addEventListener("message", (event) => {
  const port = event.ports?.[0];
  if (event.data?.type === "sw_version") {
    port?.postMessage({ version: CACHE });
    if (event.source?.id && /^therapy-shell-(?:v\d+|[0-9a-f]{64})$/.test(event.data.pageVersion)) {
      pageVersions.set(event.source.id, event.data.pageVersion);
      event.waitUntil?.((async () => {
        if (await recoverRetiringCaches() && retiringCaches.length > 0) {
          await retireOlderCaches(await windows());
        }
      })());
    } else if (self.registration.waiting) {
      // A long-lived window may outlast several waiting releases.
      self.registration.active?.postMessage?.({type: "sw_waiting", version: CACHE});
    }
  } else if (event.data?.type === "sw_waiting" && event.source && event.source === self.registration.waiting) {
    event.waitUntil(windows().then(clients => retireOlderCaches(clients, event.source, event.data.version)));
  } else if (event.data?.type === "trim_public_cache" && event.source?.id) {
    event.waitUntil(windows().then(clients => {
      if (!vendorRequests && clients.every(client => client.id === event.source.id)) return caches.delete(VENDOR_CACHE);
    }));
  } else if (event.data?.type === "SKIP_WAITING") {
    event.waitUntil((async () => {
      const clients = await windows();
      const accepted = Boolean(event.source?.id) && clients.every((client) => client.id === event.source.id);
      if (accepted) await self.skipWaiting();
      port?.postMessage({ accepted, reason: accepted ? "ok" : "other_tabs" });
    })());
  }
});

function unavailable() {
  return new Response("TheraPy server is not reachable right now.", {
    status: 503,
    headers: { "Content-Type": "text/plain" },
  });
}

async function installedFile(path) {
  return caches.open(CACHE).then(cache => verifiedFile(cache, path, MANIFEST_VERSION)).catch(() => null);
}

async function cachedShell(request, assetPath) {
  if (ASSET_DIGESTS) return await installedFile(assetPath) || unavailable();
  const cache = await caches.open(CACHE);
  const cached = await cache.match(request);
  if (matchesManifest(cached)) return cached;
  const url = new URL(request.url);
  if (assetPath !== url.pathname || url.search !== "") {
    const sameRelease = await cache.match(assetPath);
    if (matchesManifest(sameRelease)) return sameRelease;
  }
  return unavailable();
}

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (url.origin !== self.location.origin || e.request.method !== "GET" || url.pathname.startsWith("/api/")
      || url.pathname === "/health" || url.pathname === "/ready" || url.pathname === "/sw.js") return;
  const alias = /^\/_shell\/([a-f0-9]{64})(\/.*)$/.exec(url.pathname);
  if (alias && alias[1] !== MANIFEST_VERSION) return;
  const assetPath = alias ? alias[2] : url.pathname;
  if (assetPath.startsWith("/vendor/vad/")) {
    const digest = ASSET_DIGESTS?.[assetPath];
    if (ASSET_DIGESTS && !digest) return;
    e.respondWith((async () => {
      vendorRequests++;
      try {
        const cache = await caches.open(VENDOR_CACHE).catch(() => null);
        const cached = await cache?.match(assetPath).catch(() => null);
        // A runtime unchanged by the new shell can be reused after checking its bytes.
        if (cached?.status === 200 && (digest ? await responseDigest(cached) === digest : matchesManifest(cached))) {
          if (matchesManifest(cached)) return cached;
          const headers = new Headers(cached.headers);
          headers.set(MANIFEST_HEADER, MANIFEST_VERSION);
          headers.delete("Content-Encoding");
          headers.delete("Content-Length");
          const verified = new Response(cached.body, { headers });
          await cache.put(assetPath, verified.clone()).catch(() => {});
          return verified;
        }
        const res = await fetch(e.request, { signal: AbortSignal.timeout(VENDOR_FETCH_TIMEOUT_MS) });
        if (!res.ok) return res;
        if (!matchesManifest(res) || (digest && await responseDigest(res) !== digest)) {
          void self.registration.update().catch(() => {});
          return unavailable();
        }
        await cache?.put(assetPath, res.clone()).catch(() => {});
        return res;
      } catch {
        return unavailable();
      } finally {
        vendorRequests--;
      }
    })());
    return;
  }
  if (ASSET_DIGESTS && !Object.hasOwn(ASSET_DIGESTS, assetPath) && e.request.mode !== "navigate") return;

  e.respondWith((async () => {
    // Only the manifest launch opens the public shell offline-first. The account gate still checks /api/auth/me.
    const installedLaunch = e.request.mode === "navigate" && url.pathname === "/" && url.search === "?launch=installed";
    const publicFile = e.request.mode !== "navigate" && !url.search && !e.request.headers?.has("Range") &&
      assetPath !== "/" && !assetPath.endsWith(".html") && ASSET_DIGESTS?.[assetPath];
    if (installedLaunch || publicFile) {
      const file = await installedFile(assetPath);
      if (file) return file;
    }
    if (!ASSET_DIGESTS && alias && (assetPath === "/styles.css" || assetPath === "/ui/tokens.css")) {
      const installed = await caches.open(CACHE).then((cache) => cache.match(assetPath)).catch(() => null);
      if (matchesManifest(installed)) return installed;
    }
    let response;
    try {
      response = await fetch(e.request, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
    } catch {
      countShellFetch("error");
      shellFallbackActive = true;
      await postTelemetry({ name: "cache_fallback", outcome: "fallback" }).catch(() => {});
      return cachedShell(e.request, assetPath);
    }
    if (!response.ok) {
      countShellFetch("error");
      return e.request.mode === "navigate" && response.status >= 500 ? cachedShell(e.request, assetPath) : response;
    }
    if (!matchesManifest(response)) {
      countShellFetch("error");
      void self.registration.update().catch(() => {});
      return cachedShell(e.request, assetPath);
    }
    countShellFetch("success");
    if (shellFallbackActive) {
      shellFallbackActive = false;
      await postTelemetry({ name: "cache_recovery", outcome: "recovered" }).catch(() => {});
    }
    if ((url.search && !installedLaunch) || response.status !== 200 ||
        (ASSET_DIGESTS && !Object.hasOwn(ASSET_DIGESTS, assetPath))) return response;
    const copy = response.clone();
    const store = caches.open(CACHE).then(async cache => {
      if (ASSET_DIGESTS && await responseDigest(copy) !== ASSET_DIGESTS[assetPath]) return;
      await cache.put(assetPath, copy);
    }).catch(() => {});
    // A navigation can start painting before Cache.put finishes reading the body.
    if (e.request.mode === "navigate") e.waitUntil(store);
    else await store;
    return response;
  })());
});

async function displayExtensionPush(descriptor, payload) {
  if (payload.protocol !== descriptor.protocol
      || typeof payload.reference !== "string" || !/^[A-Za-z0-9_-]{1,256}$/.test(payload.reference)) return;
  const url = new URL(descriptor.displayCheck, self.location.origin);
  url.searchParams.set("reference", payload.reference);
  url.searchParams.set("protocol", String(descriptor.protocol));
  try {
    const response = await fetch(url, {
      credentials: "same-origin", cache: "no-store", redirect: "error",
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
    if (!response.ok) return;
    const check = await response.json();
    if (check.protocol !== descriptor.protocol
        || typeof check.title !== "string" || typeof check.body !== "string"
        || typeof check.tag !== "string" || !/^[A-Za-z0-9_-]{1,128}$/.test(check.tag)
        || typeof check.hash !== "string" || !/^#[^\s]{1,512}$/.test(check.hash)) return;
    await self.registration.showNotification(check.title, {
      body: check.body,
      icon: "/icon-192.png",
      badge: "/notification-badge.png",
      data: { url: "/" + check.hash, hash: check.hash },
      tag: check.tag,
      renotify: check.renotify === true,
    });
  } catch {
    // A missing response or version is never permission to display.
  }
}

const NOTIFICATION_TEXT = {
  en: {
    answer: "Your answer is ready.",
    check_in: "Just checking in to see how you are.",
    reflection: "A reflection is available whenever you want it.",
    test: "Notifications are working on this device.",
  },
  es: {
    answer: "Tu respuesta está lista.",
    check_in: "Paso a ver cómo estás.",
    reflection: "Tienes una reflexión para ver cuando quieras.",
    test: "Las notificaciones funcionan en este dispositivo.",
  },
  pt: {
    answer: "Sua resposta está pronta.",
    check_in: "Passando para saber como você está.",
    reflection: "Há uma reflexão para você ver quando quiser.",
    test: "As notificações estão funcionando neste dispositivo.",
  },
};

async function notificationText(kind) {
  let language = "";
  try {
    const cache = await caches.open("therapy-app-language");
    language = await (await cache.match("/app-language"))?.text() ?? "";
  } catch {
    // The device language below is the app's own default.
  }
  const base = (language || self.navigator?.language || "en").toLowerCase().split(/[-_]/)[0];
  return (Object.hasOwn(NOTIFICATION_TEXT, base) ? NOTIFICATION_TEXT[base] : NOTIFICATION_TEXT.en)[kind];
}

// Push payloads intentionally carry no reflection text, only local navigation.
self.addEventListener("push", (event) => {
  let payload = {};
  try { payload = event.data ? event.data.json() : {}; } catch { payload = {}; }
  if (!payload || typeof payload !== "object") return;
  if (Object.hasOwn(PUSH_TYPES, payload.type)) {
    waitUntilWithTelemetry(event, displayExtensionPush(PUSH_TYPES[payload.type], payload));
    return;
  }
  if (payload.type !== undefined && payload.type !== "answer_available" && payload.type !== "reflection_available") return;
  const title = payload.title || "TheraPy";
  // An answer the owner is waiting on is not a reflection they may get to, and
  // it must not inherit the digest's tag: a shared tag REPLACES the standing
  // notification silently, so the one push that says "your answer is here"
  // would land as an edit to a digest the owner had already ignored.
  const isAnswer = payload.type === "answer_available";
  // Same reason for a check-in: today's must alert even over yesterday's.
  const isCheckIn = payload.channel === "check_in";
  const isPushTest = payload.channel === "push_test";
  waitUntilWithTelemetry(event, (async () => {
    await postTelemetry({ name: "push_lifecycle", outcome: "received" })
      .catch(() => {});
    await self.registration.showNotification(title, {
      body: await notificationText(
        isAnswer ? "answer" : isPushTest ? "test" : isCheckIn ? "check_in" : "reflection",
      ),
      icon: "/icon-192.png",
      badge: "/notification-badge.png",
      data: { url: payload.url || "/#model", job_id: payload.job_id, push_test: isPushTest },
      tag: isAnswer ? "therapy-answer-available"
        : isPushTest ? "therapy-push-test"
        : isCheckIn ? "therapy-check-in" : "therapy-reflection-available",
      renotify: isAnswer || isCheckIn || isPushTest,
    });
    if (isPushTest) {
      const clients = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
      for (const client of clients) {
        client.postMessage({ type: "push_test_received" });
      }
    }
    await postTelemetry({ name: "push_lifecycle", outcome: "shown" })
      .catch(() => {});
  })());
});

async function openHashInWindow(client, type, hash, jobId) {
  const { port1, port2 } = new MessageChannel();
  let timeout;
  try {
    return await new Promise((resolve) => {
      timeout = setTimeout(() => resolve(false), 250);
      // Old pages acknowledge every hash, but only route Memories at startup.
      port1.onmessage = event => resolve(hash !== "#model" || event.data === "#model");
      client.postMessage({ type, hash, jobId }, [port2]);
    });
  } catch {
    return false;
  } finally {
    clearTimeout(timeout);
    port1.close();
  }
}

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const target = new URL(
    event.notification.data?.url || "/#model",
    self.location.origin,
  );
  const jobId = event.notification.data?.job_id;
  const isPushTest = event.notification.data?.push_test === true;
  const hash = target.hash;
  const reflection = hash === "#check-ins" || hash === "#model";
  if (isPushTest) target.hash = "#check-ins?test=confirmed";
  else if (hash === "#check-ins" && jobId) target.hash = `#check-ins?job=${encodeURIComponent(jobId)}`;

  const route = (async () => {
    const clients = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    const app = reflection && clients.find(client => new URL(client.url).pathname === "/");
    for (const client of app ? [app, ...clients.filter(other => other !== app)] : clients) {
      const current = new URL(client.url);
      if (current.origin !== self.location.origin || !("focus" in client)) continue;
      if (current.pathname === "/" && isPushTest && await openHashInWindow(client, "push_test_confirmed", hash)) {
        return client.focus();
      }
      // A WindowClient can still report its URL from before a hash change.
      const extensionHash = event.notification.data?.hash;
      // Older tabs only handle the exact #check-ins hash on a warm tap.
      if (current.pathname === "/" && !isPushTest && (reflection || extensionHash === hash)
          && await openHashInWindow(client, "open_hash", hash, jobId)) {
        return client.focus();
      }
      // WebKit can keep the old document on a fragment-only navigation.
      if (hash === "#model" && !isPushTest && current.pathname === "/" && current.search === target.search) {
        return self.clients.openWindow(target.href);
      }
      const installedHome = current.pathname === "/" && current.search === "?launch=installed";
      if (current.pathname === target.pathname
          && (current.search === target.search || (installedHome && !target.search))
          && current.origin === target.origin && target.hash.startsWith("#session/")
          && await openHashInWindow(client, "open_answer", target.hash)) {
        return client.focus();
      }
      const navigated = await client.navigate(target.href).catch(() => null);
      if (navigated) return navigated.focus();
    }
    return self.clients.openWindow(target.href);
  })();

  // Old pages rely on the worker's receipt. Neither report may delay the tap.
  waitUntilWithTelemetry(event, Promise.all([
    route,
    postTelemetry({ name: "push_lifecycle", outcome: "clicked" }).catch(() => {}),
    jobId && fetch(`/api/proactivity/jobs/${encodeURIComponent(jobId)}/opened`, {
      method: "POST", keepalive: true, signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    }).catch(() => {}),
  ]));
});

function urlBase64ToUint8Array(value) {
  if (typeof value !== "string" || !value) throw new Error("missing public key");
  const padding = "=".repeat((4 - value.length % 4) % 4);
  const raw = atob((value + padding).replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from([...raw], (character) => character.charCodeAt(0));
}

async function endpointSubscriptionId(endpoint) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(endpoint));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function deleteSubscriptionByEndpoint(endpoint) {
  if (typeof endpoint !== "string" || !endpoint) return;
  try {
    const id = await endpointSubscriptionId(endpoint);
    await fetch(`/api/push/subscriptions/${id}`, {
      method: "DELETE",
      credentials: "same-origin",
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
  } catch {
    // Best-effort cleanup of the retired endpoint; ignore 404 or offline errors.
  }
}

async function handlePushSubscriptionChange(event) {
  const oldEndpoint = typeof event.oldSubscription?.endpoint === "string"
    ? event.oldSubscription.endpoint : null;
  let newEndpoint = null;
  let outcome = "deactivated";
  try {
    let subscription = event.newSubscription || null;
    if (!subscription) {
      if (!self.registration?.pushManager?.subscribe) {
        throw new Error("pushManager unavailable");
      }
      const keyResponse = await fetch("/api/push/public-key", {
        cache: "no-store",
        credentials: "same-origin",
        signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
      });
      if (!keyResponse.ok) throw new Error("public key unavailable");
      const keyBody = await keyResponse.json();
      const applicationServerKey = urlBase64ToUint8Array(keyBody?.public_key);
      if (applicationServerKey.length !== 65 || applicationServerKey[0] !== 4) {
        throw new Error("invalid public key");
      }
      subscription = await self.registration.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey,
      });
    }
    const serialized = subscription?.toJSON?.();
    const endpoint = serialized?.endpoint || subscription?.endpoint;
    const p256dh = serialized?.keys?.p256dh;
    const auth = serialized?.keys?.auth;
    if (!endpoint || !p256dh || !auth) throw new Error("incomplete push subscription");
    const response = await fetch("/api/push/subscriptions", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ endpoint, p256dh, auth }),
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
    if (!response.ok) throw new Error("push registration refused");
    const body = await response.json().catch(() => null);
    if (!body?.subscription_id) throw new Error("missing subscription id");
    newEndpoint = endpoint;
    outcome = "refreshed";
  } catch {
    outcome = "deactivated";
  }
  if (oldEndpoint && oldEndpoint !== newEndpoint) {
    await deleteSubscriptionByEndpoint(oldEndpoint);
  }
  await postTelemetry({ name: "push_lifecycle", outcome }).catch(() => {});
}

self.addEventListener("pushsubscriptionchange", (event) => {
  waitUntilWithTelemetry(event, handlePushSubscriptionChange(event));
});
