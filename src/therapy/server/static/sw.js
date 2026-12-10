/* Minimal service worker: app-shell cache for installability. The live
 * conversation (WebRTC, /api/*) is never cached. Shell fetches carry a
 * timeout: a hung server (wedged Docker VM) must degrade to the cached
 * shell in seconds, not spin forever. */
const CACHE = "therapy-shell-v99";
// Immutable hands-free VAD runtime and model (/vendor/vad/) keep their own cache
// bucket so shell updates do not force phones to re-download ~16 MB.
const VENDOR_CACHE = "therapy-vendor-vad-v1";
const SHELL = [
  "/", "/ui/tokens.css", "/styles.css", "/ui/i18n.js", "/ui/dates.js",
  "/ui/sheet.js", "/ui/toast.js", "/ui/app-update.js",
  "/ui/sessions.js", "/ui/memory.js",
  "/ui/transport.js", "/ui/reconnect.js", "/ui/turn.js", "/ui/cues.js",
  "/ui/constellation.js",
  "/ui/voice-dock.js", "/ui/voice-wave.js",
  "/ui/answer-ownership.js", "/ui/crisis-resources.js",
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
  "/capture-v62/recovery-store.js", "/capture-v62/voice-outbox.js", "/capture-v62/voice-dock.js",
  "/capture-v62/worklet-dock.js", "/capture-v62/render-worklet.js", "/capture-v62/render-batcher.js",
  "/capture-v62/silero-vad.js",
  "/ui/fonts/inter-latin.woff2", "/ui/fonts/inter-latin-ext.woff2",
  "/ui/fonts/newsreader-latin.woff2", "/ui/fonts/newsreader-latin-ext.woff2",
  "/icon.svg", "/icon-192.png", "/icon-512.png", "/icon-maskable-192.png", "/icon-maskable-512.png",
  "/apple-touch-icon.png", "/notification-badge.png",
  // Default companion pack, so the presence layer renders offline on first load;
  // other avatars runtime-cache on demand via the fetch handler below.
  "/avatars/index.json", "/avatars/luna/manifest.json",
  "/avatars/luna/portrait.webp", "/avatars/luna/portrait-sm.webp",
];
// Served only when accounts are enabled; precached when present (200) and skipped on 404.
const OPTIONAL_SHELL = ["/ui/account-gate.js"];
const FETCH_TIMEOUT_MS = 8000;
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

self.addEventListener("install", (e) => {
  // Activate as soon as installed instead of waiting for every old tab to
  // close. A device that has loaded many versions of this app otherwise keeps
  // a stale worker in charge while the new one sits "waiting" — a controlling
  // worker that never updates is a known way to lose Chrome's install option.
  waitUntilWithTelemetry(e, (async () => {
    const cache = await caches.open(CACHE);
    await cache.addAll(SHELL);
    if (typeof fetch === "function") {
      await Promise.all(OPTIONAL_SHELL.map((url) =>
        fetch(url).then((res) => (res.ok ? cache.put(url, res) : undefined)).catch(() => {}),
      ));
    }
    await self.skipWaiting();
    await postTelemetry({ name: "sw_lifecycle", outcome: "installed" })
      .catch(() => {});
  })());
});

self.addEventListener("activate", (e) => {
  waitUntilWithTelemetry(e, (async () => {
    await Promise.all([
      caches.keys().then((keys) =>
        Promise.all(
          keys.filter((k) => k !== CACHE && k !== VENDOR_CACHE).map((k) => caches.delete(k)),
        )
      ),
      // Control already-open pages immediately (no reload needed), so the
      // page is service-worker-controlled on first visit.
      self.clients.claim(),
    ]);
    await self.clients.matchAll({ type: "window", includeUncontrolled: true })
      .then((clients) => {
        for (const client of clients) client.postMessage({ type: "sw_activated", version: CACHE });
      })
      .catch(() => {});
    await postTelemetry({ name: "sw_lifecycle", outcome: "activated" })
      .catch(() => {});
  })());
});

self.addEventListener("message", (event) => {
  if (event.data?.type === "sw_version") event.ports?.[0]?.postMessage({ version: CACHE });
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.pathname.startsWith("/api/")
      || url.pathname === "/health" || url.pathname === "/ready") return;
  if (url.pathname.startsWith("/vendor/vad/")) {
    e.respondWith((async () => {
      const cache = await caches.open(VENDOR_CACHE);
      const cached = await cache.match(e.request);
      if (cached) return cached;
      try {
        const res = await fetch(e.request, {
          signal: AbortSignal.timeout(VENDOR_FETCH_TIMEOUT_MS),
        });
        if (res.ok) await cache.put(e.request, res.clone());
        return res;
      } catch {
        return new Response("TheraPy VAD asset unavailable right now.", {
          status: 503,
          headers: { "Content-Type": "text/plain" },
        });
      }
    })());
    return;
  }
  e.respondWith(
    fetch(e.request, {
      signal: AbortSignal.timeout(url.pathname.startsWith("/vendor/") ? VENDOR_FETCH_TIMEOUT_MS : FETCH_TIMEOUT_MS),
    })
      .then(async (res) => {
        if (!res.ok) {
          // A resolved 4xx/5xx is NOT shell success: never cache it, never
          // clear fallback state, count it as an error.
          countShellFetch("error");
          if (e.request.mode === "navigate" && res.status >= 500) {
            return (await caches.match("/")) ?? res;
          }
          return res;
        }
        countShellFetch("success");
        if (shellFallbackActive) {
          shellFallbackActive = false;
          await postTelemetry({ name: "cache_recovery", outcome: "recovered" })
            .catch(() => {});
        }
        const copy = res.clone();
        caches.open(CACHE).then((c) => c.put(e.request, copy));
        return res;
      })
      .catch(async () => {
        shellFallbackActive = true;
        await postTelemetry({ name: "cache_fallback", outcome: "fallback" })
          .catch(() => {});
        const cached = await caches.match(e.request);
        if (cached) return cached;
        return new Response("TheraPy server is not reachable right now.", {
          status: 503,
          headers: { "Content-Type": "text/plain" },
        });
      })
  );
});

// Push payloads intentionally carry no reflection text, only local navigation.
self.addEventListener("push", (event) => {
  let payload = {};
  try { payload = event.data ? event.data.json() : {}; } catch { payload = {}; }
  const title = payload.title || "TheraPy";
  // An answer the owner is waiting on is not a reflection they may get to, and
  // it must not inherit the digest's tag: a shared tag REPLACES the standing
  // notification silently, so the one push that says "your answer is here"
  // would land as an edit to a digest the owner had already ignored.
  const isAnswer = payload.type === "answer_available";
  waitUntilWithTelemetry(event, (async () => {
    await postTelemetry({ name: "push_lifecycle", outcome: "received" })
      .catch(() => {});
    await self.registration.showNotification(title, {
      body: isAnswer
        ? "Your answer is ready."
        : "A reflection is available whenever you want it.",
      icon: "/icon-192.png",
      badge: "/notification-badge.png",
      data: { url: payload.url || "/#model", job_id: payload.job_id },
      tag: isAnswer ? "therapy-answer-available" : "therapy-reflection-available",
      renotify: isAnswer,
    });
    await postTelemetry({ name: "push_lifecycle", outcome: "shown" })
      .catch(() => {});
  })());
});

async function openAnswerInWindow(client, hash) {
  const { port1, port2 } = new MessageChannel();
  let timeout;
  try {
    return await new Promise((resolve) => {
      timeout = setTimeout(() => resolve(false), 250);
      port1.onmessage = () => resolve(true);
      client.postMessage({ type: "open_answer", hash }, [port2]);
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
  waitUntilWithTelemetry(event, (async () => {
    await postTelemetry({ name: "push_lifecycle", outcome: "clicked" })
      .catch(() => {});
    // The open signal: a tap is the one honest proof the contact was seen, so
    // report it before routing. Best-effort — a missed ping just leaves the
    // ledger silent, never wrong.
    if (jobId) {
      await fetch(
        `/api/proactivity/jobs/${encodeURIComponent(jobId)}/opened`,
        { method: "POST", keepalive: true },
      ).catch(() => {});
    }
    const clients = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    for (const client of clients) {
      const current = new URL(client.url);
      if (current.origin !== self.location.origin || !("focus" in client)) continue;
      // A WindowClient can still report its URL from before a hash change.
      if (current.pathname === target.pathname && current.search === target.search
          && current.origin === target.origin && target.hash.startsWith("#session/")
          && await openAnswerInWindow(client, target.hash)) {
        return client.focus();
      }
      const navigated = await client.navigate(target.href).catch(() => null);
      if (navigated) return navigated.focus();
    }
    return self.clients.openWindow(target.href);
  })());
});

self.addEventListener("pushsubscriptionchange", (event) => {
  const outcome = event.newSubscription ? "refreshed" : "deactivated";
  waitUntilWithTelemetry(event, postTelemetry({
    name: "push_lifecycle", outcome,
  }));
});
