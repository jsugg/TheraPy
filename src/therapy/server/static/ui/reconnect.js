/* When to try again, and when a failure we are still repairing becomes news.
 *
 * Nearly every dropped connection comes back, most of them inside two attempts,
 * a frozen or killed voice process inside half a minute and a restarting server
 * inside two. So the app keeps trying for as long as somebody can see it, and
 * says nothing while trying is likely to work. Telling is not giving up: the
 * attempts go on behind the banner, which leaves by itself once one carries.
 */
(() => {
  "use strict";

  // The pause before each attempt, held at the last: a server that is back is
  // reached within seconds, and one that is down is asked at most every few.
  const DELAYS_MS = Object.freeze([500, 1000, 2000, 4000, 5000]);

  // Subtracted, never added, so no attempt ever lands later than its slot.
  const JITTER = 0.25;

  /* The one rule for when a failure is told, for the connection and for a
   * message alike: this many tries in a row have failed AND this long has
   * passed since the first.
   *
   * A frozen voice process is noticed, replaced and warm again in 25 to 40 s; a
   * server restart takes 1 to 2 minutes. 150 s is the longer of the two and one
   * more attempt. Eight is how many attempts fit in it when every one has to
   * time out (OFFER_ANSWER_BUDGET_MS and a pause), so a few slow failures are
   * never enough and a server that hangs is not told later than one that refuses. */
  const TELL_AFTER_TRIES = 8;
  const TELL_AFTER_MS = 150000;

  // An attempt has failed once nothing about it moved for this long. Longer than
  // the server holds a peer that never connects (PENDING_PEER_BUDGET_S, 12 s), so
  // an attempt the server would still take is never thrown away here.
  const STALL_MS = 15000;

  let startedAt = 0;
  let attempts = 0;
  let refusals = 0;
  let timer = null;
  let stall = null;
  let onStalled = null;

  /* A hidden page and a phone without a network try nothing: the OS holds their
   * networking. The retry asked for meanwhile waits here, and goes out at once,
   * with its patience whole, when they are back. */
  let lastRun = null;
  let deferred = null;

  // The account gate's lock screen holds the page as surely as the OS does:
  // the server refuses every attempt with 423 until the owner unlocks.
  function held() {
    return document.visibilityState === "hidden"
      || document.documentElement.classList.contains("therapy-covered")
      || navigator.onLine === false;
  }

  function worthTelling(tries, elapsedMs) {
    return tries >= TELL_AFTER_TRIES && elapsedMs >= TELL_AFTER_MS;
  }

  function nextDelay() {
    const base = DELAYS_MS[Math.min(attempts, DELAYS_MS.length - 1)];
    return Math.round(base * (1 - Math.random() * JITTER));
  }

  function clearStall() {
    if (stall !== null) window.clearTimeout(stall);
    stall = null;
  }

  // Judged only when a try fails, so an attempt under way is left to finish.
  function tellIfWorthIt() {
    if (!worthTelling(attempts + refusals, Date.now() - startedAt)) return;
    window.Transport?.observe({ overdue: true });
  }

  function arrange(run, delay) {
    lastRun = run;
    if (startedAt === 0) startedAt = Date.now();
    attempts += 1;
    console.info(`[recovery] retry ${attempts} in ~${delay}ms`);
    window.Transport?.observe({ recovering: true });
    timer = window.setTimeout(() => attempt(run), delay);
  }

  // An attempt began, this schedule's or one somebody asked for: no pause is waited out
  // behind it, or its end would replace the peer being built.
  function started() {
    if (timer !== null) window.clearTimeout(timer);
    timer = null;
    progress();
  }

  function attempt(run) {
    started();
    run();
  }

  /* Arrange the next attempt. The one before it, if there was one, has failed. */
  function schedule(run) {
    if (typeof run !== "function") return;
    if (held()) {
      deferred = run;
      window.Transport?.observe({ recovering: true });
      return;
    }
    if (timer !== null) return;
    if (startedAt !== 0) tellIfWorthIt();
    arrange(run, nextDelay());
  }

  // The server answered this attempt with "not yet": a try that failed, inside an
  // attempt that goes on.
  function refused() {
    if (startedAt === 0) return;
    refusals += 1;
    tellIfWorthIt();
    progress();
  }

  // Now rather than at the end of the pause: the person pressed the microphone.
  function now() {
    if (timer !== null) attempt(lastRun);
  }

  /* Something about the attempt moved, so it is alive and gets its time again. */
  function progress() {
    if (startedAt === 0) return;
    clearStall();
    stall = window.setTimeout(() => {
      stall = null;
      if (timer !== null || startedAt === 0) return;
      console.info(`[recovery] nothing moved for ${STALL_MS}ms`);
      onStalled?.();
    }, STALL_MS);
  }

  function forget() {
    if (timer !== null) window.clearTimeout(timer);
    clearStall();
    timer = null;
    startedAt = 0;
    attempts = 0;
    refusals = 0;
  }

  /* The recovery is over: it worked, or the owner took over. */
  function stop() {
    forget();
    lastRun = null;
    deferred = null;
    window.Transport?.observe({ recovering: false, overdue: false });
  }

  function pause() {
    if (startedAt === 0) return;
    console.info("[recovery] paused");
    deferred ??= lastRun;
    forget();
    window.Transport?.observe({ overdue: false });
  }

  function resume() {
    if (held() || deferred === null) return;
    const run = deferred;
    deferred = null;
    console.info("[recovery] resumed");
    // After every listener of the event that brought the page back.
    if (timer === null) arrange(run, 0);
  }

  const settle = () => { if (held()) pause(); else resume(); };
  document.addEventListener("visibilitychange", settle);
  window.addEventListener("pageshow", resume);
  document.addEventListener("therapy:covered", pause);
  document.addEventListener("therapy:uncovered", resume);
  window.addEventListener("offline", pause);
  window.addEventListener("online", resume);

  window.Reconnect = {
    DELAYS_MS,
    JITTER,
    TELL_AFTER_TRIES,
    TELL_AFTER_MS,
    STALL_MS,
    worthTelling,
    get attempts() {
      return attempts;
    },
    get recovering() {
      return startedAt !== 0 || deferred !== null;
    },
    // What to do with an attempt that stopped moving.
    get onStalled() {
      return onStalled;
    },
    set onStalled(handler) {
      onStalled = typeof handler === "function" ? handler : null;
    },
    schedule,
    started,
    refused,
    progress,
    now,
    stop,
  };
})();
