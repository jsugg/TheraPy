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

  // The pause before a message, or work on one, that the server would not do now is asked for
  // again: it is there and has other work, so it is asked less often.
  const MESSAGE_DELAYS_MS = Object.freeze([2000, 4000, 8000, 16000, 20000]);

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

  function delayAfter(tries, delays = DELAYS_MS) {
    const base = delays[Math.min(tries, delays.length - 1)];
    return Math.round(base * (1 - Math.random() * JITTER));
  }

  /* No server answered, or one that says "not now": making the request again can work.
   * Any other refusal is an answer. */
  function mayPass(error) {
    if (error?.name === "AbortError" || error?.reported) return false;
    return error?.status === undefined || error.status >= 500 || [408, 425, 429].includes(error.status);
  }

  /* The same rule for a request the page makes for itself: made again after the same pauses,
   * while somebody can see the app, and told only once enough of them have failed. */
  function patience(delays = DELAYS_MS) {
    let since = 0;
    let tries = 0;
    let told = false;
    let waiting = null;
    const wait = (run, delay) => {
      window.clearTimeout(waiting);
      waiting = window.setTimeout(() => {
        waiting = null;
        if (held()) wait(run, DELAYS_MS.at(-1));
        else run();
      }, delay);
    };
    return {
      // Arrange the next try. True the one time the failure is worth telling.
      failed(run) {
        if (since === 0) since = Date.now();
        wait(run, delayAfter(tries, delays));
        tries += 1;
        if (told || !worthTelling(tries, Date.now() - since)) return false;
        told = true;
        return true;
      },
      stop() {
        window.clearTimeout(waiting);
        waiting = null;
        since = 0;
        tries = 0;
        told = false;
      },
    };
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
    arrange(run, delayAfter(attempts));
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
    MESSAGE_DELAYS_MS,
    JITTER,
    TELL_AFTER_TRIES,
    TELL_AFTER_MS,
    STALL_MS,
    worthTelling,
    mayPass,
    delayAfter,
    patience,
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
