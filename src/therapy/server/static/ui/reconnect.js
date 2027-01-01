/* When to try again, and when a failure we are still repairing becomes news.
 *
 * Nearly every dropped connection comes back, most of them inside two attempts,
 * a frozen or killed voice process inside half a minute and a restarting server
 * inside two. So the app keeps trying for as long as somebody can see it, and
 * speaks of it only when it gives up: when there is nothing left that it has not
 * tried. The attempts go on behind the banner, which leaves by itself once one carries.
 */
(() => {
  "use strict";

  // The pause before each attempt, held at the last: a server that is back is
  // reached within seconds, and one that is down is asked at most every few.
  const DELAYS_MS = Object.freeze([500, 1000, 2000, 4000, 5000]);

  // The pause before a message, or work on one, that the server would not do now is asked for
  // again: it is there and has other work, so it is asked less often.
  const MESSAGE_DELAYS_MS = Object.freeze([2000, 4000, 8000, 16000, 20000]);

  // And once its owner was told: ever less often, because each costs the server work.
  const TOLD_DELAYS_MS = Object.freeze([20000, 40000, 80000, 160000, 300000]);

  // Subtracted, never added, so no attempt ever lands later than its slot.
  const JITTER = 0.25;

  /* The one rule for when a failure is told, for the connection and for everything else
   * the app repairs by itself: when it gives up. That is no number of tries or seconds. It
   * is the moment a try that began once the server had the time for one whole repair of
   * itself has failed too, to its own end. Every try uses all there is: a new connection
   * asks for the relays again, offers, and calls directly and over each relay; a message
   * goes over the channel, by post, and over a new connection.
   *
   * The longest repair is the watchdog's (scripts/watchdog.py): three checks of 15 and 10 s
   * to notice a server that hangs, 15 s to stop it, 120 s for the new one to start. */
  const SERVER_REPAIR_MS = 210000;

  // An attempt has failed once nothing about it moved for this long. Longer than
  // the server holds a peer that never connects (PENDING_PEER_BUDGET_S, 12 s), so
  // an attempt the server would still take is never thrown away here.
  const STALL_MS = 15000;

  let startedAt = 0;
  let attemptedAt = 0;
  let attempts = 0;
  let timer = null;
  let stall = null;
  let onStalled = null;

  /* A hidden page and a phone without a network try nothing: the OS holds their
   * networking. The retry asked for meanwhile waits here, and goes out at once,
   * with its patience whole, when they are back. Voice sessions can explicitly
   * opt into background recovery via `setAllowHidden` while staying silent on
   * `gaveUp` until the owner returns. */
  let lastRun = null;
  let deferred = null;
  let allowHiddenPredicate = null;

  function isHardLocked() {
    const classes = document.documentElement.classList;
    return classes.contains("therapy-covered") && !classes.contains("therapy-visual-only");
  }

  // The account gate's lock screen holds the page as surely as the OS does:
  // the server refuses every attempt with 423 until the owner unlocks.
  function held() {
    return document.visibilityState === "hidden"
      || document.documentElement.classList.contains("therapy-covered")
      || navigator.onLine === false;
  }

  function voiceHeld() {
    if (navigator.onLine === false || isHardLocked()) return true;
    if (document.visibilityState === "hidden") {
      try {
        if (typeof allowHiddenPredicate === "function" && allowHiddenPredicate()) return false;
      } catch {
        return true;
      }
      return true;
    }
    return false;
  }

  // Of a try that failed: `failingForMs` is how long it had been failing when that try began.
  function gaveUp(failingForMs) {
    return failingForMs >= SERVER_REPAIR_MS;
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
   * while somebody can see the app, told once the app gives up, and made again after that. */
  function patience(delays = DELAYS_MS, toldDelays = delays.slice(-1)) {
    let since = 0;
    let began = 0;
    let tries = 0;
    let told = false;
    let waiting = null;
    const wait = (run, delay) => {
      window.clearTimeout(waiting);
      waiting = window.setTimeout(() => {
        waiting = null;
        if (held()) {
          wait(run, DELAYS_MS.at(-1));
          return;
        }
        began = Date.now();
        run();
      }, delay);
    };
    return {
      // Arrange the next try. True the one time the app gives up.
      failed(run) {
        if (since === 0) since = began = Date.now();
        const givesUp = !told && gaveUp(began - since);
        if (givesUp) {
          told = true;
          tries = 0;
        }
        wait(run, delayAfter(tries, told ? toldDelays : delays));
        tries += 1;
        return givesUp;
      },
      // True when it takes back something that was told.
      stop() {
        const wasTold = told;
        window.clearTimeout(waiting);
        waiting = null;
        since = 0;
        tries = 0;
        told = false;
        return wasTold;
      },
    };
  }

  function clearStall() {
    if (stall !== null) window.clearTimeout(stall);
    stall = null;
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
    attemptedAt = Date.now();
    progress();
  }

  function attempt(run) {
    started();
    run();
  }

  /* Arrange the next attempt. The one before it, if there was one, has failed. */
  function schedule(run) {
    if (typeof run !== "function") return;
    if (voiceHeld()) {
      deferred = run;
      window.Transport?.observe({ recovering: true });
      return;
    }
    if (timer !== null) return;
    if (document.visibilityState === "visible" && startedAt !== 0 && gaveUp(attemptedAt - startedAt)) {
      window.Transport?.observe({ gaveUp: true });
    }
    arrange(run, delayAfter(attempts));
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
  }

  /* The recovery is over: it worked, or the owner took over. */
  function stop() {
    forget();
    lastRun = null;
    deferred = null;
    window.Transport?.observe({ recovering: false, gaveUp: false });
  }

  function pause() {
    if (startedAt === 0) return;
    console.info("[recovery] paused");
    deferred ??= lastRun;
    forget();
    window.Transport?.observe({ gaveUp: false });
  }

  function resume() {
    if (voiceHeld()) return;
    // Returning to visible after hidden retries resets outage patience so a
    // phone whose background networking was held never greets the user with a banner.
    if (document.visibilityState === "visible" && startedAt !== 0) {
      startedAt = Date.now();
      window.Transport?.observe({ gaveUp: false });
    }
    if (deferred === null) return;
    const run = deferred;
    deferred = null;
    console.info("[recovery] resumed");
    // After every listener of the event that brought the page back.
    if (timer === null) arrange(run, 0);
  }

  function setAllowHidden(predicate) {
    allowHiddenPredicate = typeof predicate === "function" ? predicate : null;
  }

  const settle = () => { if (voiceHeld()) pause(); else resume(); };
  document.addEventListener("visibilitychange", settle);
  window.addEventListener("pageshow", resume);
  document.addEventListener("therapy:covered", (event) => {
    if (event?.detail?.visualOnly === true) return;
    pause();
  });
  document.addEventListener("therapy:uncovered", resume);
  window.addEventListener("offline", pause);
  window.addEventListener("online", resume);

  window.Reconnect = {
    DELAYS_MS,
    MESSAGE_DELAYS_MS,
    TOLD_DELAYS_MS,
    JITTER,
    SERVER_REPAIR_MS,
    STALL_MS,
    gaveUp,
    mayPass,
    delayAfter,
    patience,
    setAllowHidden,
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
    progress,
    now,
    stop,
  };
})();
