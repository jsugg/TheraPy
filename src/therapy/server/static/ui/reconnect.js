/* When to try again, and when to stop trying and say so.
 *
 * Nearly every dropped connection comes back, and most of them inside two
 * attempts. Announcing each one would teach the owner to ignore the banner,
 * which is worse than not having one — so the app retries before it says
 * anything at all.
 *
 * Retrying needs bounding in both directions. The wait between attempts grows,
 * or a server that is down is asked again twice a second for as long as the app
 * is open. And the recovery as a whole has a wall-clock budget, because an
 * attempt that hangs spends the owner's patience just as fast as one that fails
 * — a schedule that only counts attempts would sit in silence for the better
 * part of a minute waiting politely for its turn.
 *
 * The transport is told while this is in progress, because "we are still trying"
 * is a fact about the connection and there is no second place to keep it.
 */
(() => {
  "use strict";

  // Doubling from half a second and held at the last: four attempts inside
  // eight seconds, which is the window a Wi-Fi roam or an ICE consent refresh
  // resolves in.
  const DELAYS_MS = Object.freeze([500, 1000, 2000, 4000]);

  // Counted from the first failure rather than summed from the delays, so a
  // hung attempt spends it too. It is the owner's wait being bounded here, not
  // our arithmetic.
  const BUDGET_MS = 12000;

  // Subtracted, never added, so no attempt ever lands later than its slot.
  const JITTER = 0.25;

  let startedAt = 0;
  let attempts = 0;
  let timer = null;
  let deadline = null;
  let abandon = null;

  /* Whether this recovery ended by giving up rather than by succeeding.
   *
   * A peer that has died does not go quiet: it emits `disconnected` and `failed`
   * for as long as the page is open. Letting any of those arm a fresh budget
   * means the budget bounds one attempt each and nothing overall, and the owner
   * watches the banner they were finally shown disappear back into a spinner.
   * Giving up sticks until something clears it, and only two things do: a
   * connection that carries, and the owner asking again themselves. */
  let abandoned = false;

  /* A hidden page spends no budget. A locked phone has its networking held by
   * the OS, so the clock would run out on attempts that could not be made and
   * the owner would unlock into an outage nobody had watched happen. The last
   * retry asked for while hidden waits here, and coming back gives it a fresh
   * budget. */
  let lastRun = null;
  let deferred = null;

  // The account gate's lock screen holds the page as surely as the OS does:
  // the server refuses every attempt with 423 until the owner unlocks.
  function hidden() {
    return document.visibilityState === "hidden"
      || document.documentElement.classList.contains("therapy-covered");
  }

  function nextDelay() {
    const base = DELAYS_MS[Math.min(attempts, DELAYS_MS.length - 1)];
    return Math.round(base * (1 - Math.random() * JITTER));
  }

  /* Start the clock on this recovery, once, and set the alarm that ends it.
   *
   * The alarm is what makes the budget real. Checking it only when the next
   * attempt is scheduled leaves an attempt that never finishes retrying
   * forever, silently — which is the failure this module exists to prevent,
   * arrived at from the other side. */
  function arm() {
    if (startedAt !== 0) return;

    startedAt = Date.now();
    armDeadline();
  }

  /* The alarm that ends a recovery, and the only place that reports it.
   *
   * Measured from the current `startedAt` rather than printed from the
   * constant: `progress()` re-arms this same alarm, so the constant describes
   * the budget and says nothing about what this recovery actually spent. */
  function armDeadline() {
    deadline = window.setTimeout(() => {
      deadline = null;
      console.info(
        `[recovery] budget exhausted after ${Date.now() - startedAt}ms`
        + ` (budget ${BUDGET_MS}ms); abandoning`,
      );
      stop();
      abandoned = true;
      if (abandon) abandon();
    }, BUDGET_MS);
  }

  /* Arrange the next attempt, or report that there will not be one.
   *
   * Answering `false` is the moment the failure becomes news: everything we
   * could do about it quietly has been done. */
  function schedule(run) {
    if (typeof run !== "function") return false;
    // Already given up on this one. Said once, and it stays said.
    if (abandoned) {
      console.info("[recovery] ignored: already abandoned");
      return false;
    }
    if (hidden()) {
      deferred = run;
      window.Transport?.observe({ recovering: true });
      return true;
    }
    if (timer !== null) return true;
    lastRun = run;
    arm();
    const delay = nextDelay();
    if (Date.now() - startedAt + delay > BUDGET_MS) {
      console.info(`[recovery] out of road: no retry fits the remaining budget`);
      stop();
      return false;
    }
    attempts += 1;
    console.info(`[recovery] retry ${attempts} in ~${delay}ms`);
    window.Transport?.observe({ recovering: true });
    timer = window.setTimeout(() => {
      timer = null;
      run();
    }, delay);
    return true;
  }

  /* The recovery is over — it worked, it was given up on, or the owner took
   * over. All three leave nothing scheduled and the next one starting fresh. */
  function stop() {
    if (timer !== null) window.clearTimeout(timer);
    if (deadline !== null) window.clearTimeout(deadline);
    timer = null;
    deadline = null;
    startedAt = 0;
    attempts = 0;
    abandoned = false;
    lastRun = null;
    deferred = null;
    window.Transport?.observe({ recovering: false });
  }

  function pause() {
    if (startedAt === 0) return;
    console.info("[recovery] paused: page hidden");
    deferred ??= lastRun;
    if (timer !== null) window.clearTimeout(timer);
    if (deadline !== null) window.clearTimeout(deadline);
    timer = null;
    deadline = null;
    startedAt = 0;
    attempts = 0;
  }

  /* Back in view: whatever was given up on or put off starts over with the
   * whole budget, so the owner is told only about a failure they watched. */
  function resume() {
    if (hidden()) return;
    abandoned = false;
    const run = deferred;
    deferred = null;
    if (run === null) return;
    console.info("[recovery] resumed: page visible");
    schedule(run);
  }

  document.addEventListener("visibilitychange", () => {
    if (hidden()) pause();
    else resume();
  });
  window.addEventListener("pageshow", resume);
  document.addEventListener("therapy:covered", pause);
  document.addEventListener("therapy:uncovered", resume);

  /* Real progress happened: the server accepted this recovery's offer and the
   * two ends are negotiating. That is no longer a recovery that keeps failing,
   * so the clock restarts — otherwise a budget spent waiting out a warming
   * server executes the very connect it waited for (gate m36: the answer
   * landed 150 ms before the alarm). An already-abandoned recovery stays
   * abandoned; only carrying the connection or the owner clears that. */
  function progress() {
    if (startedAt === 0 || abandoned) return;
    console.info("[recovery] progress: recovery clock restarted");
    startedAt = Date.now();
    attempts = 0;
    if (timer !== null) window.clearTimeout(timer);
    timer = null;
    if (deadline !== null) window.clearTimeout(deadline);
    armDeadline();
  }

  window.Reconnect = {
    DELAYS_MS,
    BUDGET_MS,
    JITTER,
    get attempts() {
      return attempts;
    },
    get recovering() {
      return startedAt !== 0 || deferred !== null;
    },
    // Tried, and out of road. Distinct from "not recovering", which is also
    // true before anything has gone wrong.
    get abandoned() {
      return abandoned;
    },
    // What to do when the budget runs out with an attempt still in flight.
    // The `false` from `schedule` covers giving up with a caller on the stack;
    // this covers giving up when there is nobody there to tell.
    get onAbandon() {
      return abandon;
    },
    set onAbandon(handler) {
      abandon = typeof handler === "function" ? handler : null;
    },
    schedule,
    progress,
    stop,
  };
})();
