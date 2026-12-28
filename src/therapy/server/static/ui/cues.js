/* Recording, made perceptible — and made so more than one way.
 *
 * The cue follows the turn, not the gesture: it answers "is it hearing me now",
 * which a haptic on the pointer never did and hands-free, having no pointer,
 * never answered at all. Three channels, because no one of them reaches
 * everyone. Visual is mandatory and cannot be switched off. Audio is off until
 * asked for, because unexpected sound in a therapy app is intrusive. Haptic is
 * off until asked for too, best-effort, and, being motion, stands down when
 * motion is declined.
 *
 * A pressed turn is the exception to following the turn: its buzz comes from
 * the press and the release themselves (buzzPress, buzzRelease), because Chrome
 * for Android drops a vibration fired outside the gesture, and that one is felt.
 */
(function () {
  "use strict";

  const SOUND_KEY = "cueSound";
  const HAPTIC_KEY = "cueHaptic";
  // A short blip up to open a turn, a lower one to close it.
  const TONE = Object.freeze({ start: 660, stop: 440 });
  // A single tap to open, a softer double to close.
  const HAPTIC = Object.freeze({ start: 12, stop: [8, 24] });
  // Strong enough to feel on a budget Android phone through a held press.
  const PRESS = Object.freeze({ press: 25, release: 18 });

  let indicator = null;
  let audio = null;
  let sound = readPreference(SOUND_KEY);
  let haptic = readPreference(HAPTIC_KEY);
  // A press already buzzed for this turn, so its cues do not buzz again.
  let pressed = false;
  let turnFromPress = false;
  let turnFromHandsFree = false;
  let last = Object.freeze({ visual: false, audio: false, haptic: false });
  // A client that opts in shows "recording" only once the microphone delivers
  // sound, not at the press (spec decisions, 2026-11-26, push-to-talk enable).
  let waitForSound = false;
  let awaitingSound = false;

  function readPreference(key) {
    try {
      return window.localStorage.getItem(key) === "on";
    } catch {
      return false;
    }
  }

  function reducedMotion() {
    return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
  }

  function element() {
    if (!indicator) indicator = document.getElementById("recording-cue");
    return indicator;
  }

  function show(on) {
    const el = element();
    if (!el) return false;
    el.hidden = !on;
    el.classList.toggle("on", on);
    return true;
  }

  function buzz(pattern) {
    // Motion declined takes the haptic with the animation; support absent takes
    // it on its own. Either way the visual has already carried the cue.
    if (!haptic || reducedMotion() || typeof navigator.vibrate !== "function") return false;
    try {
      return navigator.vibrate(pattern) === true;
    } catch {
      return false;
    }
  }

  function tone(frequency) {
    if (!sound) return false;
    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) return false;
      audio = audio || new AudioContextClass();
      if (audio.state === "suspended") void audio.resume();
      const at = audio.currentTime;
      const osc = audio.createOscillator();
      const gain = audio.createGain();
      osc.type = "sine";
      osc.frequency.value = frequency;
      // Shaped so it opens and closes without a click.
      gain.gain.setValueAtTime(0, at);
      gain.gain.linearRampToValueAtTime(0.05, at + 0.01);
      gain.gain.linearRampToValueAtTime(0, at + 0.09);
      osc.connect(gain).connect(audio.destination);
      osc.start(at);
      osc.stop(at + 0.1);
      return true;
    } catch {
      return false;
    }
  }

  function inHandsFree() {
    return document.getElementById("hands-free")?.getAttribute("aria-pressed") === "true"
      || document.getElementById("focus-mode")?.hidden === false;
  }

  function announce(phase) {
    const visual = show(phase === "start");
    const played = !(turnFromHandsFree || inHandsFree()) && tone(TONE[phase]);
    const buzzed = !turnFromPress && buzz(HAPTIC[phase]);
    last = Object.freeze({ visual, audio: played, haptic: buzzed });
  }

  // Take the dot down without punctuating: a cancel ends the recording but is
  // not a turn, so it earns neither a tone nor a buzz.
  function clear() {
    show(false);
    last = Object.freeze({ visual: false, audio: false, haptic: false });
  }

  function persist(key, on) {
    try {
      window.localStorage.setItem(key, on ? "on" : "off");
    } catch {
      /* A preference we could not persist is still honoured this session. */
    }
  }

  window.Cues = Object.freeze({
    get sound() {
      return sound;
    },
    set sound(value) {
      sound = value === true;
      persist(SOUND_KEY, sound);
    },
    get haptic() {
      return haptic;
    },
    set haptic(value) {
      haptic = value === true;
      persist(HAPTIC_KEY, haptic);
    },
    // Call from inside the gesture's own event handler.
    buzzPress() {
      if (!buzz(PRESS.press)) return false;
      pressed = true;
      return true;
    },
    buzzRelease() {
      return buzz(PRESS.release);
    },
    // Felt like a press, but no turn follows it.
    buzzPreview() {
      return buzz(PRESS.press);
    },
    // The press ended without a recording, so the next turn's cues are its own.
    clearPress() {
      pressed = false;
    },
    // What the last cue actually did, reported by the code that did it.
    get lastChannels() {
      return last;
    },
    waitForSound() {
      waitForSound = true;
    },
    soundArrived() {
      if (!awaitingSound || window.Turn?.state !== window.Turn?.STATES.CAPTURING) return;
      awaitingSound = false;
      announce("start");
    },
  });

  // Chrome for Android drops navigator.vibrate() until the page has been
  // activated by a completed gesture, and the turn cue fires from a 200ms hold
  // timer that no longer counts as that gesture — so the first press-and-hold
  // buzzes nothing while the second one does. Exercising the API with a no-op
  // pattern on the first few activation events unlocks it before any turn, so
  // the cue lands the first time too. A zero pattern cancels vibration rather
  // than starting one, so priming is imperceptible even under reduced motion.
  function primeVibration() {
    if (!haptic) return;
    try {
      navigator.vibrate?.(0);
    } catch {
      /* no-op */
    }
  }
  for (const type of ["pointerdown", "pointerup", "touchend", "keydown"]) {
    window.addEventListener(type, primeVibration, { once: true, capture: true });
  }

  const Turn = window.Turn;
  if (!Turn) return;
  Turn.subscribe((state, _reason, previous) => {
    if (state === previous) return;
    if (state === Turn.STATES.CAPTURING) {
      turnFromPress = pressed;
      turnFromHandsFree = !turnFromPress && inHandsFree();
      pressed = false;
      if (waitForSound) awaitingSound = true;
      else announce("start");
      return;
    }
    if (previous !== Turn.STATES.CAPTURING) return;
    const started = !awaitingSound;
    awaitingSound = false;
    // Leaving capturing: the dot means "recording now", so it clears on every
    // exit. Only a capture that became a turn also punctuates with a tone and a
    // buzz; a cancel took nothing to announce, so it clears in silence.
    if (state === Turn.STATES.CAPTURED && started) announce("stop");
    else clear();
    pressed = false;
    turnFromPress = false;
    turnFromHandsFree = false;
  });
})();
