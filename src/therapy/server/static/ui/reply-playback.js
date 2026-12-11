(() => {
  "use strict";

  // Each createPlayer call owns a separate attempt. Its handle exposes ready,
  // play() and a synchronous, idempotent stop() that silences, pauses and rewinds to zero.
  // It calls ended when playback finishes. No player may start during creation.
  function create({registration, createPlayer}) {
    let closed = false;
    let contact = null;
    let handsFree = false;
    let source = null;
    let episode = null;
    let speaker = true;
    let active = null;
    const offered = new Set();

    function blocked() {
      return contact !== null || (handsFree && episode !== null);
    }

    function stop(attempt = active) {
      if (!attempt) return;
      if (active === attempt) active = null;
      try {
        attempt.player?.stop();
      } catch {
        // Output failures must not escape into a dock's capture notification.
      }
    }

    function allowed(attempt) {
      return !closed && active === attempt && !blocked()
        && (!attempt.automatic || (speaker && attempt.eligible()));
    }

    async function start(url, {automatic = false, id = null, eligible = () => true} = {}) {
      stop();
      const attempt = {automatic, id, eligible, player: null, started: false};
      active = attempt;
      try {
        attempt.player = createPlayer(url, () => {
          if (active === attempt) active = null;
        });
        await attempt.player.ready;
        if (!allowed(attempt)) {
          stop(attempt);
          return false;
        }
        await attempt.player.play();
        if (!allowed(attempt)) {
          stop(attempt);
          return false;
        }
        attempt.started = true;
        return true;
      } catch {
        stop(attempt);
        return false;
      }
    }

    function offer(identity, url) {
      if (closed || registration == null || !identity || identity.registration !== registration
        || identity.id === null || identity.id === undefined || offered.has(identity.id)) {
        return Promise.resolve(false);
      }
      const {id, eligible = () => true} = identity;
      offered.add(id);
      if (!speaker || blocked() || active) return Promise.resolve(false);
      try {
        if (!eligible()) return Promise.resolve(false);
      } catch {
        return Promise.resolve(false);
      }
      return start(url, {automatic: true, id, eligible});
    }

    function play(url) {
      if (closed || blocked()) return Promise.resolve(false);
      return start(url);
    }

    function contactStarted(token) {
      if (closed || token === null || token === undefined) return;
      contact = token;
      stop();
    }

    function contactEnded(token) {
      if (closed || contact !== token) return;
      contact = null;
    }

    function setHandsFree(enabled) {
      if (closed) return;
      handsFree = Boolean(enabled);
      if (!handsFree) episode = null;
    }

    function bindSource(current) {
      if (closed || source === current) return;
      source = current ?? null;
      episode = null;
    }

    function speechStarted(current, token) {
      if (closed || !handsFree || source === null || current !== source
        || token === null || token === undefined) return;
      episode = token;
      stop();
    }

    function speechEnded(current, token) {
      if (closed || current !== source || token !== episode) return;
      episode = null;
    }

    function setSpeaker(enabled) {
      if (closed) return;
      speaker = Boolean(enabled);
      if (!speaker) stop();
    }

    function revoke(id) {
      if (closed) return;
      offered.add(id);
      if (active?.automatic && active.id === id && !active.started) stop();
    }

    function close() {
      if (closed) return;
      closed = true;
      stop();
      offered.clear();
      contact = null;
      source = null;
      episode = null;
      handsFree = false;
    }

    return Object.freeze({
      offer, play, contactStarted, contactEnded, setHandsFree, bindSource,
      speechStarted, speechEnded, setSpeaker, revoke, close, blocked,
    });
  }

  window.ReplyPlayback = Object.freeze({create});
})();
