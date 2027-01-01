const ACTIONS = ["play", "pause", "stop"];
const owners = new WeakMap();

export function createMediaSession(options = {}) {
  const mediaSession = resolveMediaSession(options);
  const owner = {};

  function sync(metadata = {}, handlers = {}) {
    if (!mediaSession) return;
    owners.set(mediaSession, owner);
    try {
      const MediaMetadata = globalThis.MediaMetadata;
      if (typeof MediaMetadata === "function") {
        mediaSession.metadata = new MediaMetadata(metadata);
      } else {
        mediaSession.metadata = null;
      }
    } catch {
      try { mediaSession.metadata = null; } catch {}
    }

    for (const action of ACTIONS) {
      try {
        const handler = handlers[action];
        mediaSession.setActionHandler(
          action,
          typeof handler === "function" ? handler : null,
        );
      } catch {}
    }
  }

  function setPlaybackState(playbackState) {
    if (!mediaSession || owners.get(mediaSession) !== owner) return;
    try { mediaSession.playbackState = playbackState; } catch {}
  }

  function clear() {
    if (!mediaSession || owners.get(mediaSession) !== owner) return;
    try { mediaSession.playbackState = "none"; } catch {}
    try { mediaSession.metadata = null; } catch {}
    for (const action of ACTIONS) {
      try { mediaSession.setActionHandler(action, null); } catch {}
    }
    owners.delete(mediaSession);
  }

  return Object.freeze({sync, setPlaybackState, clear});
}

function resolveMediaSession(options) {
  if (Object.prototype.hasOwnProperty.call(options, "mediaSession")) {
    return options.mediaSession;
  }
  try { return globalThis.navigator?.mediaSession ?? null; }
  catch { return null; }
}
