import "./mic-capture-clock.js";
import {CaptureRuntime} from "./capture-runtime.js";
import {encodeMuLaw, pcmDigest} from "./capture-pcm.js";
import {RecoveryStore} from "./recovery-store.js";
import {VoiceOutbox} from "./voice-outbox.js";
import {VoiceStreamTransport} from "./voice-stream-transport.js";
import {PageCaptureWorker} from "./capture-page-host.js";
import {mountVoiceDock} from "./voice-dock.js";
import {createMediaSession} from "../ui/media-session.js";

function loadClassic(name) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = new URL(name, import.meta.url);
    script.onload = resolve;
    script.onerror = reject;
    document.head.append(script);
  });
}

globalThis.CaptureV62 = Object.freeze({
  CaptureRuntime, RecoveryStore, VoiceOutbox, VoiceStreamTransport, PageCaptureWorker, mountVoiceDock,
  encodeMuLaw, pcmDigest, createMediaSession,
  loadWorkletDock: () => loadClassic("./worklet-dock.js"),
});
await loadClassic("./app.js");
