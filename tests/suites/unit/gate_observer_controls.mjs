import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
import vm from "node:vm";

const request = JSON.parse(readFileSync(0, "utf8"));
if (request.kind === "timer") {
  let clock = 1000, observedAt, at, delay;
  const context = {window: {__hideEdge: {}}, Event: class {timeStamp = clock;},
    Date: {now() {clock += request.preparation; return 1700000000000;}},
    performance: {now: () => clock}, document: {}};
  const functions = vm.runInNewContext(request.clockFunctions + "; ({hideTime,parkedTailDelay})", context);
  context.document.dispatchEvent = event => {
    const dispatchAt = clock;
    clock += context.window.__hideEdge.delayListener + request.handlerDelay;
    const timeStamp = event.timeStamp;
    observedAt = context.performance.now();
    clock += 2;
    at = clock;
    delay = functions.parkedTailDelay(request.wrongOrigin ? dispatchAt
      : functions.hideTime({timeStamp, observedAt}));
  };
  vm.runInNewContext(request.scenario.replace("SCENARIO", JSON.stringify(request.scenarioName))
    .replace("GRAPH_HANDLER", "false"), context);
  const state = context.window.__hideEdge;
  console.log(JSON.stringify({delay, due: at + delay - state.begin,
    begin: state.begin, dispatchBegin: state.dispatchBegin, observedAt, timerAt: at,
    elapsed: at + delay - state.begin, afterDispatch: at + delay - state.dispatchEnd,
    fromDispatch: at + delay - (state.dispatchBegin ?? state.begin),
    occurrenceToDue: at + delay - state.eventTime}));
} else {
  const {mountVoiceDock} = await import(pathToFileURL(process.cwd() + "/src/therapy/server/static/capture-v62/voice-dock.js"));
  let mutation, scheduled = false, promote;
  class Mic extends EventTarget {
    values = new Map(); classList = {toggle() {}};
    getAttribute(key) {return this.values.get(key);}
    contains(target) {return target === this;}
    setAttribute(key, value) {
      this.values.set(key, value);
      if (key === "aria-pressed" && !scheduled && mutation) {
        scheduled = true;
        queueMicrotask(() => {scheduled = false; mutation();});
      }
    }
  }
  class Worker extends EventTarget {
    sent = [];
    postMessage(message) {this.sent.push(message); return 42;}
  }
  const mic = new Mic(), document = new EventTarget();
  document.getElementById = id => id === "mic" ? mic : null;
  const context = {document, console: {error() {}, info() {}}, performance: {now: () => 1000},
    navigator: {mediaDevices: {}}, Worker, MutationObserver: class {constructor(fn) {mutation = fn;} observe() {}},
    RTCPeerConnection: class {setLocalDescription() {} setRemoteDescription() {} close() {} createDataChannel() {}},
    MediaStreamTrack: class {stop() {}}};
  context.window = context;
  vm.runInNewContext(request.instrument, context);
  const worker = new context.Worker(new URL("https://example.test/capture-v62/mic-capture-worker.js"));
  let gestureId;
  const dock = mountVoiceDock({doc: document, input: event => {
    gestureId ??= event.id;
    worker.postMessage(request.action === "foreign-release" && event.type === "release"
      ? {...event, id: "another-hold"} : event);
  }, holdTimer: callback => {promote = callback; return 1;}, clearHoldTimer() {}});
  const send = type => {
    const event = new Event(type, {cancelable: true});
    Object.assign(event, {pointerId: request.action === "wrong-pointer" && type === "pointerup" ? 99 : 19,
      button: 0, buttons: type === "pointerdown" ? 1 : 0, isPrimary: true, clientY: 1});
    Object.defineProperty(event, "target", {value: mic});
    document.dispatchEvent(event);
    mic.dispatchEvent(event);
  };
  await Promise.resolve();
  if (request.action === "hands-free") dock.setHandsFree(true);
  else {send("pointerdown"); promote();}
  await Promise.resolve();
  const started = vm.runInNewContext("(" + request.startPredicate + ")", context)(0);
  if (request.action === "hands-free") dock.setHandsFree(false);
  else {
    if (request.action === "cancel") {send("pointercancel"); await Promise.resolve();}
    if (["refused", "draft", "discarded", "not-recorded"].includes(request.action)) {
      const effect = {type: request.action, id: gestureId};
      worker.dispatchEvent(new MessageEvent("message", {data: {effect}}));
      dock.effect(effect);
      await Promise.resolve();
    }
    if (request.action === "early-pointer-up") {send("pointerup"); await Promise.resolve();}
    if (request.action === "early-release") worker.postMessage({type: "release", id: gestureId});
    if (request.action === "policy-refusal") worker.postMessage({type: "policy", id: gestureId, granted: false});
    context.releaseAfter = context.__voiceGestures.length;
    send("pointerup");
  }
  await Promise.resolve();
  const released = vm.runInNewContext("(" + request.releasePredicate + ")", context)({after: 0, id: gestureId, pointerId: 19, releaseAfter: context.releaseAfter ?? 0});
  const message = {type: "unrelated", nested: {value: 7}};
  const returned = worker.postMessage(message);
  console.log(JSON.stringify({started, released, observed: context.__voiceGestures,
    inputs: worker.sent, transparent: returned === 42 && worker.sent.at(-1) === message}));
  dock.close();
}
