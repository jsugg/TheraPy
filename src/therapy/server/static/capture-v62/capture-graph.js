/* capture-v62. Own the clone, reader and clock leases for one worker. */
import {CaptureSession} from "./capture-session.js";
import {mountVoiceDock} from "./voice-dock.js";
import {FrameClock, conservativeOnsetUs} from "./frame-clock.js";

const NATIVE_QUEUE_FRAMES = 1000;
const STARTUP_MS = 5000;
const ENABLE_WINDOW_MS = 50;
const RETIRED_RESULT_MS = 2000;
const RETIRED_HARD_CAP_MS = 13000;
const CLOCK_WIDTH_US = 90_000;
const WALL_CLOCK_TICK_MS = 1;
// Backstop only: a draining source normally stops when the ledger releases it. Two clock widths
// (at most 90 ms each) plus the track's delivery lag.
const PARKED_TAIL_MS = 250;
const hideTime = ({timeStamp, observedAt}) => typeof timeStamp === "number" && Number.isFinite(timeStamp)
  && timeStamp > 0 && timeStamp <= observedAt
  ? timeStamp : observedAt;
// Leave 3 ms for dispatch to a fallback sample, clock coarsening and timer registration.
const parkedTailDelay = hiddenAt => hiddenAt === null ? PARKED_TAIL_MS
  : Math.max(0, Math.min(PARKED_TAIL_MS - 1,
    PARKED_TAIL_MS - 3 - (performance.now() - hiddenAt)));
const RENDER_RATE = 16000;

// The worklet module as one blob: the batcher's source with its exports stripped, then the
// processor without its import, so it loads where a worklet cannot fetch its own imports.
async function renderWorkletSource() {
  const text = async name => {
    const response = await fetch(new URL(name, import.meta.url));
    if (!response.ok) throw new Error(`render worklet source failed (${response.status})`);
    return response.text();
  };
  const [batcher, worklet] = await Promise.all([text("./render-batcher.js"), text("./render-worklet.js")]);
  const source = `${batcher.replace(/^export /gm, "")}\n${worklet.replace(/^import .*$/m, "")}`;
  return URL.createObjectURL(new Blob([source], {type: "text/javascript"}));
}

// The engine a render source runs on, for the ledger's tail claim (design R9.3).
function renderEngine() {
  const brands = globalThis.navigator?.userAgentData?.brands ?? [];
  if (brands.some(({brand}) => /Chromium/.test(brand))) return "chromium";
  const ua = globalThis.navigator?.userAgent ?? "";
  return /Firefox\//.test(ua) ? "firefox" : /AppleWebKit/.test(ua) && !/Chrome\//.test(ua) ? "webkit" : "unknown";
}

// A task switch between the two reads can look like a wall clock change.
function sampleRenderClock() {
  for (let attempt = 0; attempt < 2; attempt++) {
    const beforeMs = performance.now();
    const wallMs = Date.now();
    const afterMs = performance.now();
    if (afterMs - beforeMs <= WALL_CLOCK_TICK_MS) return {wallMs, offsetMs:wallMs - afterMs};
  }
  return null;
}

export class CaptureGraph {
  #session;
  #source = null;
  #sources = new Map();
  #nextSource = 0;
  #allowBackgroundCapture;
  #clockLease = null;
  #clockBounds = null;
  #hasClockBounds = false;
  #clockWidthUs = CLOCK_WIDTH_US;
  #dock = null;
  #inputFrozen = false;
  #parked = false;
  #pagehide = false;
  #ready = false;
  #closed = false;
  #startup;
  #parkWatchdog = null;
  #drainTimer = null;
  #timers;
  #onEffect;
  #onInput;
  #onClose;
  #canRecover;
  #pending = new Map();
  #deferredStream = null;
  #createProcessor;
  #createGenerator;
  #acquireClock;
  #render = null;
  #pendingInput = null;
  #coldPress = null;
  #coldMicrophone;

  constructor({route, admit, publish, checkpoint, onEffect, onInput = () => {}, onClose = () => {}, canRecover = () => false, requestFrame,
    worker = new Worker(new URL("./mic-capture-worker.js", import.meta.url), {type: "module"}),
    timers = {start: (callback, delay) => setTimeout(callback, delay), clear: id => clearTimeout(id)},
    createProcessor = track => new MediaStreamTrackProcessor({track, maxBufferSize: NATIVE_QUEUE_FRAMES}),
    createGenerator = typeof globalThis.MediaStreamTrackGenerator === "function"
      ? () => new MediaStreamTrackGenerator({kind: "audio"}) : null,
    acquireClock = limit => globalThis.NativeCaptureClock.forPage().acquire(limit),
    producer = "native", tailMs = null, pushToTalk = () => false,
    createContext = () => producer === "native-marked"
      ? new AudioContext({sampleRate: RENDER_RATE}) : new AudioContext(),
    workletSource = renderWorkletSource, coldMicrophone = null,
    allowBackgroundCapture = () => false,
  }) {
    this.#onEffect = onEffect;
    this.#onInput = onInput;
    this.#onClose = onClose;
    this.#canRecover = canRecover;
    this.#allowBackgroundCapture = typeof allowBackgroundCapture === "function" ? allowBackgroundCapture : () => false;
    this.#timers = timers;
    this.#createProcessor = createProcessor;
    this.#createGenerator = createGenerator;
    this.#acquireClock = acquireClock;
    this.#coldMicrophone = coldMicrophone;
    if (producer === "render" || producer === "native-marked") {
      const context = createContext();
      const frameEpoch = crypto.randomUUID();
      // A native graph renders the microphone through the core's relay when it can, so a frame
      // WebAudio fills during a delivery stall carries no source index and is never sent as audio.
      const native = producer === "native-marked";
      this.#render = {native, relayed:native && Boolean(createGenerator), context, tailMs, pushToTalk, node: null, ready: null, hidden: null, frameEpoch,
        clock: new FrameClock({epoch: frameEpoch, rate: context.sampleRate}), marks: new Map()};
      this.#render.ready = workletSource().then(url => context.audioWorklet.addModule(url).finally(() => URL.revokeObjectURL(url))).then(() => {
        if (this.#closed) return;
        const nativeFrames = this.#render.native, relayed = this.#render.relayed;
        const node = new AudioWorkletNode(context, "capture-render", {
          ...(relayed ? {numberOfOutputs:2,outputChannelCount:[1,3],channelCount:2,channelCountMode:"explicit",channelInterpretation:"discrete"}
            : nativeFrames ? {numberOfOutputs:2,outputChannelCount:[1,2],channelCount:1,channelCountMode:"explicit"} : {}),
          processorOptions: {sampleRate: context.sampleRate, frameEpoch: this.#render.frameEpoch, nativeFrames}});
        node.addEventListener("processorerror", () => this.#apply({type: "fault", reason: "processor_error"}));
        node.port.addEventListener("message", event => {
          let {data} = event;
          const render = this.#render;
          if (data?.type === "render-frame") {
            if (render.native) {
              const source = [...this.#sources.values()].find(source => source.nativeTrack);
              if (!source || data.sourceEpoch !== null && data.sourceEpoch !== source.sourceEpoch) {
                // A worker can retire the track before the worklet's queued block and mark arrive.
                // Keep the clock proof for that mark without feeding a retired block to the worker.
                if (data.sourceEpoch != null && [...render.marks.values()].some(entry =>
                  entry.mapping.sourceEpoch === data.sourceEpoch)) {
                  render.clock.observeBlock({...data, arrivedMs:performance.now()});
                }
                return;
              }
              data = {...data,sourceEpoch:source.sourceEpoch};
              this.#session.input({type:"native-block",source:source.id,block:data});
            }
            if (data.epoch === render.frameEpoch) this.#abandonMarks("frame-epoch-replaced",
              entry => entry.mapping.epoch !== data.epoch);
            const openings = [...render.marks.values()].filter(entry => !entry.mapping.lowerKnown);
            const arrivedMs = performance.now();
            const observed = render.clock.observeBlock({...data, arrivedMs});
            if (observed && !render.native) {
              this.#observeRenderEnable(data, arrivedMs);
              if (this.#coldPress && Number.isFinite(data.openedWallMs)) this.#observeColdRenderOpening(data);
            }
            if (observed && this.#coldPress) this.#startColdPress(data.sourceEpoch, arrivedMs);
            for (const entry of openings) if (entry.mapping.lowerKnown && entry.type !== "cancel"
              && !(render.native && ["arm","late-input"].includes(entry.type))) {
              this.#session.input({type:"frame-mapping",id:entry.id,markId:entry.mapping.markId,frameMapping:entry.mapping});
            }
          } else if (data?.type === "render-graph-closed" && data.frameEpoch === render.frameEpoch) {
            this.#finishRenderClose();
          } else if (data?.type === "frame-mark") {
            this.#acceptMark(data);
          } else if (data?.type === "render-source-opened" && data.frameEpoch === render.frameEpoch) {
            this.#abandonMarks("frame-source-replaced", entry => entry.source === null || entry.source < data.source);
          } else if (data?.type === "render-fault") {
            this.#apply({type: "fault", reason: data.reason});
          } else if (data?.type === "render-source-ended") {
            const source = this.#sources.get(data.source);
            if (data.endMarkId) this.#acceptMark({markId:data.endMarkId,epoch:data.frameEpoch,
              sourceEpoch:data.sourceEpoch,frame:data.endMarkFrame ?? data.ackFrame});
            if ((source?.timedEnd || render.native && source) && source.sourceEpoch === data.sourceEpoch
              && source.frameEpoch === data.frameEpoch) {
              if (render.native) {
                this.#session.input({type:"native-end",source:data.source,frameEpoch:data.frameEpoch,
                  sourceEpoch:data.sourceEpoch,processedThrough:data.processedThrough});
              } else this.#stopClone(data.source);
            }
          }
        });
        node.port.start();
        node.connect(context.destination);
        this.#render.node = node;
      });
      void this.#render.ready.catch(() => {
        if (!this.#closed && !this.#parked) this.#apply({type:"fault", reason:"worklet_unavailable"});
      });
      // The worklet's own failures fail the graph, as the native reader's do.
      context.addEventListener("error", () => this.#apply({type: "fault", reason: "context_error"}));
      context.addEventListener("statechange", () => {
        if (context.state === "closed" && !this.#closed) this.#apply({type: "fault", reason: "unexpected_close"});
        else if (context.state !== "running") {
          if (this.#source && !this.#source.ended) this.#endSource(false);
          for (const id of this.#sources.keys()) this.#stopClone(id, true);
          this.#render.needsEpoch = true;
        } else if (this.#render.needsEpoch) {
          const epoch = this.#render.frameEpoch = crypto.randomUUID();
          this.#render.clock.reset(epoch);
          this.#render.node?.port.postMessage({clockEpoch: epoch});
          this.#render.needsEpoch = false;
          if (this.#source?.track?.readyState === "live" && !this.#parked) {
            // A microphone opened while the engine was stopped is on the old clock: its sound would be ignored.
            if (!this.#source.ended) this.#endSource(false);
            for (const id of this.#sources.keys()) this.#stopClone(id, true);
            try {
              this.attach(new MediaStream([this.#source.track]));
            } catch {
              this.#apply({type:"fault", reason:"attach_failed"});
            }
          }
        }
      });
      this.#render.hidden = event => {
        // A graph closed earlier in this pagehide is still waiting for its worklet's reply.
        if (this.#closed) { if (event.type === "pagehide") this.#closeRenderContext(); }
        else if (event.type === "pagehide") this.#suspendRender(event);
        else if (document.visibilityState === "hidden" && !this.#allowBackgroundCapture()) {
          this.#suspendRender(event);
        }
      };
      document.addEventListener("visibilitychange", this.#render.hidden);
      window.addEventListener("pagehide", this.#render.hidden);
    }
    this.#session = new CaptureSession({worker, route, admit, publish, checkpoint, requestFrame,
      onEffect: effect => this.#apply(effect),
      ...(this.#render ? {tailUs: tailMs * 1000} : {})});
    this.#startup = timers.start(() => {
      if (!this.#ready && !this.#closed) this.#apply({type: "fault", reason: "worker_not_ready"});
    }, STARTUP_MS);
  }

  mountDock(options = {}) {
    if (this.#parked || this.#closed) throw new Error("inactive capture graph");
    this.#dock ??= mountVoiceDock({...options, input: event => this.input(event)});
    return this.#dock;
  }

  releaseCard(id) { this.#session.releaseCard(id); }

  answerTurnCheck(result) {
    if (!this.#closed) this.#session.input(result);
  }

  onsetEpochUs(event) {
    if (event.mode !== "auto") return event.pressUs;
    const source = this.#source;
    if (!source || source.ended || source.clone?.readyState !== "live" || source.id !== event.source
      || this.#closed || this.#inputFrozen) return undefined;
    if (this.#render) {
      const bounds = event.nativeOnsetBounds;
      if (!this.#render.native || !bounds || source.sourceEpoch !== bounds.sourceEpoch
        || source.frameEpoch !== bounds.frameEpoch || this.#render.frameEpoch !== bounds.frameEpoch) return undefined;
      return conservativeOnsetUs(bounds.lowerUs, bounds.upperUs);
    }
    const stamp = event.nativeUs;
    const bounds = this.#clockBounds;
    if (!bounds || !Number.isFinite(stamp)) return undefined;
    return conservativeOnsetUs(stamp + bounds.lowerUs, stamp + bounds.upperUs);
  }

  input(event, {latchedTap = false, pressFrameUs = event.pressUs} = {}) {
    if (this.#closed || (this.#inputFrozen && !["cancel", "bind-session", "interrupt"].includes(event.type))) return;
    if (this.#holdColdPress(event, latchedTap)) return;
    if (event.type === "interrupt" && !this.#source && !this.#pending.size) return;
    if (this.#render && event.type === "release" && this.#source?.ended) event = {...event, afterSourceEnded: true};
    if (this.#render) event = this.#toRenderClock(event, pressFrameUs);
    const pending = this.#pending.get(event.id);
    if (event.type === "arm" || event.type === "late-input") {
      this.#pending.set(event.id, event.mode === "hold" ? "hold" : "armed");
    } else if (pending === "armed" && event.type === "promote" && event.mode === "hold") {
      this.#pending.set(event.id, "hold");
    } else if (pending === "hold" && ["cancel", "draft"].includes(event.type)) {
      this.#pending.set(event.id, "armed");
    }
    if (event.type === "release") {
      const input = this.#onInput(event) ?? event;
      if (pending && input.type === "release") this.#pending.set(event.id, "released");
      else if (pending === "hold") this.#pending.set(event.id, "armed");
      this.#session.input(input);
      if (this.#render?.native) this.#postMark(event.frameMapping, {flush:true,releaseFrames:event.frameMapping});
    } else {
      this.#session.input(event);
      this.#onInput(event);
    }
  }

  holdsColdPress(id) {
    return this.#coldPress?.arm.id === id;
  }

  canPromoteColdPress(id) {
    return this.#coldPress?.promote === null && this.holdsColdPress(id);
  }

  get waitingForMicrophone() { return this.#coldPress !== null; }

  takeColdPress() {
    const press = this.#coldPress;
    this.#coldPress = null;
    return press;
  }

  restoreColdPress(press) {
    this.#coldPress = press;
    this.refreshLive();
  }

  #holdColdPress(event, latchedTap) {
    const press = this.#coldPress;
    if (press && event.type === "arm" && event.mode === "manual") {
      if (event.id !== press.arm.id) {
        this.#dock?.effect({type: "refused", id: event.id});
      }
      return true;
    }
    if (event.type === "arm" && event.mode === "manual"
      && this.#coldMicrophone?.shouldWait()) {
      const waiting = {arm: event, promote: null, reportTimeout: this.#coldMicrophone.reserveTimeout?.()};
      this.#coldPress = waiting;
      this.refreshLive();
      void this.#coldMicrophone.start().then(ready => {
        if (!ready && this.#coldPress === waiting) this.#endColdPress("refused");
      });
      return true;
    }
    if (!press) return false;
    if (event.type === "interrupt") {
      this.#endColdPress("discarded");
      return true;
    }
    if (event.id !== press.arm.id) return false;
    if (event.type === "promote") {
      if (event.mode === "tap" && !latchedTap) this.#endColdPress("not-recorded");
      else press.promote = event;
    } else if (event.type === "release") {
      this.#endColdPress("not-recorded");
    } else if (event.type === "cancel" || event.type === "draft") {
      this.#endColdPress("discarded");
    }
    return true;
  }

  #endColdPress(type, reason) {
    const press = this.#coldPress;
    if (!press) return;
    this.#coldPress = null;
    this.#dock?.effect({type, id: press.arm.id});
    this.#coldMicrophone.end(type, press.arm.id, press.promote?.mode === "hold", reason, press.reportTimeout);
    this.refreshLive();
  }

  #observeColdRenderOpening(block) {
    const source = this.#source;
    if (!block.present || source?.sourceEpoch !== block.sourceEpoch || source?.frameEpoch !== block.epoch
      || !Number.isFinite(source.renderWallOffsetMs)) return;
    const sample = sampleRenderClock();
    if (!sample) return;
    const {wallMs, offsetMs} = sample;
    // Clock changes invalidate this timing proof. The frame mapping still owns the cut.
    if (Math.abs(offsetMs - source.renderWallOffsetMs) > 2 * WALL_CLOCK_TICK_MS
      || block.openedWallMs > wallMs) return;
    const deliveredMs = source.microphoneDeliveredUs / 1000 - performance.timeOrigin;
    const waitMs = block.openedWallMs + WALL_CLOCK_TICK_MS
      - Math.min(offsetMs, source.renderWallOffsetMs) - deliveredMs;
    if (waitMs >= 0) source.coldRenderOpening = {sourceEpoch:source.sourceEpoch, frameEpoch:source.frameEpoch,
      firstFrame:block.firstFrame, waitMs};
  }

  #startColdPress(sourceEpoch, arrivedMs) {
    const source = this.#source;
    if (!source || source.sourceEpoch !== sourceEpoch) return;
    const previous = source.coldFrameObservedAt;
    source.coldFrameObservedAt = arrivedMs;
    if (!source.firstPcm || !(previous < arrivedMs)) return;
    const {arm, promote} = this.#coldPress;
    const liveUs = (performance.timeOrigin + arrivedMs) * 1000;
    const deliveredUs = source.microphoneDeliveredUs;
    // The worklet can already have buffered this contact's audio before reporting first PCM.
    const useDeliveryOpening = !this.#render.native && promote?.mode !== "tap"
      && Number.isFinite(deliveredUs) && arm.pressUs <= deliveredUs && deliveredUs <= liveUs;
    const pressFrameUs = useDeliveryOpening ? deliveredUs : liveUs;
    this.#coldPress = null;
    this.input({...arm, pressUs: liveUs, deliveredUs: liveUs, replayed: false,
      ...(useDeliveryOpening && source.coldRenderOpening ? {coldRenderOpening:source.coldRenderOpening} : {}),
      ...(this.#render.native && promote?.mode !== "tap" ? {coldStart:{source:source.id, sourceEpoch:source.sourceEpoch,
        frameEpoch:source.frameEpoch, pressUs:arm.pressUs}} : {})}, {pressFrameUs});
    if (promote) this.input(promote);
    else this.#coldMicrophone.end("live", arm.id);
  }

  #makeMark(eventMs, type, id = null, source = this.#source) {
    const render = this.#render;
    const mapping = render.clock.map(eventMs, {sourceEpoch: source?.sourceEpoch ?? null});
    render.marks.set(mapping.markId, {mapping, type, id, source:source?.id ?? null, postedMs:null, command:{flush:true}});
    if (!mapping.mappingPending) performance.mark("capture.frame_mapping", {detail:{type,id,...mapping}});
    return mapping;
  }

  #postMark(mapping, command = {flush:true}) {
    const render = this.#render, entry = render.marks.get(mapping?.markId);
    if (!entry || entry.postedMs !== null) return;
    entry.command = command;
    if (!render.node) return;
    entry.postedMs = performance.now();
    render.node.port.postMessage({...command, source:entry.source, sourceEpoch:mapping.sourceEpoch,
      frameMark:{markId:mapping.markId,epoch:mapping.epoch,sourceEpoch:mapping.sourceEpoch}});
  }

  #acceptMark(reply) {
    const render = this.#render, entry = render?.marks.get(reply.markId);
    if (!entry) return;
    const arrivedMs = performance.now();
    let mapping = render.clock.receipt({...reply,arrivedMs,postedMs:entry.postedMs});
    if (!mapping) return;
    if (render.native && ["arm","late-input"].includes(entry.type) && mapping.mappingValid) {
      mapping = {...mapping,frameLow:mapping.frameHigh,widthFrames:0};
    }
    render.marks.delete(reply.markId);
    render.clock.forget(reply.markId);
    performance.mark("capture.frame_mapping", {detail:{type:entry.type,id:entry.id,...mapping,
      postedMs:entry.postedMs,replyMs:arrivedMs}});
    for (const source of this.#sources.values()) if (source.interruptFrames?.markId === reply.markId) source.interruptFrames = mapping;
    this.#session.input({type:"frame-mapping",id:entry.id,markId:reply.markId,frameMapping:mapping});
  }

  #abandonMarks(reason, belongs = () => true) {
    const render = this.#render;
    for (const [key, entry] of render?.marks ?? []) {
      if (!belongs(entry)) continue;
      const mapping = {...entry.mapping, mappingPending:false, mappingValid:false, mappingUnavailable:true, reason,
        ...(render.native && ["arm","late-input"].includes(entry.type) ? {lowerKnown:false} : {})};
      render.clock.forget(key);
      render.marks.delete(key);
      performance.mark("capture.frame_mapping_abandoned", {detail:{type:entry.type,id:entry.id,...mapping}});
      this.#session.input({type:"frame-mapping",id:entry.id,markId:key,frameMapping:mapping});
    }
  }

  #forgetMarks(id) {
    for (const [key, entry] of this.#render?.marks ?? []) if (entry.id === id) {
      this.#render.clock.forget(key);
      this.#render.marks.delete(key);
    }
  }

  #observeRenderEnable(block, arrivedMs) {
    const source = this.#source;
    if (!source || source.sourceEpoch !== block.sourceEpoch || source.frameEpoch !== block.epoch) return;
    const absentBefore = source.renderPresent === false;
    source.renderPresent = block.present;
    const probe = source.enableProbe;
    if (!probe) return;
    const elapsedMs = arrivedMs - probe.atMs;
    if (elapsedMs > ENABLE_WINDOW_MS) source.enableProbe = null;
    else if (block.present && absentBefore) {
      this.#session.input({type:"render-enable-receipt", id:probe.id, source:source.id,
        sourceEpoch:source.sourceEpoch, frameEpoch:source.frameEpoch, first:block.firstFrame, elapsedMs});
    }
  }

  #toRenderClock(event, pressFrameUs) {
    const render = this.#render;
    const atUs = event.type === "arm" || event.type === "late-input" ? pressFrameUs : event.atUs;
    if (!Number.isFinite(atUs)) return event;
    if (event.type === "cancel") {
      this.#forgetMarks(event.id);
      if (render.pushToTalk() && this.#source?.startupActivation === event.id) {
        this.#clearRenderStartup(this.#source);
      }
    }
    // Let go with no microphone, the press has heard nothing and must not wait for the next one.
    if (!this.#source) return event.type === "release" ? {...event, sourceless:true} : event;
    const mapping = this.#makeMark(atUs / 1000 - performance.timeOrigin, event.type,
      event.type === "cancel" ? null : event.id);
    const press = render.native && ["arm","late-input"].includes(event.type);
    const mapped = {...event,frameMapping:press ? {...mapping,lowerKnown:false} : mapping};
    const command = {flush:true};
    if (event.type === "arm" || event.type === "late-input") {
      const clone = this.#source?.clone;
      if (!render.native && event.type === "arm" && render.pushToTalk()
        && clone?.enabled === false && clone.readyState === "live") mapped.renderEnabledAtPress = true;
      if (clone) {
        const atMs = mapped.renderEnabledAtPress ? performance.now() : null;
        clone.enabled = true;
        if (atMs !== null) this.#source.enableProbe = {id:event.id, atMs};
      }
      this.#watchRenderStartup(this.#source, render.pushToTalk() ? event.id : null);
    } else if (event.type === "interrupt") {
      if (this.#source) this.#source.interruptFrames = mapping;
      command.interruptFrames = mapping;
    } else if (event.type === "release" || event.type === "draft") {
      command.releaseFrames = mapping;
      if (!render.node && this.#source && !render.emptySources?.has(this.#source.id)) {
        (render.emptySources ??= new Set()).add(this.#source.id);
        this.#session.attach(this.#source.id, null, null, {timeKind:"render",frameEpoch:render.frameEpoch,
          sourceEpoch:this.#source.sourceEpoch,tailUs:render.tailMs*1000});
      }
    }
    if (!(render.native && event.type === "release")) this.#postMark(mapping,command);
    return mapped;
  }


  #suspendRender(event) {
    if (this.#closed || this.#source === null) return;
    const hiddenAt = hideTime({timeStamp: event.timeStamp, observedAt: performance.now()});
    const mapping = this.#source.interruptFrames ?? this.#makeMark(hiddenAt, "interrupt");
    this.#source.interruptFrames = mapping;
    this.#postMark(mapping,{flush:true,interruptFrames:mapping});
    this.#endSource(true, hiddenAt);
  }

  canPublish(effect) { return this.#session.canPublish(effect); }

  waitForTransport(effect, timeoutMs) { this.#session.waitForTransport(effect, timeoutMs); }

  get parked() { return this.#parked; }

  get hasReleasedTurn() { return [...this.#pending.values()].includes("released"); }

  get canOpenMetadata() { return !this.#parked && !this.#closed; }

  retainPublication(effect) { return this.#session.retainPublication(effect); }

  retryPublications() { this.#session.retryPublications(); }

  detach() {
    this.#source = null;
    for (const id of this.#sources.keys()) this.#stopClone(id, true);
    this.#clockWidthUs = CLOCK_WIDTH_US;
  }

  // `microphoneDeliveredUs`: when the browser delivered this microphone, given only by a caller
  // attaching it in that same task.
  attach(stream, {microphoneDeliveredUs = null, microphoneGrantedUs = microphoneDeliveredUs} = {}) {
    if (this.#parked || this.#closed) return null;
    const [track] = stream.getAudioTracks();
    if (!track) throw new TypeError("capture source requires an audio track");
    if (this.#source?.track === track && this.#source.clone?.readyState === "live" && !this.#source.ended) {
      return this.#source.id;
    }
    // The worklet has one stream: a new microphone under a pending turn would end the turn's
    // source mid-turn. The live clone stays (design: across a transport reconnect) and the new
    // microphone takes over once no turn needs it.
    if (this.#render && this.#pending.size && !this.#source?.ended && this.#source?.clone?.readyState === "live") {
      this.#deferredStream = stream;
      return this.#source.id;
    }
    this.#deferredStream = null;
    this.#clockWidthUs = CLOCK_WIDTH_US;
    const pendingAttach = this.#render && !this.#render.node ? this.#source : null;
    const id = ++this.#nextSource;
    let clone = null;
    const sourceEpoch = this.#render ? crypto.randomUUID() : undefined;
    try {
      if (track.readyState === "live") {
        clone = track.clone();
        clone.enabled = true;
      }
      if (this.#render) {
        // Push-to-talk keeps the clone off between turns, not under one already pressed.
        if (clone) clone.enabled = !this.#render.pushToTalk() || this.#pending.size > 0 || Boolean(this.#coldPress);
        this.#attachRender(id, track, clone, microphoneDeliveredUs, sourceEpoch, microphoneGrantedUs);
      } else {
        const processor = clone ? this.#createProcessor(clone) : null;
        this.#session.attach(id, processor?.readable ?? null, () => processor?.discardedFrames,
          Number.isFinite(microphoneDeliveredUs) ? {microphoneDeliveredUs} : {});
      }
      this.#source = {id, track, clone, ...(this.#render ? {sourceEpoch,frameEpoch:this.#render.frameEpoch} : {})};
      if (this.#pendingInput?.id === id) Object.assign(this.#source, this.#pendingInput);
      this.#pendingInput = null;
      this.#sources.set(id, this.#source);
      if (pendingAttach) this.#stopClone(pendingAttach.id);
      const activation = this.#render?.pushToTalk() ? [...this.#pending.keys()].at(-1) : null;
      this.#watchRenderStartup(this.#source, activation);
    } catch (error) {
      clone?.stop();
      throw error;
    }
    if (clone && !this.#clockLease && !this.#render) this.#startClock();
    return id;
  }

  // In the task the microphone arrived in when the worklet is already loaded (the 2026-10-09
  // ruling: no app-owned latency between arrival and capture); otherwise as soon as it loads.
  #attachRender(id, track, clone, microphoneDeliveredUs, sourceEpoch, microphoneGrantedUs) {
    const render = this.#render;
    if (render.node) {
      this.#connectRender(id, clone, microphoneDeliveredUs, sourceEpoch, microphoneGrantedUs);
      return;
    }
    const isCurrent = () => !this.#closed && !this.#parked
      && this.#source?.id === id && this.#source.sourceEpoch === sourceEpoch;
    void render.ready.then(() => {
      if (!isCurrent()) return;
      try {
        this.#connectRender(id, clone, null, sourceEpoch, microphoneGrantedUs);
      } catch {
        this.#apply({type:"fault", source:id, reason:"attach_failed"});
      }
    }, () => {});
  }

  #connectRender(id, clone, microphoneDeliveredUs = null, sourceEpoch = crypto.randomUUID(), microphoneGrantedUs = microphoneDeliveredUs) {
    const render = this.#render;
    if (this.#closed || this.#parked || (this.#sources.has(id) && this.#sources.get(id).clone !== clone)) return;
    if (render.native && (id !== this.#nextSource || clone?.readyState === "ended")) {
      if (this.#sources.get(id)?.clone === clone) this.#stopClone(id, true);
      return;
    }
    if (render.emptySources?.has(id)) {
      const source = this.#sources.get(id);
      if (!source || source !== this.#source) return;
      this.#sources.delete(id);
      id = ++this.#nextSource;
      source.id = id;
      this.#sources.set(id, source);
    }
    if (!clone) {
      this.#session.attach(id, null, null, {timeKind: "render", tailUs: render.tailMs * 1000});
      return;
    }
    const {context, node} = render;
    const renderWallOffsetMs = !render.native && this.#coldPress && Number.isFinite(microphoneDeliveredUs)
      ? sampleRenderClock()?.offsetMs ?? null : null;
    if (render.native) for (const old of this.#sources.values()) if (old.id !== id) this.#stopClone(old.id, true);
    clone.addEventListener("ended", event => this.#cloneEnded(id, clone, event));
    const channel = new MessageChannel();
    const relay = render.relayed ? {generator:this.#createGenerator(), raw:this.#createProcessor(clone)} : null;
    const input = context.createMediaStreamSource(new MediaStream([relay?.generator ?? clone]));
    input.connect(node);
    const source = this.#sources.get(id);
    const frameEpoch = render.frameEpoch;
    const inputState = {id, input, sourceEpoch, frameEpoch, microphoneDeliveredUs, renderWallOffsetMs};
    // Synchronous attach runs before the source is recorded; attach() picks the input up.
    if (source) Object.assign(source, inputState);
    else this.#pendingInput = inputState;
    const microphoneDeliveredFrames = Number.isFinite(microphoneDeliveredUs)
      ? this.#makeMark(microphoneDeliveredUs / 1000 - performance.timeOrigin, "microphone-delivery", null,
        {id,sourceEpoch}) : null;
    node.port.postMessage({port: channel.port1, source: id, sourceEpoch, frameEpoch,
      tailMs: render.tailMs}, [channel.port1]);
    const latency = clone.getSettings?.().latency;
    let readable = null, transport = {port:channel.port2}, transfer = [channel.port2];
    if (render.native) {
      const destination = new MediaStreamAudioDestinationNode(context, {channelCount:relay ? 3 : 2,channelCountMode:"explicit"});
      node.connect(destination,1);
      const [nativeTrack] = destination.stream.getAudioTracks();
      const processor = this.#createProcessor(nativeTrack);
      const resources = {nativeTrack,destination,...(relay ? {generator:relay.generator} : {})};
      if (source) Object.assign(source,resources);
      else Object.assign(this.#pendingInput,resources);
      readable = processor.readable;
      transport = {nativeFrames:true,frameAnchor:Math.floor(context.currentTime*context.sampleRate),
        ...(relay ? {sourceMarkers:true,relayReadable:relay.raw.readable,relayWritable:relay.generator.writable,
          relayTimeOriginUs:performance.timeOrigin * 1000,
          relayClockTimeoutMs:globalThis.NativeCaptureClock?.forPage().timeoutMs} : {})};
      transfer = relay ? [relay.raw.readable,relay.generator.writable] : [];
      const discardCount = () => {
        try {
          const count = relay.raw.discardedFrames;
          return Number.isSafeInteger(count) && count >= 0 ? count : null;
        } catch {
          return null;
        }
      };
      if (relay && discardCount() !== null) {
        const counter = new MessageChannel();
        counter.port1.onmessage = ({data}) => {
          if (data === "close") counter.port1.close();
          else if (data === "snapshot") {
            const count = discardCount();
            // Read total second so it bounds every packet the discard count can cover.
            let total;
            try { total = relay.raw.totalFrames; } catch {}
            counter.port1.postMessage({count, total, live:clone.readyState === "live"});
          } else counter.port1.postMessage(discardCount());
        };
        transport.relayCounterPort = counter.port2;
        transfer.push(counter.port2);
      }
      channel.port2.close();
    }
    this.#session.attach(id, readable, null, {...transport, timeKind: "render", tailUs: render.tailMs * 1000,
      engine: renderEngine(), rate: context.sampleRate, frameClock: true, frameEpoch, sourceEpoch,
      ...(Number.isFinite(microphoneGrantedUs) ? {microphoneGrantedUs} : {}),
      baseLatencyUs: Number.isFinite(context.baseLatency) ? context.baseLatency * 1e6 : null,
      inputLatencyUs: Number.isFinite(latency) ? latency * 1e6 : null,
      ...(Number.isFinite(microphoneDeliveredUs) ? {microphoneDeliveredUs, microphoneDeliveredFrames} : {})}, transfer);
    for (const entry of render.marks.values()) if (entry.source === id) this.#postMark(entry.mapping,entry.command);
  }

  // The page changed modes: hands-free listens; push-to-talk keeps the clone off between turns.
  refreshLive() {
    const clone = this.#source?.clone;
    if (!this.#render || !clone) return;
    if (!this.#render.pushToTalk() || this.#coldPress) {
      clone.enabled = true;
      this.#watchRenderStartup(this.#source, this.#coldPress?.arm.id);
    } else if (!this.#pending.size) {
      clone.enabled = false;
      this.#clearRenderStartup(this.#source);
    }
  }

  get renderReady() { return this.#render?.ready ?? null; }

  get renderContext() { return this.#render?.context ?? null; }

  get renderNode() { return this.#render?.node ?? null; }

  resumeRender() {
    const render = this.#render;
    if (!render || this.#closed || this.#parked || render.context.state === "running") return;
    // A boot resume can remain pending until a trusted gesture calls resume again.
    const attempt = render.context.resume();
    render.resume = attempt;
    void attempt.catch(() => {
      if (render.resume === attempt && render.context.state !== "running" && !this.#closed && !this.#parked) {
        this.#apply({type:"fault", reason:"resume_failed"});
      }
    }).finally(() => {
      if (render.resume === attempt) render.resume = null;
    });
  }

  #clearRenderStartup(source) {
    if (source?.startupTimer == null) return;
    this.#timers.clear(source.startupTimer);
    source.startupTimer = null;
    source.startupActivation = null;
  }

  #watchRenderStartup(source, activation = null) {
    if (!this.#render || !source?.clone?.enabled || source.firstPcm) return;
    if (source.startupTimer != null && (activation === null || source.startupActivation === activation)) return;
    this.#clearRenderStartup(source);
    source.startupActivation = activation;
    const timer = this.#timers.start(() => {
      if (source.startupTimer !== timer) return;
      this.#clearRenderStartup(source);
      if (source === this.#source && source.clone.enabled && !source.ended
        && !this.#closed && !this.#parked && !source.firstPcm) {
        this.#apply({type:"fault", source:source.id, reason:"startup_timeout"});
      }
    }, STARTUP_MS);
    source.startupTimer = timer;
  }

  #startClock() {
    try {
      const lease = this.#acquireClock(() => this.#clockWidthUs);
      this.#clockLease = lease;
      void lease.promise.then(bounds => {
        if (this.#clockLease === lease && !this.#closed) {
          this.#clockBounds = bounds;
          this.#postBounds(bounds);
        }
      }, error => {
        if (this.#clockLease === lease && !this.#closed) {
          if (error?.message === "capture_clock_uncertain" && Number.isFinite(error.lowerUs)
            && Number.isFinite(error.upperUs) && error.lowerUs <= error.upperUs) {
            this.#postBounds(error);
          } else {
            this.#session.refuseClock();
          }
          this.#onEffect({type: "fault", reason: "clock_unavailable"});
        }
      });
    } catch {
      this.#session.refuseClock();
      this.#onEffect({type: "fault", reason: "clock_unavailable"});
    }
  }

  #postBounds(bounds) {
    this.#session.evidence(bounds);
    this.#hasClockBounds = true;
    if (this.#parked && ![...this.#pending.values()].includes("released")) {
      clearTimeout(this.#parkWatchdog);
      this.#parkWatchdog = setTimeout(() => this.close(), RETIRED_RESULT_MS);
    }
  }

  freezeInput(atUs, cancelFailedGesture = null) {
    if (this.#inputFrozen || this.#closed) return;
    this.#inputFrozen = true;
    if (cancelFailedGesture) this.#dock?.preserveCancellation(cancelFailedGesture);
    if (this.#dock) this.#dock.endGestureForLifecycle(atUs);
    else this.input({type: "interrupt", atUs});
    this.#dock?.close();
    this.#dock = null;
  }

  park(atUs = (performance.timeOrigin + performance.now()) * 1000, cancelFailedGesture = null, {drain = false, hide} = {}) {
    if (this.#parked || this.#closed) return;
    const hiddenAt = hide ? hideTime(hide) : null;
    if (this.#render && hiddenAt !== null) atUs = (performance.timeOrigin + hiddenAt) * 1000;
    this.freezeInput(atUs, cancelFailedGesture);
    this.#parked = true;
    // A live render source keeps its clone until the worklet's end: its tail is still audio.
    const tailing = this.#render ? this.#endRender(hiddenAt) : null;
    // On a hide, a track processor's sources stay while a turn may still need their reads, a held
    // one up to the hide (R46 1): the ledger releases each source once nothing does, and the timer
    // is only a backstop.
    const draining = !this.#render && drain && !cancelFailedGesture && this.#pending.size > 0;
    if (draining) this.#drainTimer = setTimeout(() => this.cutoff(), parkedTailDelay(hiddenAt));
    // Otherwise recording stops synchronously. EOF can still deliver already queued frames.
    this.#source = null;
    if (!draining) for (const id of this.#sources.keys()) if (id !== tailing) this.#stopClone(id);
    if (!this.#pending.size) {
      this.close();
    } else {
      const hasReleasedTurn = [...this.#pending.values()].includes("released");
      // An interrupted hold can be recovered as soon as its clock is available.
      // A deliberate release keeps the full worker drain and acknowledgement window.
      const limit = this.#hasClockBounds && !hasReleasedTurn ? RETIRED_RESULT_MS : RETIRED_HARD_CAP_MS;
      this.#parkWatchdog = setTimeout(() => this.close(), limit);
    }
  }

  // A hard lifecycle boundary: every clone stops now and a worklet source ends at once. What was
  // already read still reaches its turns; a turn without proof becomes a draft of exactly that.
  cutoff({pagehide = false} = {}) {
    clearTimeout(this.#drainTimer);
    if (this.#closed) return;
    const {node, dead} = this.#render ?? {};
    if (node && !dead) node.port.postMessage({end: true});
    for (const id of this.#sources.keys()) {
      this.#captureEnded(id, performance.now(), true);
      this.#stopClone(id);
    }
    if (pagehide && this.#parked) {
      this.#pagehide = true;
      this.closeIfRecoverable();
    }
  }

  closeIfRecoverable() {
    if (this.#closed || !this.#pagehide || !this.#pending.size) return;
    for (const [id, state] of this.#pending) {
      if (state !== "hold" || !this.#canRecover(id)) return;
    }
    this.close();
  }

  // The worklet's source ends after the quanta it has rendered, on the worklet's own port; one
  // that no longer renders (failed, suspended, never connected) has delivered all it will.
  // A live one ends as a hide ends it, after now and any released turn's tail; its id is returned.
  #endRender(hiddenAt = null) {
    const {node, context, dead} = this.#render;
    const live = node && !dead && context.state === "running" ? this.#source?.id ?? null : null;
    for (const id of this.#sources.keys()) if (id !== live) this.#session.detach(id);
    if (live === null) return null;
    // Already ended on a timer (a hide): its tail is still rendering, so its clone stays too.
    if (this.#source.ended) return this.#source.timedEnd ? live : null;
    this.#endSource(true, hiddenAt);
    return live;
  }

  // The device behind the clone went away: the source ends there.
  #captureEnded(id, eventMs, hardCutoff = false) {
    const source = this.#sources.get(id);
    const hardRelayCutoff = hardCutoff && !!source?.generator;
    if (!this.#render || this.#render.context.state !== "running") {
      if (hardRelayCutoff) this.#session.input({type:"source-cutoff",source:id,hardRelayCutoff});
      return;
    }
    const frameMapping = this.#makeMark(eventMs, "source-cutoff", null, source);
    this.#session.input({type:"source-cutoff",source:id,frameMapping,...(hardRelayCutoff ? {hardRelayCutoff} : {})});
    this.#postMark(frameMapping);
  }

  #cloneEnded(id, clone, event) {
    const source = this.#sources.get(id);
    if (this.#closed || source?.clone !== clone || (!this.#parked && this.#source !== source)) return;
    this.#captureEnded(id, event.timeStamp);
    // What the worklet renders after this is not audio: no tail wait, even if a hide or park
    // already ended the source on a timer (N1).
    if (source.ended) {
      const {node, context, dead} = this.#render;
      if (source.timedEnd) {
        if (node && !dead && context.state === "running") node.port.postMessage({end: true});
        else this.#session.detach(id);
      }
      source.timedEnd = false;
      return;
    }
    if (source.generator && this.#render.context.state === "running" && !this.#render.dead) {
      source.ended = true;
      source.timedEnd = false;
      this.#session.input({type:"relay-track-ended", source:id,
        atUs:(performance.timeOrigin + event.timeStamp) * 1000});
      return;
    }
    this.#endSource(false);
  }

  // A release the page handles after this says so, without a clock (the main thread runs both in
  // order). A worklet that still renders sends its partial batch, then the end.
  #endSource(timed, hiddenAt = null) {
    if (this.#source.ended) return;
    this.#source.ended = true;
    this.#source.timedEnd = timed;
    const {node, context, dead} = this.#render;
    // The worklet counts the rendered tail; the page cap releases the microphone even if
    // either the worklet or the ledger worker can no longer answer.
    if (node && !dead && context.state === "running") {
      const source = this.#source;
      if (timed && !source.interruptFrames) {
        const eventMs = performance.now();
        source.interruptFrames = this.#makeMark(eventMs, "interrupt");
      }
      if (timed && source.interruptFrames?.mappingPending) {
        const entry = this.#render.marks.get(source.interruptFrames.markId);
        if (entry && entry.postedMs === null) this.#postMark(source.interruptFrames,{end:true,endFrames:source.interruptFrames});
        else node.port.postMessage({end:true,source:source.id,sourceEpoch:source.sourceEpoch,endFrames:source.interruptFrames});
      } else node.port.postMessage(timed
        ? {end:true,source:source.id,sourceEpoch:source.sourceEpoch,endFrames:source.interruptFrames}
        : {end:true,source:source.id,sourceEpoch:source.sourceEpoch});
      if (timed) {
        source.stopTimer = setTimeout(() => {
          if (!this.#sources.has(source.id)) return;
          node.port.postMessage({end: true, source: source.id});
          this.#stopClone(source.id, true);
        }, parkedTailDelay(hiddenAt));
      }
    }
    else this.#session.detach(this.#source.id);
  }

  #stopClone(id, detach = false) {
    const source = this.#sources.get(id);
    clearTimeout(source?.stopTimer);
    this.#clearRenderStartup(source);
    try { source?.input?.disconnect(); } catch { /* already disconnected */ }
    if (detach) this.#session.detach(id);
    else this.#session.sampleCounter(id);
    source?.clone?.stop();
    source?.nativeTrack?.stop();
    source?.generator?.stop();
    if (source?.destination) try { this.#render.node?.disconnect(source.destination); } catch { /* already disconnected */ }
    this.#sources.delete(id);
  }

  #apply(effect) {
    if (effect.type === "fault" && effect.reason === "relay_clock_changed"
      && effect.source !== undefined && !this.#sources.has(effect.source)) return;
    if (effect.type === "native-relay-clock-needed") {
      const {source} = effect;
      const reject = () => {
        if (!this.#closed && this.#sources.has(source)) {
          this.#session.input({type:"native-relay-clock", source, rejected:true});
        }
      };
      this.#calibrateRelayClock(source);
      const lease = this.#clockLease;
      if (!lease) reject();
      else void lease.promise.catch(error => {
        if (error?.message !== "capture_clock_uncertain") reject();
      });
      return;
    }
    if (this.#parked && effect.type === "fault"
      && ["worker_error", "invalid_worker_effect", "worker_not_ready"].includes(effect.reason)) {
      this.close();
      return;
    }
    if (this.#parked && effect.type === "fault") this.cutoff();
    if (effect.type === "native-first-pcm" || effect.type === "render-first-pcm") {
      const source = this.#source;
      if (!source || source.id !== effect.source || source.sourceEpoch !== effect.sourceEpoch
        || source.frameEpoch !== effect.frameEpoch || source.ended) return;
      source.firstPcm = true;
      this.#clearRenderStartup(source);
    }
    if (effect.type === "fault" && this.#coldPress) this.#endColdPress("not-recorded", effect.reason);
    if (effect.type === "fault" && this.#render
      && ["processor_error", "context_error", "unexpected_close", "worklet_unavailable",
        "attach_failed", "resume_failed", "startup_timeout"].includes(effect.reason)) {
      this.#render.dead = true;
      for (const source of this.#sources.keys()) {
        this.#session.input({type: "fault", source, atUs: (performance.timeOrigin + performance.now()) * 1000, reason: effect.reason});
      }
      if (typeof this.#render.node?.port.close === "function") {
        this.#render.node.port.close();
        this.#abandonMarks("frame-port-closed");
      } else if (this.#render.context.state === "closed") this.#abandonMarks("frame-context-closed");
    }
    if (effect.enableLatencyMaxFrames > 0) {
      performance.mark("capture.enable_latency", {detail:{id:effect.id,
        frames:effect.enableLatencyFrames, durationUs:effect.enableLatencyUs,
        maxFrames:effect.enableLatencyMaxFrames, maxDurationUs:effect.enableLatencyMaxUs}});
    }
    if (effect.type === "release-source") this.#stopClone(effect.source, true);
    if (effect.type === "source-ended" && (this.#parked || this.#render?.native)
      && (!this.#render?.native || !this.#parked || !this.#pending.size)
      && this.#sources.has(effect.source)) this.#stopClone(effect.source);
    if (effect.type === "calibration-width") this.#clockWidthUs = effect.widthUs;
    // Push-to-talk: the clone goes quiet once no turn needs live audio, unless the page has
    // recorded an input the ledger had not read when it said so (a newer press).
    if (effect.type === "capture-live" && this.#render && !effect.live && this.#render.pushToTalk()
      && effect.revision >= this.#session.revision && this.#source?.clone && !this.#coldPress) {
      this.#source.clone.enabled = false;
      this.#clearRenderStartup(this.#source);
    }
    if (effect.type === "ready") {
      this.#ready = true;
      this.#timers.clear(this.#startup);
    }
    const settled = ["sealed", "draft", "discarded", "overlap", "not-recorded", "refused"].includes(effect.type);
    if (settled) {
      for (const id of effect.ids ?? [effect.id]) { this.#pending.delete(id); this.#forgetMarks(id); }
    }
    if (!this.#parked || effect.type !== "admitted") {
      this.#dock?.effect(effect);
      this.#onEffect(effect);
    }
    if (this.#parked && !this.#pending.size) this.close();
    else if (settled) this.closeIfRecoverable();
    if (this.#deferredStream && !this.#pending.size && !this.#parked && !this.#closed) {
      this.attach(this.#deferredStream);
    }
  }

  #calibrateRelayClock(source) {
    if (this.#closed || !this.#sources.has(source)) return;
    const fail = () => {
      if (this.#closed || !this.#sources.has(source)) return;
      this.#session.input({type:"fault", source, reason:"clock_unavailable",
        atUs:(performance.timeOrigin + performance.now()) * 1000});
      this.#apply({type:"fault", source, reason:"clock_unavailable"});
    };
    try {
      const lease = this.#clockLease ??= this.#acquireClock(() => this.#clockWidthUs);
      const forward = ({lowerUs, upperUs}) => {
        if (!this.#closed && this.#sources.has(source)) {
          this.#session.input({type:"native-relay-clock", source, lowerUs, upperUs});
        }
      };
      void lease.promise.then(forward, error => {
        if (error?.message === "capture_clock_uncertain" && Number.isFinite(error.lowerUs)
          && Number.isFinite(error.upperUs) && error.lowerUs <= error.upperUs) forward(error);
        else fail();
      });
    } catch { fail(); }
  }

  #finishRenderClose() {
    const render = this.#render;
    if (!render?.closing || render.finished) return;
    render.finished = true;
    this.#timers.clear(this.#parkWatchdog);
    render.node?.port.close();
    this.#abandonMarks("frame-port-closed");
    try { render.node?.disconnect(); } catch { /* already disconnected */ }
    this.#closeRenderContext();
  }

  #closeRenderContext() {
    const render = this.#render;
    if (render.contextClosed) return;
    render.contextClosed = true;
    window.removeEventListener("pagehide", render.hidden);
    void render.context.close().catch(() => {});
  }

  close() {
    if (this.#closed) return;
    this.#closed = true;
    this.#timers.clear(this.#startup);
    clearTimeout(this.#parkWatchdog);
    clearTimeout(this.#drainTimer);
    this.#dock?.close();
    this.#source = null;
    for (const id of this.#sources.keys()) this.#stopClone(id);
    if (this.#clockLease) void this.#clockLease.release();
    this.#clockLease = null;
    if (this.#render) {
      document.removeEventListener("visibilitychange", this.#render.hidden);
      this.#render.closing = true;
      // The worker terminal is on another port; queued worklet proof and stop ACKs precede this barrier.
      if (this.#render.node && !this.#render.dead) {
        this.#render.node.port.postMessage({close:true});
        // A page being hidden for good will not deliver the worklet's reply.
        if (this.#pagehide) this.#closeRenderContext();
        else this.#parkWatchdog = this.#timers.start(() => this.#closeRenderContext(), RETIRED_HARD_CAP_MS);
      } else this.#finishRenderClose();
    }
    this.#session.close();
    const abandoned = [...this.#pending.keys()];
    this.#pending.clear();
    this.#onClose(abandoned);
  }
}
