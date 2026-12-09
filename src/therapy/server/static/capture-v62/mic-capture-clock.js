/* A document's independently bounded track-processor clock.
 *
 * Chromium 149 stamps synthetic MediaStream destination buffers from native
 * Now plus a bounded FIFO adjustment. In 150 the processor converts that stamp
 * to its construction realm's performance origin. Calibration and microphone
 * processors are both constructed in this page, so either convention has one
 * constant offset to our gesture clock. From 152 a readable transferred to a
 * worker is re-stamped on the worker's origin; this graph is read where it is
 * built, so any Chromium qualifies at runtime and calibration decides the rest.
 * No microphone or RTP sender enters this temporary calibration graph.
 */
(() => {
  // Chromium packets 10 ms at rate/100. At 12.8 kHz that is exactly the
  // witnessed 128-frame quantum, so the calibration FIFO adds no timestamp offset.
  const RATE = 12800;
  const FRAME_US = 10000;
  const DEFAULT_WIDTH_US = 2500;
  const MAX_OBSERVATIONS = 32;
  // Four independent 100 us clock clamps, plus arithmetic rounding.
  const SLACK_US = 500;
  const MODULE = `class CaptureClockQuantum extends AudioWorkletProcessor {
    constructor() { super(); this.sent = false; }
    process(_input, output) {
      const frames = output[0]?.[0]?.length ?? 0;
      if (!this.sent || frames !== 128) {
        this.port.postMessage({frames, rate: sampleRate}); this.sent = true;
      }
      return true;
    }
  }; registerProcessor('capture-clock-quantum', CaptureClockQuantum);`;

  function supported(env = globalThis) {
    return typeof env.AudioContext === "function"
      && typeof env.AudioWorkletNode === "function"
      && typeof env.MediaStreamAudioDestinationNode === "function"
      && typeof env.MediaStreamTrackProcessor === "function"
      && typeof env.AudioData === "function"
      && typeof env.performance?.now === "function";
  }

  class Provider {
    constructor({ environment = globalThis, timeoutMs = 5000, maxWidthUs = () => DEFAULT_WIDTH_US } = {}) {
      this.environment = environment;
      this.timeoutMs = timeoutMs;
      this.maxWidthUs = maxWidthUs;
      this.status = "idle";
      this.evidence = null;
      this.pending = null;
      this.context = null;
      this.abortController = null;
      this.clients = new Map();
      this.observations = [];
    }

    acquire(maxWidthUs = this.maxWidthUs) {
      const client = Symbol("capture graph");
      this.clients.set(client, maxWidthUs);
      return {
        promise: this.ensure(),
        release: async () => {
          if (!this.clients.delete(client)) return;
          if (this.clients.size === 0 && !this.evidence) await this.dispose();
        },
      };
    }

    ensure() {
      if (this.evidence) return Promise.resolve(this.evidence);
      if (this.pending) return this.pending;
      if (this.status === "disposed" || !supported(this.environment)) {
        return Promise.reject(new Error("capture_clock_unsupported"));
      }
      this.status = "measuring";
      this.abortController = new AbortController();
      this.pending = this.measure().then(
        (evidence) => {
          if (this.status === "disposed") throw new Error("capture_clock_disposed");
          this.evidence = Object.freeze(evidence);
          this.status = "ready";
          return this.evidence;
        },
        (error) => { if (this.status !== "disposed") this.status = "failed"; throw error; },
      );
      return this.pending;
    }

    wake() {
      if (this.context && this.context.state !== "running") {
        void this.context.resume().catch(() => {});
      }
    }

    async dispose() {
      // Successful evidence outlives its already-closed graph. Its page clock
      // stays constant through visibility changes and bfcache restoration.
      if (this.evidence) return;
      this.status = "disposed";
      this.abortController?.abort();
      await this.pending?.catch(() => {});
    }

    async measure() {
      const env = this.environment;
      const now = () => env.performance.timeOrigin + env.performance.now();
      const deadline = env.performance.now() + this.timeoutMs;
      const signal = this.abortController.signal;
      const wait = (promise, cleanup = false) => new Promise((resolve, reject) => {
        let timer;
        const abort = () => finish(reject, new Error("capture_clock_disposed"));
        const finish = (settle, value) => {
          env.clearTimeout(timer);
          signal.removeEventListener("abort", abort);
          settle(value);
        };
        timer = env.setTimeout(() => finish(reject, new Error("capture_clock_timeout")),
          cleanup ? 2000 : Math.max(1, deadline - env.performance.now()));
        if (!cleanup) {
          signal.addEventListener("abort", abort, { once: true });
          if (signal.aborted) abort();
        }
        Promise.resolve(promise).then(value => finish(resolve, value), error => finish(reject, error));
      });
      let context = null;
      let node = null;
      let url = null;
      let evidence = null;
      let invalidQuantum = false;
      let primaryError = null;
      const cleanupErrors = [];
      let interval = null;
      const contributors = [];
      const uncertain = () => Object.assign(new Error("capture_clock_uncertain"), {
        ...interval, widthUs: interval.upperUs - interval.lowerUs,
        contributors: [...contributors], observations: [...this.observations],
      });
      const checkOwner = () => {
        if (signal.aborted) throw new Error("capture_clock_disposed");
        if (invalidQuantum) throw new Error("capture_clock_quantum");
      };
      const checkDeadline = () => {
        checkOwner();
        if (env.performance.now() >= deadline) {
          throw interval ? uncertain() : new Error("capture_clock_timeout");
        }
      };
      try {
        context = new env.AudioContext({ sampleRate: RATE });
        this.context = context;
        if (context.sampleRate !== RATE) throw new Error("capture_clock_rate");
        url = env.URL.createObjectURL(new env.Blob([MODULE], { type: "text/javascript" }));
        await wait(context.audioWorklet.addModule(url));
        let resolveQuantum;
        const quantum = new Promise(resolve => { resolveQuantum = resolve; });
        node = new env.AudioWorkletNode(context, "capture-clock-quantum");
        node.port.onmessage = ({ data }) => {
          if (data?.frames !== 128 || data?.rate !== RATE) invalidQuantum = true;
          resolveQuantum();
        };
        node.connect(context.destination); // the worklet emits zeros only
        await wait(context.resume());
        await wait(quantum);
        if (invalidQuantum) throw new Error("capture_clock_quantum");
        // Every observation owns a fresh destination, source, reader and first
        // frame. A coarse read is never drained for a later convenient frame.
        // The document clock and the independently witnessed quantum persist.
        for (let index = 1; index <= MAX_OBSERVATIONS; index++) {
          checkDeadline();
          // A read followed immediately by a new connection repeats the same render phase.
          if (index > 1) await wait(new Promise(resolve => env.setTimeout(resolve, (index - 1) % 10)));
          checkDeadline();
          let destination = null;
          let source = null;
          let reader = null;
          let first = null;
          let frame = null;
          let candidate = null;
          let observationError = null;
          const observationCleanupErrors = [];
          try {
            destination = new env.MediaStreamAudioDestinationNode(context, { channelCount: 1 });
            source = context.createConstantSource();
            source.offset.value = 0.125;
            const processor = new env.MediaStreamTrackProcessor({
              track: destination.stream.getAudioTracks()[0], maxBufferSize: 1000,
            });
            reader = processor.readable.getReader();
            first = reader.read().then(packet => {
              // A late read still owns its AudioData, even if abort won wait().
              if (!packet.done) frame = packet.value;
              return packet;
            });
            source.start();
            const beforeMs = now();
            source.connect(destination);
            const packet = await wait(first);
            const afterMs = now();
            if (packet.done) throw new Error("capture_clock_ended");
            checkOwner();
            if (frame.sampleRate !== RATE || frame.numberOfFrames !== 128
              || frame.duration !== FRAME_US || !Number.isFinite(frame.timestamp)) {
              throw new Error("capture_clock_format");
            }
            const pcm = new Float32Array(frame.numberOfFrames);
            frame.copyTo(pcm, { planeIndex: 0, format: "f32-planar" });
            // Strictly witness our connected source; no silent-buffer draining.
            if (!pcm.every(sample => sample === 0.125)) throw new Error("capture_clock_signal");
            candidate = {
              lowerUs: beforeMs * 1000 - frame.timestamp - SLACK_US,
              upperUs: afterMs * 1000 - frame.timestamp + SLACK_US,
            };
          } catch (error) {
            observationError = error;
          } finally {
            const cleanup = async action => {
              try { await action(); } catch (error) { observationCleanupErrors.push(error); }
            };
            if (reader) await cleanup(() => wait(reader.cancel(), true));
            if (first) await cleanup(() => wait(first.catch(() => {}), true));
            if (frame) await cleanup(() => frame.close());
            if (source) {
              await cleanup(() => source.stop());
              await cleanup(() => source.disconnect());
            }
            if (destination) {
              for (const track of destination.stream.getTracks()) await cleanup(() => track.stop());
              await cleanup(() => destination.disconnect());
            }
          }
          checkOwner();
          // An invalid observation exports no bounds, even if earlier ones
          // were usable. A cleanup refusal cannot start another owner.
          if (observationError) {
            // A pending read supplies no new evidence, but a cleanly released
            // owner cannot revoke earlier valid bounds when the deadline wins.
            if (observationError.message === "capture_clock_timeout" && interval
              && !observationCleanupErrors.length) throw uncertain();
            throw observationError;
          }
          if (observationCleanupErrors.length) throw new Error("capture_clock_cleanup", {
            cause: observationCleanupErrors[0],
          });
          if (!Number.isFinite(candidate.lowerUs) || !Number.isFinite(candidate.upperUs)) {
            throw new Error("capture_clock_format");
          }
          interval = interval ? {
            lowerUs: Math.max(interval.lowerUs, candidate.lowerUs),
            upperUs: Math.min(interval.upperUs, candidate.upperUs),
          } : candidate;
          this.observations.push({ index, ...candidate, widthUs: candidate.upperUs - candidate.lowerUs });
          contributors.push(index);
          if (interval.upperUs < interval.lowerUs) throw new Error("capture_clock_contradictory");
          checkDeadline();
          const widthUs = Math.min(this.maxWidthUs(), ...[...this.clients.values()].map(width => width()));
          if (interval.upperUs - interval.lowerUs <= widthUs) {
            evidence = { ...interval, contributors: [...contributors] };
            break;
          }
        }
        if (!evidence) throw uncertain();
      } catch (error) {
        primaryError = error;
      } finally {
        const cleanup = async (action) => {
          try { await action(); } catch (error) { cleanupErrors.push(error); }
        };
        if (node) {
          node.port.onmessage = null;
          await cleanup(() => node.disconnect());
        }
        if (url) await cleanup(() => env.URL.revokeObjectURL(url));
        if (context) await cleanup(() => wait(context.close(), true));
        this.context = null;
      }
      // A late invalidation or failed cleanup also revokes a coarse interval:
      // callers must not use that rejection's bounds to recover microphone PCM.
      if (signal.aborted) throw new Error("capture_clock_disposed");
      if (invalidQuantum) throw new Error("capture_clock_quantum");
      if (cleanupErrors.length && (primaryError === null
        || primaryError?.message === "capture_clock_uncertain")) throw new Error("capture_clock_cleanup", {
        cause: primaryError ?? cleanupErrors[0],
      });
      if (primaryError !== null) throw primaryError;
      checkDeadline();
      return evidence;
    }
  }

  let pageProvider = null;
  globalThis.NativeCaptureClock = Object.freeze({
    supported,
    Provider,
    forPage() {
      if (!pageProvider || pageProvider.status === "disposed") pageProvider = new Provider();
      return pageProvider;
    },
  });
})();
