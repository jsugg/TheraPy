/* Source frames and channel validity go to the worker; the graph receives the stop ACK directly. */
import {RenderBatcher, FrameStampProof} from "./render-batcher.js";

class RenderCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.nativeFrames = options?.processorOptions?.nativeFrames === true;
    this.rate = options?.processorOptions?.sampleRate ?? globalThis.sampleRate ?? 16000;
    this.frameEpoch = options?.processorOptions?.frameEpoch ?? null;
    this.batcher = null;
    this.out = null;
    this.releases = [];
    this.marks = new Map();
    this.pendingMarks = new Set();
    this.commands = [];
    this.positionEnd = null;
    this.firstPosition = null;
    this.staleStamps = 0;
    this.stampProof = new FrameStampProof();
    this.sentStaleStamps = 0;
    this.endFrames = null;
    this.tailFrames = 0;
    this.blocks = [];
    this.sourceId = null;
    this.sourceEpoch = null;
    this.port.onmessage = ({data}) => {
      if (this.closed) return;
      if (data.close) {
        this.endSource();
        this.closed = true;
        this.port.postMessage({type:"render-graph-closed",frameEpoch:this.frameEpoch});
        return;
      }
      if (data.clockEpoch) {
        this.frameEpoch = data.clockEpoch;
        this.positionEnd = null;
        this.firstPosition = null;
        this.pendingMarks.clear();
        this.commands = [];
      }
      if (!data.port && (data.source !== undefined && data.source !== this.sourceId
        || data.sourceEpoch !== undefined && data.sourceEpoch !== this.sourceEpoch)) return;
      if (data.port) {
        this.endSource();
        this.sourceId = data.source;
        this.sequence = 0;
        this.opened = false;
        this.sourceEpoch = data.sourceEpoch;
        if (!this.nativeFrames) this.positionEnd = null;
        this.firstPosition = null;
        this.staleStamps = 0;
        this.stampProof = new FrameStampProof();
        this.sentStaleStamps = 0;
        this.frameEpoch = data.frameEpoch;
        this.tailFrames = Math.ceil(data.tailMs * this.rate / 1000);
        if (!this.nativeFrames) this.blockHistoryFrames = Math.ceil(this.rate * 1.024);
        this.blocks = [];
        this.releases = [];
        this.marks.clear();
        this.pendingMarks.clear();
        this.commands = [];
        const out = this.out = data.port;
        const batcher = this.batcher = this.nativeFrames ? null : new RenderBatcher({rate: this.rate, post: (batch, transfer) => {
          out.postMessage({type: "render-batch", protocolVersion:4, sequence:++this.sequence, source: this.sourceId,
            sourceEpoch: this.sourceEpoch, frameEpoch: this.frameEpoch, ...batch,
            staleStamps:this.staleStamps-this.sentStaleStamps}, transfer);
          this.sentStaleStamps = this.staleStamps;
        }});
        out.onmessage = ({data: back}) => { if (back.type === "give-back") batcher?.giveBack(back); };
        this.port.postMessage({type:"render-source-opened",source:this.sourceId,
          sourceEpoch:this.sourceEpoch,frameEpoch:this.frameEpoch});
      }
      if (data.frameMark?.epoch === this.frameEpoch && data.frameMark.sourceEpoch === this.sourceEpoch) {
        this.pendingMarks.add(data.frameMark.markId);
      }
      if ([data.releaseFrames,data.interruptFrames,data.endFrames].some(mapping => mapping?.mappingPending)) this.commands.push(data);
      else this.command(data);
    };
  }

  command(data) {
    data = {...data, releaseFrames: this.resolveMark(data.releaseFrames),
      interruptFrames: this.resolveMark(data.interruptFrames), endFrames: this.resolveMark(data.endFrames)};
    if (data.flush) this.batcher?.requestFlush();
    if (data.releaseFrames?.mappingValid && data.releaseFrames.epoch === this.frameEpoch) {
      this.releases.push(data.releaseFrames);
    }
    if (data.interruptFrames) {
      this.interruptFrames = data.interruptFrames;
      if (this.endFrames) this.endFrames = data.interruptFrames;
    }
    if (data.end) {
      const mapping = data.endFrames;
      if (mapping?.mappingValid && mapping.epoch === this.frameEpoch) this.endFrames = mapping;
      else this.endSource();
    }
  }

  resolveMark(mapping) {
    if (!mapping?.mappingPending) return mapping;
    const receipt = this.marks.get(mapping.markId);
    const frameLow = mapping.lowerKnown === false ? this.firstPosition : mapping.frameLow;
    return receipt ? {...mapping,mappingPending:false,frameLow,lowerKnown:frameLow !== null,
      mappingValid:Number.isSafeInteger(frameLow) && frameLow <= receipt.frame,frameHigh:receipt.frame} : null;
  }

  target(mapping) {
    const block = this.blocks.find(block => block.first <= mapping.frameHigh && mapping.frameHigh < block.end);
    return block ? block.end + this.tailFrames : null;
  }

  endSource() {
    const ending = this.endFrames;
    this.endFrames = null;
    this.interruptFrames = null;
    if (!this.out) return;
    const dropped = this.batcher?.end() ?? 0;
    this.out.postMessage({type: "render-end", protocolVersion:4, sequence:++this.sequence, source: this.sourceId, sourceEpoch: this.sourceEpoch,
      frameEpoch: this.frameEpoch, processedThrough: this.blocks.at(-1)?.end ?? null, dropped});
    if (this.sourceId != null) this.port.postMessage({type: "render-source-ended", protocolVersion:4, endSequence:this.sequence, source: this.sourceId,
      sourceEpoch: this.sourceEpoch, frameEpoch: this.frameEpoch, processedThrough: this.blocks.at(-1)?.end ?? null,
      endMarkId: ending?.markId, endMarkFrame: ending?.frameHigh, ackFrame: globalThis.currentFrame});
    this.batcher = null;
    this.out = null;
  }

  process(inputs, outputs) {
    if (this.closed) return false;
    const stamp = globalThis.currentFrame;
    const first = Math.max(stamp, this.positionEnd ?? stamp);
    const length = inputs[0]?.[0]?.length ?? outputs?.[0]?.[0]?.length ?? 128;
    if (!Number.isSafeInteger(first)) {
      if (this.out) this.port.postMessage({type: "render-fault", reason: "frame-counter-unavailable"});
      this.endSource();
      return true;
    }
    const stampCatchUp = this.stampProof.observe({rawFirstFrame:stamp,firstFrame:first,length,present:!!inputs[0]?.[0]});
    this.staleStamps = this.stampProof.staleStamps;
    if (this.nativeFrames) {
      const [pcm, marker, sourceMarker] = outputs[1];
      pcm.set(inputs[0]?.[0] ?? new Float32Array(length));
      // The relay's source index, or 0 where WebAudio filled a delivery stall.
      if (sourceMarker) {
        if (inputs[0]?.[1]) sourceMarker.set(inputs[0][1]);
        else sourceMarker.fill(0);
      }
      for (let i = 0; i < length; i++) marker[i] = ((first + i) % (2 ** 24) + 1) / (2 ** 24);
    }
    this.positionEnd = first + length;
    this.firstPosition ??= first;
    this.port.postMessage({type:"render-frame",epoch:this.frameEpoch,sourceEpoch:this.sourceEpoch,
      rawFirstFrame:stamp,firstFrame:first,endFrame:first+length,length,present:!!inputs[0]?.[0],staleStamps:this.staleStamps,stampCatchUp,
      ...(this.batcher && !this.opened ? {openedWallMs:Date.now()} : {})});
    for (const markId of this.pendingMarks) {
      const receipt = this.marks.get(markId) ?? {type:"frame-mark",markId,epoch:this.frameEpoch,
        source:this.sourceId,sourceEpoch:this.sourceEpoch,frame:first};
      this.marks.set(markId,receipt);
      this.port.postMessage(receipt);
    }
    this.pendingMarks.clear();
    for (const command of this.commands.splice(0)) this.command(command);
    if (this.nativeFrames) {
      if (!this.out) return true;
    } else {
      if (!this.batcher) return true;
    }
    if (!this.opened) {
      this.out.postMessage({type:"render-open",protocolVersion:4,sequence:++this.sequence,
        source:this.sourceId,sourceEpoch:this.sourceEpoch,frameEpoch:this.frameEpoch,
        firstContextFrame:first,rate:this.rate,channelCount:inputs[0]?.length ?? 0});
      this.opened = true;
    }
    this.blocks.push({first, end: first + length});
    if (this.nativeFrames) {
      if (this.blocks.length > 128) this.blocks.shift();
    } else {
      while (this.blocks[0].end <= first + length - this.blockHistoryFrames) this.blocks.shift();
    }
    if (this.batcher) {
      if (!this.batcher.push(inputs[0]?.[0] ?? null, first, length, stamp)) {
        this.out.postMessage({type: "render-gap", protocolVersion:4, sequence:++this.sequence, source: this.sourceId, sourceEpoch: this.sourceEpoch,
          frameEpoch: this.frameEpoch, rawFirstFrame:stamp, firstFrame: first, length,
          present:!!inputs[0]?.[0], reason: "pool-drop"});
      }
    }
    this.releases = this.releases.filter(mapping => {
      const target = this.target(mapping);
      if (target === null || first + length < target) return true;
      this.batcher?.requestFlush();
      return false;
    });
    const target = this.endFrames ? this.target(this.endFrames) : null;
    if (target !== null && first + length >= target) this.endSource();
    return true;
  }
}

registerProcessor("capture-render", RenderCapture);
