const MODULUS = 2 ** 24;

// A private Float32 channel carries exact producer positions through native repacketization.
export class NativeFrameAssembler {
  #blocks = [];
  #firstFrame = null;
  #pending = [];
  #last = null;
  #through = null;
  #end = null;
  #eof = false;
  #lastSource = null;
  #sourceThrough = null;
  pendingSamples = 0;
  finished = false;

  constructor({frameEpoch, sourceEpoch, anchor, sourceAnchor = null, onRead, onGap = () => {}, onPadding = () => {}, maxPendingSamples = 32000}) {
    this.#sourceThrough = sourceAnchor;
    Object.assign(this, {frameEpoch, sourceEpoch, anchor, onRead, onGap, onPadding, maxPendingSamples});
  }

  block(block) {
    if (block.epoch !== this.frameEpoch || block.sourceEpoch !== this.sourceEpoch) return false;
    if (!Number.isSafeInteger(block.firstFrame) || block.firstFrame < 0
      || !Number.isSafeInteger(block.length) || block.length <= 0 || typeof block.present !== 'boolean'
      || this.#blocks.length && block.firstFrame < this.#blocks.at(-1).firstFrame + this.#blocks.at(-1).length) {
      throw new Error('native marker metadata');
    }
    this.#blocks.push(block);
    this.#firstFrame ??= block.firstFrame;
    if (this.#blocks.length > 2048) throw new Error('native marker metadata buffer');
    this.#drain();
    return true;
  }

  // `sourceMarkers`, when the render input is the relay: each frame's source sample index, encoded
  // as the frame markers are, or 0 where WebAudio filled a stall with no source sample.
  push(pcm, markers, sourceMarkers = null) {
    if (this.finished) return;
    if (pcm.length !== markers.length || sourceMarkers && sourceMarkers.length !== pcm.length) {
      throw new Error('native marker channel');
    }
    let sources = null, lastSource = this.#lastSource;
    if (sourceMarkers) {
      sources = new Float64Array(sourceMarkers.length);
      for (let i = 0; i < sourceMarkers.length; i++) {
        const encoded = sourceMarkers[i] * MODULUS;
        if (encoded === 0) { sources[i] = -1; continue; }
        if (!Number.isInteger(encoded) || encoded < 1 || encoded > MODULUS) throw new Error('native source marker invalid');
        const residue = encoded - 1;
        const index = lastSource === null ? residue
          : residue + Math.round((lastSource + 1 - residue) / MODULUS) * MODULUS;
        if (lastSource !== null && index <= lastSource) throw new Error('native source marker order');
        sources[i] = lastSource = index;
      }
    }
    const frames = new Float64Array(markers.length);
    let last = this.#last;
    for (let i = 0; i < markers.length; i++) {
      const encoded = markers[i] * MODULUS;
      if (!Number.isInteger(encoded) || encoded < 1 || encoded > MODULUS) throw new Error('native marker invalid');
      const residue = encoded - 1;
      const near = last === null ? this.anchor : last + 1;
      const frame = residue + Math.round((near - residue) / MODULUS) * MODULUS;
      if (!Number.isSafeInteger(frame) || frame < 0 || last !== null && frame <= last
        || Math.abs(frame - near) >= MODULUS / 2) throw new Error('native marker order');
      frames[i] = last = frame;
    }
    if (this.pendingSamples + pcm.length > this.maxPendingSamples) throw new Error('native marker PCM buffer');
    this.#last = last;
    this.#lastSource = lastSource;
    this.#pending.push({pcm,frames,sources,offset:0});
    this.pendingSamples += pcm.length;
    this.#drain();
  }

  sourcePoint() {
    for (const chunk of this.#pending) for (let i = chunk.offset; chunk.sources && i < chunk.sources.length; i++) {
      if (chunk.sources[i] >= 0) return {frame:chunk.frames[i], sourceSample:chunk.sources[i]};
    }
    return undefined;
  }

  end(frame) {
    if (!Number.isSafeInteger(frame) || frame < 0) throw new Error('native marker end');
    this.#end = frame;
    this.#drain();
  }

  finish({allowUnmatchedSuffix = false} = {}) {
    if (this.finished) return;
    this.#eof = true;
    this.#drain();
    if (this.pendingSamples && !allowUnmatchedSuffix) throw new Error('native marker metadata missing at EOF');
  }

  // A new source is wired in before the audio thread knows it. What was rendered in between was
  // announced as the source before it, so no block will ever come for it here.
  #dropEarlier() {
    if (this.#firstFrame === null) return;
    while (this.#pending.length && this.#pending[0].frames[this.#pending[0].offset] < this.#firstFrame) {
      const chunk = this.#pending[0], start = chunk.offset;
      while (chunk.offset < chunk.frames.length && chunk.frames[chunk.offset] < this.#firstFrame) chunk.offset++;
      this.pendingSamples -= chunk.offset - start;
      if (chunk.offset === chunk.frames.length) this.#pending.shift();
    }
  }

  #drain() {
    this.#dropEarlier();
    while (this.#pending.length) {
      const firstChunk = this.#pending[0], first = firstChunk.frames[firstChunk.offset];
      while (this.#blocks.length && this.#blocks[0].firstFrame + this.#blocks[0].length <= first
        && this.#blocks[0].firstFrame + this.#blocks[0].length <= (this.#end ?? Infinity)) {
        const missing = this.#blocks.shift();
        this.onGap(missing);
        this.#through = missing.firstFrame + missing.length;
      }
      if (this.#end !== null && first >= this.#end) break;
      const block = this.#blocks[0];
      if (!block || first < block.firstFrame) break;
      const endFrame = block.firstFrame + block.length;
      if (this.#end !== null && endFrame > this.#end) throw new Error('native marker end quantum');
      if (this.#last < endFrame - 1 && !this.#eof) break;
      const pcm = new Float32Array(block.length), runs = [], gaps = [], stalls = [];
      let filled = 0, position = block.firstFrame;
      while (this.#pending.length) {
        const chunk = this.#pending[0], start = chunk.offset, frame = chunk.frames[start], sources = chunk.sources;
        if (frame >= endFrame) break;
        if (frame > position) gaps.push({firstFrame:position,length:frame-position});
        const stall = sources?.[start] === -1;
        let end = start + 1;
        while (end < chunk.frames.length && chunk.frames[end] === chunk.frames[end - 1] + 1
          && chunk.frames[end] < endFrame
          && (!sources || (stall ? sources[end] === -1 : sources[end] === sources[end - 1] + 1))) end++;
        const length = end - start;
        if (stall) {
          const previous = stalls.at(-1);
          if (previous && previous.firstFrame + previous.length === frame) previous.length += length;
          else stalls.push({firstFrame:frame,length});
        } else {
          pcm.set(chunk.pcm.subarray(start,end), filled);
          filled += length;
          const sourceGap = sources && this.#sourceThrough !== null ? sources[start] - this.#sourceThrough : 0;
          if (sources) this.#sourceThrough = sources[end - 1] + 1;
          const previous = runs.at(-1);
          if (previous && previous.firstFrame + previous.length === frame && !sourceGap) previous.length += length;
          else runs.push({firstFrame:frame,length,present:block.present,
            rawFirstFrame:Number.isSafeInteger(block.rawFirstFrame) ? block.rawFirstFrame + frame - block.firstFrame : null,
            ...(sources ? {relayFirst:sources[start]} : {}),
            ...(sourceGap ? {sourceGap} : {})});
        }
        position = frame + length;
        this.pendingSamples -= length;
        chunk.offset = end;
        if (end === chunk.frames.length) this.#pending.shift();
      }
      if (position < endFrame) gaps.push({firstFrame:position,length:endFrame-position});
      if (gaps.length || stalls.length) {
        // Native loss and stall fill split PCM runs, not the producer stamp or release quantum.
        for (const run of runs) run.producerBlock = block;
      }
      const located = gap => ({...gap,present:block.present,producerBlock:block,
        rawFirstFrame:Number.isSafeInteger(block.rawFirstFrame) ? block.rawFirstFrame + gap.firstFrame - block.firstFrame : null});
      const missing = gaps.map(located);
      this.#blocks.shift();
      this.#through = endFrame;
      // Stall fill is reported first: the ledger accounts for its frames before the PCM after it.
      if (stalls.length) this.onPadding(stalls.map(located));
      if (filled) this.onRead(pcm.slice(0,filled), runs, missing);
      for (const gap of missing) this.onGap(gap);
    }
    if (this.#end !== null && (this.#through === this.#end || this.#end === 0)) {
      this.finished = true;
      this.#pending = [];
      this.#blocks = [];
      this.pendingSamples = 0;
    }
  }
}
