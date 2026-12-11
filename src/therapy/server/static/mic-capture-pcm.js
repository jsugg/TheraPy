/* Microphone frames to the capture format: PCM16 at 16 kHz (pure).
 *
 * Quantization is the capture worklet's own formula, so both producers record
 * identical samples from identical input. At 16 kHz nothing else happens: the
 * resampler is the identity and exactness tests depend on that.
 */

export const CAPTURE_RATE = 16000;
// Sinc zero crossings kept on each side of the kernel centre.
const KERNEL_ZEROS = 16;
// Passband edge relative to the output Nyquist: stays below 8 kHz.
const CUTOFF_RATIO = 0.9;

export function floatToPcm16(input, output = new Int16Array(input.length)) {
  for (let index = 0; index < input.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, input[index]));
    output[index] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }
  return output;
}

function greatestCommonDivisor(left, right) {
  let a = left;
  let b = right;
  while (b) [a, b] = [b, a % b];
  return a;
}

function sinc(value) {
  if (value === 0) return 1;
  const angle = Math.PI * value;
  return Math.sin(angle) / angle;
}

function blackman(position) {
  // `position` runs over [-1, 1] across the kernel.
  const phase = (position + 1) / 2;
  return 0.42 - 0.5 * Math.cos(2 * Math.PI * phase) + 0.08 * Math.cos(4 * Math.PI * phase);
}

/* Stateful polyphase windowed-sinc rate converter for one continuous source.
 *
 * History and phase carry across `push` calls, so frame boundaries leave no
 * trace in the output; a new source needs a new instance. Output sample n sits
 * at input position n * inputRate / outputRate, and is produced once the input
 * reaches past the kernel's right edge, which delays output by `halfTaps` input
 * samples (about 1 ms) — far inside the capture boundary margin.
 */
export class PcmResampler {
  constructor(inputRate, outputRate = CAPTURE_RATE) {
    if (!Number.isInteger(inputRate) || inputRate <= 0) {
      throw new RangeError("inputRate must be a positive integer");
    }
    if (!Number.isInteger(outputRate) || outputRate <= 0) {
      throw new RangeError("outputRate must be a positive integer");
    }
    this.inputRate = inputRate;
    this.outputRate = outputRate;
    this.identity = inputRate === outputRate;
    if (this.identity) return;
    const divisor = greatestCommonDivisor(inputRate, outputRate);
    this.step = inputRate / divisor; // input advance per output, in phase units
    this.phases = outputRate / divisor;
    const cutoff = CUTOFF_RATIO * Math.min(1, outputRate / inputRate);
    this.halfTaps = Math.ceil(KERNEL_ZEROS / cutoff);
    this.taps = 2 * this.halfTaps;
    this.kernels = Array.from({ length: this.phases }, (_, phase) => {
      const fraction = phase / this.phases;
      const kernel = new Float64Array(this.taps);
      let total = 0;
      for (let tap = 0; tap < this.taps; tap += 1) {
        const distance = tap - (this.halfTaps - 1) - fraction;
        const weight = cutoff * sinc(cutoff * distance) * blackman(distance / this.halfTaps);
        kernel[tap] = weight;
        total += weight;
      }
      // Unity DC gain in every phase, so a constant input stays constant.
      for (let tap = 0; tap < this.taps; tap += 1) kernel[tap] /= total;
      return kernel;
    });
    // `history[0]` is input sample `historyStart`; the kernel for output n
    // starts at input index floor(n * step / phases) - (halfTaps - 1).
    this.historyStart = -(this.halfTaps - 1);
    this.history = new Float64Array(this.halfTaps - 1);
    this.consumed = 0; // input samples received
    this.produced = 0; // output samples emitted
    this.flushed = false;
  }

  push(input) {
    if (!(input instanceof Int16Array)) throw new TypeError("input must be an Int16Array");
    if (this.flushed) throw new Error("resampler is already flushed");
    if (this.identity) return input.slice();
    this.#append(input);
    return this.#produce(this.consumed);
  }

  // Ends the stream: emits the samples still owed, reading silence past the end.
  flush() {
    if (this.identity || this.flushed) {
      this.flushed = true;
      return new Int16Array(0);
    }
    this.flushed = true;
    const owed = Math.round(this.consumed * this.outputRate / this.inputRate);
    this.#append(new Int16Array(this.taps));
    return this.#produce(this.consumed, owed);
  }

  #append(input) {
    const next = new Float64Array(this.history.length + input.length);
    next.set(this.history);
    for (let index = 0; index < input.length; index += 1) {
      next[this.history.length + index] = input[index];
    }
    this.history = next;
    this.consumed += input.length;
  }

  #produce(available, limit = Number.POSITIVE_INFINITY) {
    const output = [];
    for (;;) {
      if (this.produced >= limit) break;
      const position = this.produced * this.step;
      const centre = Math.floor(position / this.phases);
      const first = centre - (this.halfTaps - 1);
      if (first + this.taps > available) break;
      const kernel = this.kernels[position % this.phases];
      const offset = first - this.historyStart;
      let value = 0;
      for (let tap = 0; tap < this.taps; tap += 1) {
        value += this.history[offset + tap] * kernel[tap];
      }
      output.push(Math.max(-32768, Math.min(32767, Math.round(value))));
      this.produced += 1;
    }
    const nextFirst = Math.floor(this.produced * this.step / this.phases) - (this.halfTaps - 1);
    const drop = Math.max(0, nextFirst - this.historyStart);
    if (drop > 0) {
      this.history = this.history.slice(drop);
      this.historyStart += drop;
    }
    return Int16Array.from(output);
  }
}
