/* Captures a held turn's microphone audio as PCM16, off the main thread.
 *
 * The live WebRTC media path loses whatever is spoken before the peer connects
 * — ~3-4 s on a cold start — and whatever a hostile network drops after. So a
 * held turn is not streamed live at all: it is captured here, whole, and
 * delivered over the ordered, reliable data channel instead. This worklet is
 * the capture. It runs in the audio-rendering thread, reads the microphone at
 * the context's rate (the page builds the context at 16 kHz so no resampling is
 * needed), and hands the main thread batches of 16-bit samples to buffer.
 *
 * It only emits while recording, so holding it in the graph between turns costs
 * nothing. `start` clears the buffer and begins; `stop` flushes what is left and
 * reports `done` so the main thread knows the last batch has arrived and can
 * put the turn on the wire.
 */
class MicCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._recording = false;
    // ~128 ms at 16 kHz: large enough that message traffic is a handful a
    // second, small enough that a stop flushes almost immediately.
    this._flushAt = 2048;
    // Filled in place: allocating per quantum hands the render thread garbage
    // at its deadlines, and a late render is how the capture sink drops audio.
    this._buffer = new Int16Array(this._flushAt);
    this._filled = 0;
    this.port.onmessage = (event) => {
      if (event.data === "start") {
        this._filled = 0;
        this._recording = true;
      } else if (event.data === "stop") {
        this._recording = false;
        this._flush();
        this.port.postMessage({ done: true });
      }
    };
  }

  _flush() {
    if (this._filled === 0) return;
    if (this._filled < this._flushAt) {
      // Only a stop flushes a partial batch; the buffer stays for the next turn.
      this.port.postMessage(this._buffer.slice(0, this._filled));
    } else {
      // Transfer the full batch so nothing is copied crossing to the main
      // thread, and take a fresh one: one allocation per batch, not per quantum.
      const full = this._buffer;
      this._buffer = new Int16Array(this._flushAt);
      this.port.postMessage(full, [full.buffer]);
    }
    this._filled = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (this._recording && channel && channel.length) {
      for (let i = 0; i < channel.length; i += 1) {
        // Float [-1, 1] to signed 16-bit, clamped so a hot sample cannot wrap.
        const sample = Math.max(-1, Math.min(1, channel[i]));
        this._buffer[this._filled] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
        this._filled += 1;
        if (this._filled === this._flushAt) this._flush();
      }
    }
    // Keep the processor alive across the silent gaps between turns.
    return true;
  }
}

registerProcessor("mic-capture", MicCaptureProcessor);
