/* capture-v62. Silero VAD v6 on onnxruntime-web's single-threaded WASM backend, loaded only
 * when hands-free asks for it.
 *
 * Framing and state follow faster_whisper's SileroVADModel, so a frame scores as it does on
 * the server: each 512-sample 16 kHz frame runs behind the previous frame's last 64 samples,
 * and the LSTM's h and c carry from one frame to the next. A stream starts from zeros.
 */
export const VAD_RATE = 16000;
export const VAD_FRAME = 512;
const VAD_CONTEXT = 64;
const VENDOR = new URL("../vendor/vad/", import.meta.url);

export async function loadSileroVad({model} = {}) {
  const ort = await import(new URL("ort.wasm.min.mjs", VENDOR).href);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  if (!model) {
    const response = await fetch(new URL("silero_vad_v6.onnx", VENDOR));
    if (!response.ok) throw new Error(`silero_vad_v6.onnx: ${response.status}`);
    model = new Uint8Array(await response.arrayBuffer());
  }
  const session = await ort.InferenceSession.create(model, {executionProviders: ["wasm"]});
  const zeros = () => new ort.Tensor("float32", new Float32Array(128), [1, 1, 128]);
  // One session serves every stream; its runs go one at a time.
  let queue = Promise.resolve();
  return {
    stream() {
      let context = new Float32Array(VAD_CONTEXT), h = zeros(), c = zeros();
      return {
        run(frame) {
          const input = new Float32Array(VAD_CONTEXT + VAD_FRAME);
          input.set(context);
          input.set(frame, VAD_CONTEXT);
          context = input.slice(-VAD_CONTEXT);
          const result = queue.then(async () => {
            const out = await session.run({input: new ort.Tensor("float32", input, [1, input.length]), h, c});
            h = out.hn;
            c = out.cn;
            return out.speech_probs.data[0];
          });
          queue = result.catch(() => {});
          return result;
        },
      };
    },
    idle: () => queue,
  };
}
