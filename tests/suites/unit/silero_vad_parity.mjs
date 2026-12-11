// Speech probabilities of the browser's Silero runner, one frame per 512 samples, for each
// float32 clip named on the command line, as JSON on stdout.
import {readFileSync} from 'node:fs';
import {loadSileroVad, VAD_FRAME} from '../../../src/therapy/server/static/capture-v62/silero-vad.js';

const [model, ...clips] = process.argv.slice(2);
const runner = await loadSileroVad({model: readFileSync(model)});
const out = {probs: [], msPerFrame: 0};
let frames = 0, elapsed = 0;
for (const clip of clips) {
  const bytes = readFileSync(clip);
  const samples = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const stream = runner.stream();
  const probs = [];
  for (let at = 0; at + VAD_FRAME <= samples.length; at += VAD_FRAME) {
    const started = performance.now();
    probs.push(await stream.run(samples.slice(at, at + VAD_FRAME)));
    elapsed += performance.now() - started;
    frames++;
  }
  out.probs.push(probs);
}
out.msPerFrame = elapsed / frames;
process.stdout.write(JSON.stringify(out));
