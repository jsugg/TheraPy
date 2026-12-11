import {CAPTURE_RATE, PcmResampler} from "../capture-v61/mic-capture-pcm.js";
import {PCM_TRANSFER_SAMPLES} from "./pcm-transfer.js";

export {CAPTURE_RATE};

export const TURN_CHECK_SAMPLES = 6 * CAPTURE_RATE;

export function encodeMuLaw(pcm) {
  const samples = new Int16Array(pcm).subarray(-TURN_CHECK_SAMPLES);
  const encoded = new Uint8Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const sample = samples[i];
    const biased = Math.min(Math.abs(sample), 32635) + 132;
    const exponent = 24 - Math.clz32(biased);
    const mantissa = (biased >> (exponent + 3)) & 0x0F;
    encoded[i] = (sample < 0 ? 0x7F : 0xFF) ^ ((exponent << 4) | mantissa);
  }
  return encoded;
}

export async function pcmDigest(pcm) {
  const buffer = await crypto.subtle.digest("SHA-256", pcm);
  return Array.from(new Uint8Array(buffer), byte => byte.toString(16).padStart(2, "0")).join("");
}

export function normalizePcm(pcm, rate) {
  if (rate === CAPTURE_RATE) return pcm;
  const converter = new PcmResampler(rate, CAPTURE_RATE);
  const output = new Int16Array(Math.round(pcm.length * CAPTURE_RATE / rate));
  let written = 0;
  for (let offset = 0; offset < pcm.length; offset += PCM_TRANSFER_SAMPLES) {
    const chunk = converter.push(pcm.subarray(offset, offset + PCM_TRANSFER_SAMPLES));
    output.set(chunk, written);
    written += chunk.length;
  }
  output.set(converter.flush(), written);
  return output;
}

function select(exclusionsCheckedParts, first, end, rate) {
  if (!(first < end)) return null;
  const samples = new Int16Array(end - first);
  let coveredThrough = first;
  for (const part of exclusionsCheckedParts) {
    if (!(part.pcm instanceof Int16Array) || part.end - part.first !== part.pcm.length) return null;
    const begin = Math.max(first, part.first);
    const limit = Math.min(end, part.end);
    if (limit <= begin) continue;
    if (begin !== coveredThrough) return null;
    samples.set(part.pcm.subarray(begin - part.first, limit - part.first), begin - first);
    coveredThrough = limit;
  }
  return coveredThrough === end ? normalizePcm(samples, rate) : null;
}

export function combinedPreview(effect) {
  if (effect.type !== "overlap" || !effect.session || !effect.merge || effect.ids.length !== 2) return null;
  return select(effect.parts, effect.parts[0]?.first, effect.parts.at(-1)?.end, effect.rate);
}

export function overlapPlayback(effect) {
  if (effect.merge) {
    const combined = combinedPreview(effect);
    return combined?.length ? [combined] : [];
  }
  return (effect.audible ?? []).map(({first, end}) => select(effect.parts, first, end, effect.rate))
    .filter(pcm => pcm?.length);
}

export function waveBlob(pcm) {
  const buffer = new ArrayBuffer(44 + pcm.byteLength);
  const header = new DataView(buffer);
  for (const [offset, value] of [[0, "RIFF"], [8, "WAVE"], [12, "fmt "], [36, "data"]]) {
    for (let index = 0; index < value.length; index++) header.setUint8(offset + index, value.charCodeAt(index));
  }
  header.setUint32(4, 36 + pcm.byteLength, true);
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, CAPTURE_RATE, true);
  header.setUint32(28, CAPTURE_RATE * 2, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  header.setUint32(40, pcm.byteLength, true);
  for (let index = 0; index < pcm.length; index++) header.setInt16(44 + index * 2, pcm[index], true);
  return new Blob([buffer], {type: "audio/wav"});
}
