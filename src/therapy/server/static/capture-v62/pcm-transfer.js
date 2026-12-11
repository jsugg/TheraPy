export const PCM_TRANSFER_SAMPLES = 32 * 1024;

// A capture result may have one owned span, unverified raw audio, or a set of
// shared extents. The map preserves the manifest while the port moves bytes.
export function mapEffectPcm(effect, visit) {
  const result = {...effect};
  if (effect.pcm) result.pcm = visit(effect.pcm);
  if (effect.raw) result.raw = {...effect.raw, pcm: visit(effect.raw.pcm)};
  if (effect.parts) result.parts = effect.parts.map(part => ({...part, pcm: visit(part.pcm)}));
  return result;
}
