/* Match only recorded input evidence, never recorder outcomes. */
export function resolved_mapping(initial, updates, firstFrame = null, source = null) {
  if (!initial?.mappingPending) return initial;
  const update = updates.find(record => {
    const value = record.frameMapping ?? record;
    return !value.mappingPending && value.markId === initial.markId
      && (record.markId === undefined || record.markId === initial.markId)
      && value.epoch === initial.epoch && value.sourceEpoch === initial.sourceEpoch
      && (source === null || record.source === source);
  });
  if (!update) return initial;
  const value = update.frameMapping ?? update;
  if (update.frameMapping || "frameHigh" in value) return {...initial, ...value};
  const low = initial.lowerKnown === false ? firstFrame : initial.frameLow;
  if (!Number.isSafeInteger(low) || !Number.isSafeInteger(value.frame)) return initial;
  return {...initial, mappingPending: false, lowerKnown: true,
    mappingValid: low <= value.frame, frameLow: low, frameHigh: value.frame};
}
