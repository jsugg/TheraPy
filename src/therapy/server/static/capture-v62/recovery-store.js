import {PcmResampler} from "../capture-v61/mic-capture-pcm.js";
import {CAPTURE_RATE, combinedPreview, normalizePcm, overlapPlayback, pcmDigest, waveBlob} from "./capture-pcm.js";
import {PCM_TRANSFER_SAMPLES} from "./pcm-transfer.js";

const RECORDS = "records";
const REVOCATIONS = "revocations";
const CHECKPOINTS = "checkpoints";
const CHECKPOINT_PCM = "checkpoint-pcm";
const PUBLICATIONS = "publications";
const DATABASE = "therapy-voice-capture-v62";
const STORES = [RECORDS, REVOCATIONS, CHECKPOINTS, CHECKPOINT_PCM, PUBLICATIONS];
const REVOCATION_LIFETIME_MS = 24 * 60 * 60 * 1000;
const PARTIAL_LIFETIME_MS = 60 * 60 * 1000;
const DRAFT_PCM_VERSION = 1;
const CHECKPOINT_PROOF_VERSION = 1;

function resultOf(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export function openRecoveryDatabase(name = DATABASE) {
  const request = indexedDB.open(name, 3);
  request.onupgradeneeded = event => {
    const database = request.result;
    if (event.oldVersion === 0) {
      const records = database.createObjectStore(RECORDS, {keyPath: "id"});
      records.createIndex("originals", "ids", {multiEntry: true});
      database.createObjectStore(REVOCATIONS, {keyPath: "id"});
    }
    if (event.oldVersion < 2) {
      database.createObjectStore(CHECKPOINTS, {keyPath: "id"});
      const pcm = database.createObjectStore(CHECKPOINT_PCM, {keyPath: ["id", "first"]});
      pcm.createIndex("turn", "id");
    }
    database.createObjectStore(PUBLICATIONS, {keyPath: "id"});
  };
  return resultOf(request);
}

async function transaction(database, mode, operation) {
  const tx = database.transaction(STORES, mode);
  const completion = new Promise((resolve, reject) => {
    tx.oncomplete = resolve;
    tx.onabort = () => reject(tx.error ?? new Error("capture storage aborted"));
  });
  const run = async () => {
    try {
      return await operation(...STORES.map(name => tx.objectStore(name)));
    } catch (error) {
      try { tx.abort(); } catch { /* The database already aborted it. */ }
      throw error;
    }
  };
  const [result] = await Promise.all([run(), completion]);
  return result;
}

function validCheckpoint(effect) {
  const raw = effect?.raw;
  return effect?.type === "checkpoint" && typeof effect.id === "string" && typeof effect.epoch === "string"
    && typeof effect.owner === "string" && Number.isSafeInteger(effect.revision) && effect.revision > 0
    && Number.isSafeInteger(effect.rate) && effect.rate >= 8000 && effect.rate <= 192000
    && Number.isSafeInteger(raw?.first) && raw.first >= 0 && Number.isSafeInteger(raw.end)
    && raw.pcm instanceof Int16Array && raw.end - raw.first === raw.pcm.length
    && raw.pcm.length <= effect.rate * 600;
}

function validPublication(intent) {
  return typeof intent?.id === "string" && typeof intent.owner === "string"
    && typeof intent.session === "string" && Boolean(intent.session)
    && Number.isSafeInteger(intent.ordinal) && intent.ordinal > 0
    && Number.isSafeInteger(intent.revision) && intent.revision >= 0
    && intent.rate === CAPTURE_RATE && intent.pcm instanceof Int16Array
    && (intent.pcm.length > 0 || intent.segmentCount > 0) && intent.pcm.length <= CAPTURE_RATE * 600;
}

function safeCheckpoint(stamp) {
  const {safe, first, end, granted, session, releaseUs, nativeReleaseUs, createdAt} = stamp;
  return stamp.checkpointProofVersion === CHECKPOINT_PROOF_VERSION
    && granted === true && Boolean(session) && releaseUs === null && nativeReleaseUs == null
    && Number.isFinite(createdAt) && safe && Number.isSafeInteger(safe.first) && Number.isSafeInteger(safe.end)
    && safe.first >= first && safe.end <= end && safe.first < safe.end;
}

// A checkpoint's samples in order, or null when any is missing.
function readCheckpointPcm(stamp, chunks) {
  const pcm = new Int16Array(stamp.end - stamp.first);
  let coveredThrough = stamp.first;
  for (const chunk of [...chunks].sort((x, y) => x.first - y.first)) {
    if (chunk.first !== coveredThrough || !(chunk.pcm instanceof Int16Array)) return null;
    pcm.set(chunk.pcm, coveredThrough - stamp.first);
    coveredThrough += chunk.pcm.length;
  }
  return coveredThrough === stamp.end ? pcm : null;
}

// What would be sent has a non-zero 16 kHz sample: an all-zero recording is neither kept nor sent.
function heard(pcm, rate) {
  return pcm.some(sample => sample !== 0) && normalizePcm(pcm, rate).some(sample => sample !== 0);
}

// A nonzero sample emitted before flush survives later PCM appended at the same start.
function heardThrough(pcm, rate, first) {
  if (rate === CAPTURE_RATE) {
    const sample = pcm.findIndex(value => value !== 0);
    return sample < 0 ? null : first + sample + 1;
  }
  const resampler = new PcmResampler(rate, CAPTURE_RATE);
  for (let offset = 0; offset < pcm.length; offset += PCM_TRANSFER_SAMPLES) {
    const end = Math.min(pcm.length, offset + PCM_TRANSFER_SAMPLES);
    if (resampler.push(pcm.subarray(offset, end)).some(sample => sample !== 0)) return first + end;
  }
  return resampler.flush().some(sample => sample !== 0) ? Infinity : null;
}

// The owner let go of it to send it: only a hold that never ended is not a message.
export function wasReleased(record) {
  return record.effect.type === "overlap" || ["unsent-incomplete", "unsent-complete"].includes(record.effect.disposition);
}

function deliveryPcm(effect) {
  // Where the missing samples fall is unknown, what was captured is sent as captured.
  if (effect.type === "draft") return effect.pcm?.length ? retryDraftPcm(effect) ?? normalizePcm(effect.pcm, effect.rate) : null;
  if (effect.type !== "overlap") return null;
  const parts = overlapPlayback(effect);
  const pcm = new Int16Array(parts.reduce((length, part) => length + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    pcm.set(part, offset);
    offset += part.length;
  }
  return pcm;
}

export function isStalePartial(record) {
  return record.effect.disposition === "unsent-partial" && Date.now() - record.createdAt > PARTIAL_LIFETIME_MS;
}

function retryDraftPcm({pcm, rate, missingPcm}) {
  if (!missingPcm?.length) return normalizePcm(pcm, rate);
  const parts = [];
  let first = 0, length = pcm.length;
  for (const gap of missingPcm) {
    const invalidGap = gap.undeliveredSamples === undefined ? gap.end <= gap.first
      : !Number.isSafeInteger(gap.undeliveredSamples) || gap.undeliveredSamples <= 0 || gap.end !== gap.first;
    if (!Number.isSafeInteger(gap.first) || !Number.isSafeInteger(gap.end)
      || gap.first < first || gap.end > pcm.length || invalidGap) return null;
    parts.push(pcm.subarray(first, gap.first));
    length -= gap.end - gap.first;
    first = gap.end;
  }
  parts.push(pcm.subarray(first));
  const delivered = new Int16Array(length);
  let offset = 0;
  for (const part of parts) {
    delivered.set(part, offset);
    offset += part.length;
  }
  return normalizePcm(delivered, rate);
}

function currentRetryEvidence(record) {
  const {effect} = record;
  if (effect.type === "checkpoint-draft") return record.checkpointProofVersion === CHECKPOINT_PROOF_VERSION;
  if (effect.type !== "draft") return true;
  return record.draftPcmVersion === DRAFT_PCM_VERSION
    && (!effect.raw || effect.checkpointProofVersion === CHECKPOINT_PROOF_VERSION);
}

export function canRetryDraft(record) {
  const {effect, session} = record;
  return effect.type === "draft" && currentRetryEvidence(record)
    && session && effect.granted && (effect.pcm?.length || effect.segmentCount > 0)
    && (effect.memoryOnly || effect.continuity === "unconfirmed"
      || effect.disposition === "unsent-partial" && !isStalePartial(record)
      || Boolean(effect.segmentFault));
}

function resendableDraft(record) {
  if (record.effect.memoryOnly === true || !canRetryDraft(record)) return false;
  if (record.effect.segmentCount > 0) return true;
  try { return retryDraftPcm(record.effect)?.some(sample => sample !== 0) === true; }
  catch { return false; }
}

const SEGMENT_KEY_PREFIX = "seg:";
const SEGPUB_KEY_PREFIX = "segpub:";

async function getPublicationRecord(id, audio, publications) {
  const direct = await resultOf(publications.get(id));
  if (direct) return direct;
  const wrapped = await resultOf(audio.get([SEGPUB_KEY_PREFIX + id, -1]));
  return wrapped?.publication ?? null;
}

function putPublicationRecord(candidate, audio, publications) {
  // Fence segmented publications from pre-v114 clients: v113 reads `publications`
  // blindly and would upload only the final fragment under the full turn id.
  // Storing segmented publications in `checkpoint-pcm` under `segpub:` keeps them
  // invisible to v113 while preserving full durability across v114 reloads.
  if (candidate.segmentCount > 0) {
    publications.delete(candidate.id);
    audio.put({id: SEGPUB_KEY_PREFIX + candidate.id, first: -1, publication: candidate});
  } else {
    publications.put(candidate);
  }
}

function deletePublicationRecord(id, audio, publications) {
  publications.delete(id);
  audio.delete([SEGPUB_KEY_PREFIX + id, -1]);
}

async function removeCheckpoint(id, checkpoints, audio) {
  const keys = await resultOf(audio.index("turn").getAllKeys(id));
  for (const key of keys) audio.delete(key);
  checkpoints.delete(id);
}

async function removeStagedSegments(id, audio) {
  const keys = await resultOf(audio.index("turn").getAllKeys(SEGMENT_KEY_PREFIX + id));
  for (const key of keys) audio.delete(key);
}

export class RecoveryStore {
  #database = null;
  #storageState = "opening";
  #closed = false;
  #entries = new Map();
  #committedCheckpoints = new Map();
  #revoked = new Set();
  #dirty = new Map();
  #flush = null;
  #listeners = new Set();
  #newId;
  #pinning = new Map();
  #attempted = new Set();
  #owners = new Map();
  #checkpointBytes = new Map();
  #publicationBytes = new Map();
  #leave;

  constructor({accountReady = null, open = openRecoveryDatabase, newId = () => crypto.randomUUID()} = {}) {
    this.#newId = newId;
    this.ready = this.#adopt(accountReady ? () => accountReady.then(accountId =>
      open(accountId ? globalThis.VoiceStorage?.name(DATABASE, accountId) ?? `${DATABASE}:${accountId}` : undefined)) : open);
  }

  // Only compact discard markers when no other page can still hold a stale writer.
  async #join(database) {
    const key = `capture-v62:${database.name}:pages`;
    await navigator.locks.request(key, {ifAvailable: true}, async lock => {
      if (!lock) return;
      await transaction(database, "readwrite", async (records, revocations, checkpoints, _, publications) => {
        const cutoff = Date.now() - REVOCATION_LIFETIME_MS;
        const entries = await resultOf(revocations.getAll());
        await Promise.all(entries.map(async ({id, revokedAt}) => {
          if (!Number.isFinite(revokedAt)) {
            revocations.put({id, revokedAt: Date.now()});
          } else if (revokedAt < cutoff) {
            const present = await Promise.all([records.index("originals"), checkpoints, publications]
              .map(store => resultOf(store.getKey(id))));
            if (present.every(item => item === undefined)) revocations.delete(id);
          }
        }));
      }).catch(() => {}); // A full disk must not block reading queued recordings.
    });
    const held = new Promise(resolve => { this.#leave = resolve; });
    await new Promise((resolve, reject) => {
      navigator.locks.request(key, {mode: "shared"}, () => { resolve(); return held; }).catch(reject);
    });
    if (this.#closed) this.#leave();
  }

  async #adopt(open) {
    let database;
    try {
      if (!globalThis.navigator?.locks?.request) throw new Error("capture ownership unavailable");
      database = await open();
      await this.#join(database);
      if (this.#closed) { database.close();return false; }
      this.#storageState = "lost";
      const [records, tombstones, publications, checkpoints, chunks] = await transaction(database, "readonly",
        (records, revocations, checkpoints, audio, publications) => Promise.all([
          resultOf(records.getAll()), resultOf(revocations.getAllKeys()), resultOf(publications.getAll()),
          resultOf(checkpoints.getAll()), resultOf(audio.getAll()),
        ]));
      if (this.#closed) { database.close();return false; }
      const segPubs = chunks
        .filter(chunk => typeof chunk.id === "string" && chunk.id.startsWith(SEGPUB_KEY_PREFIX) && chunk.publication)
        .map(chunk => chunk.publication);
      const allPublications = [...publications, ...segPubs];
      for (const chunk of chunks) {
        if (typeof chunk.id === "string" && chunk.id.startsWith(SEGPUB_KEY_PREFIX)) continue;
        this.#checkpointBytes.set(chunk.id,
          (this.#checkpointBytes.get(chunk.id) ?? 0) + (chunk.pcm?.byteLength ?? 0));
      }
      for (const intent of allPublications) this.#publicationBytes.set(intent.id, intent.pcm?.byteLength ?? 0);
      for (const intent of allPublications) if (intent.attempted) this.#attempted.add(intent.id);
      for (const id of tombstones) this.#revoked.add(id);
      for (let record of records) {
        if (record.ids.some(id => this.#revoked.has(id))) continue;
        if (record.effect.type === "checkpoint-draft" && !currentRetryEvidence(record)) {
          record = {...record, effect: {...record.effect, canSend: false}};
        }
        if (!this.#entries.has(record.id)) this.#entries.set(record.id, {record, durable: true});
      }
      for (const [id, entry] of this.#entries) {
        if (entry.record.ids.some(id => this.#revoked.has(id))) this.#entries.delete(id);
      }
      const replaced = new Set([
        ...records.flatMap(record => record.ids),
        ...allPublications.filter(intent => intent.attempted).map(intent => intent.id),
      ]);
      const pinned = new Set(allPublications.map(intent => intent.id));
      // A checkpoint an older page wrote while its hold was silent is discarded, not offered. One
      // whose samples are missing is not silence and stays as it was.
      const obsolete = [];
      // One whose safe slice is all zero while its raw samples have sound cannot be sent, and is
      // kept as an unsent card (lead ruling on R39 4).
      const silentSafe = new Set();
      for (const stamp of checkpoints) {
        const pcm = readCheckpointPcm(stamp, chunks.filter(chunk => chunk.id === stamp.id));
        if (pcm === null) continue;
        if (!(stamp.segmentCount > 0) && !heard(pcm, stamp.rate)) {
          if (!pinned.has(stamp.id)) obsolete.push(stamp);
        } else if (safeCheckpoint(stamp) && !(stamp.segmentCount > 0)
          && !heard(pcm.slice(stamp.safe.first - stamp.first, stamp.safe.end - stamp.first), stamp.rate)) {
          silentSafe.add(stamp.id);
        }
      }
      for (const stamp of checkpoints) {
        await this.#withLocks(database, [stamp.id], async () => {
          const {id, owner, session, persona, accountId, releaseUs, createdAt, revision, onset, captureMode} = stamp;
          if (replaced.has(id) || this.#revoked.has(id) || this.#entries.has(id)) return;
          // A released checkpoint and its staged recording share an id. Discarding the
          // checkpoint from the draft outbox would revoke the recording waiting to send.
          if (releaseUs !== null && pinned.has(id)) return;
          if (releaseUs === null && !pinned.has(id) && Date.now() - createdAt > PARTIAL_LIFETIME_MS) {
            obsolete.push(stamp);
            return;
          }
          this.#entries.set(id, {durable: true, pinned: pinned.has(id), record: {id, owner, session, persona, accountId, ids: [id],
            createdAt, ...(onset ? {onset} : {}), ...(captureMode ? {captureMode} : {}),
            checkpointRevision: revision, checkpointProofVersion: stamp.checkpointProofVersion,
            effect: {type: "checkpoint-draft", canSend: !pinned.has(id) && !silentSafe.has(id) && Boolean(safeCheckpoint(stamp)),
              ...(stamp.segmentCount > 0 ? {segmentCount: stamp.segmentCount} : {}),
              ...(stamp.latched === true ? {latched: true} : {}),
              disposition: releaseUs === null ? "unsent-partial" : "unsent-incomplete"}}});
        });
      }
      if (this.#closed) { database.close();return false; }
      this.#database = database;
      this.#storageState = "durable";
      database.onversionchange = database.onclose = () => this.#loseDatabase(database);
      for (const {id, revision, epoch} of obsolete) {
        if (!replaced.has(id) && !this.#revoked.has(id)) this.discard(id, {ifUnchanged: {id, revision, epoch}});
      }
      // An older page pinned an all-zero checkpoint for a retry; unless that send was attempted it
      // is discarded like the checkpoint itself (R39 3).
      for (const {record} of this.items()) {
        const {intent} = record;
        if (record.effect.type === "checkpoint-draft" && !(record.effect.segmentCount > 0 || intent?.segmentCount > 0)
          && intent?.pcm instanceof Int16Array
          && !this.#attempted.has(intent.turnId) && !heard(intent.pcm, intent.rate)) this.discard(record.id);
      }
      this.#notify();
      void this.flush();
      return true;
    } catch {
      this.#leave?.();
      database?.close();
      if (this.#storageState === "opening") this.#storageState = "never-opened";
      this.#notify();
      return false;
    }
  }

  #lockName(database, id) { return `capture-v62:${database.name}:turn:${id}`; }

  async #own(database, id) {
    if (this.#closed) return null;
    let state = this.#owners.get(id);
    if (!state) {
      let grant, release;
      const ready = new Promise(resolve => { grant = resolve; });
      const released = new Promise(resolve => { release = resolve; });
      state = {ready, release, writes: 0, committed: false};
      this.#owners.set(id, state);
      void Promise.resolve().then(() => navigator.locks.request(this.#lockName(database, id), {ifAvailable: true}, async lock => {
        if (!lock || this.#closed) { grant(false);return; }
        grant(true);
        await released;
      })).catch(() => grant(false));
      void ready.then(acquired => { if (!acquired && this.#owners.get(id) === state) this.#owners.delete(id); });
    }
    state.writes++;
    if (await state.ready) return state;
    state.writes--;
    return null;
  }

  #finishWrite(id, owner, committed) {
    if (!owner) return;
    owner.committed ||= committed;
    owner.writes--;
    if (!owner.committed && owner.writes === 0 && this.#owners.get(id) === owner) this.#releaseOwners([id]);
  }

  #releaseOwners(ids) {
    for (const id of ids) {
      const state = this.#owners.get(id);
      this.#owners.delete(id);
      state?.release();
    }
  }

  #withLocks(database, ids, operation, denied = null) {
    const pending = [...new Set(ids)].sort();
    const acquire = async index => {
      if (this.#closed) return denied;
      if (index === pending.length) return operation();
      const owner = this.#owners.get(pending[index]);
      if (owner && await owner.ready && this.#owners.get(pending[index]) === owner) return acquire(index + 1);
      return navigator.locks.request(this.#lockName(database, pending[index]), {mode: "shared", ifAvailable: true},
        lock => lock ? acquire(index + 1) : denied);
    };
    return acquire(0);
  }

  items() { return [...this.#entries.values()]; }

  get audioBytes() {
    let bytes = 0;
    for (const size of this.#checkpointBytes.values()) bytes += size;
    for (const size of this.#publicationBytes.values()) bytes += size;
    for (const {record: {effect, intent}} of this.#entries.values()) {
      bytes += (effect.pcm?.byteLength ?? 0) + (effect.raw?.pcm?.byteLength ?? 0) + (intent?.pcm?.byteLength ?? 0);
      for (const part of effect.parts ?? []) bytes += part.pcm?.byteLength ?? 0;
    }
    return bytes;
  }

  #forgetBytes(ids, {includeSegments = true} = {}) {
    for (const id of ids) {
      this.#checkpointBytes.delete(id);
      if (includeSegments) this.#checkpointBytes.delete(SEGMENT_KEY_PREFIX + id);
      this.#publicationBytes.delete(id);
    }
  }

  wasDiscarded(id) { return this.#revoked.has(id); }

  hasResendableRecovery(id) {
    if (!this.#database || this.#revoked.has(id) || this.#attempted.has(id)) return false;
    const entry = this.#entries.get(id);
    if (entry?.durable && entry.resendable && !entry.sending && !isStalePartial(entry.record)) return true;
    const proof = this.#committedCheckpoints.get(id);
    return proof !== undefined && Date.now() - proof.createdAt <= PARTIAL_LIFETIME_MS;
  }

  get storageState() { return this.#storageState; }

  #loseDatabase(database) {
    if (database !== this.#database) return;
    this.#database = null;
    this.#leave?.();
    this.#storageState = "lost";
    this.#releaseOwners([...this.#owners.keys()]);
    this.#committedCheckpoints.clear();
    database.close();
    this.#notify();
  }

  get discardPending() { return [...this.#dirty.values()].some(op => op.type === "discard"); }

  subscribe(listener) {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  #notify() { for (const listener of this.#listeners) listener(); }

  retain(effect) {
    const {id, owner, session, persona, accountId} = effect;
    const ids = [...(effect.ids ?? [id])];
    if (this.#closed || ids.some(id => this.#revoked.has(id))) return false;
    const existing = this.#entries.get(id);
    const prior = existing?.record.effect.type === "checkpoint-draft" ? null : existing;
    const createdAt = Number.isFinite(effect.createdAt) ? effect.createdAt : Date.now();
    const knownDraftPcm = effect.type === "draft" && (!effect.frameClock || Array.isArray(effect.missingPcm));
    const record = prior?.record ?? {id, ids, owner, session, persona, accountId, effect, createdAt,
      ...(knownDraftPcm ? {draftPcmVersion: DRAFT_PCM_VERSION} : {})};
    this.#entries.set(id, {record, durable: prior?.durable ?? false, resendable: prior?.resendable});
    if (effect.memoryOnly !== true) this.#dirty.set(id, {type: "retain", record});
    this.#notify();
    void this.flush();
    return true;
  }

  discard(id, {ifUnchanged = null} = {}) {
    if (this.#closed) return false;
    const entry = this.#entries.get(id) ?? this.items().find(({record}) => record.ids.includes(id));
    if (this.#attempted.has(entry?.record.intent?.turnId ?? id)) return false;
    // The outbox drops unfinished holds. A checkpoint taken before release can
    // still look unfinished after the complete recording has been staged.
    if (entry?.pinned) {
      this.#entries.delete(id);
      this.#notify();
      return true;
    }
    const ids = entry?.record.ids ?? [id];
    const key = entry?.record.id ?? id;
    for (const original of ids) {
      this.#revoked.add(original);
      this.#committedCheckpoints.delete(original);
    }
    this.#entries.delete(key);
    this.#dirty.set(key, {type: "discard", ids, ifUnchanged});
    this.#notify();
    void this.flush();
    return true;
  }

  hasCombined({recoveryId, turnId, digest}) {
    const record = this.#entries.get(recoveryId)?.record;
    return record?.intent?.turnId === turnId && record.intent.digest === digest;
  }

  markRecoveryEnd(turnId) {
    for (const entry of this.#entries.values()) {
      if (entry.record.intent?.turnId !== turnId || entry.record.effect.disposition !== "unsent-partial") continue;
      entry.sending = true;
      this.#notify();
      return;
    }
  }

  async checkpoint(effect) {
    const database = this.#database;
    if (!database || this.#closed || !validCheckpoint(effect) || this.#revoked.has(effect.id)) return false;
    const {id, raw, ...stamp} = effect;
    let ownership = null, committed = false;
    try {
      ownership = await this.#own(database, id);
      if (!ownership || this.#database !== database || this.#closed) return false;
      const saved = await transaction(database, "readwrite",
        async (records, revocations, checkpoints, audio, publications) => {
        const [revoked, terminal, previous, published] = await Promise.all([
          resultOf(revocations.getKey(id)), resultOf(records.index("originals").getKey(id)), resultOf(checkpoints.get(id)),
          getPublicationRecord(id, audio, publications),
        ]);
        if (revoked !== undefined || terminal !== undefined || published?.attempted || this.#revoked.has(id)) return false;
        let base = previous;
        if (base && (stamp.rolloverReset === true || (stamp.segmentCount > 0 && base.end !== raw.first))) {
          if (base.owner !== stamp.owner || base.epoch !== stamp.epoch || base.rate !== stamp.rate
            || base.session && base.session !== stamp.session || base.revision >= stamp.revision) return false;
          // Rollover moved the frontier forward: replace pre-rollover tail chunks while keeping `seg:` rows.
          await removeCheckpoint(id, checkpoints, audio);
          base = null;
        }
        if (base && (base.owner !== stamp.owner || base.epoch !== stamp.epoch || base.rate !== stamp.rate
          || base.session && base.session !== stamp.session || base.revision >= stamp.revision
          || base.end !== raw.first)) return false;
        // The first checkpoint of a hold that starts silent reaches its first sound (R39 4), so it
        // may be longer than one row.
        for (let offset = 0; offset < raw.pcm.length; offset += PCM_TRANSFER_SAMPLES) {
          audio.add({id, first: raw.first + offset, pcm: raw.pcm.slice(offset, offset + PCM_TRANSFER_SAMPLES)});
        }
        const next = {id, ...stamp, checkpointProofVersion: CHECKPOINT_PROOF_VERSION,
          first: base?.first ?? raw.first, end: raw.end,
          createdAt: base?.createdAt ?? (Number.isFinite(stamp.createdAt) ? stamp.createdAt : Date.now())};
        checkpoints.put(next);
        const proof = published ? null : await this.#checkpointProof(next, base, raw, audio);
        return {proof, bytes: (next.end - next.first) * 2};
      });
      committed = Boolean(saved);
      if (!saved || this.#revoked.has(id)) return false;
      if (this.#database === database) {
        this.#checkpointBytes.set(id, saved.bytes);
        if (saved.proof) this.#committedCheckpoints.set(id, saved.proof);
        else this.#committedCheckpoints.delete(id);
      }
      return true;
    } catch {
      return false;
    } finally {
      this.#finishWrite(id, ownership, committed);
    }
  }

  async #checkpointProof(stamp, previous, raw, audio) {
    if (!safeCheckpoint(stamp)) return null;
    const {id, first, end, rate, safe, createdAt, revision} = stamp;
    const known = this.#committedCheckpoints.get(id);
    const prior = known?.revision === previous?.revision ? known : null;
    if (prior?.first === safe.first && prior.rawThrough <= end && prior.safeThrough <= safe.end) {
      return {...prior, revision};
    }
    const pcm = previous ? readCheckpointPcm(stamp, await resultOf(audio.index("turn").getAll(id))) : raw.pcm;
    if (!pcm) return null;
    const rawThrough = heardThrough(pcm, rate, first);
    if (rawThrough === null) return null;
    const safeThrough = safe.first === first && safe.end === end ? rawThrough
      : heardThrough(pcm.subarray(safe.first - first, safe.end - first), rate, safe.first);
    return safeThrough === null ? null : {first: safe.first, rawThrough, safeThrough, createdAt, revision};
  }

  // `strict` rejects, rather than answering null, when storage cannot be read right now.
  async recoverCheckpoint(id, {strict = false} = {}) {
    if (strict && !this.#database && !this.#closed) throw new Error("capture storage unavailable");
    if (!this.#database || this.#closed || this.#revoked.has(id)) return null;
    try {
      const draft = await this.#withLocks(this.#database, [id], () => transaction(this.#database, "readonly", async (records, revocations, checkpoints, audio, publications) => {
        const [revoked, terminal, stamp, chunks, published] = await Promise.all([
          resultOf(revocations.getKey(id)), resultOf(records.index("originals").getKey(id)),
          resultOf(checkpoints.get(id)), resultOf(audio.index("turn").getAll(id)),
          getPublicationRecord(id, audio, publications),
        ]);
        if (revoked !== undefined || terminal !== undefined || published || !stamp || this.#revoked.has(id)) return null;
        const pcm = new Int16Array(stamp.end - stamp.first);
        let coveredThrough = stamp.first;
        for (const chunk of chunks) {
          if (chunk.first !== coveredThrough || !(chunk.pcm instanceof Int16Array)) return null;
          pcm.set(chunk.pcm, coveredThrough - stamp.first);
          coveredThrough += chunk.pcm.length;
        }
        if (coveredThrough !== stamp.end) return null;
        if (!(stamp.segmentCount > 0) && !heard(pcm, stamp.rate)) return {silent: true};
        const proved = safeCheckpoint(stamp) ? stamp.safe : null;
        // A silent safe slice is nothing to listen to or send; the sounded raw stays discard-only.
        const safe = proved && (stamp.segmentCount > 0 || heard(pcm.slice(proved.first - stamp.first, proved.end - stamp.first), stamp.rate))
          ? proved : null;
        return {type: "draft", id, owner: stamp.owner, session: stamp.session, rate: stamp.rate,
          createdAt: stamp.createdAt, persona: stamp.persona, accountId: stamp.accountId,
          ...(stamp.segmentCount > 0 ? {segmentCount: stamp.segmentCount} : {}),
          ...(stamp.latched === true ? {latched: true} : {}),
          ...(stamp.onset ? {onset: stamp.onset} : {}),
          ...(stamp.captureMode ? {captureMode: stamp.captureMode} : {}),
          disposition: stamp.releaseUs === null ? "unsent-partial" : "unsent-incomplete",
          possiblyAttempted: stamp.releaseUs !== null || !proved && stamp.granted === true && Boolean(stamp.session),
          granted: Boolean(safe), revision: stamp.revision, checkpointProofVersion: stamp.checkpointProofVersion,
          pcm: safe ? pcm.slice(safe.first - stamp.first, safe.end - stamp.first) : undefined,
          raw: {first: stamp.first, end: stamp.end, pcm}};
      }));
      if (!draft?.silent) return draft;
      this.discard(id);
      return null;
    } catch (error) {
      if (strict) throw error;
      return null;
    }
  }

  async stagePublication(intent) {
    const database = this.#database;
    if (!database || this.#closed || !validPublication(intent) || this.#revoked.has(intent.id)) return null;
    const {id, session, owner, ordinal, revision, recoveryId} = intent;
    let ownership = null, committed = false;
    try {
      ownership = await this.#own(database, id);
      if (!ownership || this.#database !== database || this.#closed) return null;
      const pcm = intent.pcm.slice();
      const digest = await pcmDigest(pcm);
      if (this.#database !== database || this.#closed) return null;
      const result = await transaction(database, "readwrite", async (records, revocations, _, audio, publications) => {
        const [revoked, current, terminal] = await Promise.all([
          resultOf(revocations.getKey(id)), getPublicationRecord(id, audio, publications), resultOf(records.index("originals").getKey(id)),
        ]);
        if (revoked !== undefined || terminal !== undefined || this.#revoked.has(id)) return null;
        if (recoveryId) {
          const recovery = await resultOf(records.get(recoveryId));
          if (recovery?.intent?.turnId !== id || recovery.intent.digest !== digest
            || recovery.owner !== owner || recovery.intent.session !== session
            || recovery.ids.some(original => this.#revoked.has(original))) return null;
        }
        if (current) {
          if (current.owner !== owner || current.session !== session || current.ordinal !== ordinal) return null;
          if (current.revision === revision) return current.digest === digest ? current : null;
          if (current.attempted || current.revision > revision) return null;
        }
        const candidate = {...intent, pcm, digest, attempted: false,
          createdAt: current?.createdAt ?? intent.createdAt, firstRenderWallMs: current?.firstRenderWallMs};
        putPublicationRecord(candidate, audio, publications);
        return candidate;
      });
      committed = Boolean(result);
      if (result) {
        this.#committedCheckpoints.delete(id);
        this.#publicationBytes.set(id, result.pcm.byteLength);
      }
      return this.#revoked.has(id) ? null : result;
    } catch {
      // A write error only fences the dispatcher if reads fail too.
      await this.publications();
      return null;
    } finally {
      this.#finishWrite(id, ownership, committed);
    }
  }

  async publications() {
    const database = this.#database;
    if (!database || this.#closed) return null;
    try {
      return await transaction(database, "readonly", async (_, revocations, _checkpoints, audio, publications) => {
        const [rows, chunks, revoked] = await Promise.all([
          resultOf(publications.getAll()), resultOf(audio.getAll()), resultOf(revocations.getAllKeys()),
        ]);
        const segRows = chunks
          .filter(chunk => typeof chunk.id === "string" && chunk.id.startsWith(SEGPUB_KEY_PREFIX) && chunk.publication)
          .map(chunk => chunk.publication);
        const excluded = new Set(revoked);
        return [...rows, ...segRows].filter(row => !excluded.has(row.id)).map(row => {
          const recovery = row.recoveryId && this.#entries.get(row.recoveryId)?.record;
          return recovery && !currentRetryEvidence(recovery) ? {...row, failed: true} : row;
        }).sort((a, b) => a.ordinal - b.ordinal);
      });
    } catch {
      this.#loseDatabase(database);
      return null;
    }
  }

  async canResumeReleased({id, owner, session, revision, digest, manualOnly}) {
    const database = this.#database;
    if (!database || this.#closed) return false;
    // The ledger stages a normal publication only after release and grant.
    // A short recording may finish before its first checkpoint.
    return this.#withLocks(database, [id], () => transaction(database, "readonly",
      async (_, revocations, _checkpoints, audio, publications) => {
        const [current, revoked] = await Promise.all([
          getPublicationRecord(id, audio, publications), resultOf(revocations.getKey(id)),
        ]);
        return revoked === undefined && !this.#revoked.has(id) && current?.owner === owner
          && current.session === session && current.revision === revision && current.digest === digest
          && !current.explicit && !current.recoveryId && current.manualOnly === manualOnly
          && (current.segmentCount > 0 || heard(current.pcm, current.rate));
      }), false);
  }

  async publicationWave(id) {
    const row = (await this.publications())?.find(row => row.id === id);
    return row?.pcm?.length ? waveBlob(normalizePcm(row.pcm, row.rate)) : null;
  }

  setPublicationFirstRender(id, session, wallMs) {
    if (!Number.isFinite(wallMs)) return Promise.resolve(false);
    return this.#updatePublication(id, session, current => ({...current, firstRenderWallMs: wallMs}));
  }

  failPublication(id, session, manualOnly) {
    return this.#updatePublication(id, session, current =>
      ({...current, failed: true, manualOnly: current.manualOnly || manualOnly}));
  }

  resumePublication(id, session) {
    return this.#updatePublication(id, session, current => ({...current, failed: false}));
  }

  async #updatePublication(id, session, update) {
    const database = this.#database;
    if (!database || this.#closed) return false;
    try {
      return await transaction(database, "readwrite", async (_, _revocations, _checkpoints, audio, publications) => {
        const current = await getPublicationRecord(id, audio, publications);
        if (!current || current.session !== session) return false;
        putPublicationRecord(update(current), audio, publications);
        return true;
      });
    } catch {
      return false;
    }
  }

  async discardPublication(id, session) {
    const database = this.#database;
    if (!database || this.#closed) return false;
    try {
      const deleted = await transaction(database, "readwrite", async (records, revocations, checkpoints, audio, publications) => {
        const current = await getPublicationRecord(id, audio, publications);
        if (!current || current.session !== session || !current.failed) return false;
        const recovery = current.recoveryId && await resultOf(records.get(current.recoveryId));
        const originals = recovery?.intent?.turnId === id ? recovery.ids : [];
        if (recovery?.intent?.turnId === id) {
          records.delete(recovery.id);
          for (const original of originals) revocations.put({id: original, revokedAt: Date.now()});
          await Promise.all(originals.map(original => removeCheckpoint(original, checkpoints, audio)));
        }
        deletePublicationRecord(id, audio, publications);
        revocations.put({id, revokedAt: Date.now()});
        await removeCheckpoint(id, checkpoints, audio);
        await removeStagedSegments(id, audio);
        return originals;
      });
      if (!deleted) return false;
      this.#forgetBytes([id, ...deleted]);
      this.#releaseOwners([id, ...deleted]);
      this.#attempted.delete(id);
      this.#revoked.add(id);
      for (const original of [id, ...deleted]) this.#committedCheckpoints.delete(original);
      for (const original of deleted) this.#revoked.add(original);
      for (const [key, {record}] of this.#entries) {
        if (key === id || record.intent?.turnId === id) this.#entries.delete(key);
      }
      this.#notify();
      return true;
    } catch {
      return false;
    }
  }

  async markPublicationAttempted(id, revision, digest) {
    if (!this.#database || this.#closed) return false;
    this.#attempted.add(id);
    this.#committedCheckpoints.delete(id);
    try {
      const saved = await transaction(this.#database, "readwrite", async (_, revocations, checkpoints, audio, publications) => {
        const [current, revoked] = await Promise.all([
          getPublicationRecord(id, audio, publications), resultOf(revocations.getKey(id)),
        ]);
        if (revoked !== undefined) return "revoked";
        if (!current || current.revision !== revision || current.digest !== digest) return false;
        putPublicationRecord({...current, attempted: true}, audio, publications);
        await removeCheckpoint(id, checkpoints, audio);
        return true;
      });
      if (saved) this.#checkpointBytes.delete(id);
      if (saved === "revoked") { this.#releaseOwners([id]);return false; }
      return saved;
    } catch {
      return false;
    }
  }

  async acceptPublication({id, session, digest}) {
    if (!this.#database || this.#closed) return false;
    try {
      const accepted = await transaction(this.#database, "readwrite",
        async (records, revocations, checkpoints, audio, publications) => {
        const [current, revoked] = await Promise.all([
          getPublicationRecord(id, audio, publications), resultOf(revocations.getKey(id)),
        ]);
        if (!current && revoked !== undefined) return "revoked";
        if (!current || current.session !== session || current.digest !== digest) return false;
        const recovery = current.recoveryId && await resultOf(records.get(current.recoveryId));
        if (recovery?.intent?.turnId === id) {
          records.delete(recovery.id);
          for (const original of recovery.ids) revocations.put({id: original, revokedAt: Date.now()});
          await Promise.all(recovery.ids.map(original => removeCheckpoint(original, checkpoints, audio)));
        }
        deletePublicationRecord(id, audio, publications);
        revocations.put({id, revokedAt: Date.now()});
        await removeCheckpoint(id, checkpoints, audio);
        await removeStagedSegments(id, audio);
        return recovery?.intent?.turnId === id ? recovery.ids : [];
      });
      if (accepted === "revoked") { this.#releaseOwners([id]);return false; }
      if (!accepted) return false;
      this.#forgetBytes([id, ...accepted]);
      this.#releaseOwners([id, ...accepted]);
      this.#attempted.delete(id);
      this.#revoked.add(id);
      for (const original of [id, ...accepted]) this.#committedCheckpoints.delete(original);
      for (const original of accepted) this.#revoked.add(original);
      const removedCheckpoint = this.#entries.get(id)?.record.effect.type === "checkpoint-draft"
        && this.#entries.delete(id);
      if (accepted.length) {
        for (const [key, {record}] of this.#entries) {
          if (record.intent?.turnId === id) this.#entries.delete(key);
        }
      }
      if (accepted.length || removedCheckpoint) this.#notify();
      return true;
    } catch {
      return false;
    }
  }

  prepareCombined(id) {
    return this.#prepareSelection(id, combinedPreview);
  }

  // A draft kept before its conversation had an id goes to `destination`, the
  // conversation its card named; once pinned, that stays its destination.
  prepareRetry(id, destination = null) {
    const entry = this.#entries.get(id);
    return this.#prepareSelection(id, effect =>
      entry && canRetryDraft({...entry.record, session: entry.record.session ?? destination})
        ? retryDraftPcm(effect) : null, true, destination);
  }

  // A released recording pinned for the outbox, under its own id when it has one, so a
  // copy the server may already hold is the same message. Null when it can never be sent;
  // rejects when it cannot be pinned yet (storage failed, its checkpoint moved on).
  prepareDelivery(id, destination = null) {
    const entry = this.#entries.get(id);
    if (!entry || !wasReleased(entry.record)) return Promise.resolve(null);
    return this.#prepareSelection(id, deliveryPcm, true, destination, true);
  }

  #prepareSelection(id, select, allowMemory = false, destination = null, delivery = false) {
    if (this.#pinning.has(id)) return this.#pinning.get(id);
    const result = this.#pinSelection(id, select, allowMemory, destination, delivery).finally(() => this.#pinning.delete(id));
    this.#pinning.set(id, result);
    return result;
  }

  async #pinSelection(id, select, allowMemory, destination, delivery) {
    const entry = this.#entries.get(id);
    const database = this.#database;
    const memoryOnly = allowMemory && !entry?.durable && !database
      && ["never-opened", "lost"].includes(this.#storageState);
    const later = () => {
      if (delivery) throw new Error("capture delivery cannot be pinned yet");
      return null;
    };
    if (!entry) return null;
    if (!memoryOnly && (!entry.durable || !database)) return later();
    const {record} = entry;
    try {
      const checkpoint = allowMemory && record.effect.type === "checkpoint-draft";
      if (allowMemory && isStalePartial(record)) return null;
      if (allowMemory && entry.sending) return later();
      if (checkpoint && !record.effect.canSend && !delivery) return null;
      if (checkpoint && record.intent) {
        if (heard(record.intent.pcm, record.intent.rate)) return await this.#withLocks(database, record.ids, () => record.intent);
        this.discard(id);
        return null;
      }
      const saved = checkpoint ? await this.recoverCheckpoint(id, {strict: delivery}) : null;
      const savedPcm = delivery ? saved?.pcm ?? saved?.raw?.pcm : saved?.pcm;
      if (checkpoint && !savedPcm) return null;
      if (checkpoint && saved.revision !== record.checkpointRevision) return later();
      const segmentCount = record.ids.length === 1
        ? (record.effect.segmentCount > 0 ? record.effect.segmentCount
          : saved?.segmentCount > 0 ? saved.segmentCount : undefined)
        : undefined;
      const rawPcm = saved ? normalizePcm(savedPcm, saved.rate) : select(record.effect);
      const pcm = rawPcm ?? (segmentCount ? new Int16Array(0) : null);
      if (!pcm || (!segmentCount && !pcm.length)) return null;
      // A backstop: an all-zero payload is never sent, unless prior staged segments already carry speech.
      if (!segmentCount && !pcm.some(sample => sample !== 0)) {
        if (checkpoint && !saved.raw.pcm.some(sample => sample !== 0)) this.discard(id);
        return null;
      }
      const ownId = (delivery || segmentCount > 0) && record.ids.length === 1 ? record.id : null;
      const onset = ownId ? record.onset ?? record.effect.onset ?? saved?.onset : undefined;
      const captureMode = record.ids.length === 1 ? record.captureMode ?? record.effect.captureMode ?? saved?.captureMode : undefined;
      const digest = await pcmDigest(pcm);
      if (this.#closed || record.ids.some(id => this.#revoked.has(id))) return null;
      if (memoryOnly) {
        if (this.#entries.get(id) !== entry) return later();
        if (record.intent) return delivery || record.intent.digest === digest ? record.intent : null;
        const turnId = ownId ?? this.#newId();
        if (!ownId && record.ids.includes(turnId)) return later();
        record.intent = {turnId, recoveryId: id, owner: record.owner, session: record.session ?? destination,
          persona: record.persona, accountId: record.accountId,
          rate: CAPTURE_RATE, pcm, digest, createdAt: Date.now(), explicit: true, memoryOnly: true,
          ...(segmentCount ? {segmentCount} : {}),
          ...(onset ? {onset} : {}), ...(captureMode ? {captureMode} : {})};
        return record.intent;
      }
      const result = await this.#withLocks(database, record.ids, () => transaction(database, "readwrite", async (records, revocations, checkpoints, audio, publications) => {
        const [stored, ...evidence] = await Promise.all([
          resultOf(records.get(id)), ...record.ids.map(id => resultOf(revocations.getKey(id))),
        ]);
        let current = stored;
        if (checkpoint && !current) {
          const [stamp, publication] = await Promise.all([
            resultOf(checkpoints.get(id)), getPublicationRecord(id, audio, publications),
          ]);
          if (!stamp || publication || stamp.owner !== record.owner
            || stamp.session !== record.session || !delivery && !safeCheckpoint(stamp) || isStalePartial(record)) return null;
          if (stamp.revision !== saved.revision) return later();
          current = record;
        }
        if (!current || evidence.some(key => key !== undefined)) return null;
        if (current.owner !== record.owner || current.session !== record.session) return later();
        if (current.intent) return delivery || current.intent.digest === digest ? current : null;
        const turnId = ownId ?? this.#newId();
        if (!ownId && current.ids.includes(turnId)) return later();
        const intent = {turnId, recoveryId: id, owner: current.owner, session: current.session ?? destination,
          persona: current.persona, accountId: current.accountId,
          rate: CAPTURE_RATE, pcm, digest, createdAt: Date.now(), explicit: true,
          ...(segmentCount ? {segmentCount} : {}),
          ...(onset ? {onset} : {}), ...(captureMode ? {captureMode} : {})};
        const pinned = {...current, intent};
        records.put(pinned);
        return pinned;
      }));
      if (!result || record.ids.some(id => this.#revoked.has(id))) return null;
      this.#entries.set(id, {record: result, durable: true});
      this.#notify();
      return result.intent;
    } catch (error) {
      if (delivery) throw error;
      return null;
    }
  }

  markMemoryPublicationAttempted(id) { this.#attempted.add(id); }

  settleMemoryPublication(id) {
    this.#attempted.delete(id);
    for (const [key, {record}] of this.#entries) {
      if (record.intent?.turnId !== id || !record.intent.memoryOnly) continue;
      this.#entries.delete(key);
      this.#dirty.delete(key);
      for (const original of record.ids) this.#revoked.add(original);
      this.#notify();
      return;
    }
  }

  async flush() {
    if (!this.#database || this.#closed) return false;
    if (this.#flush) return this.#flush;
    const running = this.#writePending();
    this.#flush = running;
    try { return await running; }
    finally { this.#flush = null; }
  }

  async #writePending() {
    while (this.#dirty.size && !this.#closed && this.#database) {
      const [key, op] = this.#dirty.entries().next().value;
      try {
        const ids = op.type === "discard" ? op.ids : op.record.ids;
        const saved = await this.#withLocks(this.#database, ids, () => transaction(this.#database, "readwrite", (records, revocations, checkpoints, audio, publications) => {
          if (op.type === "discard") {
            return this.#writeDiscard(records, revocations, checkpoints, audio, publications, op.ids, op.ifUnchanged);
          }
          return this.#writeRetained(records, revocations, checkpoints, audio, publications, op.record);
        }), "live");
        if (saved === "live") {
          if (this.#dirty.get(key) === op) this.#dirty.delete(key);
          if (op.type === "discard") for (const id of op.ids) this.#revoked.delete(id);
          this.#notify();
          continue;
        }
        if (saved !== false && saved !== "stale") this.#releaseOwners(op.type === "discard" ? saved : ids);
        if (op.type === "retain" && saved) {
          for (const id of saved.ids) this.#committedCheckpoints.delete(id);
        }
        if (this.#dirty.get(key) !== op) continue;
        if (saved === "stale") {
          this.#dirty.delete(key);
          for (const id of op.ids) this.#revoked.delete(id);
          this.#notify();
          continue;
        }
        if (op.type === "discard" && saved === false) return false;
        if (saved) this.#forgetBytes(op.type === "discard" ? saved : op.record.ids, {includeSegments: op.type === "discard"});
        this.#dirty.delete(key);
        if (op.type === "retain") {
          if (saved) this.#entries.set(key, {record: saved, durable: true, resendable: resendableDraft(saved)});
          else {
            for (const id of op.record.ids) this.#revoked.add(id);
            this.#entries.delete(key);
          }
        }
        this.#notify();
      } catch {
        return false;
      }
    }
    return this.#dirty.size === 0;
  }

  async #writeRetained(records, revocations, checkpoints, audio, publications, record) {
    const evidence = await Promise.all(record.ids.map(id => resultOf(revocations.getKey(id))));
    if (evidence.some(key => key !== undefined)) return null;
    const existing = await resultOf(records.get(record.id));
    if (existing) return existing;
    const intents = await Promise.all(record.ids.map(id => getPublicationRecord(id, audio, publications)));
    if (intents.some(intent => intent?.attempted)) throw new Error("capture disposition conflicts with attempted PCM");
    records.add(record);
    for (const id of record.ids) deletePublicationRecord(id, audio, publications);
    await Promise.all(record.ids.map(id => removeCheckpoint(id, checkpoints, audio)));
    return record;
  }

  async #writeDiscard(records, revocations, checkpoints, audio, publications, ids, ifUnchanged = null) {
    if (ifUnchanged) {
      // A newer checkpoint, completed draft or prepared upload supersedes the cleanup snapshot.
      const {id, revision, epoch} = ifUnchanged;
      const [stamp, record, intent] = await Promise.all([
        resultOf(checkpoints.get(id)), resultOf(records.index("originals").getKey(id)),
        getPublicationRecord(id, audio, publications),
      ]);
      if (!stamp || stamp.revision !== revision || stamp.epoch !== epoch
        || record !== undefined || intent !== null) return "stale";
    }
    const index = records.index("originals");
    const matches = await Promise.all(ids.map(id => resultOf(index.getAll(id))));
    const affected = new Set(ids);
    for (const record of matches.flat()) {
      for (const id of record.ids) affected.add(id);
      if (record.intent) affected.add(record.intent.turnId);
    }
    const staged = await Promise.all([...affected].map(id => getPublicationRecord(id, audio, publications)));
    if (staged.some(intent => intent?.attempted)) return false;
    for (const record of matches.flat()) {
      records.delete(record.id);
    }
    for (const id of affected) {
      this.#revoked.add(id);
      revocations.put({id, revokedAt: Date.now()});
      deletePublicationRecord(id, audio, publications);
    }
    await Promise.all([...affected].map(async id => {
      await removeCheckpoint(id, checkpoints, audio);
      await removeStagedSegments(id, audio);
    }));
    return [...affected];
  }

  async stageSegment(groupId, segmentIndex, pcm, sha256, {isFinalTail = false} = {}) {
    const database = this.#database;
    if (!database || this.#closed || typeof groupId !== "string" || !groupId
      || !Number.isSafeInteger(segmentIndex) || segmentIndex < 0 || this.#revoked.has(groupId)) return false;
    try {
      const storedBytes = await transaction(database, "readwrite", async (_records, revocations, _checkpoints, audio) => {
        if (await resultOf(revocations.getKey(groupId)) !== undefined) return -1;
        const copy = pcm instanceof Int16Array ? pcm.slice() : null;
        audio.put({
          id: SEGMENT_KEY_PREFIX + groupId,
          first: segmentIndex,
          pcm: copy,
          sha256,
          uploaded: false,
          ...(isFinalTail ? {isFinalTail: true} : {}),
        });
        const all = await resultOf(audio.index("turn").getAll(SEGMENT_KEY_PREFIX + groupId));
        return all.reduce((sum, row) => sum + (row.pcm?.byteLength ?? 0), 0);
      });
      if (storedBytes < 0) return false;
      if (this.#database === database) this.#checkpointBytes.set(SEGMENT_KEY_PREFIX + groupId, storedBytes);
      return true;
    } catch {
      return false;
    }
  }

  async markSegmentUploaded(groupId, segmentIndex, sha256) {
    const database = this.#database;
    if (!database || this.#closed || typeof groupId !== "string" || !groupId || this.#revoked.has(groupId)) return false;
    try {
      return await transaction(database, "readwrite", async (_records, revocations, _checkpoints, audio) => {
        if (await resultOf(revocations.getKey(groupId)) !== undefined) return false;
        const existing = await resultOf(audio.get([SEGMENT_KEY_PREFIX + groupId, segmentIndex]));
        audio.put({
          id: SEGMENT_KEY_PREFIX + groupId,
          first: segmentIndex,
          pcm: existing?.pcm ?? null,
          sha256,
          uploaded: true,
          ...(existing?.isFinalTail ? {isFinalTail: true} : {}),
        });
        return true;
      });
    } catch {
      return false;
    }
  }

  async readStagedSegments(groupId) {
    const database = this.#database;
    if (!database || this.#closed || typeof groupId !== "string" || !groupId) return null;
    try {
      const rows = await transaction(database, "readonly", async (_records, _revocations, _checkpoints, audio) =>
        resultOf(audio.index("turn").getAll(SEGMENT_KEY_PREFIX + groupId)),
      );
      return rows
        .map(row => ({
          segmentIndex: row.first,
          sha256: row.sha256,
          uploaded: row.uploaded === true,
          isFinalTail: row.isFinalTail === true,
          pcm: row.pcm instanceof Int16Array ? row.pcm : null,
        }))
        .sort((a, b) => a.segmentIndex - b.segmentIndex);
    } catch {
      return null;
    }
  }

  async clearStagedSegments(groupId) {
    const database = this.#database;
    if (!database || this.#closed || typeof groupId !== "string" || !groupId) return false;
    try {
      await transaction(database, "readwrite", async (_records, _revocations, _checkpoints, audio) => {
        await removeStagedSegments(groupId, audio);
      });
      this.#checkpointBytes.delete(SEGMENT_KEY_PREFIX + groupId);
      return true;
    } catch {
      return false;
    }
  }

  close() {
    this.#closed = true;
    this.#leave?.();
    this.#releaseOwners([...this.#owners.keys()]);
    this.#database?.close();
    this.#database = null;
    this.#committedCheckpoints.clear();
    this.#listeners.clear();
  }
}
