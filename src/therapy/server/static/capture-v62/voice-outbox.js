import {wasReleased} from "./recovery-store.js";

const RETRY_FIRST_MS = 2_000;
const RETRY_MAX_MS = 60_000;
// How long a message kept before its conversation had a name waits for this page to name it.
const NAME_WAIT_MS = 25_000;
const OWNER_TOKEN = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/;

// Voice messages the page kept instead of sending: one the owner released goes to its own
// conversation by itself, retried until the server answers; anything else is let go. Those of
// one conversation go one at a time, in the order they were spoken.
// Nothing here asks the owner anything.
export class VoiceOutbox {
  #store;
  #route;
  #post;
  #settled;
  #newSession;
  #publications;
  #blocked;
  #accountId;
  #uploads = new AbortController();
  #busy = new Set();
  #done = new Set();
  // Refused for a reason of their own: retried, but nothing waits behind them.
  #refused = new Set();
  #waits = new Map();
  #unsubscribe;
  #closed = false;

  // `post(intent)` answers "accepted", "gone", "retry" when no server took it, or "refused"
  // when one would not have it now. `accountId()` returns null
  // for a local installation and undefined until the signed-in account is known.
  constructor({store, route, post, settled = () => {}, newSession = () => crypto.randomUUID().replaceAll("-", ""),
    publications = async () => [], blocked = () => false, accountId = () => null}) {
    this.#store = store;
    this.#route = route;
    this.#post = post;
    this.#settled = settled;
    this.#newSession = newSession;
    this.#publications = publications;
    this.#blocked = blocked;
    this.#accountId = accountId;
    this.#unsubscribe = store.subscribe(() => this.pump());
    this.pump();
  }

  hasPending() {
    return this.#busy.size > 0 || this.#waits.size > 0;
  }

  // Now, rather than at the next backoff: the connection may be back.
  retryNow() {
    for (const wait of this.#waits.values()) clearTimeout(wait.timer);
    for (const wait of this.#waits.values()) wait.timer = null;
    this.pump();
  }

  pump() {
    const accountId = this.#accountId();
    if (this.#closed || accountId === undefined) return;
    const {signal} = this.#uploads;
    const current = () => !signal.aborted && this.#accountId() === accountId;
    const belongs = recording => (recording.accountId ?? null) === accountId;
    void this.#publications().catch(() => []).then(publications => {
      if (!current()) return;
      const kept = (publications ?? []).filter(belongs).map(publication => ({
        key: `publication:${publication.id}`, message: publication, ready: true,
        send: () => this.#sendPublication(publication, current, signal),
      }));
      // Only once saved, or where nothing can be saved: the store pins only what it holds.
      const memory = ["never-opened", "lost"].includes(this.#store.storageState);
      for (const {record, durable, sending} of this.#store.items()) {
        // Keep interrupted latched/segmented drafts and continuity-faulted recordings
        // outside automatic delivery/discard so the owner explicitly reviews, sends, or discards them.
        if (record.effect?.segmentFault || (!wasReleased(record) && (record.effect?.latched === true || record.effect?.segmentCount > 0))) {
          continue;
        }
        if (belongs(record)) kept.push({
          key: `record:${record.id}`, message: record,
          ready: !sending && (durable || memory) && (!wasReleased(record) || !this.#blocked(record.id, record)),
          send: () => this.#sendRecord(record, current, signal),
        });
      }
      const waitedFor = new Set();
      for (const {key, message, ready, send} of kept.sort((a, b) => (a.message.createdAt ?? 0) - (b.message.createdAt ?? 0))) {
        const conversation = this.#conversation(message);
        if (this.#done.has(key) || waitedFor.has(conversation)) continue;
        if (ready) this.#start(key, send, message.createdAt + NAME_WAIT_MS);
        if (!this.#refused.has(key) && !(this.#waits.get(key)?.delayMs >= RETRY_MAX_MS)) {
          waitedFor.add(conversation);
        }
      }
    });
  }

  #conversation({intent, session, owner}) {
    if (intent?.session ?? session) return intent?.session ?? session;
    const route = this.#route();
    return (owner === route.owner && route.session) || `unnamed:${owner}`;
  }

  #start(key, send, namedBy) {
    if (this.#closed || this.#busy.has(key) || this.#done.has(key) || this.#waits.get(key)?.timer) return;
    this.#busy.add(key);
    void send().then(outcome => {
      this.#busy.delete(key);
      if (outcome === "refused") this.#refused.add(key);
      if (outcome === "retry" || outcome === "refused") this.#wait(key);
      else if (outcome === "unnamed") this.#wait(key, Math.max(0, namedBy - Date.now()));
      else {
        this.#waits.delete(key);
        if (outcome === "done") this.#done.add(key);
      }
      if (outcome !== "retry" && outcome !== "unnamed") this.pump();
    }, () => {
      this.#busy.delete(key);
      this.#wait(key);
    });
  }

  #wait(key, atMostMs = RETRY_MAX_MS) {
    if (this.#closed) return;
    const wait = this.#waits.get(key) ?? {delayMs: RETRY_FIRST_MS / 2, timer: null};
    wait.delayMs = Math.min(wait.delayMs * 2, RETRY_MAX_MS);
    wait.timer = setTimeout(() => {
      wait.timer = null;
      this.pump();
    }, Math.min(wait.delayMs, atMostMs));
    this.#waits.set(key, wait);
    if (wait.delayMs === RETRY_MAX_MS) this.pump();
  }

  // Where a kept recording goes: its own conversation; one kept before its conversation had a
  // name goes where this page names it, or, from an earlier page or once that wait is over,
  // into one named after its owner: a page gives each conversation a token of its own, so
  // everything said in it stays together whichever page sends it.
  #destination(record) {
    if (record.intent?.session) return record.intent.session;
    if (record.session) return record.session;
    const route = this.#route();
    if (record.owner === route.owner && route.session) return route.session;
    if (record.owner === route.owner && Date.now() - record.createdAt < NAME_WAIT_MS) return null;
    return OWNER_TOKEN.test(record.owner) ? record.owner.replaceAll("-", "") : this.#newSession();
  }

  async #sendRecord(record, current, signal) {
    const {id} = record;
    if (!wasReleased(record)) {
      this.#store.discard(id);
      return "done";
    }
    const destination = this.#destination(record);
    if (!destination) return "unnamed";
    let intent;
    try {
      intent = await this.#store.prepareDelivery(id, destination);
    } catch {
      return current() ? "retry" : "later";
    }
    if (!current()) return "later";
    if (!intent) {
      this.#store.discard(id);
      this.#settled({id, session: destination, outcome: "gone"});
      return "done";
    }
    const {turnId, session, pcm, persona, accountId, onset, captureMode, segmentCount} = intent;
    const outcome = await this.#post({
      id: turnId, session, pcm, persona, accountId, onset, captureMode, signal,
      ...(segmentCount > 0 ? {segmentCount} : {}),
    });
    if (!current()) return "later";
    if (outcome === "retry" || outcome === "refused") return outcome;
    this.#store.discard(id);
    this.#settled({id: intent.turnId, session: intent.session, outcome, captureMode: intent.captureMode});
    return "done";
  }

  async #sendPublication(publication, current, signal) {
    const outcome = await this.#post({...publication, signal});
    if (!current()) return "later";
    if (outcome === "retry" || outcome === "refused") return outcome;
    await publication.settle(outcome);
    this.#settled({id: publication.id, session: publication.session, outcome,
      captureMode: publication.captureMode});
    return "done";
  }

  pause() {
    this.#uploads.abort();
    this.#uploads = new AbortController();
    for (const wait of this.#waits.values()) clearTimeout(wait.timer);
    this.#waits.clear();
  }

  close() {
    this.#closed = true;
    this.#unsubscribe();
    this.pause();
  }
}
