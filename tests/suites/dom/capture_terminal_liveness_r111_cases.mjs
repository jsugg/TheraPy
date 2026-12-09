import path from 'node:path';
import {pathToFileURL} from 'node:url';

const directory = path.resolve(process.argv[2] ?? 'src/therapy/server/static/capture-v62');
const {TurnLedger} = await import(pathToFileURL(path.join(directory, 'turn-ledger.js')));
const epoch = {source: 1, frameEpoch: 'C', sourceEpoch: 'S'};
const terminal = new Set(['sealed', 'draft', 'overlap', 'discarded', 'not-recorded', 'refused']);
const sample = frame => 1 + (17 * frame + 73) % 29957;

function run({end = 16384, successor = true, reply = true, zero = false, dropped = 0, late = true} = {}) {
  const ledger = new TurnLedger(), effects = [], errors = [], queue = [];
  let now = 0, order = 0;
  const plan = (at, label, fn) => queue.push({at, label, fn, order: ++order});
  function send(type, fields = {}) {
    for (const effect of ledger.accept({type, ...fields})) {
      effects.push({...effect, at: now});
      if (effect.type === 'publication') send('published', {id: effect.id, revision: effect.revision});
    }
  }
  function key(id, type, frame, {invalid = false, response = frame + 1} = {}) {
    const markId = id + type;
    const pending = {epoch: 'C', sourceEpoch: 'S', markId, frameLow: frame - 128,
      lowerKnown: true, mappingValid: false, mappingPending: true};
    plan(frame, type + ' ' + id, () => {
      send(type, {id, owner: 'o', session: 's', mode: 'hold', pressUs: frame * 62.5,
        deliveredUs: frame * 62.5, atUs: frame * 62.5, frameMapping: pending});
      if (type === 'arm') { send('promote', {id}); send('policy', {id, granted: true}); }
    });
    if (Number.isFinite(response)) plan(response, 'mapping ' + markId, () => send('frame-mapping', {
      markId, frameMapping: {...pending, mappingPending: false,
        ...(invalid ? {reason: 'frame-pair-inconsistent'} : {mappingValid: true, frameHigh: frame})},
    }));
  }
  send('attach', {...epoch, epoch: 'E', timeKind: 'render', tailUs: 100000, atUs: 0});
  key('A', 'arm', 2048);
  key('A', 'release', 4096, {invalid: true});
  key('B', 'arm', 4224, {invalid: true});
  key('B', 'release', 7168, {response: !reply ? Infinity : late ? end + 3 : 7169});
  if (successor) {
    key('C', 'arm', 9984, {response: end + 4});
    key('C', 'release', 12288, {response: end + 5});
  }
  for (let firstFrame = 0; firstFrame < end; firstFrame += 128) plan(firstFrame + 128, 'read', () => send('read', {
    ...epoch, rate: 16000, pcm: Int16Array.from({length: 128}, (_, i) => zero ? 0 : sample(firstFrame + i)),
    frameBlocks: [{firstFrame, rawFirstFrame: firstFrame, length: 128, present: true}],
  }));
  plan(end + 2, 'EOF', () => send('eof', {...epoch, processedThrough: end + dropped * 128, dropped}));
  for (const [index, id] of (successor ? ['A', 'B', 'C'] : ['A', 'B']).entries()) {
    plan(190000 + index, 'hard deadline ' + id, () => send('deadline', {id, atUs: now * 62.5}));
    plan(380000 + index, 'proposal deadline ' + id, () => {
      const proposal = effects.findLast(effect => effect.type === 'publication' && effect.id === id);
      if (proposal) send('proposal-deadline', {id, proposalRevision: proposal.revision, atUs: now * 62.5});
    });
  }
  while (queue.length) {
    queue.sort((a, b) => a.at - b.at || a.order - b.order);
    const event = queue.shift(); now = event.at;
    try { event.fn(); } catch (error) { errors.push({event: event.label, error: String(error)}); }
  }
  const rows = effects.filter(effect => terminal.has(effect.type));
  const cards = rows.filter(effect => effect.type === 'overlap').map(effect => ({
    ids: effect.ids, at: effect.at, parts: effect.parts.map(part => ({first: part.first, end: part.end,
      exact: part.pcm.length === part.end - part.first && part.pcm.every((value, i) => value === sample(part.first + i))})),
  }));
  const sealed = rows.filter(effect => effect.type === 'sealed').map(effect => {
    const publication = effects.find(p => p.type === 'publication' && p.id === effect.id && p.revision === effect.revision);
    return {id: effect.id, first: effect.first, end: effect.end,
      exact: publication?.pcm.length === effect.end - effect.first
        && publication.pcm.every((value, i) => value === sample(effect.first + i))};
  });
  return {errors, cards, sealed, outcomes: Object.fromEntries((successor ? ['A', 'B', 'C'] : ['A', 'B']).map(id => [id,
    rows.filter(effect => (effect.ids ?? [effect.id]).includes(id)).map(effect => ({type: effect.type, reason: effect.reason, at: effect.at})),
  ]))};
}

process.stdout.write(JSON.stringify({
  delayed: run(),
  delayedWithoutSuccessor: run({successor: false}),
  missingReply: run({reply: false}),
  completeZeros: run({end: 9728, successor: false, zero: true, late: false}),
  droppedSuffix: run({end: 5376, successor: false, zero: true, dropped: 8, late: false}),
  incompleteZeros: run({end: 5376, successor: false, zero: true, late: false}),
}));
