"""Exercise the v62 worker, journal and wire adapter together in Chromium."""

from __future__ import annotations

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SETUP = """
const url = '/capture-v62/capture-runtime.js';
if (!(await (await fetch(url)).text()).includes('export class CaptureRuntime')) return {missing:'runtime'};
const {CaptureRuntime} = await import(url);
const {RecoveryStore, openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
const store = new RecoveryStore(STORE_OPTIONS);
const phase = [], effects = [], sent = [];
let wake = () => {}, stream;
const wait = async predicate => {while (!predicate()) await new Promise(resolve=>{wake=resolve;});};
const runtime = new CaptureRuntime({store, legacy:Promise.resolve([]), route:()=>({owner:'owner',session:'S'}),
  onEffect: effect => {effects.push(effect);wake();}});
const channel = {readyState:'open',bufferedAmount:0,send(value){sent.push(JSON.parse(value));wake();}};
runtime.setPeer({lease:'one',owner:'owner',session:'S',channel});
const origin = performance.timeOrigin * 1000;
let ADMIT = () => true;
const graph = runtime.graph({admit:intent=>ADMIT(intent),requestFrame:fn=>phase.push(fn),
  acquireClock:()=>({promise:Promise.resolve({lowerUs:origin,upperUs:origin+20000}),release(){}}),
  createProcessor:()=>({readable:new ReadableStream({start(c){stream=c;}})})});
graph.attach({getAudioTracks:()=>[{readyState:'live',clone:()=>({stop(){stream.close();}})}]});
const arm = (id, at) => {
  graph.input({type:'arm',id,mode:'manual',pressUs:origin+at*1000,deliveredUs:origin+at*1000});
  graph.input({type:'promote',id,mode:'hold'});
};
const release = (id, at) => graph.input({type:'release',id,atUs:origin+at*1000});
const frame = at => {for (const fn of phase.splice(0)) fn(at);};
const read = (first,end) => stream.enqueue(new AudioData({format:'f32-planar',sampleRate:16000,
  numberOfFrames:end-first,numberOfChannels:1,timestamp:Math.round(first*62.5),
  data:Float32Array.from({length:end-first},(_,i)=>(-first-i-1)/32768)}));
await runtime.ready;
"""


def run_capture_runtime(
    page: Page, body: str, *, storage_setup: str = "const STORE_OPTIONS = {};"
) -> object:
    setup = _SETUP.replace(
        "const store = new RecoveryStore",
        storage_setup + "\nconst store = new RecoveryStore",
    )
    return page.evaluate(f"""async () => {{
      {setup}
      try {{
        return await Promise.race([(async () => {{ {body} }})(),
          new Promise((_,reject)=>setTimeout(()=>reject(Error('capture runtime timed out')),6000))]);
      }} finally {{runtime.close();store.close();}}
    }}""")


def test_unavailable_since_load_sends_in_page_order_with_exact_pcm(
    static_page: Page,
) -> None:
    assert run_capture_runtime(
        static_page,
        """
      arm('A',800);read(0,18000);release('A',1000);frame(1100);
      await wait(()=>sent.some(m=>m.turn_id==='A'&&m.phase==='end'));
      arm('B',1250);read(18000,26000);release('B',1450);frame(1510);
      await wait(()=>effects.some(e=>e.type==='publication'&&e.id==='B'));
      const beforeAck=sent.filter(m=>m.turn_id==='B').map(m=>m.phase);
      runtime.ack({type:'audio_turn_ack',status:'accepted',turn_id:'A',
        acceptance:'durable_audio',session_id:'S'}, 'one');
      await wait(()=>sent.some(m=>m.turn_id==='B'&&m.phase==='end'));
      const chunks=sent.filter(m=>m.phase==='chunk').map(m=>{
        const pcm=new Int16Array(Uint8Array.from(atob(m.pcm),c=>c.charCodeAt(0)).buffer);
        return [pcm[0],pcm.at(-1),pcm.length];
      });
      const expectedMemory=effects.filter(e=>e.type==='memory-only-publication').map(e=>e.id);
      return {beforeAck,wire:sent.map(m=>[m.turn_id,m.phase,m.seq]),chunks,expectedMemory};
    """,
        storage_setup="""const STORE_OPTIONS = {open: async () => {
        throw new DOMException('storage disabled','InvalidStateError');
    }};""",
    ) == {
        "beforeAck": ["begin"],
        "wire": [
            ["A", "begin", 0],
            ["A", "chunk", 1],
            ["A", "end", 2],
            ["B", "begin", 0],
            ["B", "chunk", 1],
            ["B", "end", 2],
        ],
        "chunks": [[-12481, -16320, 3840], [-19681, -23520, 3840]],
        "expectedMemory": ["A", "B"],
    }


def test_storage_loss_after_open_keeps_exact_cut_and_the_outbox_delivers_it(
    static_page: Page,
) -> None:
    assert run_capture_runtime(
        static_page,
        """
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      arm('kept',800);await wait(()=>sent.some(m=>m.phase==='begin'));
      database.dispatchEvent(new Event('versionchange'));
      read(0,18000);release('kept',1000);frame(1100);
      await wait(()=>effects.some(e=>e.type==='draft'&&e.id==='kept')
        || sent.some(m=>m.phase==='chunk'));
      if (sent.some(m=>m.phase==='chunk')) return {autoSentAfterStorageLoss:true};
      const {record,durable}=store.items()[0];
      const before={pcm:[record.effect.pcm[0],record.effect.pcm.at(-1),record.effect.pcm.length],
        durable,phases:sent.filter(m=>m.turn_id==='kept').map(m=>[m.phase,m.seq]),
        chunks:sent.filter(m=>m.phase==='chunk').length};
      runtime.ack({type:'audio_turn_ack',status:'rejected',reason:'empty',turn_id:'kept'},'one');
      const posted=[];
      store.subscribe(()=>wake());
      const outbox=new VoiceOutbox({store,route:()=>({session:'S'}),
        post:async intent=>{posted.push(intent);return 'accepted';}});
      try {
        await wait(()=>posted.length&&!store.items().length);
        const [intent]=posted;
        return {before,delivered:{id:intent.id,session:intent.session},
          exact:intent.pcm.length===record.effect.pcm.length
            && intent.pcm.every((sample,i)=>sample===record.effect.pcm[i])};
      } finally {outbox.close();}
    """,
        storage_setup="""let database;
      const STORE_OPTIONS = {open:async()=>database=await openRecoveryDatabase()};""",
    ) == {
        "before": {
            "pcm": [-12481, -16320, 3840],
            "durable": False,
            "phases": [["begin", 0], ["end", 1]],
            "chunks": 0,
        },
        "delivered": {"id": "kept", "session": "S"},
        "exact": True,
    }


def test_live_open_precedes_pcm_and_pcm_waits_for_durable_staging(
    static_page: Page,
) -> None:
    assert run_capture_runtime(
        static_page,
        """
      let resume;
      const actual = store.stagePublication.bind(store);
      store.stagePublication = intent => new Promise(resolve=>{resume=()=>{
        const staged=actual(intent);resolve(staged);return staged;
      };wake();});
      arm('first',800);
      await wait(()=>sent.length===1);
      const live = sent.map(m=>m.phase);
      read(0,18000);release('first',1000);frame(1100);
      await wait(()=>Boolean(resume));
      const beforeCommit = sent.map(m=>m.phase);
      resume();await wait(()=>sent.some(m=>m.phase==='end'));
      const phases = sent.map(m=>m.phase);
      const {pcm}=sent.find(m=>m.phase==='chunk');
      const values = new Int16Array(Uint8Array.from(atob(pcm),c=>c.charCodeAt(0)).buffer);
      const received = runtime.ack({type:'audio_turn_ack',turn_id:'first',session_id:'S',
        status:'accepted',acceptance:'durable_audio'},'one');
      await wait(()=>effects.some(e=>e.type==='publication-settled'));
      return {live,beforeCommit,phases,received,samples:[values[0],values.at(-1)],remaining:(await store.publications()).length};
    """,
    ) == {
        "live": ["begin"],
        "beforeCommit": ["begin"],
        "phases": ["begin", "chunk", "end"],
        "received": True,
        "samples": [-12481, -16320],
        "remaining": 0,
    }


def test_successor_during_staging_revokes_first_proposal_before_any_pcm(
    static_page: Page,
) -> None:
    """A press inside the first turn's end zone while its proposal is staging revokes that proposal
    before any of its PCM is sent: `first` is re-proposed whole up to the press and sent, and
    `second` opens at the press, the two contiguous, with no card."""
    assert run_capture_runtime(
        static_page,
        """
      const held = [];
      const actual = store.stagePublication.bind(store);
      store.stagePublication = intent => new Promise(resolve=>{held.push(()=>resolve(actual(intent)));wake();});
      const proposed = () => effects.filter(e=>e.type==='publication').map(e=>[e.id,e.first,e.end]);
      const settle = predicate => Promise.race([wait(predicate),new Promise(resolve=>setTimeout(resolve,1500))]);
      arm('first',800);read(0,19000);release('first',1000);frame(1040);
      await wait(()=>held.length>0);
      arm('second',1005);release('second',1100);frame(1130);
      await settle(()=>proposed().filter(([id])=>id==='first').length===2);
      const beforePcm = sent.map(m=>[m.turn_id,m.phase]);
      store.stagePublication = actual;held.splice(0).forEach(resume=>resume());
      await settle(()=>sent.some(m=>m.turn_id==='first'&&m.phase==='end'));
      runtime.ack({type:'audio_turn_ack',turn_id:'first',session_id:'S',
        status:'accepted',acceptance:'durable_audio'},'one');
      await settle(()=>sent.some(m=>m.turn_id==='second'&&m.phase==='end'));
      const chunks = sent.filter(m=>m.phase==='chunk').map(m=>{
        const pcm=new Int16Array(Uint8Array.from(atob(m.pcm),c=>c.charCodeAt(0)).buffer);
        return [m.turn_id,pcm[0],pcm.at(-1),pcm.length];
      });
      await store.flush();
      return {beforePcm,proposed:proposed(),wire:sent.map(m=>[m.turn_id,m.phase]),chunks,
        overlaps:effects.filter(e=>e.type==='overlap').length,cards:store.items().length};
    """,
    ) == {
        "beforePcm": [["first", "begin"]],
        "proposed": [
            ["first", 12480, 16320],
            ["first", 12480, 15760],
            ["second", 15760, 17920],
        ],
        "wire": [
            ["first", "begin"],
            ["first", "chunk"],
            ["first", "end"],
            ["second", "begin"],
            ["second", "chunk"],
            ["second", "end"],
        ],
        "chunks": [["first", -12481, -15760, 3280], ["second", -15761, -17920, 2160]],
        "overlaps": 0,
        "cards": 0,
    }


def test_send_as_one_uses_the_same_ordered_sender_and_settles_both_originals(
    static_page: Page,
) -> None:
    assert run_capture_runtime(
        static_page,
        """
      arm('first',800);read(0,19000);release('first',1000);frame(1040);
      await wait(()=>sent.some(m=>m.phase==='end'));
      store.retain({type:'overlap',id:'a',ids:['a','b'],owner:'owner',session:'S',rate:16000,merge:true,
        parts:[{first:0,end:2,candidates:['a'],pcm:Int16Array.of(-1,-2)},
          {first:2,end:3,candidates:['a','b'],pcm:Int16Array.of(-3)},
          {first:3,end:5,candidates:['b'],pcm:Int16Array.of(-4,-5)}]});
      await store.flush();
      const selection = await store.prepareCombined('a');
      const before = sent.filter(m=>m.phase==='chunk').map(m=>m.turn_id);
      const [queued, repeated] = await Promise.all([runtime.sendRecovery(selection),runtime.sendRecovery(selection)]);
      const blocked = sent.filter(m=>m.phase==='chunk').map(m=>m.turn_id);
      const accept = id => runtime.ack({type:'audio_turn_ack',turn_id:id,session_id:'S',
        status:'accepted',acceptance:'durable_audio'},'one');
      accept('first');
      await wait(()=>sent.some(m=>m.turn_id===selection.turnId&&m.phase==='end'));
      const merged = sent.filter(m=>m.turn_id===selection.turnId);
      const pcm = new Int16Array(Uint8Array.from(atob(merged.find(m=>m.phase==='chunk').pcm),
        c=>c.charCodeAt(0)).buffer);
      const accepted = accept(selection.turnId);
      await wait(()=>effects.some(e=>e.type==='publication-settled'&&e.id===selection.turnId));
      return {newId:selection.turnId!=='a'&&selection.turnId!=='b',before,queued,repeated,blocked,accepted,
        phases:merged.map(m=>m.phase),samples:Array.from(pcm),cards:store.items().length,
        remaining:(await store.publications()).length};
    """,
    ) == {
        "newId": True,
        "before": ["first"],
        "queued": True,
        "repeated": True,
        "blocked": ["first"],
        "accepted": True,
        "phases": ["begin", "chunk", "end"],
        "samples": [-1, -2, -3, -4, -5],
        "cards": 0,
        "remaining": 0,
    }


def test_retired_graph_releases_its_clock_only_after_the_worker_disposes_its_turn(
    static_page: Page,
) -> None:
    # A parked hold drafts the one draft span: on a zero-width clock, the allowance past the park
    # shows (lead ruling 13).
    assert run_capture_runtime(
        static_page,
        """
      let resumeClock, reader;
      let releases = 0;
      const retired = runtime.graph({admit:()=>true,
        acquireClock:()=>({promise:new Promise(resolve=>{resumeClock=resolve;}),release(){releases++;wake();}}),
        createProcessor:()=>({readable:new ReadableStream({start(c){reader=c;}})})});
      retired.attach({getAudioTracks:()=>[{readyState:'live',clone:()=>({stop(){reader.close();}})}]});
      retired.input({type:'arm',id:'retired',mode:'manual',pressUs:origin+700000,deliveredUs:origin+700000});
      retired.input({type:'promote',id:'retired',mode:'hold'});
      reader.enqueue(new AudioData({format:'f32-planar',sampleRate:16000,numberOfFrames:16000,
        numberOfChannels:1,timestamp:0,data:new Float32Array(16000).fill(-1/32768)}));
      retired.park(origin+900000);
      await wait(()=>effects.some(e=>e.type==='source-ended'));
      const before = releases;
      resumeClock({lowerUs:origin,upperUs:origin});
      await wait(()=>effects.some(e=>e.type==='draft'&&e.id==='retired'));
      await store.flush();
      return {before,after:releases,pcm:store.items()[0].record.effect.pcm.length,
        wire:sent.map(m=>m.phase)};
    """,
    ) == {"before": 0, "after": 1, "pcm": 3520, "wire": []}


@pytest.mark.parametrize("ending", ["cancel", "refused"])
def test_a_checkpointed_hold_that_is_cancelled_or_refused_leaves_nothing_after_reload(
    static_page: Page,
    ending: str,
) -> None:
    """Cancel and discard are durable across reload (owner, 2026-11-23).

    A hold whose audio already reached the recovery store as a checkpoint, then cancelled, or
    refused when its admission resolves, must leave no checkpoint and no recovery item for a
    store opened afterwards, as after a reload.
    """
    assert run_capture_runtime(
        static_page,
        f"""
      let refuse;
      ADMIT = () => new Promise(resolve => {{ refuse = () => resolve(false); }});
      arm('A', 100);read(0, 48000);
      const checkpoints = async () => {{
        const db = await openRecoveryDatabase();
        try {{
          return await new Promise((resolve, reject) => {{
            const request = db.transaction('checkpoints', 'readonly').objectStore('checkpoints').getAllKeys();
            request.onsuccess = () => resolve(request.result);request.onerror = () => reject(request.error);
          }});
        }} finally {{ db.close(); }}
      }};
      for (let i = 0; i < 40 && !(await checkpoints()).includes('A'); i++) await new Promise(r => setTimeout(r, 100));
      const before = await checkpoints();
      if ('{ending}' === 'cancel') graph.input({{type:'cancel', id:'A', atUs:origin + 3100000}});
      else refuse();
      await wait(() => effects.some(e => ['discarded', 'not-recorded'].includes(e.type) && e.id === 'A'));
      await store.flush();
      const reloaded = new RecoveryStore(STORE_OPTIONS);
      await reloaded.ready;
      const items = reloaded.items().flatMap(item => item.record.ids);
      reloaded.close();
      return {{before, after: await checkpoints(), items}};
    """,
    ) == {"before": ["A"], "after": [], "items": []}


def test_a_durable_receipt_on_a_late_named_peer_before_the_join_settles_the_recovered_turn(
    static_page: Page,
) -> None:
    """After a reload the peer is set before the channel names its conversation. The server's
    durable receipt for a recovered turn arrives before the runtime joins: the turn is settled
    at the join, not sent again."""
    assert run_capture_runtime(
        static_page,
        """
      arm('A',800);read(0,18000);release('A',1000);frame(1100);
      await wait(()=>sent.some(m=>m.turn_id==='A'&&m.phase==='end'));
      await store.flush();
      const store2 = new RecoveryStore(STORE_OPTIONS);
      let joinNow;
      const legacy = new Promise(resolve => { joinNow = resolve; });
      const sent2 = [];
      const runtime2 = new CaptureRuntime({store: store2, legacy,
        route: () => ({owner: 'owner', session: null}), onEffect: () => {}});
      try {
        runtime2.setPeer({lease: 'two', owner: 'owner', session: null,
          channel: {readyState: 'open', bufferedAmount: 0, send(value) { sent2.push(JSON.parse(value)); }}});
        runtime2.bind('owner', 'S');
        runtime2.ack({type: 'audio_turn_ack', status: 'accepted', turn_id: 'A',
          acceptance: 'durable_audio', session_id: 'S'}, 'two');
        joinNow([]);
        await runtime2.ready;
        await new Promise(resolve => setTimeout(resolve, 300));
        return {replayed: sent2.filter(m => m.turn_id === 'A').map(m => m.phase),
                left: (await store2.publications()).map(p => p.id)};
      } finally { runtime2.close(); store2.close(); }
    """,
    ) == {"replayed": [], "left": []}


@pytest.mark.parametrize("reason", ["unproved_capture", "no_sound"])
def test_a_hold_that_ends_not_recorded_leaves_no_checkpoint(
    static_page: Page, reason: str
) -> None:
    """R39 finding 1: a checkpointed hold that ends `unproved_capture` kept its checkpoint, so a
    reload offered it. The worker's checkpoint is real ledger output; the terminal effect reaches
    the runtime through the graph. Reds when the checkpoint survives either reason."""
    assert run_capture_runtime(
        static_page,
        f"""
      const {{TurnLedger}} = await import('/capture-v62/turn-ledger.js');
      const ledger = new TurnLedger();
      const all = [];
      const send = (type, props = {{}}) => all.push(...ledger.accept({{type, ...props}}));
      send('evidence', {{lowerUs: 0, upperUs: 0}});
      send('attach', {{source: 'mic', epoch: 'mic', atUs: 0, timeKind: 'native', tailUs: 100000}});
      send('arm', {{id: 'X', pressUs: 0, deliveredUs: 0, owner: 'owner', session: 'S', mode: 'hold'}});
      send('promote', {{id: 'X'}});send('policy', {{id: 'X', granted: true}});
      for (let i = 0; i < 20; i++) send('read', {{source: 'mic', timestampUs: i * 10000, pcm: new Int16Array(480).fill(900), rate: 48000}});
      send('checkpoint', {{id: 'X', atUs: 200000}});
      const written = await store.checkpoint(all.find(e => e.type === 'checkpoint'));
      const listeners = [];
      const worker = {{addEventListener(type, fn) {{ if (type === 'message') listeners.push(fn); }},
        removeEventListener() {{}}, postMessage() {{}}, terminate() {{}}}};
      const post = effect => listeners.forEach(fn => fn({{data: {{type: 'effect', effect}}}}));
      runtime.graph({{worker, admit: () => true, requestFrame: fn => phase.push(fn),
        acquireClock: () => ({{promise: new Promise(() => {{}}), release() {{}}}}), createProcessor: () => ({{}})}});
      post({{type: 'ready'}});
      post({{type: 'not-recorded', id: 'X', reason: '{reason}'}});
      await store.flush();
      const db = await openRecoveryDatabase();
      const keys = await new Promise((resolve, reject) => {{
        const request = db.transaction('checkpoints', 'readonly').objectStore('checkpoints').getAllKeys();
        request.onsuccess = () => resolve(request.result);request.onerror = () => reject(request.error);
      }});
      db.close();
      const reloaded = new RecoveryStore(STORE_OPTIONS);
      await reloaded.ready;
      const items = reloaded.items().flatMap(item => item.record.ids);
      reloaded.close();
      return {{written, keys, items}};
    """,
    ) == {"written": True, "keys": [], "items": []}


def test_an_abandoned_hold_whose_checkpoint_is_all_zero_keeps_nothing(
    static_page: Page,
) -> None:
    """R39 finding 3: when the worker goes away, the abandonment path retained a zero checkpoint
    as a draft. It ends as a hold with no checkpoint does. Reds when a draft is kept or the
    missing-result outcome is not reported."""
    assert run_capture_runtime(
        static_page,
        """
      await store.checkpoint({type:'checkpoint',id:'Z',epoch:'e',owner:'owner',session:'S',rate:16000,
        revision:1,pressUs:0,releaseUs:null,nativeReleaseUs:null,granted:true,createdAt:Date.now(),
        safe:{first:0,end:160},raw:{first:0,end:160,pcm:new Int16Array(160)}});
      arm('Z', 100);
      graph.close();
      const settled = () => effects.some(e => e.type === 'not-recorded' && e.id === 'Z') || store.items().length;
      for (let i = 0; i < 100 && !settled(); i++) await new Promise(resolve => setTimeout(resolve, 20));
      await store.flush();
      return {kept: store.items().map(({record}) => record.id),
        outcome: effects.filter(e => e.id === 'Z' && e.type === 'not-recorded').map(e => e.reason)};
    """,
    ) == {"kept": [], "outcome": ["missing_worker_result"]}


@pytest.mark.parametrize("checkpoint", ["released", "held", "absent"])
def test_a_released_turn_waiting_behind_an_unacknowledged_turn_survives_reload(
    static_page: Page, checkpoint: str
) -> None:
    assert static_page.evaluate("""async checkpoint => {
      const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
      const store = new RecoveryStore();
      await store.ready;
      const route = {owner:'owner', session:'S', rate:16000};
      const first = await store.stagePublication({...route, id:'A', ordinal:1,
        revision:1, pcm:Int16Array.of(-1,-2)});
      if (!await store.markPublicationAttempted('A', first.revision, first.digest)) return false;
      if (checkpoint !== 'absent' && !await store.checkpoint({...route, type:'checkpoint', id:'B',
        epoch:'mic', revision:1, pressUs:20, releaseUs:checkpoint === 'held' ? null : 300, granted:true,
        raw:{first:4, end:6, pcm:Int16Array.of(-5,-6)}})) return false;
      const saved = await store.stagePublication({...route, id:'B', ordinal:2,
        revision:2, pcm:Int16Array.of(-5,-6,-7,-8)});
      return saved?.attempted === false;
    }""", checkpoint) is True

    recover = """async settle => {
      const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
      const {CaptureRuntime} = await import('/capture-v62/capture-runtime.js');
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      const route = () => ({owner:'owner', session:'S'});
      const store = new RecoveryStore();
      const wire = [], restored = [], posts = [];
      const client = new CaptureRuntime({store, legacy:[], route, onEffect:e=>{
        if (e.type === 'publication-restored') restored.push(e.id);
      }});
      const outbox = new VoiceOutbox({store, route, settled:m=>posts.push(m.outcome),
        post:async m=>{posts.push(m.id);return 'retry';}});
      await client.ready;
      client.setPeer({lease:'two', ...route(), channel:{readyState:'open', bufferedAmount:0,
        send:text=>wire.push(JSON.parse(text))}});
      const ends = () => wire.filter(m=>m.phase==='end').map(m=>m.turn_id);
      const before = ends();
      if (settle) client.intake('S','A');
      const after = ends();
      const pcm = wire.filter(m=>m.turn_id==='B' && m.phase==='chunk')
        .flatMap(m=>Array.from(new Int16Array(Uint8Array.from(atob(m.pcm),c=>c.charCodeAt(0)).buffer)));
      await store.flush();
      const pending = (await store.publications()).filter(r=>r.id==='B').map(r=>r.id);
      const cards = store.items().map(item=>item.record.id);
      outbox.close();client.close();store.close();
      return {before,after,pcm,restored,pending,cards,posts};
    }"""
    assert static_page.evaluate(recover, False) == {
        "before": ["A"], "after": ["A"], "pcm": [], "restored": ["A"], "pending": ["B"], "cards": [], "posts": [],
    }
    static_page.reload()
    assert static_page.evaluate(recover, True) == {
        "before": ["A"], "after": ["A", "B"], "pcm": [-5, -6, -7, -8],
        "restored": ["A", "B"], "pending": ["B"], "cards": [], "posts": [],
    }


def test_a_released_recording_past_the_replay_window_stays_available_after_another_reload(static_page: Page) -> None:
    assert run_capture_runtime(
        static_page,
        """
      await store.checkpoint({type:'checkpoint', id:'B', epoch:'mic', owner:'owner', session:'S',
        rate:16000, revision:1, pressUs:20, releaseUs:300, granted:true,
        raw:{first:4, end:6, pcm:Int16Array.of(-5,-6)}});
      await store.stagePublication({id:'B', owner:'owner', session:'S', ordinal:2,
        createdAt:Date.now()-25*3600000, revision:2, rate:16000, pcm:Int16Array.of(-5,-6,-7,-8)});
      store.close();
      const reload = async () => {
        const next = new RecoveryStore(STORE_OPTIONS);
        const kept = [];
        const client = new CaptureRuntime({store:next, legacy:[], route:()=>({owner:'owner',session:'S'}),
          onEffect:e=>{if (e.type === 'publication-manual') kept.push(e.id);}});
        await client.ready;
        client.setPeer({lease:'two', owner:'owner', session:'S', channel});
        const [saved] = await next.publications();
        client.close();next.close();
        return [kept,saved.manualOnly,Array.from(saved.pcm)];
      };
      return [await reload(),await reload(),sent];
    """,
    ) == [[["B"], True, [-5, -6, -7, -8]], [["B"], True, [-5, -6, -7, -8]], []]


@pytest.mark.parametrize("settle", ["ack", "expire", "pass"])
def test_released_draft_waits_for_the_prior_live_upload(static_page: Page, settle: str) -> None:
    result = run_capture_runtime(
        static_page,
        f"const settle = '{settle}';" + """
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      const posted = [];
      let checked = false;
      const outbox = new VoiceOutbox({store,route:()=>({owner:'owner',session:'S'}),
        blocked: id => {
          const blocked = runtime.blocksRecovery(id);
          checked = blocked;
          wake();
          return blocked;
        },
        post: async intent => {
          posted.push([intent.id, intent.pcm.length, intent.pcm[0], intent.pcm.at(-1)]);
          wake();
          return 'accepted';
        }});
      try {
        arm('A',800);read(0,18000);release('A',1000);frame(1100);
        await wait(()=>sent.some(m=>m.turn_id==='A'&&m.phase==='end'));
        // The gap sends B through recovery while A still awaits its receipt.
        arm('B',1250);read(18000,21300);read(22300,26000);release('B',1450);frame(1510);
        await wait(()=>effects.some(e=>e.type==='draft'&&e.id==='B'));
        await store.flush();
        await wait(()=>checked || posted.length);
        const [first] = await store.publications();
        const captureTimeKept = first.createdAt === Math.floor((origin + 800000) / 1000);
        const early = [...posted];
        if (settle === 'ack') runtime.ack({type:'audio_turn_ack',status:'accepted',turn_id:'A',
          acceptance:'durable_audio',session_id:'S'}, 'one');
        if (settle === 'expire') runtime.expire('A');
        if (settle === 'pass') runtime.letOthersPass('A');
        outbox.pump();
        await wait(()=>posted.length);
        return {early,posted,captureTimeKept};
      } finally {outbox.close();}
    """,
    )
    assert result == {"early": [], "posted": [["B", 2840, -19681, -23520]], "captureTimeKept": True}
