"""Check the versioned recovery store against real IndexedDB transactions."""

from __future__ import annotations

from uuid import uuid4

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SETUP = """
const url = '/capture-v62/recovery-store.js';
if (!(await (await fetch(url)).text()).includes('export class RecoveryStore')) return {missing:'store'};
const {RecoveryStore, openRecoveryDatabase} = await import(url);
const effect = {
  type:'overlap', id:'a', ids:['a','b'], owner:'owner', session:'conversation', rate:16000,
  merge:true, parts:[{first:12,end:14,candidates:['a'],pcm:Int16Array.of(-1,-2)},
    {first:14,end:15,candidates:['a','b'],pcm:Int16Array.of(-3)},
    {first:15,end:17,candidates:['b'],pcm:Int16Array.of(-4,-5)}],
};
"""


def _run(page: Page, name: str, body: str) -> object:
    return page.evaluate(f"""async name => {{
      {_SETUP}
      return Promise.race([(async () => {{ {body} }})(),
        new Promise((_,reject)=>setTimeout(()=>reject(Error('recovery store timed out')),4000))]);
    }}""", name)


def test_b7_pending_store_is_memory_only_until_oncomplete_and_survives_reload(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      let resume;
      const store = new RecoveryStore({open:() => new Promise(resolve=>{resume=resolve;})});
      store.retain(effect);
      const ram = store.items()[0]?.durable;
      resume(await openRecoveryDatabase(name));
      await store.ready;await store.flush();
      const saved = store.items()[0]?.durable;
      store.close();
      return {ram,saved};
    """) == {"ram": False, "saved": True}
    static_page.reload()
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});
      await store.ready;
      const items = store.items().map(({record,durable})=>({ids:record.ids,
        samples:record.effect.parts.flatMap(p=>Array.from(p.pcm)), durable}));
      store.close();return items;
    """) == [{"ids": ["a", "b"], "samples": [-1, -2, -3, -4, -5], "durable": True}]


def test_discard_by_either_original_fences_late_adoption_and_stale_writers(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const open = () => openRecoveryDatabase(name);
      const first = new RecoveryStore({open});await first.ready;
      first.retain(effect);await first.flush();
      let resume;
      const second = new RecoveryStore({open:() => new Promise(resolve=>{resume=resolve;})});
      second.retain(effect);second.discard('b');
      const during = second.items().length;
      resume(await open());await second.ready;await second.flush();
      first.retain(effect);await first.flush();
      first.close();second.close();
      const reloaded = new RecoveryStore({open});await reloaded.ready;
      const after = reloaded.items().length;
      reloaded.close();return {during,after};
    """) == {"during": 0, "after": 0}


def test_unavailable_storage_keeps_overlap_visible_and_reports_uncommitted_discard(static_page: Page) -> None:
    assert _run(static_page, "unavailable", """
      const store = new RecoveryStore({open:() => Promise.reject(Error('unavailable'))});
      store.retain(effect);await store.ready;
      const visible = store.items().map(item=>item.durable);
      store.discard('a');
      const durable = await store.flush();
      const result = {visible, count:store.items().length, durable, discardPending:store.discardPending};
      store.close();return result;
    """) == {"visible": [False], "count": 0, "durable": False, "discardPending": True}


def test_combined_selection_pins_one_new_id_across_tabs_and_reload(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const open = ()=>openRecoveryDatabase(name);
      const first = new RecoveryStore({open, newId:()=> 'new-first'});await first.ready;
      first.retain(effect);await first.flush();
      const second = new RecoveryStore({open, newId:()=> 'new-second'});await second.ready;
      const a = await first.prepareCombined('a');
      const [b,c] = await Promise.all([second.prepareCombined('a'),first.prepareCombined('a')]);
      const result = {id:a.turnId,same:b.turnId===a.turnId&&c.turnId===a.turnId,
        samples:Array.from(b.pcm),digest:a.digest===b.digest};
      first.close();second.close();return result;
    """) == {"id": "new-first", "same": True, "samples": [-1, -2, -3, -4, -5], "digest": True}
    static_page.reload()
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name),newId:()=> 'must-not-be-used'});
      await store.ready;
      const intent = await store.prepareCombined('a');
      store.close();return {id:intent.turnId,session:intent.session,samples:Array.from(intent.pcm)};
    """) == {"id": "new-first", "session": "conversation", "samples": [-1, -2, -3, -4, -5]}


def test_a_released_draft_kept_across_a_reload_is_delivered_with_its_saved_audio(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});
      await store.ready;
      store.retain({type:'draft',id:'overrun',owner:'owner',session:'conversation',
        disposition:'unsent-incomplete',continuity:'unconfirmed',granted:true,
        rate:16000,pcm:Int16Array.of(-8,-9,-10)});
      const saved = await store.flush();
      store.close();
      return saved;
    """) is True
    static_page.reload()
    assert _run(static_page, name, """
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      const deliver = async (store, route) => {
        const posted = [];
        const outbox = new VoiceOutbox({store, route, newSession:()=> 'minted',
          post: async intent => {posted.push({id:intent.id,session:intent.session,samples:Array.from(intent.pcm)});return 'accepted';}});
        while (store.items().length) await new Promise(resolve => setTimeout(resolve, 10));
        await store.flush();outbox.close();
        return posted;
      };
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name),newId:()=> 'manual-message'});
      await store.ready;
      const posted = await deliver(store, ()=>({session:'conversation'}));
      store.close();
      const reopened = new RecoveryStore({open:()=>openRecoveryDatabase(name)});await reopened.ready;
      const left = reopened.items().length;reopened.close();
      return {posted,left};
    """) == {"posted": [{"id": "overrun", "session": "conversation", "samples": [-8, -9, -10]}], "left": 0}


def test_an_overlap_is_delivered_once_as_one_message(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      const deliver = async (store, route) => {
        const posted = [];
        const outbox = new VoiceOutbox({store, route, newSession:()=> 'minted',
          post: async intent => {posted.push({id:intent.id,session:intent.session,samples:Array.from(intent.pcm)});return 'accepted';}});
        while (store.items().length) await new Promise(resolve => setTimeout(resolve, 10));
        await store.flush();outbox.close();
        return posted;
      };
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name),newId:()=> 'new-message'});
      await store.ready;store.retain(effect);await store.flush();
      const posted = await deliver(store, ()=>({owner:'owner',session:'conversation'}));
      store.close();return posted;
    """) == [{"id": "new-message", "session": "conversation", "samples": [-1, -2, -3, -4, -5]}]


def test_an_overlap_with_a_possible_gap_is_delivered_without_the_gap(static_page: Page) -> None:
    assert _run(static_page, "unavailable", """
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      const deliver = async (store, route) => {
        const posted = [];
        const outbox = new VoiceOutbox({store, route, newSession:()=> 'minted',
          post: async intent => {posted.push({id:intent.id,session:intent.session,samples:Array.from(intent.pcm)});return 'accepted';}});
        while (store.items().length) await new Promise(resolve => setTimeout(resolve, 10));
        await store.flush();outbox.close();
        return posted;
      };
      const store = new RecoveryStore({open:()=>Promise.reject(Error('unavailable')),newId:()=> 'new-message'});
      store.retain({...effect,merge:false,audible:[{first:12,end:14},{first:15,end:17}]});
      await store.ready;
      const posted = await deliver(store, ()=>({owner:'owner',session:'conversation'}));
      store.close();return posted;
    """) == [{"id": "new-message", "session": "conversation", "samples": [-1, -2, -4, -5]}]


def test_rolling_checkpoint_restores_contiguous_unproved_audio_after_reload(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});
      const meta = {type:'checkpoint',id:'open-a',epoch:'epoch-1',owner:'owner',session:'conversation',
        rate:16000,pressUs:10000,releaseUs:null,granted:true};
      await store.ready;
      const first = {...meta,revision:1,raw:{first:100,end:102,pcm:Int16Array.of(-1,-2)}};
      const second = {...meta,revision:2,releaseUs:12000,raw:{first:102,end:105,pcm:Int16Array.of(-3,-4,-5)}};
      const results = [await store.checkpoint(first),await store.checkpoint(second),await store.checkpoint(first)];
      store.close();return results;
    """) == [True, True, False]
    static_page.reload()
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});await store.ready;
      const draft = await store.recoverCheckpoint('open-a');store.close();
      return {samples:Array.from(draft.raw.pcm), range:[draft.raw.first,draft.raw.end], session:draft.session,
        disposition:draft.disposition, possiblyAttempted:draft.possiblyAttempted, granted:draft.granted};
    """) == {"samples": [-1, -2, -3, -4, -5], "range": [100, 105], "session": "conversation",
        "disposition": "unsent-incomplete", "possiblyAttempted": True, "granted": False}


def test_a_reloaded_unreleased_checkpoint_is_let_go_without_a_send(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});
      await store.ready;
      const saved = await store.checkpoint({type:'checkpoint',id:'interrupted',epoch:'epoch',
        owner:'owner',session:'conversation',rate:16000,revision:1,pressUs:20,releaseUs:null,granted:true,
        raw:{first:0,end:2,pcm:Int16Array.of(-9,-8)}});
      store.close();return saved;
    """) is True
    static_page.reload()
    assert _run(static_page, name, """
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      const deliver = async (store, route) => {
        const posted = [];
        const outbox = new VoiceOutbox({store, route, newSession:()=> 'minted',
          post: async intent => {posted.push({id:intent.id,session:intent.session,samples:Array.from(intent.pcm)});return 'accepted';}});
        while (store.items().length) await new Promise(resolve => setTimeout(resolve, 10));
        await store.flush();outbox.close();
        return posted;
      };
      const open = ()=> openRecoveryDatabase(name);
      const store = new RecoveryStore({open});await store.ready;
      const kept = store.items().length;
      const posted = await deliver(store, ()=>({session:'conversation'}));
      await store.flush();store.close();
      const next = new RecoveryStore({open});await next.ready;
      const after = await next.recoverCheckpoint('interrupted');
      next.close();return {kept,posted,after};
    """) == {"kept": 1, "posted": [], "after": None}


def test_late_checkpoint_cannot_restore_discarded_or_terminal_audio(static_page: Page) -> None:
    assert _run(static_page, f"capture-{uuid4().hex}", """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});await store.ready;
      const checkpoint = id => ({type:'checkpoint',id,epoch:'epoch',owner:'owner',session:'conversation',
        rate:16000,revision:1,pressUs:100,releaseUs:null,granted:true,raw:{first:0,end:1,pcm:Int16Array.of(-1)}});
      const stored = await store.checkpoint(checkpoint('a'));
      store.retain(effect);await store.flush();
      const terminal = await store.recoverCheckpoint('a');
      const lateBeneathTerminal = await store.checkpoint(checkpoint('b'));
      const cancelled = await store.checkpoint(checkpoint('cancelled'));
      store.discard('cancelled');await store.flush();
      const lateCancel = await store.checkpoint({...checkpoint('cancelled'),revision:2});
      const gone = await store.recoverCheckpoint('cancelled');
      store.close();return {stored,terminal,lateBeneathTerminal,cancelled,lateCancel,gone};
    """) == {"stored": True, "terminal": None, "lateBeneathTerminal": False,
        "cancelled": True, "lateCancel": False, "gone": None}


def test_checkpoint_retry_uses_only_worker_proved_samples_and_respects_a_publication_pin(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});await store.ready;
      const checkpoint = {type:'checkpoint',id:'partial',epoch:'epoch',owner:'owner',session:'conversation',
        rate:16000,revision:1,pressUs:20,releaseUs:null,granted:true,
        raw:{first:90,end:94,pcm:Int16Array.of(-1,-2,-3,-4)},safe:{first:91,end:93}};
      const partial = await store.checkpoint(checkpoint);
      const competing = await store.checkpoint({...checkpoint,id:'competing'});
      const pin = await store.stagePublication({id:'competing',owner:'owner',session:'conversation',
        ordinal:1,rate:16000,revision:2,pcm:Int16Array.of(-5,-6)});
      store.close();return [partial,competing,Boolean(pin)];
    """) == [True, True, True]
    static_page.reload()
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name),newId:()=> 'asked'});await store.ready;
      const competing = store.items().find(({record})=>record.id==='competing');
      const pending = await store.prepareRetry('competing');
      const partial = await store.prepareRetry('partial');
      const repeated = await store.prepareRetry('partial');
      store.close();return {pending, competing:competing.record.effect.canSend, id:partial.turnId, session:partial.session,
        pcm:Array.from(partial.pcm),repeated:repeated.turnId};
    """) == {"pending": None, "competing": False, "id": "asked", "session": "conversation",
        "pcm": [-2, -3], "repeated": "asked"}


def test_publication_journal_pins_the_attempt_and_can_join_after_reload(static_page: Page) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});await store.ready;
      const intent = {id:'turn',owner:'owner',session:'conversation',ordinal:7,rate:16000,revision:3,
        pcm:Int16Array.of(-1,-2,-3)};
      const first = await store.stagePublication(intent);
      const stageOnly = (await store.publications())[0].attempted;
      const wrong = await store.markPublicationAttempted('turn',3,'wrong');
      const attempted = await store.markPublicationAttempted('turn',3,first.digest);
      const replacement = await store.stagePublication({...intent,revision:4,pcm:Int16Array.of(-4)});
      store.close();return {stageOnly,wrong,attempted,replacement};
    """) == {"stageOnly": False, "wrong": False, "attempted": True, "replacement": None}
    static_page.reload()
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});await store.ready;
      const [saved] = await store.publications();
      const foreign = await store.acceptPublication({id:saved.id,session:'other',digest:saved.digest});
      const accepted = await store.acceptPublication(saved);
      const stale = await store.stagePublication(saved);
      const result = {id:saved.id,ordinal:saved.ordinal,attempted:saved.attempted,pcm:Array.from(saved.pcm),
        foreign,accepted,stale,remaining:(await store.publications()).length};
      store.close();return result;
    """) == {"id": "turn", "ordinal": 7, "attempted": True, "pcm": [-1, -2, -3],
        "foreign": False, "accepted": True, "stale": None, "remaining": 0}


def test_candidate_from_before_replacement_revision_is_safe_only_for_exact_reconciliation(static_page: Page) -> None:
    assert _run(static_page, f"capture-{uuid4().hex}", """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});await store.ready;
      const first = await store.stagePublication({id:'turn',owner:'owner',session:'conversation',ordinal:1,
        revision:3,rate:16000,pcm:Int16Array.of(1)});
      const second = await store.stagePublication({...first,revision:4,pcm:Int16Array.of(2)});
      const stale = await store.markPublicationAttempted('turn',first.revision,first.digest);
      const result = {stale,proposed:second.attempted,pcm:Array.from(second.pcm),
        digestChanged:first.digest!==second.digest};
      store.close();return result;
    """) == {"stale": False, "proposed": False, "pcm": [2], "digestChanged": True}


def test_a_reload_between_chunks_of_a_hold_that_starts_silent_keeps_the_live_turn(static_page: Page) -> None:
    """R39 finding 4, rebuilt from army/R39-logs/store_replay.py with the ledger's own chunks: a
    48 kHz hold of 2 s of zeros, then speech. A second page hydrates after the first chunk is
    written; the live page then appends the next one. Reds when the hydration revokes the turn or
    the live append is rejected."""
    assert _run(static_page, f"capture-{uuid4().hex}", """
      const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
      const ledger = new TurnLedger();
      const open = () => openRecoveryDatabase(name);
      const live = new RecoveryStore({open});await live.ready;
      let t = 0;
      const send = (type, props = {}) => ledger.accept({type, ...props});
      const read = value => { send('read', {source:'mic', timestampUs:t, pcm:new Int16Array(480).fill(value), rate:48000}); t += 10000; };
      send('evidence', {lowerUs:0, upperUs:0});
      send('attach', {source:'mic', epoch:'mic', atUs:0, timeKind:'native', tailUs:100000});
      for (let i = 0; i < 20; i++) read(0);
      send('arm', {id:'A', pressUs:t, deliveredUs:t, owner:'owner', session:'conversation', mode:'hold'});
      send('promote', {id:'A'});send('policy', {id:'A', granted:true});
      const written = [];
      const tick = async () => {
        for (const e of send('checkpoint', {id:'A', atUs:t})) {
          if (e.type !== 'checkpoint') continue;
          const committed = await live.checkpoint(e);
          written.push(committed);
          send('checkpoint-ack', {id:'A', checkpointRevision:e.revision, committed});
        }
      };
      let hydrated = null;
      for (let i = 0; i < 200; i++) { read(0); await tick(); }
      for (let i = 0; i < 40; i++) {
        read(900);await tick();
        if (written.length === 1 && !hydrated) {
          hydrated = new RecoveryStore({open});await hydrated.ready;await hydrated.flush();
        }
      }
      const result = {offered: hydrated?.items().map(({record}) => record.effect.type) ?? null,
        revoked: hydrated?.wasDiscarded('A') ?? null, appended: written.length > 1 && written.every(Boolean)};
      hydrated?.close();live.close();
      return result;
    """) == {"offered": [], "revoked": False, "appended": True}


def test_a_sounded_checkpoint_with_a_silent_safe_slice_is_kept_unsendable(static_page: Page) -> None:
    """R39 finding 4, store replay case "safe slice silent, raw has sound": hydration offered it
    as sendable and the retry then discarded the whole raw recording. It stays an unsent card
    that cannot be sent, and nothing discards it. Reds when it is offered as sendable, when the
    retry returns a payload, or when the recording is gone after the retry or the next reload."""
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name)});await store.ready;
      const pcm = new Int16Array(160);pcm[0] = 1;
      const saved = await store.checkpoint({type:'checkpoint',id:'a',epoch:'e',owner:'owner',
        session:'conversation',rate:16000,revision:1,pressUs:0,releaseUs:null,nativeReleaseUs:null,
        granted:true,createdAt:Date.now(),safe:{first:1,end:160},raw:{first:0,end:160,pcm}});
      store.close();return saved;
    """) is True
    static_page.reload()
    assert _run(static_page, name, """
      const open = () => openRecoveryDatabase(name);
      const store = new RecoveryStore({open});await store.ready;
      const canSend = store.items().map(({record}) => record.effect.canSend);
      const retry = await store.prepareRetry('a');
      await store.flush();
      const revoked = store.wasDiscarded('a');
      store.close();
      const next = new RecoveryStore({open});await next.ready;
      const after = next.items().map(({record}) => record.effect.type);
      const raw = (await next.recoverCheckpoint('a'))?.raw.pcm[0];
      next.close();
      return {canSend, retry, revoked, after, raw};
    """) == {"canSend": [False], "retry": None, "revoked": False, "after": ["checkpoint-draft"], "raw": 1}


_LEGACY_PIN = """
  const zeros = new Int16Array(160);
  const open = () => openRecoveryDatabase(name);
  const writer = new RecoveryStore({open});await writer.ready;
  await writer.checkpoint({type:'checkpoint',id:'old',epoch:'e',owner:'owner',session:'conversation',
    rate:16000,revision:1,pressUs:0,releaseUs:null,nativeReleaseUs:null,granted:true,createdAt:Date.now(),
    safe:{first:0,end:160},raw:{first:0,end:160,pcm:zeros}});
  writer.close();
  // What the round-one store wrote when its retry pinned the checkpoint (bc7cc7a2, #pinSelection).
  const database = await open();
  await new Promise((resolve, reject) => {
    const tx = database.transaction(['records', 'publications'], 'readwrite');
    const intent = {turnId:'pinned',recoveryId:'old',owner:'owner',session:'conversation',rate:16000,
      pcm:zeros,digest:'d',createdAt:Date.now(),explicit:true};
    tx.objectStore('records').put({id:'old',owner:'owner',session:'conversation',ids:['old'],
      createdAt:Date.now(),checkpointRevision:1,
      effect:{type:'checkpoint-draft',canSend:true,disposition:'unsent-partial'},intent});
    if (STAGED !== null) tx.objectStore('publications').put({...intent,id:'pinned',ordinal:1,revision:0,attempted:STAGED});
    tx.oncomplete = resolve;tx.onerror = () => reject(tx.error);
  });
  database.close();
"""


@pytest.mark.parametrize("staged", [None, False], ids=["pinned", "staged-unattempted"])
def test_a_legacy_zero_checkpoint_pinned_by_a_retry_is_not_offered_or_sent(static_page: Page, staged: bool | None) -> None:
    """R39 finding 3, store replay "legacy pinned zero retry": the round-one store pinned 160 zeros
    by an explicit retry; the current store offered the card, returned those zeros on retry and
    staged them. Reds when the card is offered, the retry returns a payload, or an unattempted
    publication of it remains."""
    assert _run(static_page, f"capture-{uuid4().hex}", f"""
      const STAGED = {'null' if staged is None else 'false'};
      {_LEGACY_PIN}
      const store = new RecoveryStore({{open}});await store.ready;
      const offered = store.items().map(({{record}}) => record.id);
      const retry = await store.prepareRetry('old');
      await store.flush();
      const left = (await store.publications()).map(p => p.id);
      store.close();
      return {{offered, retry, left}};
    """) == {"offered": [], "retry": None, "left": []}


def test_an_attempted_legacy_zero_publication_is_left_to_reconciliation(static_page: Page) -> None:
    """R39 finding 3: attempted publications are not touched by the zero guard. Control for the
    node above: reds when the attempted row or its pinned record is removed. R46 (M5-pinned-send
    backstop): the attempted zero pin stays reconcilable and an explicit retry of it returns no
    payload; reds when the retry returns the 160 zeros."""
    assert _run(static_page, f"capture-{uuid4().hex}", f"""
      const STAGED = true;
      {_LEGACY_PIN}
      const store = new RecoveryStore({{open}});await store.ready;
      await store.flush();
      const retry = await store.prepareRetry('old');
      await store.flush();
      const left = (await store.publications()).map(p => [p.id, p.attempted]);
      const revoked = store.wasDiscarded('old');
      store.close();
      return {{left, revoked, retry: retry?.pcm.length ?? null}};
    """) == {"left": [["pinned", True]], "revoked": False, "retry": None}


def test_recovering_a_zero_checkpoint_returns_nothing_and_drops_it(static_page: Page) -> None:
    """R39 finding 3, store replay "abandoned zero checkpoint read without hydration":
    `recoverCheckpoint` returned the 160 zeros as a draft. Reds when it returns a draft or the
    checkpoint is still there for the next page."""
    assert _run(static_page, f"capture-{uuid4().hex}", """
      const open = () => openRecoveryDatabase(name);
      const store = new RecoveryStore({open});await store.ready;
      await store.checkpoint({type:'checkpoint',id:'z',epoch:'e',owner:'owner',session:'conversation',
        rate:16000,revision:1,pressUs:0,releaseUs:null,nativeReleaseUs:null,granted:true,createdAt:Date.now(),
        safe:{first:0,end:160},raw:{first:0,end:160,pcm:new Int16Array(160)}});
      const draft = await store.recoverCheckpoint('z');
      await store.flush();store.close();
      const next = new RecoveryStore({open});await next.ready;
      const after = await next.recoverCheckpoint('z');
      next.close();
      return {draft, after};
    """) == {"draft": None, "after": None}


def test_hydration_does_not_delete_speech_appended_after_its_snapshot(static_page: Page) -> None:
    """R46 finding 8 (army/R46-logs/test_store_probe.py): a second store hydrates over a zero
    checkpoint; right after its read, the live store appends sound to it. Reds when hydration's
    discard still lands: the checkpoint revoked and the appended speech gone."""
    assert _run(static_page, f"capture-{uuid4().hex}", """
      const open = () => openRecoveryDatabase(name);
      const active = new RecoveryStore({open}); await active.ready;
      const checkpoint = (revision, first, value) => ({
        type:'checkpoint',id:'a',epoch:'e',owner:'owner',session:'conversation',rate:16000,
        revision,pressUs:0,releaseUs:null,nativeReleaseUs:null,granted:true,createdAt:Date.now(),
        safe:{first:0,end:first+160},raw:{first,end:first+160,pcm:new Int16Array(160).fill(value)}
      });
      if (!await active.checkpoint(checkpoint(1,0,0))) throw Error('seed failed');
      let append;
      const getAll = IDBObjectStore.prototype.getAll;
      IDBObjectStore.prototype.getAll = function (...args) {
        const request = getAll.apply(this,args);
        if (this.name === 'checkpoint-pcm' && !append) {
          request.addEventListener('success', () => { append = active.checkpoint(checkpoint(2,160,777)); },
            {once:true});
        }
        return request;
      };
      const fresh = new RecoveryStore({open}); await fresh.ready;
      IDBObjectStore.prototype.getAll = getAll;
      const appended = await append;
      await fresh.flush();
      active.close();
      const next = new RecoveryStore({open}); await next.ready;
      const result = {appended, revoked:next.wasDiscarded('a'),
        next:(await next.recoverCheckpoint('a'))?.raw.pcm[160] ?? null};
      active.close();fresh.close();next.close();
      return result;
    """) == {"appended": True, "revoked": False, "next": 777}


def test_an_abandoned_checkpoint_whose_safe_slice_is_silent_is_discard_only(static_page: Page) -> None:
    """R46 finding 9: abandoning a checkpoint whose raw samples have sound but whose safe slice is
    all zero kept a draft that offered the silent slice to listen to and to retry. Reds when the
    kept draft can be listened to or retried, or when its sounded raw recording is not kept."""
    assert _run(static_page, f"capture-{uuid4().hex}", """
      const {canRetryDraft} = await import('/capture-v62/recovery-store.js');
      const open = () => openRecoveryDatabase(name);
      const store = new RecoveryStore({open}); await store.ready;
      const pcm = new Int16Array(160); pcm[0] = 1;
      if (!await store.checkpoint({
        type:'checkpoint',id:'a',epoch:'e',owner:'owner',session:'conversation',rate:16000,
        revision:1,pressUs:0,releaseUs:null,nativeReleaseUs:null,granted:true,createdAt:Date.now(),
        safe:{first:1,end:160},raw:{first:0,end:160,pcm}
      })) throw Error('seed failed');
      const draft = await store.recoverCheckpoint('a');
      if (draft) store.retain(draft);
      await store.flush();
      const [{record}] = store.items();
      const result = {type:record.effect.type, listen:Boolean(record.effect.pcm?.length),
        retry:Boolean(canRetryDraft(record)), raw:record.effect.raw.pcm[0]};
      store.close();return result;
    """) == {"type": "draft", "listen": False, "retry": False, "raw": 1}


def test_a_released_draft_from_an_older_page_version_is_delivered_too(static_page: Page) -> None:
    result = _run(static_page, f"capture-{uuid4().hex}", """
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      const deliver = async (store, route) => {
        const posted = [];
        const outbox = new VoiceOutbox({store, route, newSession:()=> 'minted',
          post: async intent => {posted.push({id:intent.id,session:intent.session,samples:Array.from(intent.pcm)});return 'accepted';}});
        while (store.items().length) await new Promise(resolve => setTimeout(resolve, 10));
        await store.flush();outbox.close();
        return posted;
      };
      const open = () => openRecoveryDatabase(name);
      const database = await open();
      await new Promise((resolve, reject) => {
        const tx = database.transaction('records', 'readwrite');
        const draft = id => ({type:'draft',id,owner:'owner',session:'conversation',rate:16000,
          continuity:'unconfirmed',disposition:'unsent-incomplete',granted:true,pcm:Int16Array.of(-8,0,-10)});
        for (const id of ['old', 'current']) {
          const record = {id, ids:[id], owner:'owner', session:'conversation', createdAt:Date.now(), effect:draft(id)};
          if (id === 'current') record.draftPcmVersion = 1;
          tx.objectStore('records').put(record);
        }
        tx.oncomplete = resolve;
        tx.onabort = () => reject(tx.error);
      });
      database.close();
      const store = new RecoveryStore({open});
      await store.ready;
      const posted = await deliver(store, ()=>({session:'conversation',owner:'owner'}));
      store.close();
      return posted.sort((a, b) => a.id.localeCompare(b.id));
    """)
    assert result == [
        {"id": "current", "session": "conversation", "samples": [-8, 0, -10]},
        {"id": "old", "session": "conversation", "samples": [-8, 0, -10]},
    ]


@pytest.mark.parametrize("has_raw_capture", [False, True])
def test_native_draft_summary_is_optional_when_loading_and_sending(
    static_page: Page, has_raw_capture: bool
) -> None:
    result = _run(static_page, f"capture-{uuid4().hex}", """
      const database = await openRecoveryDatabase(name);
      const draft = {type:'draft',id:'saved',owner:'owner',session:'conversation',rate:16000,
        continuity:'unconfirmed',disposition:'unsent-incomplete',granted:true,
        pcm:Int16Array.of(-7,0,-9)};
      if (HAS_RAW_CAPTURE) draft.rawCapture = {rate:48000,firstTimestampUs:0,lastTimestampUs:10000,
        discardedFrames:1,timestampRealm:'page',realmTransitions:0};
      await new Promise((resolve,reject) => {
        const tx = database.transaction('records','readwrite');
        tx.objectStore('records').put({id:'saved',ids:['saved'],owner:'owner',session:'conversation',
          createdAt:Date.now(),draftPcmVersion:1,effect:draft});
        tx.oncomplete = resolve; tx.onabort = () => reject(tx.error);
      });
      database.close();
      const store = new RecoveryStore({open:()=>openRecoveryDatabase(name),newId:()=> 'resent'});
      await store.ready;
      const loaded = store.items()[0];
      const intent = await store.prepareRetry('saved');
      const result = {durable:loaded.durable,pcm:Array.from(loaded.record.effect.pcm),
        hasRaw:Object.hasOwn(loaded.record.effect,'rawCapture'),sent:Array.from(intent.pcm),
        session:intent.session,explicit:intent.explicit};
      store.close();
      return result;
    """.replace("HAS_RAW_CAPTURE", "true" if has_raw_capture else "false"))
    assert result == {"durable": True, "pcm": [-7, 0, -9], "hasRaw": has_raw_capture,
                      "sent": [-7, 0, -9], "session": "conversation", "explicit": True}


def test_a_released_draft_survives_a_storage_failure_while_it_is_pinned_and_is_sent_on_retry(
    static_page: Page,
) -> None:
    name = f"capture-{uuid4().hex}"
    assert _run(static_page, name, """
      const {VoiceOutbox} = await import('/capture-v62/voice-outbox.js');
      const open = ()=>openRecoveryDatabase(name);
      const store = new RecoveryStore({open});await store.ready;
      store.retain({type:'draft',id:'released',owner:'owner',session:'conversation',
        disposition:'unsent-incomplete',continuity:'unconfirmed',granted:true,
        rate:16000,pcm:Int16Array.of(-8,-9,-10)});
      await store.flush();
      const real = IDBDatabase.prototype.transaction;
      let failures = 0;
      IDBDatabase.prototype.transaction = function (stores, mode, ...rest) {
        if (mode === 'readwrite' && failures === 0) {
          failures += 1;
          throw new DOMException('transaction aborted', 'AbortError');
        }
        return real.call(this, stores, mode, ...rest);
      };
      const posted = [];
      const outbox = new VoiceOutbox({store, route:()=>({owner:'owner',session:'conversation'}),
        post: async intent => {posted.push({id:intent.id,session:intent.session,samples:Array.from(intent.pcm)});return 'accepted';}});
      while (!failures) await new Promise(resolve => setTimeout(resolve, 10));
      await new Promise(resolve => setTimeout(resolve, 50));
      await store.flush();
      const afterFailure = {kept:store.items().length, posted:posted.length};
      const reread = new RecoveryStore({open});await reread.ready;
      afterFailure.durable = reread.items().length;reread.close();
      IDBDatabase.prototype.transaction = real;
      outbox.retryNow();
      for (let i = 0; i < 100 && store.items().length; i++) await new Promise(resolve => setTimeout(resolve, 10));
      await store.flush();outbox.close();store.close();
      return {afterFailure, posted, left:store.items().length};
    """) == {
        "afterFailure": {"kept": 1, "posted": 0, "durable": 1},
        "posted": [{"id": "released", "session": "conversation", "samples": [-8, -9, -10]}],
        "left": 0,
    }
