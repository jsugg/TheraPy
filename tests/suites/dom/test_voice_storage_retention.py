"""Voice admission and account transitions against a real browser storage origin."""

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


@pytest.mark.parametrize(("shell", "width"), [("v61", 320), ("v62", 414)])
def test_pressure_refuses_new_audio_without_evicting_the_previous_recording(
    app: AppHarness, monkeypatch: pytest.MonkeyPatch, shell: str, width: int
) -> None:
    if shell == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)
    app.page.set_viewport_size({"width": width, "height": 720})
    app.page.add_init_script("""
        window.__remaining = 400_000;
        navigator.storage.estimate = async () => ({quota: 100_000_000, usage: 100_000_000 - __remaining});
    """)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("""() => {
        unsentAudioTurnDrafts.set("retained", {record: {pcm: Int16Array.of(4,5,6)}});
        document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "tap"}}));
    }""")
    warning = app.page.locator("[data-voice-storage-full]")
    expect(warning).to_be_visible(timeout=3500)
    assert "space" in warning.inner_text().lower()
    assert warning.evaluate("""element => {
      const {left, right} = element.getBoundingClientRect();
      const parent = element.parentElement.getBoundingClientRect();
      return left >= parent.left && right <= parent.right && element.scrollWidth <= element.clientWidth;
    }""")
    assert not any(m.get("type") == "audio_turn" for m in app.sent())
    assert app.page.evaluate('() => [...unsentAudioTurnDrafts.get("retained").record.pcm]') == [4, 5, 6]
    app.page.evaluate("""async () => {
        window.__remaining = 95_000_000;
        await VoiceStorage.refresh();
        clearAudioTurnStorageFullNotice();
    }""")
    expect(warning).to_have_count(0)


def test_byte_capacity_counts_drafts_even_with_no_quota_estimate(app: AppHarness) -> None:
    assert app.page.evaluate("""() => {
      const pcm = new Int16Array(16_000 * 600);
      for (let i = 0; i < 3; ++i) unsentAudioTurnDrafts.set('draft'+i, {record:{pcm}});
      ensureAudioTurnAdmissionNotice();
      const paused = !!document.querySelector('[data-voice-storage-full]');
      unsentAudioTurnDrafts.delete('draft0');
      clearAudioTurnStorageFullNotice();
      return [paused, !!document.querySelector('[data-voice-storage-full]'), unresolvedAudioTurnCount()];
    }""") == [True, False, 2]


def test_sign_out_removes_only_the_current_owners_recordings(static_page: Page) -> None:
    static_page.evaluate("""() => {
      window.TherapyAccountGate = {accountId:'A',accountReady:Promise.resolve('A'),ownerGeneration:'original'};
    }""")
    static_page.add_script_tag(url="/ui/voice-storage.js")
    assert static_page.evaluate("""async () => {
      const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
      for (const owner of ['A','B']) {
        const db = await openRecoveryDatabase('therapy-voice-capture-v62:'+owner);
        const tx = db.transaction('publications','readwrite');
        tx.objectStore('publications').put({id:'test',pcm:Int16Array.of(1,2,3)});
        await new Promise(resolve=>tx.oncomplete=resolve);
        db.close();
      }
      const hadAudio = await window.voiceHasUnsentRecordings();
      await window.clearSignedOutRecordings('A');
      return [hadAudio,...(await indexedDB.databases()).map(d=>d.name).filter(n=>n.startsWith('therapy-voice-'))];
    }""") == [True, "therapy-voice-capture-v62:B"]


def test_restore_uses_a_fresh_queue_and_fences_the_old_tab(static_page: Page) -> None:
    static_page.evaluate("""() => {
      window.TherapyAccountGate = {accountId:'A', accountReady:Promise.resolve('A'),ownerGeneration:'original'};
    }""")
    static_page.add_script_tag(url="/ui/voice-storage.js")
    assert static_page.evaluate("""async () => {
      const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
      const gate = window.TherapyAccountGate;
      const store = new RecoveryStore({accountReady: gate.accountReady});
      await store.ready;
      store.retain({type:'draft', owner:'o', id:'first', disposition:'unsent-complete', session:'s',
        accountId:'A', pcm:Int16Array.of(5), rate:16000});
      await store.flush();
      store.close();
      gate.ownerGeneration = "new-epoch";
      document.dispatchEvent(new Event('therapy:account-changed'));
      const blocked = !VoiceStorage.current();
      const next = new RecoveryStore({accountReady:gate.accountReady});
      await next.ready;
      const ids = next.items().map(e=>e.record.id);
      next.close();
      return [blocked,ids];
    }""") == [True, []]


def test_expired_cleanup_keeps_released_audio_and_live_revocations(static_page: Page) -> None:
    assert static_page.evaluate("""async () => {
      const {RecoveryStore,openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
      const open = () => openRecoveryDatabase('retention');
      const before = await open();
      const tx = before.transaction(['revocations','checkpoints','checkpoint-pcm'],'readwrite');
      const cutoff = Date.now()-2*86400000;
      tx.objectStore('revocations').put({id:'old', revokedAt:cutoff});
      tx.objectStore('revocations').put({id:'recent', revokedAt:Date.now()});
      for (const id of ['partial','released']) {
        tx.objectStore('checkpoints').put({id,first:0,end:3,epoch:'ep',owner:'owner',revision:1,
          session:'s',rate:16000,createdAt:cutoff,releaseUs:id==='partial'?null:10});
        tx.objectStore('checkpoint-pcm').put({id,first:0,pcm:Int16Array.of(-1,2,-3)});
      }
      await new Promise(resolve=>tx.oncomplete=resolve);
      before.close();
      const store = new RecoveryStore({open});
      await store.ready;await store.flush();
      const bytes = store.audioBytes;
      store.close();
      const db = await open();
      const read = db.transaction(['revocations','checkpoints','checkpoint-pcm'],'readonly');
      const markers = read.objectStore('revocations').getAllKeys();
      const kept = read.objectStore('checkpoints').getAllKeys();
      const recorded = read.objectStore('checkpoint-pcm').getAll();
      await new Promise(resolve=>read.oncomplete=resolve);
      db.close();
      return [markers.result,kept.result,recorded.result.map(r=>[...r.pcm]),bytes];
    }""") == [["partial", "recent"], ["released"], [[-1, 2, -3]], 6]


def test_a_stale_expiry_snapshot_cannot_delete_a_newly_completed_recording(static_page: Page) -> None:
    assert static_page.evaluate("""async () => {
      const {RecoveryStore,openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
      const open = () => openRecoveryDatabase('race');
      const stale = new RecoveryStore({open});
      const live = new RecoveryStore({open});
      await Promise.all([stale.ready, live.ready]);
      live.retain({type:'draft', owner:'o', id:'first', disposition:'unsent-complete', session:'s',
        pcm:Int16Array.of(3,2,1), rate:16000});
      await live.flush();
      stale.discard('first', {ifUnchanged:{id:'first',epoch:'expired',revision:1}});
      await stale.flush();
      stale.close();
      live.close();
      const after = new RecoveryStore({open});
      await after.ready;
      const kept = after.items().map(e=>[...e.record.effect.pcm]);
      after.close();
      return kept;
    }""") == [[3, 2, 1]]


def test_storage_pressure_trims_only_replaceable_data_while_idle(static_page: Page) -> None:
    static_page.add_script_tag(url="/ui/voice-storage.js")
    assert static_page.evaluate("""async () => {
      const calls=[];
      Object.defineProperty(navigator,'serviceWorker',{value:{controller:{postMessage:e=>calls.push(e.type)}}});
      window.TranscriptCache={purge:async ()=>calls.push('purge')};
      let active=true;
      VoiceStorage.attach({listening:()=>active});
      VoiceStorage.trim();
      const busy=calls.length;
      active=false;
      VoiceStorage.trim();
      return [busy,calls.sort()];
    }""") == [0, ["purge", "trim_public_cache"]]


def test_pending_audio_posts_only_with_the_original_account_and_generation(app: AppHarness) -> None:
    app.page.add_init_script("""
      window.TherapyAccountGate={accountReady:Promise.resolve("A"), accountId:"A",
        ownerGeneration:"current", settled:true};
    """)
    app.reopen()
    assert app.page.evaluate("""async () => {
      const submitted=[];
      const send=window.fetch;
      window.fetch=(url,options)=> {
        if (String(url).includes('/voice-turns/')) {
          submitted.push([options.headers['X-Therapy-Account'],options.headers['X-Therapy-Owner-Generation']]);
          return Promise.resolve(new Response(null,{status:202}));
        }
        return send(url,options);
      };
      const intent={id:'a',session:'test',accountId:'A',pcm:Int16Array.of(-1,1)};
      await uploadVoiceTurn(intent);
      window.TherapyAccountGate.ownerGeneration='replaced';
      document.dispatchEvent(new Event('therapy:account-changed'));
      await uploadVoiceTurn(intent);
      return submitted;
    }""") == [["A", "current"]]


def test_completed_legacy_recovery_bytes_count_once_across_stores(static_page: Page) -> None:
    static_page.add_script_tag(url="/ui/voice-storage.js")
    assert static_page.evaluate("""() => {
      const record = {messages:[{phase:'begin'}, {phase:'chunk',pcm:'AQI='}, {phase:'end'}]};
      const saved = new Map([['a',{record}]]);
      return [VoiceStorage.bytes(new Map(), saved), VoiceStorage.bytes(new Map([['a',record]]),saved)];
    }""") == [2, 2]


@pytest.mark.fake_clock
def test_a_replayable_publication_still_goes_over_http_if_the_channel_never_connects(app: AppHarness) -> None:
    app.page.evaluate("""async () => {
      await captureRuntime.ready;
      const store=captureRecoveryStore;
      const id='kept';
      const publication=await store.stagePublication({id,owner:'past',session:'previous',
        rate:16000,ordinal:1,revision:1,createdAt:Date.now(),pcm:Int16Array.of(57,8)});
      if (!publication || !await store.markPublicationAttempted(id,1,publication.digest)) {
        throw Error('No pending recording');
      }
    }""")
    requests: list[bytes] = []

    def receive(route: Route) -> None:
        requests.append(route.request.post_data_buffer or b"")
        route.fulfill(status=202, json={})

    app.page.route("**/api/sessions/previous/voice-turns/kept*", receive)
    app.reopen()
    app.page.evaluate("() => captureRuntime.ready")
    assert requests == []
    app.fast_forward(26)
    app.page.wait_for_function("() => !audioTurnOutbox.has('kept')", timeout=4000)
    assert requests == [b"9\x00\x08\x00"]
