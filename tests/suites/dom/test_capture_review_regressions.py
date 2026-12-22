"""Deterministic regression cases for capture ownership, recovery and upgrades."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Page, Request, Route

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    PIN_WORKLET_CAPTURE,
    WORKLET_ONLY,
    AppHarness,
    use_capture_kind,
)
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    go_live,
    hold,
    open_ramp_microphone,
    play,
    release,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _assert_sent_by_the_outbox,  # pyright: ignore[reportPrivateUsage]
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
    _retained_drafts,  # pyright: ignore[reportPrivateUsage]
    _spy_on_retained_drafts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_capture_v62_runtime import run_capture_runtime
from tests.suites.dom.test_capture_v62_worker_and_dock import run_ledger_session

_STATIC: Final = Path(__file__).parents[3] / "src/therapy/server/static"
_LEGACY_WORKER: Final = "/mic-capture-worker.js"
_LEDGER_WORKER: Final = "/capture-v62/mic-capture-worker.js"


@pytest.fixture
def ledger_app(request: pytest.FixtureRequest) -> AppHarness:
    return cast("AppHarness", request.getfixturevalue("app"))


def _worker(page: Page, scenario: str, worker_path: str) -> dict[str, object]:
    """Use actual AudioData and a close/command barrier, with a fixed epoch."""

    def serve(route: Route) -> None:
        probe = """
          Object.defineProperty(performance,'timeOrigin',{value:0});
          Object.defineProperty(performance,'now',{value:()=>now});
          let now=2000,closed=0;
          const close=AudioData.prototype.close;
          AudioData.prototype.close=function(){
            close.call(this);self.postMessage({closed:++closed});
          };
          self.addEventListener('message',({data})=>{
            if(data.cmd==='clock-tick') {
              now=data.now;
              queueMicrotask(()=>{advanceRuns();self.postMessage({tick:true});});
            }
          });
        """
        route.fulfill(
            status=200, content_type="text/javascript",
            body=probe + (_STATIC / worker_path.lstrip("/")).read_text(),
        )

    page.route(f"**{worker_path}", serve)
    return cast(
        "dict[str, object]",
        page.evaluate(
            """async ({scenario,path})=>{
              const worker=new Worker(path,{type:'module'}),seen=[];
              let notify=()=>{},controller;
              worker.onmessage=({data})=>{seen.push(data);notify();};
              const awaitMessage=async predicate=>{
                while(!seen.some(predicate))await new Promise(resolve=>{notify=resolve;});
              };
              const post=(cmd,fields={})=>worker.postMessage({cmd,...fields});
              const readable=new ReadableStream({start(c){controller=c;}});
              const slice=(at,ms,value)=>controller.enqueue(new AudioData({
                format:'f32-planar',sampleRate:16000,numberOfFrames:ms*16,
                numberOfChannels:1,timestamp:at*1000,data:new Float32Array(ms*16).fill(value/32768)
              }));
              const collect=()=>seen.filter(m=>m.pcm&&m.run===1).flatMap(m=>Array.from(m.pcm));
              try {
                await awaitMessage(m=>m.ready);
                const outlier=scenario==='outlier',midRun=scenario==='mid-run',legacy=scenario==='legacy';
                if(scenario==='early')post('evidence',{lowerUs:0,upperUs:0});
                post('start',{run:1,at:outlier?600:0,awaitAdmission:!legacy&&!outlier&&!midRun});
                const frameCounts=outlier?5:midRun?41:120;
                worker.postMessage({cmd:'attach',source:1,readable},[readable]);
                if(midRun) {
                  post('evidence',{lowerUs:-85000,upperUs:0});
                  for(let k=0;k<20;k++)slice(k*10,10,-1);
                  await awaitMessage(m=>m.pcm&&m.run===1);
                  slice(200,30,-2);
                  for(let k=0;k<20;k++)slice(230+k*10,10,-3);
                } else if(outlier) {
                  slice(440,160,-1);
                  for(let k=0;k<4;k++)slice(600+k*20,20,-2-k);
                } else {
                  for(let k=0;k<120;k++)slice(k*10,10,k<60?-1:-2);
                }
                await awaitMessage(m=>m.closed===frameCounts||(midRun&&m.failure));
                if(!legacy&&!outlier&&!midRun)post('admit',{run:1,notBeforeMs:600});
                if(!legacy&&!midRun)post('evidence',{lowerUs:outlier?-85000:0,upperUs:0});
                post('stop',{run:1,at:outlier?680:midRun?400:legacy?3000:1000});
                controller.close();
                post('clock-tick',{now:20000});
                await awaitMessage(m=>m.tick);
                return {pcm:collect(),widths:seen.filter(m=>m.calibrationWidthUs).map(m=>m.calibrationWidthUs),
                  anchored:seen.find(m=>m.done&&m.run===1)?.anchored,
                  failure:seen.find(m=>m.failure)?.failure??null,
                  closed:Math.max(...seen.filter(m=>m.closed).map(m=>m.closed))};
              } finally {worker.terminate();}
            }""",
            {"scenario": scenario, "path": worker_path},
        ),
    )


def _ledger_worker(
    page: Page, body: str, *, late_clock: bool = False, width_us: int = 0
) -> dict[str, object]:
    def observe_closes(route: Route) -> None:
        probe = """
          let consumed=0;
          const close=AudioData.prototype.close;
          AudioData.prototype.close=function(){
            close.call(this);
            self.postMessage({consumed:++consumed});
          };
        """
        route.fulfill(
            content_type="text/javascript",
            body=probe + (_STATIC / _LEDGER_WORKER.lstrip("/")).read_text(),
        )

    page.route(f"**{_LEDGER_WORKER}", observe_closes)
    result = run_ledger_session(page, """
      let closed = 0;
      worker.addEventListener('message', ({data}) => {
        if (data.consumed !== undefined) {closed = data.consumed;wake();}
      });
      const begin = (at, mode='manual') => {
        session.input({type:'arm',id:'R',mode,source:1,
          ...(mode==='auto' ? {nativeUs:at*1000} : {pressUs:origin+at*1000}),
          deliveredUs:origin+at*1000});
        session.input({type:'promote',id:'R',mode:mode==='auto' ? 'hands-free' : 'hold'});
        policy(true);
      };
      const block = (at, ms, mark) => read(at*16,(at+ms)*16,16000,()=>mark/32768);
      const stop = at => {
        session.input({type:'release',id:'R',atUs:origin+at*1000});
        evidence();
        setFrame(at+100);
        stream.close();
      };
    """ + body + """
      await wait(() => effects.some(e=>e.type==='source-ended'));
      return {closed, pcm:Array.from(sent[0]?.pcm??[]),
        widths:effects.filter(e=>e.type==='calibration-width').map(e=>e.widthUs),
        anchored:effects.some(e=>e.type==='sealed'),
        failure:effects.find(e=>e.type==='fault')?.reason??null};
    """, late_clock=late_clock, width_us=width_us)
    return cast("dict[str, object]", result)


@pytest.mark.parametrize("evidence", ["early", "late"])
def test_review_hands_free_does_not_publish_delayed_idle_pcm(
    static_page: Page, evidence: str,
) -> None:
    result = _ledger_worker(static_page, """
      begin(1000, 'auto');
      for (let k=0;k<120;k++) block(k*10,10,k<60?-1:-2);
      await wait(()=>closed===120);
      stop(1100);
      await wait(()=>effects.some(e=>e.type==='sealed'));
    """, late_clock=evidence == "late")
    assert result["closed"] == 120, result["closed"]
    pcm = cast("list[int]", result["pcm"])
    assert pcm.count(-2) >= 400 * 16, len(pcm)
    assert set(pcm) == {-2}, {sample: pcm.count(sample) for sample in set(pcm)}


def test_review_old_tabs_still_record_without_clock_evidence(static_page: Page) -> None:
    result = _worker(static_page, "legacy", _LEGACY_WORKER)
    assert result["closed"] == 120, result["closed"]
    pcm = cast("list[int]", result["pcm"])
    assert pcm.count(-2) >= 400 * 16, len(pcm)
    assert _LEDGER_WORKER != _LEGACY_WORKER


def test_review_one_long_frame_does_not_prevent_later_pcm(static_page: Page) -> None:
    result = _ledger_worker(static_page, """
      begin(600);
      block(440,160,-1);
      for (let k=0;k<4;k++) block(600+k*20,20,-2-k);
      // The final native frame reaches the exact cut with zero uncertainty.
      stop(680);
      await wait(()=>effects.some(e=>e.type==='sealed'));
    """)
    assert result["closed"] == 5, result["closed"]
    assert result["failure"] is None, result["failure"]
    pcm = cast("list[int]", result["pcm"])
    assert set(range(-5, -1)) <= set(pcm), set(pcm)
    assert pcm.count(-1) <= 100 * 16, pcm.count(-1)
    assert result["widths"] == [100_000 - 20_000], result["widths"]


def test_closure_mid_run_glitch_keeps_anchoring_and_both_sides(static_page: Page) -> None:
    result = _ledger_worker(static_page, """
      const shift = Math.ceil(performance.now()) + 1;
      begin(shift);
      for(let k=0;k<20;k++) block(shift+k*10,10,-1);
      block(shift+200,30,-2);
      for(let k=0;k<20;k++) block(shift+230+k*10,10,-3);
      stop(shift+330);
      await wait(()=>effects.some(e=>e.type==='sealed'));
    """, width_us=85000)
    assert result["failure"] is None, result["failure"]
    assert result["closed"] == 41, result["closed"]
    assert result["anchored"] is True, result
    pcm = cast("list[int]", result["pcm"])
    assert pcm.count(-2) == 30 * 16
    assert pcm.count(-1) > 0, set(pcm)
    assert pcm.count(-3) > 0, set(pcm)


_PARKED_GRAPH: Final = """
  let finishClock, reader, startup;
  let leaseReleased = 0, parkedEOF = false;
  const commands = [];
  const parkedWorker = new Worker('/capture-v62/mic-capture-worker.js', {type:'module'});
  parkedWorker.addEventListener('message',({data})=>{
    if(data.type==='effect'&&data.effect.type==='source-ended'){parkedEOF=true;wake();}
  });
  const post = parkedWorker.postMessage.bind(parkedWorker);
  parkedWorker.postMessage = (event, ...transfer) => {
    commands.push(event.type);
    return post(event, ...transfer);
  };
  const parked = runtime.graph({worker:parkedWorker,admit:()=>true,
    requestFrame:()=>{},
    timers:{start:fn=>{startup=fn;return 1;},clear(){}},
    acquireClock:()=>({promise:new Promise(resolve=>{finishClock=resolve;}),
      release(){leaseReleased++;wake();}}),
    createProcessor:()=>({readable:new ReadableStream({start(c){reader=c;}})})});
  parked.attach({getAudioTracks:()=>[{readyState:'live',clone:()=>({stop(){reader.close();}})}]});
  const startParked = () => {
    parked.input({type:'arm',id:'parked',mode:'manual',pressUs:origin,deliveredUs:origin});
    parked.input({type:'promote',id:'parked',mode:'hold'});
  };
  const enqueue = (first, samples) => reader.enqueue(new AudioData({format:'f32-planar',
    numberOfFrames:samples.length,numberOfChannels:1,sampleRate:16000,timestamp:Math.round(first*62.5),
    data:Float32Array.from(samples,sample=>(sample+0.5)/32767)}));
  const calibrate = async () => {
    finishClock({lowerUs:origin,upperUs:origin});
    await Promise.resolve();
  };
  const draft = async () => {
    await wait(()=>effects.some(e=>e.type==='draft'&&e.id==='parked'));
    await store.flush();
    const restored = new RecoveryStore();
    await restored.ready;
    const saved = restored.items().find(({record})=>record.id==='parked');
    const result = {pcm:Array.from(saved?.record.effect.pcm??[]),durable:saved?.durable,
      sent:sent.filter(frame=>frame.pcm).length,leaseReleased};
    restored.close();
    return result;
  };
"""


def test_closure_snapshot_reply_budget_starts_after_the_clock(static_page: Page) -> None:
    result = run_capture_runtime(static_page, _PARKED_GRAPH + """
      startParked();enqueue(0,[30]);
      parked.park(origin+1000);
      await wait(()=>parkedEOF);
      startup();
      const beforeClock=leaseReleased;
      await calibrate();
      return {beforeClock,commands:commands.filter(type=>['interrupt','evidence'].includes(type)),
        ...await draft()};
    """)
    assert result == {"beforeClock": 0, "commands": ["interrupt", "evidence"], "pcm": [30],
                      "durable": True, "sent": 0, "leaseReleased": 1}


def test_closure_keyboard_hold_carries_keydown_time(ledger_app: AppHarness) -> None:
    _assert_deferred_press(ledger_app, "keyboard")


def test_closure_empty_older_stop_cannot_reset_the_admitted_hold(ledger_app: AppHarness) -> None:
    _expire_older_hold(ledger_app)


def test_closure_legacy_pruning_cannot_remove_a_protected_draft(ledger_app: AppHarness) -> None:
    result = ledger_app.page.evaluate(
        """async()=>{
          await captureRecoveryStore.ready;
          captureRecoveryStore.retain({type:'draft',id:'isolated',...captureRoute(),
            rate:16000,disposition:'unsent-incomplete',continuity:'unconfirmed',
            granted:true,pcm:Int16Array.of(31,32)});
          await captureRecoveryStore.flush();
          const before=captureRecoveryStore.items().some(({record})=>record.id==='isolated');
          const legacy=await audioTurnStorageDatabase;
          let pruned=0;
          await runAudioTurnStorageTransaction(legacy,'partials','readwrite',transaction=>{
            const store=transaction.objectStore('partials');
            for(let k=0;k<9;k++)store.put({
              turn_id:'legacy-'+k,createdAt:Date.now()+k+1,rate:AUDIO_TURN_RATE,pcm:new Int16Array([k])
            });
            const request=store.getAll();
            request.onsuccess=()=>{
              const records=request.result.sort((a,b)=>a.createdAt-b.createdAt);
              for(const record of records.slice(0,-8)){pruned++;store.delete(record.turn_id);}
            };
          });
          const reader=new CaptureV62.RecoveryStore();
          await reader.ready;
          const saved=reader.items().find(({record})=>record.id==='isolated');
          const result={before,pruned,pcm:Array.from(saved?.record.effect.pcm??[]),
            durable:saved?.durable,automatic:audioTurnOutbox.has('isolated')
              || (await reader.publications()).some(record=>record.id==='isolated')};
          reader.close();
          return result;
        }"""
    )
    assert result["before"] is True, result
    assert result["pruned"] > 0, result
    assert result["pcm"] == [31, 32], result
    assert result["durable"] is True, result
    assert result["automatic"] is False, result


@pytest.mark.parametrize("mode", ["hold", "tap"])
@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_closure_manual_gesture_promotes_the_hands_free_worker(
    ledger_app: AppHarness, mode: str, kind: str
) -> None:
    app = ledger_app
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.page.evaluate("""([mode, kind]) => {
      document.getElementById('hands-free').click();
      if (pushToTalk) throw Error('The hands-free control did not turn on');
      const commands=[];
      const post=captureGraph.worker.postMessage.bind(captureGraph.worker);
      captureGraph.worker.postMessage=(event,...transfer)=>{
        commands.push(event);return post(event,...transfer);
      };
      // The worklet stamps a press on the render clock, shifted by Date.now(), whose 1 ms
      // resolution can put the press up to 1 ms before an earlier Date.now() read.
      const then=(kind==='worklet' ? Date.now()-1 : performance.timeOrigin+performance.now())*1000;
      window.__manualPromotion={then,commands};
      document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode}}));
    }""", [mode, kind])
    app.page.wait_for_function(
        "() => __manualPromotion.commands.some(e=>e.type==='policy' && e.granted)", timeout=8000
    )
    result = app.page.evaluate("""() => {
      const {then,commands}=__manualPromotion;
      const open=commands.find(e=>e.type==='arm');
      const promote=commands.find(e=>e.type==='promote'&&e.id===open.id);
      const admit=commands.find(e=>e.type==='policy'&&e.id===open.id);
      return {active:Turn.state==='capturing',open:open.mode,mode:promote?.mode,
        admitted:admit?.granted,afterPress:open.pressUs>=then,
        order:commands.indexOf(open)<commands.indexOf(promote)
          && commands.indexOf(promote)<commands.indexOf(admit)};
    }""")
    assert result == {"active": True, "open": "manual", "mode": mode, "admitted": True,
                      "afterPress": True, "order": True}


def test_closure_page_pcm_is_durable_while_another_run_awaits_snapshot(static_page: Page) -> None:
    result = run_capture_runtime(static_page, _PARKED_GRAPH + """
      startParked();
      let closeVoice, pendingReader;
      const pending=runtime.graph({admit:()=>true,
        acquireClock:()=>({promise:new Promise(resolve=>{closeVoice=resolve;}),release(){}}),
        createProcessor:()=>({readable:new ReadableStream({start(c){pendingReader=c;}})})});
      pending.attach({getAudioTracks:()=>[{readyState:'live',clone:()=>({stop(){pendingReader.close();}})}]});
      pending.input({type:'arm',id:'cold',mode:'manual',pressUs:origin,deliveredUs:origin});
      pending.input({type:'promote',id:'cold',mode:'hold'});
      pendingReader.enqueue(new AudioData({format:'f32-planar',sampleRate:16000,numberOfFrames:2,
        numberOfChannels:1,timestamp:0,data:new Float32Array([-35/32768,-36/32768])}));
      await wait(()=>effects.some(e=>e.type==='armed'&&e.id==='cold'));
      parked.input({type:'release',id:'parked',atUs:origin+1000});
      enqueue(0,[33,34]);
      await calibrate();
      parked.park(origin+1000);
      pending.park(origin+1000);
      await wait(()=>parkedEOF);
      post({type:'deadline',id:'parked',atUs:origin+11000000});
      const warm=await draft();
      const coldPending=!effects.some(e=>e.id==='cold'&&['draft','not-recorded'].includes(e.type));
      closeVoice({lowerUs:origin,upperUs:origin});
      await wait(()=>effects.some(e=>e.id==='cold'&&e.type==='draft'));
      const cold=effects.find(e=>e.id==='cold'&&e.type==='draft');
      return {...warm,pending:coldPending,cold:Array.from(cold.pcm)};
    """)
    assert result == {"pcm": [33, 34], "durable": True, "sent": 0,
                      "leaseReleased": 1, "pending": True, "cold": [-35, -36]}


@pytest.mark.realtime_audio
@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_pagehide_names_a_released_native_turn_after_its_proved_cut_drains(
    ledger_app: AppHarness, kind: str
) -> None:
    app = ledger_app
    # The whole ramp after the drain is the property: on the worklet the ramp plays in the capture context.
    if kind == "worklet":
        app.page.add_init_script("""(() => {
          const Platform = AudioContext;
          window.AudioContext = class extends Platform {
            constructor(options) { super({sampleRate: 16000, ...options}); }
          };
        })();""")
    open_ramp_microphone(app, kind, in_capture_context=kind == "worklet")
    go_live(app, kind)
    disconnects: list[str] = []

    def is_owner_left(request: Request) -> bool:
        url = urlsplit(request.url)
        return url.path == "/api/voice/disconnect" and parse_qs(url.query).get("owner_left") == ["true"]

    app.page.on("request", lambda request: disconnects.append(request.url) if is_owner_left(request) else None)
    app.page.evaluate("""() => {
      const stage=captureRecoveryStore.stagePublication.bind(captureRecoveryStore);
      const gate=new Promise(resolve=>{window.__releaseNativeStage=resolve;});
      captureRecoveryStore.stagePublication=async intent=>{
        window.__nativeStageHeld=true;
        await gate;
        return stage(intent);
      };
    }""")
    hold(app)
    wait_for_phase(app, "begin")
    play(app, 8000, 0)
    release(app)
    app.page.wait_for_function("() => window.__nativeStageHeld===true", timeout=8000)
    app.page.evaluate("() => window.dispatchEvent(new PageTransitionEvent('pagehide'))")
    assert app.page.evaluate("() => window.__rtc.channel()?.readyState") == "open"
    assert disconnects == []
    with app.page.expect_request(is_owner_left, timeout=8000) as owner_left:
        app.page.evaluate("() => window.__releaseNativeStage()")
        wait_for_phase(app, "end")
    [(turn_id, pcm)] = wire_turns(app).items()
    assert_whole_ramp(pcm, 0, 8000)
    assert parse_qs(urlsplit(owner_left.value.url).query)["pending_turn"] == [turn_id]
    app.receive({"type": "audio_turn_ack", "status": "accepted", "acceptance": "durable_audio",
                 "turn_id": turn_id, "session_id": "test-session"})


def _disable_indexeddb(app: AppHarness) -> None:
    app.page.add_init_script("""Object.defineProperty(indexedDB, 'open', {
      value() {throw new DOMException('storage disabled','InvalidStateError');}
    });""")
    app.reopen()


@pytest.mark.realtime_audio
@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_live_release_without_storage_sends_and_shows_memory_only(
    ledger_app: AppHarness, kind: str
) -> None:
    app = ledger_app
    # The ruled matcher reds this one 2 in 10 at -n 4 (two dropped buffers in one capture), so on
    # the worklet the ramp plays in the capture context.
    if kind == "worklet":
        app.page.add_init_script("""(() => {
          const Platform = AudioContext;
          window.AudioContext = class extends Platform {
            constructor(options) { super({sampleRate: 16000, ...options}); }
          };
        })();""")
    open_ramp_microphone(app, kind, in_capture_context=kind == "worklet")
    _disable_indexeddb(app)
    go_live(app, kind)
    hold(app)
    wait_for_phase(app, "begin")
    play(app, 8000, 0)
    release(app)
    wait_for_phase(app, "end")
    assert app.page.get_by_role("status").get_by_text("Not saved on this device.", exact=True).is_visible()
    (samples,) = wire_turns(app).values()
    assert_whole_ramp(samples, 0, 8000)


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_closure_a_kept_recording_without_indexeddb_is_posted_from_memory(
    ledger_app: AppHarness, kind: str
) -> None:
    app = ledger_app
    if kind == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
    _disable_indexeddb(app)
    deliveries = _Deliveries(app)
    go_live(app, kind)
    app.page.evaluate("""async () => {
      await captureRuntime.ready;
      captureRecoveryStore.retain({type:'draft',id:'memory',...captureRoute(),
        rate:16000,disposition:'unsent-incomplete',continuity:'unconfirmed',
        granted:true,pcm:Int16Array.of(35,36)});
    }""")
    _assert_sent_by_the_outbox(
        app, deliveries, {"id": "memory", "rate": 16_000, "missingPcm": None}, [35, 36]
    )
    assert not [m for m in app.sent() if m.get("type") == "audio_turn"]


@pytest.mark.parametrize("released", [False, True], ids=["held", "released"])
@pytest.mark.parametrize("queued", [False, True], ids=["pending-clock", "pending-pcm"])
def test_review_lifecycle_recovers_already_read_cold_audio(
    static_page: Page, released: bool, queued: bool,
) -> None:
    result = run_capture_runtime(static_page, _PARKED_GRAPH + f"""
      const released={str(released).lower()},queued={str(queued).lower()};
      startParked();
      if(queued){{await calibrate();enqueue(0,[17]);}}
      enqueue(queued?1:0,[18,19,20]);
      await wait(()=>effects.some(e=>e.type==='admitted'&&e.id==='parked'));
      if(released)parked.input({{type:'release',id:'parked',atUs:origin+1000}});
      parked.park(origin+1000);
      await wait(()=>parkedEOF);
      if(!queued)await calibrate();
      if(released)post({{type:'deadline',id:'parked',atUs:origin+11000000}});
      const result=await draft();
      return {{...result,completed:effects.some(e=>e.type==='completed-end'&&e.id==='parked')}};
    """)
    assert result == {"pcm": [17, 18, 19, 20] if queued else [18, 19, 20],
                      "durable": True, "sent": 0, "leaseReleased": 1, "completed": False}


@pytest.mark.parametrize("armed", [False, True], ids=["direct", "pointer-arm"])
def test_review_deferred_hold_uses_the_press_clock(ledger_app: AppHarness, armed: bool) -> None:
    _assert_deferred_press(ledger_app, "pointer-arm" if armed else "direct")


def _assert_deferred_press(app: AppHarness, kind: str) -> None:
    app.page.evaluate("""kind => {
      const media=navigator.mediaDevices;
      const get=media.getUserMedia.bind(media);
      let release;
      const gate=new Promise(resolve=>{release=resolve;});
      media.getUserMedia=async (...args)=>{await gate;return get(...args);};
      const commands=[];
      const post=captureGraph.worker.postMessage.bind(captureGraph.worker);
      captureGraph.worker.postMessage=(event,...transfer)=>{
        commands.push(event.type==='attach'?{type:'attach'}:event);
        return post(event,...transfer);
      };
      const epoch=performance.timeOrigin;
      const pressAt=epoch+performance.now();
      window.__deferredPress={release,commands,pressAt};
      if(kind==='keyboard'){
        const event=new KeyboardEvent('keydown',{key:'Enter',bubbles:true,cancelable:true});
        Object.defineProperty(event,'timeStamp',{value:pressAt-epoch});
        document.getElementById('mic').dispatchEvent(event);
      }else if(kind==='pointer-arm'){
        document.dispatchEvent(new CustomEvent('therapy:voice-arm'));
      }else{
        document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'hold',pressAt}}));
      }
    }""", kind)
    if kind == "pointer-arm":
        app.page.wait_for_function("() => performance.timeOrigin + performance.now() > __deferredPress.pressAt")
        app.page.evaluate("""() => document.dispatchEvent(new CustomEvent(
          'therapy:voice-start',{detail:{mode:'hold'}}))""")
    # No microphone yet: the page holds the press, and the worker has not heard of it.
    app.page.wait_for_function("() => captureGraph.ledger.waitingForMicrophone", timeout=4000)
    assert app.page.evaluate(
        "() => captureSource === null && !__deferredPress.commands.some(e=>['arm','promote','policy'].includes(e.type))"
    )
    app.page.evaluate("() => __deferredPress.release()")
    app.page.wait_for_function(
        """() => __deferredPress.commands.some(e=>e.type==='attach')
          && __deferredPress.commands.some(e=>e.type==='policy'&&e.granted)""",
        timeout=8000,
    )
    sent = app.page.evaluate("""() => {
      const {commands,pressAt}=__deferredPress;
      const arms=commands.filter(e=>e.type==='arm');
      const [arm]=arms;
      return {arms:arms.length,render:captureGraph.kind==='worklet',
        sameId:arm.id===commands.find(e=>e.type==='promote').id,
        waitedUs:arm.pressUs-pressAt*1000,driftUs:(arm.coldStart?.pressUs??NaN)-pressAt*1000};
    }""")
    assert sent["arms"] == 1, sent
    assert sent["sameId"] is True, sent
    # The turn opens at the microphone's first sound, so it is never timed before the press.
    assert sent["waitedUs"] > 0, sent
    if sent["render"]:
        return
    if kind == "pointer-arm":
        # The arm event timestamps itself at delivery, before the later promotion.
        assert 0 <= sent["driftUs"] < 10_000, sent
    else:
        assert abs(sent["driftUs"]) <= 1, sent


# Needs the track processor: waits for `NativeCaptureClock.forPage()` and the native ledger row.
@pytest.mark.mstp
@pytest.mark.parametrize("input_kind", ["named", "pointer"])
def test_review_cancel_removes_direct_failure_draft(
    ledger_app: AppHarness, input_kind: str,
) -> None:
    _review_cancel_removes_failure_draft(ledger_app, input_kind, "mstp")


@WORKLET_ONLY
@pytest.mark.parametrize("input_kind", ["named", "pointer"])
def test_worklet_cancel_removes_direct_failure_draft(ledger_app: AppHarness, input_kind: str) -> None:
    _review_cancel_removes_failure_draft(ledger_app, input_kind, "worklet")


def _review_cancel_removes_failure_draft(app: AppHarness, input_kind: str, producer: str) -> None:
    open_ramp_microphone(app, producer, in_capture_context=producer == "worklet")
    deliveries = _Deliveries(app)
    go_live(app, producer)
    _spy_on_retained_drafts(app)
    app.page.evaluate("""kind => {
      captureGraph.worker.addEventListener('message',({data})=>{
        if(data.type==='pcm'&&data.pcm.includes(-8000)) window.__capturedFailureTail=true;
      });
      if (kind==='named') {
        document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'hold'}}));
      } else {
        document.getElementById('mic').dispatchEvent(new PointerEvent('pointerdown',{
          pointerId:71,pointerType:'touch',isPrimary:true,button:0,clientY:200,bubbles:true,
        }));
      }
    }""", input_kind)
    app.page.wait_for_function("""kind => nativeRows.get(nativeGesture)?.policyAdmitted
      && (kind === "worklet" ? window.__rampMic.input?.context === captureGraph.ledger.renderContext
        : NativeCaptureClock.forPage().status === 'ready')""", arg=producer, timeout=8000)
    app.page.evaluate("() => window.__failedNativeWitness=nativeGesture")
    play(app, 8000, 0)
    app.page.wait_for_function("() => window.__capturedFailureTail===true", timeout=8000)
    if producer == "worklet":
        app.page.evaluate("() => captureGraph.ledger.renderNode.dispatchEvent(new Event('processorerror'))")
    else:
        app.page.evaluate("""() => captureGraph.worker.dispatchEvent(new MessageEvent('message',{
      data:{type:'effect',effect:{type:'fault',reason:'readable_error'}},
    }))""")
    app.page.wait_for_function("() => window.__retained.some(({type}) => type === 'draft')", timeout=8000)
    (draft,) = _retained_drafts(app)
    assert_whole_ramp(cast("list[int]", draft["pcm"]), 0, 8000)
    original = cast("str", app.page.evaluate("() => __failedNativeWitness"))
    assert draft["id"] == original
    app.page.evaluate("""kind => {
      if (kind==='named') {
        document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:true}}));
      } else {
        document.getElementById('mic').dispatchEvent(new PointerEvent('pointermove',{
          pointerId:71,pointerType:'touch',isPrimary:true,clientY:100,bubbles:true,
        }));
      }
    }""", input_kind)
    assert app.page.evaluate("() => captureRecoveryStore.flush()"), "discard did not commit"
    assert wire_turns(app) == {}
    app.reopen()
    restored = app.page.evaluate("""async id=>{
      await captureRecoveryStore.ready;
      return captureRecoveryStore.items().some(({record})=>record.id===id);
    }""", original)
    assert restored is False, original
    assert deliveries.posted == [], "a cancelled recording was sent"


def test_review_empty_failure_is_visible_while_a_newer_hold_records(ledger_app: AppHarness) -> None:
    app = ledger_app
    current = _expire_older_hold(app)
    app.page.evaluate("() => __emptyHoldWitness.allowMicrophone()")
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "id => nativeGesture===id && nativeRows.get(id)?.policyAdmitted",
        arg=current, timeout=8000,
    )
    assert app.turn == {"state": "capturing", "reason": None}
    play(app, 8000, 0)
    release(app)
    wait_for_phase(app, "end")
    turns = wire_turns(app)
    assert list(turns) == [current], turns
    assert_whole_ramp(turns[current], 0, 8000)


def _expire_older_hold(app: AppHarness) -> str:
    """Release one hold before the microphone opens, then hold again."""
    open_ramp_microphone(app)
    result = app.page.evaluate("""() => {
      const media=navigator.mediaDevices;
      const get=media.getUserMedia.bind(media);
      let allowMicrophone;
      const gate=new Promise(resolve=>{allowMicrophone=resolve;});
      media.getUserMedia=async (...args)=>{await gate;return get(...args);};
      window.__emptyHoldWitness={allowMicrophone};
      const start=()=>document.dispatchEvent(new CustomEvent(
        'therapy:voice-start',{detail:{mode:'hold'}}));
      start();
      const older=externalNativeId;
      const held=captureGraph.ledger.holdsColdPress(older);
      document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{}}));
      const failure={state:Turn.state,reason:Turn.reason};
      start();
      return {older,held,failure,current:externalNativeId};
    }""")
    assert result["held"] is True, result
    # The dock says at once that the older hold was not recorded.
    assert result["failure"] == {"state": "failed", "reason": "not_recorded"}, result
    current = cast("str", result["current"])
    assert isinstance(current, str), result
    assert current != result["older"], result
    app.page.wait_for_timeout(700)
    assert app.page.evaluate(
        "id => externalNativeId===id && captureGraph.ledger.holdsColdPress(id)", current
    )
    assert not [m for m in app.sent() if m.get("type") == "audio_turn"]
    return current


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_review_released_uncertain_audio_survives_age_pressure_until_the_server_takes_it(
    ledger_app: AppHarness, kind: str
) -> None:
    app = ledger_app
    use_capture_kind(app, kind)
    status = 503
    posted: list[bytes | None] = []

    def answer(route: Route) -> None:
        posted.append(route.request.post_data_buffer)
        route.fulfill(status=status, content_type="application/json", body='{"status": "accepted"}')

    app.page.route("**/api/sessions/*/voice-turns/manual-only*", answer)
    go_live(app, kind)
    result = app.page.evaluate(
        """async()=>{
          await captureRecoveryStore.ready;
          const now=Date.now;
          Date.now=()=>now()-2*AUDIO_TURN_OUTBOX_MAX_AGE_MS;
          try {
            captureRecoveryStore.retain({type:'draft',id:'manual-only',...captureRoute(),
              rate:16000,disposition:'unsent-incomplete',continuity:'unconfirmed',
              granted:true,pcm:Int16Array.of(25,26)});
          } finally {Date.now=now;}
          const before=captureRecoveryStore.items().some(({record})=>record.id==='manual-only');
          await captureRecoveryStore.flush();
          for(let k=0;k<AUDIO_TURN_OUTBOX_MAX_TURNS+1;k++)await writeAudioTurnDraft({
            turn_id:'draft-'+k,rate:AUDIO_TURN_RATE,createdAt:Date.now(),pcm:new Int16Array([k+1])
          });
          const reader=new CaptureV62.RecoveryStore();
          await reader.ready;
          const saved=reader.items().find(({record})=>record.id==='manual-only');
          const outboxBefore=audioTurnOutbox.has('manual-only')||(await reader.publications()).length>0;
          const result={before,outboxBefore,pcm:Array.from(saved?.record.effect.pcm??[])};
          reader.close();
          return result;
        }"""
    )
    assert result["before"] is True, result
    assert result["pcm"] == [25, 26], result
    assert result["outboxBefore"] is False, result
    assert posted, "the released recording was never offered to the server"
    status = 202
    app.page.evaluate("() => voiceOutbox.retryNow()")
    app.page.wait_for_function(
        "() => !captureRecoveryStore.items().some(({record}) => record.id === 'manual-only')", timeout=8000
    )
    assert set(posted) == {b"\x19\x00\x1a\x00"}, posted
    assert wire_turns(app) == {}


_RATE_CONTEXT_AND_TAP = """(() => {
  const Platform = AudioContext;
  window.AudioContext = class extends Platform {
    constructor(options) { super({sampleRate: DEVICE_RATE, ...options}); }
  };
  const Worklet = AudioWorkletNode;
  window.__recoveryInput = [];
  window.AudioWorkletNode = class extends Worklet {
    constructor(context, name, options) {
      super(context, name, options);
      if (name === 'capture-render') this.port.addEventListener('message', ({data}) => {
        if (data.type === 'test-recovery-input') __recoveryInput.push(data);
      });
    }
  };
})()"""

_RECOVERY_INPUT = """
    if (this.batcher && this.sourceEpoch) {
      const channel = inputs[0]?.[0];
      this.port.postMessage({type:'test-recovery-input', sourceEpoch:this.sourceEpoch,
        first, length, channel:channel ? Array.from(channel) : null});
    }
"""


@pytest.mark.realtime_audio
@pytest.mark.parametrize("rate", [44_100, 48_000])
@pytest.mark.parametrize("journey", ["pagehide", "memory-only"])
def test_worklet_recovery_publishes_proved_device_rate_pcm(
    ledger_app: AppHarness, rate: int, journey: str
) -> None:
    app = ledger_app
    app.page.add_init_script(_RATE_CONTEXT_AND_TAP.replace("DEVICE_RATE", str(rate)))

    def tap_worklet(route: Route) -> None:
        source = (_STATIC / "capture-v62/render-worklet.js").read_text()
        anchor = "    this.blocks.push({first, end: first + length});"
        assert source.count(anchor) == 1
        route.fulfill(
            content_type="application/javascript",
            body=source.replace(anchor, _RECOVERY_INPUT + anchor),
        )

    app.page.route("**/capture-v62/render-worklet.js", tap_worklet)
    open_ramp_microphone(app, "worklet")
    if journey == "memory-only":
        _disable_indexeddb(app)
    go_live(app, "worklet")
    requests: list[str] = []

    def is_owner_left(request: Request) -> bool:
        query = parse_qs(urlsplit(request.url).query)
        return urlsplit(request.url).path == "/api/voice/disconnect" and query.get(
            "owner_left"
        ) == ["true"]

    if journey == "pagehide":
        app.page.on(
            "request",
            lambda request: (
                requests.append(request.url) if is_owner_left(request) else None
            ),
        )
        app.page.evaluate("""() => {
          const stage = captureRecoveryStore.stagePublication.bind(captureRecoveryStore);
          const ready = new Promise(resolve => { window.__releaseRecoveryStage = resolve; });
          captureRecoveryStore.stagePublication = async intent => {
            window.__recoveryStageHeld = true;
            await ready;
            return stage(intent);
          };
        }""")
    hold(app)
    wait_for_phase(app, "begin")
    play(app, 8000, 0)
    release(app)
    if journey == "pagehide":
        app.page.wait_for_function("() => window.__recoveryStageHeld === true")
        app.page.evaluate(
            "() => window.dispatchEvent(new PageTransitionEvent('pagehide'))"
        )
        assert app.page.evaluate("() => window.__rtc.channel()?.readyState") == "open"
        assert requests == []
        with app.page.expect_request(is_owner_left, timeout=8000):
            app.page.evaluate("() => window.__releaseRecoveryStage()")
            wait_for_phase(app, "end")
    else:
        wait_for_phase(app, "end")
        assert (
            app.page.get_by_role("status")
            .get_by_text("Not saved on this device.", exact=True)
            .is_visible()
        )

    [(turn_id, pcm)] = wire_turns(app).items()
    if journey == "pagehide":
        (disconnect,) = requests
        assert parse_qs(urlsplit(disconnect).query)["pending_turn"] == [turn_id]
    expected = app.page.evaluate(
        """async rate => {
      const mappings = performance.getEntriesByName('capture.frame_mapping').map(e=>e.detail);
      const press = mappings.find(e=>e.type==='arm' && e.mappingValid);
      const release = mappings.find(e=>e.type==='release' && e.mappingValid);
      if (press?.rate !== rate || !release) throw Error('missing device-rate gesture mappings');
      const blocks = __recoveryInput.filter(b=>b.sourceEpoch===press.sourceEpoch && b.first>=press.frameLow);
      const first = blocks.findIndex(b=>b.channel!==null);
      const released = blocks.find(b=>b.first<=release.frameHigh && b.first+b.length>release.frameHigh);
      const target = released?.first + released?.length + Math.ceil(rate / 10);
      const end = blocks.findIndex(b=>b.first+b.length>=target);
      if (first < 0 || end < first) throw Error('missing input witness at the release tail');
      const selected = blocks.slice(first,end+1);
      if (selected.some((b,i)=>!b.channel || i && selected[i-1].first+selected[i-1].length!==b.first)) {
        throw Error('noncontiguous input witness');
      }
      const raw = selected.flatMap(b=>b.channel)
        .map(v=>Math.trunc(Math.max(-1,Math.min(1,v))*(v<0?32768:32767)));
      const {normalizePcm} = await import('/capture-v62/capture-pcm.js');
      return Array.from(normalizePcm(Int16Array.from(raw),rate));
    }""",
        rate,
    )
    assert len(expected) >= 8000
    assert pcm == expected
    if journey == "pagehide":
        app.receive(
            {
                "type": "audio_turn_ack",
                "status": "accepted",
                "acceptance": "durable_audio",
                "turn_id": turn_id,
                "session_id": "test-session",
            }
        )
