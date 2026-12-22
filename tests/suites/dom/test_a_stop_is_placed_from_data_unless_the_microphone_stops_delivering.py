"""Where the track-processor producer places a stop, for page-audio microphones.

The microphone is a page `AudioContext` whose `MediaStreamDestination` track a
getUserMedia stub hands out. A destination keeps delivering frames only while
something renders into it (Chromium drops an input-less destination from its
automatic pull), so the two shapes of microphone guard the two ways a stop is
placed:

- continuous (a gain-0 keep-alive renders bit-exact silence into it): the stop
  is placed from the frames read, within the margin plus delivery slack;
- one that stops delivering after the speech: nothing can confirm the stop, so
  it waits out the release deadline, keeps every frame, and the outbox posts it.
  A turn pressed behind it is released in order, with its own fate.
"""

from __future__ import annotations

import json
from typing import Final, cast

import pytest
from playwright.sync_api import Page

from tests.suites.dom.capture_clock_diagnostics import capture_clock_observation
from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    WAIT_MS,
    assert_whole_ramp,
    go_live,
    hold,
    play,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.render_relay import RESOLVED_MAPPING_JS
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _assert_sent_by_the_outbox,  # pyright: ignore[reportPrivateUsage]
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
    _retained_drafts,  # pyright: ignore[reportPrivateUsage]
    _spy_on_retained_drafts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.worklet_capture import connect_worklet_ramp, open_worklet_ramp

pytestmark = pytest.mark.dom

# The producer's 100 ms boundary margin plus generous delivery slack.
_PLACED_FROM_DATA_MS: Final = 400
# The producer's 2 s confirmation timeout, plus its idle probe and slack.
_TIMEOUT_FROM_MS: Final = 2_000
_TIMEOUT_TO_MS: Final = 2_600
# The capture core's STOP_DEADLINE_MS, plus slack. With the track processor the worklet goes on
# rendering, so the ledger goes on reading and its 2 s idle drain never applies.
_DEADLINE_FROM_MS: Final = 11_000
_DEADLINE_TO_MS: Final = 11_600
_RAMP_SAMPLES: Final = 9_600  # 0.6 s at 16 kHz
_SECOND_RAMP_BASE: Final = 20_000

_MICROPHONE: Final = """(() => {
  const rate = RATE;
  const keepAlive = KEEP_ALIVE;
  const context = rate === null ? new AudioContext() : new AudioContext({ sampleRate: rate });
  const destination = context.createMediaStreamDestination();
  // Exact zeros keep the destination pulled, as a real microphone keeps
  // delivering through silence.
  const hum = context.createConstantSource();
  const mute = context.createGain();
  mute.gain.value = 0;
  hum.connect(mute);
  hum.start();
  window.__deliver = async (on) => {
    if (!on) return mute.disconnect();
    mute.connect(destination);
    await context.resume();
  };
  window.__stopsDelivering = !keepAlive;
  if (keepAlive) mute.connect(destination);
  navigator.mediaDevices.getUserMedia = async () => destination.stream;
  const play = async (data) => {
    await context.resume();
    const buffer = context.createBuffer(1, data.length, context.sampleRate);
    buffer.copyToChannel(data, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(destination);
    source.start();
    await new Promise((resolve) => { source.onended = resolve; });
  };
  window.__playTone = (seconds) => {
    const frames = Math.ceil(context.sampleRate * seconds);
    const data = new Float32Array(frames);
    for (let i = 0; i < frames; i += 1) {
      data[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / context.sampleRate);
    }
    return play(data);
  };
  // Index ramp (-(base + 1), -(base + 2), ...): exact through capture at 16 kHz.
  window.__playRamp = (samples, base) => play(Float32Array.from(
    { length: samples }, (_, i) => -(base + 1 + i) / 32768,
  ));
  window.__contextRate = context.sampleRate;
})();"""

# Times the stop commands and every `done` where the page and worker exchange them.
_TIME_STOPS: Final = """() => {
  window.__stops = [];
  window.__dones = [];
  window.__captureOrder = [];
  const channel = window.__rtc.channel();
  const send = channel.send.bind(channel);
  const native = Boolean(captureGraph.ledger);
  channel.send = raw => {
    const message = JSON.parse(raw);
    if (message.type === 'audio_turn' && message.phase === 'begin') {
      window.__captureOrder.push(['begin', message.turn_id]);
    }
    const sent = send(raw);
    if (native && message.type === 'audio_turn' && message.phase === 'end' && message.seq === 1) {
      // A server receipt arrives in a later task than the local send.
      setTimeout(() => window.__rtc.deliver({type:'audio_turn_ack',
        turn_id:message.turn_id,status:'rejected',reason:'empty'}),0);
    }
    return sent;
  };
  if (native) {
    const worker = captureGraph.worker;
    const post = worker.postMessage.bind(worker);
    worker.postMessage = (command,...args) => {
      if (command.type === 'release') {
        window.__stops.push({run:command.id,at:performance.now()});
      }
      return post(command,...args);
    };
    const transfers = new Map();
    worker.addEventListener('message',({data})=>{
      if (data.type === 'effect-start' && ['publication','draft'].includes(data.effect.type)) {
        transfers.set(data.id,data.effect);
      } else if (data.type === 'effect-end' && transfers.has(data.id)) {
        const effect=transfers.get(data.id);
        transfers.delete(data.id);
        const proved=effect.type==='publication';
        window.__dones.push({run:effect.id,at:performance.now(),
          tail:proved ? 'confirmed' : 'unconfirmed',
          tailBy:proved ? 'data' : effect.reason});
        window.__captureOrder.push(['done',effect.id]);
      }
    }, {capture:true});
    return;
  }
  const post = captureGraph.post.bind(captureGraph);
  captureGraph.post = (command) => {
    if (command.cmd === "stop") {
      window.__stops.push({ run: command.run, at: performance.now() });
    }
    return post(command);
  };
  const deliver = captureGraph.worker.onmessage;
  captureGraph.worker.onmessage = event => {
    if (event.data?.done) {
      window.__dones.push({ at: performance.now(), ...event.data });
      window.__captureOrder.push(['done', event.data.run]);
    }
    deliver.call(captureGraph.worker, event);
  };
}"""

# One held turn per entry of `speech`: press, wait `leadMs` (300 ms by default),
# speak, release 100 ms after it ends. A microphone that stops delivering does so
# with the speech, and is back 200 ms before the next.
_HOLDS: Final = """async ({ speech, gapMs }) => {
  const dispatch = (type, detail = {}) => document.dispatchEvent(
    new CustomEvent(type, { detail }),
  );
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  for (const [index, say] of speech.entries()) {
    if (index) await wait(gapMs);
    dispatch("therapy:voice-arm");
    dispatch("therapy:voice-start", { mode: "hold" });
    await wait((say.leadMs ?? 300) - 200);
    if (window.__stopsDelivering) await window.__deliver(true);
    await wait(200);
    if (say.kind === "tone") await window.__playTone(say.seconds);
    else await window.__playRamp(say.samples, say.base);
    // The microphone hands over its last frame first.
    await wait(30);
    if (window.__stopsDelivering) window.__deliver(false);
    await wait(70);
    dispatch("therapy:voice-end", { cancelled: false });
  }
  return { contextRate: window.__contextRate };
}"""

_STOP_REPORTS: Final = """() => window.__stops.map((stop) => {
  const done = window.__dones.find((item) => item.run === stop.run) ?? null;
  return { stop, done, doneAfterStopMs: done ? done.at - stop.at : null };
})"""


def _open(app: AppHarness, *, rate: int | None, keep_alive: bool) -> None:
    script = _MICROPHONE.replace("RATE", "null" if rate is None else str(rate))
    app.page.add_init_script(
        script.replace("KEEP_ALIVE", "true" if keep_alive else "false")
    )
    app.reopen()
    go_live(app)
    app.page.evaluate(_TIME_STOPS)


def _stop_reports(app: AppHarness, count: int, timeout: int = WAIT_MS) -> list[dict[str, object]]:
    app.page.wait_for_function(
        """(count) => window.__stops.length >= count && window.__stops.every(
            (stop) => window.__dones.some((done) => done.run === stop.run)
        )""",
        arg=count,
        timeout=timeout,
    )
    return cast("list[dict[str, object]]", app.page.evaluate(_STOP_REPORTS))


def _native_draft(app: AppHarness, turn_id: str) -> dict[str, object]:
    return cast("dict[str, object]", app.page.evaluate("""id => {
      const {record}=captureRecoveryStore.items().find(({record})=>record.id===id);
      return {turn_id:record.id,pcm:Array.from(record.effect.pcm),
        capture_unconfirmed:record.effect.disposition==='unsent-incomplete'};
    }""", turn_id))


def _assert_audio_was_kept_off_wire(app: AppHarness, ids: list[str], evidence: str) -> None:
    messages = [message for message in app.sent_on_every_peer() if message.get("type") == "audio_turn"]
    expected = [(turn_id, phase, seq) for turn_id in ids
                for phase, seq in (("begin", 0), ("end", 1))]
    assert [(message["turn_id"], message["phase"], message["seq"])
            for message in messages] == expected, evidence
    assert all("pcm" not in message for message in messages), evidence


@pytest.mark.mstp
@pytest.mark.parametrize("rate", [None, 16_000], ids=["default-rate", "16k"])
def test_a_continuous_microphone_has_its_stop_placed_from_data(
    app: AppHarness, rate: int | None
) -> None:
    """Confirmed by a frame read past the stop, within M + slack (400 ms)."""
    _open(app, rate=rate, keep_alive=True)
    held = app.page.evaluate(
        _HOLDS, {"speech": [{"kind": "tone", "seconds": 0.6}], "gapMs": 0}
    )
    [report] = _stop_reports(app, 1)
    evidence = json.dumps({"rate": rate, "held": held, **report}, sort_keys=True)
    print(f"STOP_PLACED_FROM_DATA {evidence}", flush=True)
    done = cast("dict[str, object]", report["done"])
    assert done["tail"] == "confirmed", evidence
    assert done["tailBy"] == "data", evidence
    assert cast("float", report["doneAfterStopMs"]) <= _PLACED_FROM_DATA_MS, evidence
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        app.page.wait_for_function("""() => (window.__rtc.channel()?.sent ?? []).map(JSON.parse)
          .some(m=>m.type==='audio_turn' && m.phase==='end')""", timeout=3000)
        (pcm,) = wire_turns(app).values()
        assert any(pcm), evidence


@pytest.mark.mstp
def test_a_microphone_that_stops_delivering_waits_out_the_timeout_and_keeps_every_frame(
    app: AppHarness,
) -> None:
    """Unconfirmed at the release deadline; the whole ramp is kept, then posted by the outbox."""
    _open(app, rate=16_000, keep_alive=False)
    _spy_on_retained_drafts(app)
    deliveries = _Deliveries(app)
    held = app.page.evaluate(
        _HOLDS,
        {
            "speech": [{"kind": "ramp", "samples": _RAMP_SAMPLES, "base": 0}],
            "gapMs": 0,
        },
    )
    [report] = _stop_reports(app, 1, _DEADLINE_TO_MS + WAIT_MS)
    (turn_id,) = wire_turn_order(app)
    (draft,) = _retained_drafts(app)
    turn = cast("list[int]", draft["pcm"])
    evidence = json.dumps(
        {"held": held, **report, "samples": len(turn)}, sort_keys=True
    )
    print(f"STOP_WAITS_OUT_THE_TIMEOUT {evidence}", flush=True)
    done = cast("dict[str, object]", report["done"])
    assert done["tail"] == "unconfirmed", evidence
    waited = cast("float", report["doneAfterStopMs"])
    assert _DEADLINE_FROM_MS <= waited <= _DEADLINE_TO_MS, evidence
    assert_whole_ramp(turn, 0, _RAMP_SAMPLES)
    assert draft["id"] == turn_id, evidence
    assert draft["disposition"] == "unsent-incomplete", evidence
    assert wire_turns(app) == {}, evidence
    _assert_audio_was_kept_off_wire(app, [turn_id], evidence)
    assert app.page.evaluate("(id) => !audioTurnOutbox.has(id)", turn_id), evidence
    _assert_sent_by_the_outbox(app, deliveries, draft, turn)


@pytest.mark.mstp
def test_a_turn_pressed_behind_a_stop_waiting_out_its_timeout_arrives_whole_after_it(
    app: AppHarness,
) -> None:
    """Re-pressed 300 ms after the release, silent until turn 1 has waited out its
    deadline: turn 2's begin waits for it, then both whole ramps are kept."""
    with capture_clock_observation(
        app,
        "test_a_turn_pressed_behind_a_stop_waiting_out_its_timeout_arrives_whole_after_it",
    ):
        _open(app, rate=16_000, keep_alive=False)
        _spy_on_retained_drafts(app)
        deliveries = _Deliveries(app)
        held = app.page.evaluate(
            _HOLDS,
            {
                "speech": [
                    {"kind": "ramp", "samples": _RAMP_SAMPLES, "base": 0},
                    {
                        "kind": "ramp",
                        "samples": _RAMP_SAMPLES,
                        "base": _SECOND_RAMP_BASE,
                        # A frame read past turn 1's stop would confirm it from data.
                        "leadMs": _DEADLINE_TO_MS,
                    },
                ],
                "gapMs": 300,
            },
        )
        reports = _stop_reports(app, 2, _DEADLINE_TO_MS + WAIT_MS)
        order = wire_turn_order(app)
        kept = _retained_drafts(app)
        evidence = json.dumps(
            {
                "held": held,
                "reports": reports,
                "order": order,
                "kept": [(draft["id"], draft["disposition"], len(cast("list[int]", draft["pcm"]))) for draft in kept],
            },
            sort_keys=True,
        )
        print(f"TURN_BEHIND_A_WAITING_STOP {evidence}", flush=True)
        assert len(order) == 2, evidence
        assert cast("float", reports[0]["doneAfterStopMs"]) >= _DEADLINE_FROM_MS, (
            f"turn 1 did not wait out its deadline, so nothing was held behind it: {evidence}"
        )
        first, second = order
        events = app.page.evaluate("() => window.__captureOrder")
        first_run = cast("dict[str, object]", reports[0]["stop"])["run"]
        assert events.index(["done", first_run]) < events.index(["begin", second]), (
            evidence
        )
        _assert_audio_was_kept_off_wire(app, [first, second], evidence)
        assert [draft["id"] for draft in kept] == [first, second], evidence
        assert all(draft["disposition"] == "unsent-incomplete" for draft in kept), evidence
        assert app.page.evaluate("() => audioTurnOutbox.size === 0"), evidence
        assert_whole_ramp(cast("list[int]", kept[0]["pcm"]), 0, _RAMP_SAMPLES)
        assert_whole_ramp(cast("list[int]", kept[1]["pcm"]), _SECOND_RAMP_BASE, _RAMP_SAMPLES)
        app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=WAIT_MS)
        assert [path.rsplit("/", 1)[-1] for path, _ in deliveries.posted] == [first, second]


@WORKLET_ONLY
@pytest.mark.parametrize("default_rate", [False, True], ids=["16k", "default-rate"])
def test_worklet_continuous_microphone_seals_from_rendered_tail(
    app: AppHarness, default_rate: bool,
) -> None:
    if default_rate:
        app.page.add_init_script(RAMP_MICROPHONE.replace(
            "new AudioContext({ sampleRate: RATE })", "new AudioContext()", 1,
        ))
        app.page.add_init_script(RAMP_IN_THE_CAPTURE_CONTEXT)
        app.reopen()
    else:
        open_worklet_ramp(app)
    connect_worklet_ramp(app)
    assert app.page.evaluate("() => window.__rampMic.input.context.sampleRate") == 16_000
    if not default_rate:
        assert app.page.evaluate("() => window.__rampMic.context.sampleRate") == 16_000
    hold(app)
    wait_for_phase(app, "begin")
    play(app, _RAMP_SAMPLES, 0)
    app.page.evaluate("""() => {
      document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail:{cancelled:false}}));
    }""")
    wait_for_phase(app, "end", timeout=_PLACED_FROM_DATA_MS)
    [pcm] = wire_turns(app).values()
    assert_whole_ramp(pcm, 0, _RAMP_SAMPLES)
    report = app.page.evaluate("""() => __captureLedger.workers.flatMap(w => w.effects)
        .filter(e => e.type === "sealed")""")
    assert len(report) == 1, report


_STARVED_INPUT_OBSERVER: Final = """import {TurnLedger as Shipped} from "./turn-ledger.js?shipped";
export * from "./turn-ledger.js?shipped";
const input = {events:[], drafts:[]}, sources = new Map();
export class TurnLedger extends Shipped {
  accept(event) {
    const {type,id,source,rate,frameEpoch,sourceEpoch,frameMapping,frameBlocks} = event;
    const sequence = input.events.length + 1;
    if(type==='read')sources.set(source,{frameEpoch,sourceEpoch});
    const sourceIdentity=sources.get(source)??null;
    input.events.push({type,id,source,rate,frameEpoch,sourceEpoch,sequence,sourceIdentity,
      frameMapping:frameMapping ? {...frameMapping} : null,
      frameBlocks:frameBlocks?.map(block=>({...block})) ?? null});
    const effects = super.accept(event);
    for (const effect of effects) if (effect.type === 'draft') {
      input.drafts.push({id:effect.id,sequence,trigger:type});
    }
    if (type === 'eof' || effects.some(effect=>effect.type==='draft'))
      self.postMessage({type:'__starvedFrameInput',input});
    return effects;
  }
}
"""


def _observe_starved_frame_input(app: AppHarness) -> None:
    app.page.context.route('**/capture-v62/turn-ledger.js', lambda route: (
        route.fallback() if '?' in route.request.url else route.fulfill(
            content_type='application/javascript', body=_STARVED_INPUT_OBSERVER,
        )
    ))
    app.page.add_init_script("""(() => {
      window.__starvedFrameInputs = [];
      const Worker = window.Worker;
      window.Worker = new Proxy(Worker,{construct(target,args){
        const worker = Reflect.construct(target,args,target);
        const index = window.__starvedFrameInputs.push(null)-1;
        worker.addEventListener('message',({data})=>{
          if(data.type==='__starvedFrameInput')window.__starvedFrameInputs[index]=data.input;
        });
        return worker;
      }});
    })()""")


def _starved_frame_evidence(app: AppHarness, turn: str) -> dict[str, object]:
    return cast("dict[str, object]", app.page.evaluate("""turn => {
      RESOLVED_INPUT_HELPER
      const input = window.__starvedFrameInputs.find(record=>record?.events.some(
        event=>event.type==='arm' && event.id===turn));
      if(!input)return {pending:true};
      const release=input.events.find(event=>event.type==='release' && event.id===turn);
      const end=resolved_mapping(release?.frameMapping,input.events);
      const reads=input.events.filter(event=>event.type==='read' && event.frameEpoch===end?.epoch
        && event.sourceEpoch===end?.sourceEpoch);
      const source=reads[0]?.source;
      const terminal=input.events.find(event=>event.type==='eof' && event.source===source);
      const draft=input.drafts.find(event=>event.id===turn);
      const blocks=reads.flatMap(event=>event.frameBlocks??[]);
      return {source,epoch:end?.epoch,sourceEpoch:end?.sourceEpoch,
        eofEpoch:terminal?.sourceIdentity?.frameEpoch,eofSourceEpoch:terminal?.sourceIdentity?.sourceEpoch,
        eofSequence:terminal?.sequence??null,draftSequence:draft?.sequence??null,
        draftTrigger:draft?.trigger,endLow:end?.frameLow,lowerKnown:end?.lowerKnown,
        minimumEnd:Number.isSafeInteger(end?.frameLow) ? end.frameLow+Math.ceil(reads[0].rate*.100) : null,
        deliveredEnd:blocks.length ? Math.max(...blocks.map(block=>block.firstFrame+block.length)) : null};
    }""".replace("RESOLVED_INPUT_HELPER", RESOLVED_MAPPING_JS), turn))


def _suspend_render_after_ramp(app: AppHarness, base: int) -> float:
    play(app, _RAMP_SAMPLES, base)
    return cast("float", app.page.evaluate("""async () => {
      const ctx = window.__rampMic.input.context;
      captureGraph.ledger.renderNode.port.postMessage({flush:true});
      await new Promise(resolve => setTimeout(resolve, 80));
      await ctx.suspend();
      const at = performance.now();
      document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail:{cancelled:false}}));
      return at;
    }"""))


def _wait_for_starved_draft(app: AppHarness, turn: str, at: float, base: int) -> None:
    app.page.wait_for_function(
        "id => captureRecoveryStore.items().some(({record}) => record.id === id)",
        arg=turn, timeout=_TIMEOUT_TO_MS,
    )
    elapsed = cast("float", app.page.evaluate("at => performance.now() - at", at))
    draft = _native_draft(app, turn)
    assert elapsed <= _TIMEOUT_TO_MS, elapsed
    frame_input = _starved_frame_evidence(app, turn)
    assert frame_input.get("eofSequence") is not None, frame_input
    assert frame_input["eofEpoch"] == frame_input["epoch"], frame_input
    assert frame_input["eofSourceEpoch"] == frame_input["sourceEpoch"], frame_input
    assert cast("int", frame_input["eofSequence"]) <= cast("int", frame_input["draftSequence"]), frame_input
    assert frame_input["lowerKnown"] is not False, frame_input
    assert cast("int", frame_input["minimumEnd"]) > cast("int", frame_input["deliveredEnd"]), frame_input
    assert draft["capture_unconfirmed"] is True, draft["capture_unconfirmed"]
    assert_whole_ramp(cast("list[int]", draft["pcm"]), base, _RAMP_SAMPLES)


@WORKLET_ONLY
def test_worklet_starved_render_waits_then_keeps_every_sample(app: AppHarness) -> None:
    _observe_starved_frame_input(app)
    open_worklet_ramp(app)
    connect_worklet_ramp(app)
    hold(app)
    wait_for_phase(app, "begin")
    [first] = wire_turn_order(app)
    at = _suspend_render_after_ramp(app, 0)
    _wait_for_starved_draft(app, first, at, 0)
    _assert_audio_was_kept_off_wire(app, [first], "starved worklet")
    assert app.page.evaluate("id => !audioTurnOutbox.has(id)", first)


@WORKLET_ONLY
def test_worklet_second_press_behind_starved_tail_keeps_both_in_order(app: AppHarness) -> None:
    _observe_starved_frame_input(app)
    open_worklet_ramp(app)
    connect_worklet_ramp(app)
    hold(app)
    wait_for_phase(app, "begin")
    [first] = wire_turn_order(app)
    at = _suspend_render_after_ramp(app, 0)
    app.page.evaluate("""() => {
      const context = captureGraph.ledger.renderContext;
      window.__resumeStarvedRender = context.resume.bind(context);
      context.resume = async () => {};
    }""")
    app.page.wait_for_timeout(300)
    hold(app)
    assert wire_turn_order(app) == [first]
    _wait_for_starved_draft(app, first, at, 0)
    _assert_audio_was_kept_off_wire(app, [first], "first starved worklet turn")
    app.receive({"type": "audio_turn_ack", "turn_id": first, "status": "rejected", "reason": "empty"})
    app.page.evaluate("() => window.__resumeStarvedRender()")
    wait_for_phase(app, "begin", 2)
    first_on_wire, second = wire_turn_order(app)
    assert first_on_wire == first
    at = _suspend_render_after_ramp(app, _SECOND_RAMP_BASE)
    _wait_for_starved_draft(app, second, at, _SECOND_RAMP_BASE)
    _assert_audio_was_kept_off_wire(app, [first, second], "two starved worklet turns")


@WORKLET_ONLY
@pytest.mark.parametrize("tail_delivered", [False, True], ids=["short", "covered-late-reply"])
def test_worklet_ended_epoch_waits_for_a_late_mapping_only_when_the_tail_can_be_covered(
    static_page: Page, tail_delivered: bool,
) -> None:
    result = static_page.evaluate("""async ({samples,covered}) => {
      const {TurnLedger}=await import('/capture-v62/turn-ledger.js');
      const ledger=new TurnLedger(),effects=[];
      const put=event=>effects.push(...ledger.accept(event));
      const epoch='starved-control',sourceEpoch='starved-source';
      const mapping=(markId,low,high)=>({epoch,sourceEpoch,markId,rate:16000,blockFrames:128,
        lowerKnown:true,frameLow:low,frameHigh:high,mappingPending:high===null,mappingValid:high!==null});
      put({type:'attach',source:1,epoch:'e',frameEpoch:epoch,sourceEpoch,timeKind:'render',
        tailUs:100000,rate:16000,engine:'chromium',baseLatencyUs:0,inputLatencyUs:0});
      put({type:'arm',id:'A',owner:'original',session:'session',mode:'manual',pressUs:0,
        deliveredUs:0,frameMapping:mapping('press',0,0)});
      put({type:'promote',id:'A'});put({type:'policy',id:'A',granted:true});
      const read=(first,end)=>put({type:'read',source:1,rate:16000,frameEpoch:epoch,sourceEpoch,
        pcm:Int16Array.from({length:end-first},(_,i)=>first+i<samples?-(first+i+1):0),
        frameBlocks:Array.from({length:(end-first)/128},(_,i)=>({firstFrame:first+i*128,length:128,present:true})),dropped:0});
      read(0,samples);
      const low=samples+1024,high=low+128;
      const target=high+128+1600;
      const end=Math.ceil(target/128)*128;
      put({type:'release',id:'A',atUs:low*1000000/16000,frameMapping:mapping('release',low,null)});
      if(covered)read(samples,end);
      const deliveredEnd=covered?end:samples;
      put({type:'flush',source:1,reason:'suspend'});
      const afterFlush=effects.filter(effect=>effect.type==='draft').map(effect=>effect.id);
      put({type:'eof',source:1});
      const afterEof=effects.filter(effect=>['draft','publication'].includes(effect.type))
        .map(effect=>({id:effect.id,type:effect.type,pcm:Array.from(effect.pcm??[])}));
      put({type:'frame-mapping',markId:'release',frameMapping:mapping('release',low,high)});
      const outcomes=effects.filter(effect=>['draft','publication'].includes(effect.type))
        .map(effect=>({id:effect.id,type:effect.type,pcm:Array.from(effect.pcm??[])}));
      return {afterFlush,afterEof,outcomes,low,target,end,deliveredEnd};
    }""", {"samples": _RAMP_SAMPLES, "covered": tail_delivered})
    assert result["afterFlush"] == [], result
    if tail_delivered:
        assert result["low"] + 1600 <= result["deliveredEnd"], result
        assert result["afterEof"] == [], result
        assert [(item["id"], item["type"]) for item in result["outcomes"]] == [("A", "publication")], result
        assert result["outcomes"][0]["pcm"] == [-i - 1 for i in range(_RAMP_SAMPLES)] + [0] * (result["end"] - _RAMP_SAMPLES)
    else:
        assert result["low"] + 1600 > result["deliveredEnd"], result
        assert [(item["id"], item["type"]) for item in result["afterEof"]] == [("A", "draft")], result
        assert result["outcomes"] == result["afterEof"], result
        assert result["outcomes"][0]["pcm"] == [-i - 1 for i in range(_RAMP_SAMPLES)]
