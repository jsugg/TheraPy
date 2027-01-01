"""Exercise the versioned capture session with a real worker and dock."""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SETUP = """
const urls = ['capture-session.js', 'voice-dock.js', 'mic-capture-worker.js'];
for (const name of urls) {
  const response = await fetch(`/capture-v62/${name}`);
  if (!(await response.text()).includes('capture-v62')) return {missing: name};
}
const {CaptureSession} = await import('/capture-v62/capture-session.js');
const {mountVoiceDock} = await import('/capture-v62/voice-dock.js');
document.body.innerHTML = `<section id="composer"><button id="mic"></button>
  <button id="hands-free"></button><button id="text-toggle"></button>
  <textarea id="text"></textarea><button id="send"></button></section>`;
const effects = [], journaled = [], sent = [], checkpoints = [], pendingFrames = [], holds = [];
const origin = performance.timeOrigin * 1000;
let policy;
let wake = () => {};
const wait = async predicate => {
  while (!predicate()) await new Promise(resolve => {wake = resolve;});
};
const worker = new Worker('/capture-v62/mic-capture-worker.js', {type:'module'});
const session = new CaptureSession({
  worker, route: () => ({owner:'owner', session:'original-conversation'}),
  admit: () => new Promise(resolve => {policy = resolve;}),
  onEffect: effect => {dock.effect(effect);effects.push(effect);wake();},
  publish: effect => {sent.push(effect);return true;},
  checkpoint: async effect => {checkpoints.push(effect);wake();return true;},
  requestFrame: callback => pendingFrames.push(callback),
});
const dock = mountVoiceDock({
  input: event => {journaled.push(event);session.input(event);},
  holdTimer: fn => {holds.push(fn);return holds.length;},
  clearHoldTimer: () => {},
});
const mic = document.querySelector('#mic');
const sendKey = (type, key, at) => {
  const event = new KeyboardEvent(type, {key, bubbles:true, cancelable:true});
  Object.defineProperty(event, 'timeStamp', {value:at});
  mic.dispatchEvent(event);
};
const sendPointer = (type, id, at) => {
  const event = new PointerEvent(type, {pointerId:id, pointerType:'touch', isPrimary:true, button:0});
  Object.defineProperty(event, 'timeStamp', {value:at});
  mic.dispatchEvent(event);
};
const setFrame = stamp => {for (const callback of pendingFrames.splice(0)) callback(stamp);};
let stream;
session.attach(1, new ReadableStream({start(controller) {stream = controller;}}), () => discardedFrames);
// 440 Hz at -12 dBFS, as PCM16 and as the floats the capture quantizer maps back to it.
const TONE_PCM = i => Math.round(8192 * Math.sin(2 * Math.PI * 440 * i / 16000));
const TONE = i => TONE_PCM(i) < 0 ? TONE_PCM(i) / 0x8000 : (TONE_PCM(i) + 0.5) / 0x7fff;
const read = (first, end, rate = 16000, marker = i => (-i - 1) / 32768, jitterUs = 0) => {
  stream.enqueue(new AudioData({format:'f32-planar', sampleRate:rate, numberOfFrames:end-first,
    numberOfChannels:1, timestamp:Math.round(first*1e6/rate) + jitterUs,
    data:Float32Array.from({length:end-first}, (_, i)=>marker(first + i))}));
};
await wait(() => effects.some(effect => effect.type === 'ready'));
"""


def run_ledger_session(
    page: Page,
    body: str,
    width_us: int = 0,
    *,
    counter: bool = False,
    late_clock: bool = False,
) -> object:
    return page.evaluate(f"""async () => {{
      let discardedFrames = {"0" if counter else "null"};
      {_SETUP}
      const evidence = () => session.evidence({{lowerUs:origin, upperUs:origin+{width_us}}});
      {"evidence();" if not late_clock else ""}
      try {{
        return await Promise.race([
          (async () => {{ {body} }})(),
          new Promise((_,reject) => setTimeout(() => reject(Error('capture effects timed out')), 4000)),
        ]);
      }} finally {{session.close();dock.close();}}
    }}""")


@pytest.mark.parametrize("late_clock", [False, True], ids=["early-clock", "late-clock"])
def test_original_9600_idle_samples_are_outside_the_hands_free_look_back(
    static_page: Page,
    late_clock: bool,
) -> None:
    assert run_ledger_session(
        static_page,
        """
      session.input({type:'arm', id:'onset', mode:'auto', source:1, nativeUs:1000000, deliveredUs:origin+1000000});
      session.input({type:'promote', id:'onset', mode:'hands-free'});
      policy(true);
      for (let first=0; first<19200; first+=160) {
        read(first,first+160,16000,()=>first<9600 ? -1/32768 : -2/32768);
      }
      session.input({type:'release', id:'onset', atUs:origin+1100000});
      evidence();setFrame(1130);
      await wait(() => effects.some(e=>e.type==='sealed'));
      const pcm=Array.from(sent[0].pcm);
      return {begin:sent[0].first, samples:pcm.length, payload:[...new Set(pcm)]};
    """,
        late_clock=late_clock,
    ) == {"begin": 9600, "samples": 8320, "payload": [-2]}


def test_only_stable_frame_length_tightens_the_clock_margin(static_page: Page) -> None:
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown','Enter',160);holds.shift()();policy(true);
      const frames = [[0,2560,-1],[2560,2880,-2],[2880,3200,-3],[3200,3520,-4],[3520,3840,-5],[3840,4160,-6]];
      for (const [first,end,marker] of frames) read(first,end,16000,()=>marker/32768);
      sendKey('keyup','Enter',240);setFrame(260);
      await wait(() => effects.some(e=>e.type==='sealed'));
      return {widths:effects.filter(e=>e.type==='calibration-width').map(e=>e.widthUs),
        payload:[...new Set(sent[0].pcm)]};
    """,
    ) == {"widths": [80_000], "payload": [-2, -3, -4, -5, -6]}


def test_intact_ramp_maps_through_measured_timestamp_jitter(static_page: Page) -> None:
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown','Enter',500);holds.shift()();policy(true);
      read(0,8000);read(8000,8160,16000,undefined,19651);read(8160,9600);
      sendKey('keyup','Enter',900);
      read(9600,18000);setFrame(940);
      await wait(() => effects.some(e=>e.type==='sealed'||e.type==='fault'));
      const [sealed] = sent;
      const timing = performance.getEntriesByName('capture.continuity','mark').at(-1)?.detail;
      return {faults:effects.filter(e=>e.type==='fault').map(e=>e.reason), first:sealed?.pcm[0],
        count:sealed?.pcm.length,last:sealed?.pcm.at(-1),timing};
    """,
        counter=True,
    ) == {
        "faults": [],
        "first": -8001,
        "count": 6720,
        "last": -14720,
        "timing": {"continuity": "confirmed", "discardedFrames": 0, "gaps": 0},
    }


@pytest.mark.mstp
def test_native_worker_exports_the_observed_label_gap_duration(static_page: Page) -> None:
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown', 'Enter', 3); holds.shift()(); policy(true);
      for(let first=0; first<16000; first+=640) {
        if(first !== 1280) read(first,first+640);
      }
      sendKey('keyup', 'Enter', 400); setFrame(440);
      await wait(() => effects.some(e => e.type === 'draft' || e.type === 'sealed'));
      const effect = effects.find(e => e.name === 'capture.continuity');
      const timing = performance.getEntriesByName('capture.continuity','mark').at(-1)?.detail;
      return {gaps:effect?.gaps, duration:effect?.labelGapUs, timing,
        outcomes:effects.filter(e => e.type === 'draft' || e.type === 'sealed').map(e => e.type)};
    """,
    ) == {
        "gaps": 1,
        "duration": 40_000,
        "timing": {"continuity": "unconfirmed", "discardedFrames": None, "gaps": 1, "labelGapUs": 40_000},
        "outcomes": ["draft"],
    }


def test_worker_owns_enter_release_while_mic_policy_is_pending(
    static_page: Page,
) -> None:
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown','Enter',500);
      holds.shift()();
      sendKey('keyup',' ',700);
      sendKey('keyup','Enter',1100);
      read(0,8000);read(8000,23000);
      setFrame(1120);
      await wait(() => effects.some(effect => effect.type === 'armed'));
      const beforeGrant = sent.length;
      policy(true);
      await wait(() => effects.some(effect => effect.type === 'sealed'));
      const [proposal] = sent;
      const [arm, move, release] = journaled;
      return {events:journaled.map(e=>e.type), sameId:arm.id===move.id&&arm.id===release.id,
        press:arm.pressUs-origin, release:release.atUs-origin, beforeGrant,
        samples:proposal.pcm.length, edges:[proposal.pcm[0],proposal.pcm.at(-1)],
        session:proposal.session};
    """,
    ) == {
        "events": ["arm", "promote", "release"],
        "sameId": True,
        "press": 500000,
        "release": 1100000,
        "beforeGrant": 0,
        "samples": 9920,
        "edges": [-8001, -17920],
        "session": "original-conversation",
    }


def test_old_mic_policy_reply_keeps_a_newer_pointer_arm(static_page: Page) -> None:
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown','Enter',500);holds.shift()();sendKey('keyup','Enter',800);
      const first = journaled.find(event=>event.type==='arm').id;
      const firstPolicy = policy;
      sendPointer('pointerdown',3,810);holds.shift()();
      firstPolicy(false);
      await wait(() => effects.some(effect=>effect.type==='not-recorded' && effect.id===first
        && effect.reason==='sender_not_ready'));
      sendPointer('pointerup',3,1000);
      const second = journaled.filter(e=>e.id===journaled.at(-1).id);
      return {types:second.map(e=>e.type), at:second.at(-1).atUs-origin};
    """,
    ) == {"types": ["arm", "promote", "release"], "at": 1000000}


def test_hands_free_uses_native_onset_and_silence_even_if_reads_overtake_policy(
    static_page: Page,
) -> None:
    assert run_ledger_session(
        static_page,
        """
      document.querySelector('#hands-free').click();
      read(0,6400,16000,()=>0);read(6400,8800,16000,TONE);
      read(8800,28000,16000,()=>0);
      await wait(() => effects.some(effect => effect.edge === 'endpoint'));
      const before = sent.length;
      setFrame(1800);policy(true);
      await wait(() => effects.some(effect => effect.type === 'sealed'));
      const [proposal] = sent;
      const said = i => i >= 6400 && i < 8800 ? TONE_PCM(i) : 0;
      return {before, edges:effects.filter(e=>e.type==='detector').map(e=>[e.edge,e.nativeUs]),
        selected:[proposal.first,proposal.end],
        voiced:proposal.pcm.length === proposal.end - proposal.first
          && proposal.pcm.every((s, j) => s === said(proposal.first + j))};
    """,
    ) == {
        "before": 0,
        "edges": [["onset", 450000], ["endpoint", 1750000]],
        "selected": [800, 28000],
        "voiced": True,
    }


def test_b4_indexed_onset_cannot_replace_a_pending_manual_press(
    static_page: Page,
) -> None:
    assert run_ledger_session(
        static_page,
        """
      document.querySelector('#hands-free').click();
      sendKey('keydown','Enter',90);
      read(0,1600,16000,()=>0);read(1600,4000,16000,TONE);
      await wait(() => effects.some(effect => effect.edge === 'onset'));
      holds.shift()();
      return journaled.filter(e=>['arm','promote'].includes(e.type)).map(e=>[e.type,e.mode]);
    """,
    ) == [["arm", "manual"], ["promote", "hold"]]


@pytest.mark.parametrize("rate", [44100, 48000])
def test_worker_resamples_only_within_a_sealed_span_and_packetizes_its_output(
    static_page: Page, rate: int
) -> None:
    assert run_ledger_session(
        static_page,
        f"""
      const rate = {rate};
      const first = rate / 2;
      const end = first + rate * 3;
      const marker = i => i < first || i >= end + rate / 50 + 1 || i === first + 1500 ? -0.5 : 0;
      sendKey('keydown','Enter',500);holds.shift()();sendKey('keyup','Enter',3500);
      for (let at = 0; at < end + 3000;) {{
        const next = Math.min(at + 9701, end + 3000);
        read(at,next,rate,marker);at=next;
      }}
      setFrame(3510);policy(true);
      await wait(() => effects.some(effect => effect.type === 'sealed'));
      const [proposal] = sent;
      const zeros = samples => samples.every(value=>value===0);
      return {{rate:proposal.rate, nativeRate:proposal.nativeRate, samples:proposal.pcm.length,
        nonzero:proposal.pcm.some(sample=>sample!==0), quietEdges:
          zeros(proposal.pcm.slice(0,100)) && zeros(proposal.pcm.slice(-100)),
        endInAllowance:proposal.end >= end + rate / 50 && proposal.end <= end + rate / 50 + 1}};
    """,
    ) == {
        "rate": 16000,
        "nativeRate": rate,
        "samples": 48320,
        "nonzero": True,
        "quietEdges": True,
        "endInAllowance": True,
    }


def test_b1_worker_ready_disarms_the_startup_timer_even_after_the_graph_is_parked(
    static_page: Page,
) -> None:
    result: object = static_page.evaluate("""async () => {
      const url = '/capture-v62/capture-graph.js';
      if (!(await (await fetch(url)).text()).includes('export class CaptureGraph')) return {missing:'native graph'};
      const {CaptureGraph} = await import(url);
      const effects = [];
      let wake = () => {}, stream, calibrate, startup;
      let stops = 0, clones = 0, cleared = false;
      const origin = performance.timeOrigin * 1000;
      const wait = async predicate => {while (!predicate()) await new Promise(resolve=>{wake=resolve;});};
      const graph = new CaptureGraph({
        route: () => ({owner:'owner',session:'conversation'}), admit: () => true,
        onEffect: effect => {effects.push(effect);wake();}, publish: () => {throw Error('unreleased draft published');},
        timers: {start: fn => {startup=fn;return 1;}, clear: () => {cleared=true;}},
        createProcessor: () => ({readable:new ReadableStream({start(c) {stream=c;}})}),
        acquireClock: () => ({promise:new Promise(resolve=>{calibrate=resolve;}),release(){}}),
      });
      const track = {readyState:'live', clone() {
        clones++;
        return {readyState:'live',stop() {stops++;this.readyState='ended';stream.close();}};
      }};
      const audio = {getAudioTracks: () => [track]};
      try {
        return await Promise.race([(async () => {
          graph.input({type:'arm',id:'A',mode:'manual',pressUs:origin,deliveredUs:origin});
          graph.input({type:'promote',id:'A',mode:'hold'});
          const first = graph.attach(audio);
          const second = graph.attach(audio);
          stream.enqueue(new AudioData({format:'f32-planar',sampleRate:16000,numberOfFrames:160,
            numberOfChannels:1,timestamp:0,data:new Float32Array(160).fill(-1/32768)}));
          graph.park(origin+10000);
          const parkedBeforeReady = !effects.some(e=>e.type==='ready');
          await wait(() => effects.some(e=>e.type==='source-ended'));
          startup();
          calibrate({lowerUs:origin,upperUs:origin});
          await wait(() => effects.some(e=>e.type==='draft'));
          const draft = effects.find(e=>e.type==='draft');
          return {parkedBeforeReady,clones,stops,cleared,same:first===second,
            pcm:draft.pcm.length,last:draft.pcm.at(-1), faults:effects.filter(e=>e.type==='fault').length};
        })(), new Promise((_,reject)=>setTimeout(()=>reject(Error('parked reader timed out')),4000))]);
      } finally {graph.close();}
    }""")
    assert result == {
        "parkedBeforeReady": True,
        "clones": 1,
        "stops": 1,
        "cleared": True,
        "same": True,
        "pcm": 160,
        "last": -1,
        "faults": 0,
    }


def test_terminal_coarse_clock_drafts_the_one_draft_span_and_its_bound(
    static_page: Page,
) -> None:
    """A fault parks the hold on a 200 ms clock: the draft runs from the press's earliest mapping to the
    park's latest plus the allowance, [4800, 14720), and records that overrun bound (lead ruling 13)."""
    result: object = static_page.evaluate("""async () => {
      const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
      const origin = performance.timeOrigin * 1000;
      const events = [];
      let stream, refuse, wake = () => {};
      const wait = async predicate => {while (!predicate()) await new Promise(resolve=>{wake=resolve;});};
      const graph = new CaptureGraph({
        route: () => ({owner:'owner',session:'session'}), admit: () => true,
        acquireClock: () => ({promise:new Promise((_,reject)=>{refuse=reject;}),release(){}}),
        createProcessor: () => ({readable:new ReadableStream({start(c){stream=c;}})}),
        onEffect(effect) {
          events.push(effect);wake();
          if (effect.type==='fault') graph.park(origin+900000);
        },
        publish() {throw Error('unreleased capture reached the sender');},
      });
      const track = {readyState:'live',clone:()=>({stop(){stream.close();}})};
      let timeout;
      try {
        return await Promise.race([(async () => {
          graph.attach({getAudioTracks:()=>[track]});
          graph.input({type:'arm',id:'a',mode:'manual',pressUs:origin+500000,deliveredUs:origin+500000});
          graph.input({type:'promote',id:'a',mode:'hold'});
          stream.enqueue(new AudioData({format:'f32-planar',sampleRate:16000,numberOfFrames:16000,
            numberOfChannels:1,timestamp:0,data:Float32Array.from({length:16000},(_,i)=>(-i-1)/32768)}));
          await wait(()=>events.some(e=>e.type==='admitted') && events.some(e=>e.type==='level'));
          refuse(Object.assign(Error('capture_clock_uncertain'),{lowerUs:origin,upperUs:origin+200000}));
          await wait(()=>events.some(e=>e.type==='draft'));
          const draft = events.find(e=>e.type==='draft');
          return {edges:[draft.pcm?.[0]??null,draft.pcm?.at(-1)??null],count:draft.pcm?.length??0,
            bound:draft.overrunBoundUs??null};
        })(), new Promise((_,reject)=>{timeout=setTimeout(()=>reject(Error('coarse draft timed out')),6500);})]);
      } finally {clearTimeout(timeout);graph.close();}
    }""")
    # Clock width (200 ms) plus the allowance (20 ms).
    assert result == {"edges": [-4801, -14720], "count": 9920, "bound": 220000}


def test_late_touch_diagnostic_reaches_the_page_without_capture_content(
    static_page: Page,
) -> None:
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown','Enter',800);holds.shift()();sendKey('keyup','Enter',1000);
      read(0,18000);setFrame(1040);policy(true);
      await wait(() => effects.some(e=>e.type==='sealed'));
      session.input({type:'late-input',id:'next',mode:'manual',input:'touch',
        pressUs:origin+1005000,deliveredUs:origin+1203000});
      await wait(() => effects.some(e=>e.name==='capture.successor_after_publish'));
      return performance.getEntriesByName('capture.successor_after_publish','mark').map(e=>e.detail);
    """,
        width_us=20000,
    ) == [{"deliveryDelayUs": 198000, "contestedWidthUs": 15000, "zoneWidthUs": 35000}]


def test_worker_checkpoints_an_incomplete_turn_without_waiting_for_its_release(
    static_page: Page,
) -> None:
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown','Enter',100);holds.shift()();policy(true);
      read(0,8000);
      await wait(() => checkpoints.length===1);
      const first = checkpoints[0];
      return {before:sent.length,granted:first.granted,release:first.releaseUs,epoch:typeof first.epoch,
        range:[first.raw.first,first.raw.end],samples:[first.raw.pcm[0],first.raw.pcm.at(-1)]};
    """,
    ) == {
        "before": 0,
        "granted": True,
        "release": None,
        "epoch": "string",
        "range": [1600, 8000],
        "samples": [-1601, -8000],
    }


def test_opening_text_composer_preserves_held_recording_as_draft(
    static_page: Page,
) -> None:
    """Clicking #text-toggle during a held press ends it as a draft without freezing the session.

    The dock stamps the click from the page clock, so the press, the audio and the frame barrier
    are placed on that clock too: the click always falls after the press, whatever the host's speed.
    """
    result = run_ledger_session(
        static_page,
        """
      const sample = ms => Math.round(ms * 16);
      const pressMs = Math.ceil(performance.now());
      sendPointer('pointerdown', 1, pressMs);
      holds.shift()();
      policy(true);
      let readTo = sample(pressMs + 200);
      read(0, readTo, 16000, () => -1 / 32768);
      await wait(() => effects.some(e => e.type === 'admitted'));
      document.querySelector('#text-toggle').click();
      const clickUs = journaled.find(e => e.type === 'draft').atUs - origin;
      const clickMs = clickUs / 1000;
      if (sample(clickMs + 100) > readTo) {
        read(readTo, sample(clickMs + 100), 16000, () => -1 / 32768);
        readTo = sample(clickMs + 100);
      }
      setFrame(clickMs + 50);
      await wait(() => effects.some(e => e.type === 'draft'));
      const draft = effects.find(e => e.type === 'draft');
      // A subsequent recording still works because the session was not frozen.
      const nextMs = clickMs + 100;
      sendPointer('pointerdown', 2, nextMs);
      holds.shift()();
      sendPointer('pointerup', 2, nextMs + 200);
      read(readTo, sample(nextMs + 400), 16000, () => -2 / 32768);
      setFrame(nextMs + 250);
      policy(true);
      await wait(() => effects.some(e => e.type === 'sealed'));
      return {
        pressed: mic.getAttribute('aria-pressed'),
        typing: document.querySelector('#composer').classList.contains('typing'),
        draftPositive: draft.pcm.length > 0,
        // The ledger cuts at the first sample at or after each moment.
        cut: [draft.first - sample(pressMs), draft.end - Math.ceil(clickUs * 16 / 1000)],
        draftPayload: [...new Set(draft.pcm)],
        sealedCount: sent.length,
      };
    """,
    )
    assert result == {
        "pressed": "false",
        "typing": True,
        "draftPositive": True,
        "cut": [0, 320],
        "draftPayload": [-1],
        "sealedCount": 1,
    }


@pytest.mark.parametrize(
    "width_us", [40_000, 150_000], ids=["narrow-clock", "wide-clock"]
)
def test_a_composer_draft_keeps_everything_the_clock_cannot_place_after_the_click(
    static_page: Page,
    width_us: int,
) -> None:
    """With a capture clock known only to within `width_us`, the click maps to a span of samples. A
    draft must end at the latest of them, so nothing said before the click is lost, and no more
    than 100 ms past it. A clock wider than the manual margin takes the ledger's unproved cut."""
    result = cast(
        "dict[str, object]",
        run_ledger_session(
            static_page,
            f"""
      const sample = ms => Math.round(ms * 16);
      // Pressed 300 ms ago, so the click comes more than the clock's width after the press.
      const pressMs = Math.ceil(performance.now()) - 300;
      sendPointer('pointerdown', 1, pressMs);
      holds.shift()();
      policy(true);
      let readTo = sample(pressMs + 500);
      read(0, readTo, 16000, () => -1 / 32768);
      await wait(() => effects.some(e => e.type === 'admitted'));
      document.querySelector('#text-toggle').click();
      const clickUs = journaled.find(e => e.type === 'draft').atUs - origin;
      const clickMs = clickUs / 1000;
      read(readTo, Math.max(readTo, sample(clickMs + 400)), 16000, () => -1 / 32768);
      setFrame(clickMs + {width_us} / 1000 + 50);
      await wait(() => effects.some(e => e.type === 'draft' || e.type === 'not-recorded'));
      const draft = effects.find(e => e.type === 'draft');
      // The ledger cuts at the first sample at or after the click, mapped with the earliest offset.
      const latest = Math.ceil(clickUs * 16 / 1000);
      return {{draft: Boolean(draft), pastLatest: draft ? draft.end - latest : null}};
    """,
            width_us=width_us,
        ),
    )
    assert result["draft"] is True, result
    past = cast("int", result["pastLatest"])
    assert past >= 0, ("the draft lost audio said before the click", result)
    assert past <= 1_600, ("the draft ran more than 100 ms past the click", result)


def test_opening_text_composer_disarms_pending_gesture_without_draft(
    static_page: Page,
) -> None:
    """Clicking #text-toggle before a pending press promotes cancels it without a draft."""
    result = run_ledger_session(
        static_page,
        """
      sendPointer('pointerdown', 1, 100);
      document.querySelector('#text-toggle').click();
      await wait(() => effects.some(e => e.type === 'discarded'));
      return {
        pressed: mic.getAttribute('aria-pressed'),
        typing: document.querySelector('#composer').classList.contains('typing'),
        cancelled: journaled.some(e => e.type === 'cancel'),
        drafts: effects.filter(e => e.type === 'draft').length,
      };
    """,
    )
    assert result == {
        "pressed": "false",
        "typing": True,
        "cancelled": True,
        "drafts": 0,
    }


def test_hide_checkpoint_does_not_invalidate_a_released_turn(static_page: Page) -> None:
    """Hide between release and publication, while the last microphone buffers are in flight."""
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown','Enter',160);holds.shift()();policy(true);
      await Promise.resolve();
      for (let first=0; first<3520; first+=160) read(first,first+160);
      sendKey('keyup','Enter',240);
      session.input({type:'flush-checkpoints'});
      for (let first=3520; first<4320; first+=160) read(first,first+160);
      setFrame(260);
      await wait(() => effects.some(e=>e.type==='sealed'));
      return sent.map(({pcm}) => [pcm[0], pcm.at(-1), pcm.length,
        pcm.every((sample,i) => sample === pcm[0] - i)]);
    """,
    ) == [[-2561, -4160, 1600, True]]


def test_hidden_recording_keeps_checkpointing_new_speech(static_page: Page) -> None:
    assert run_ledger_session(
        static_page,
        """
      sendKey('keydown','Enter',100);holds.shift()();policy(true);
      read(0,8000);
      await wait(() => checkpoints.length === 1);
      session.input({type:'flush-checkpoints'});
      read(8000,16000);
      await wait(() => checkpoints.some(c => c.raw.end === 16000));
      const pcm = checkpoints.flatMap(c => Array.from(c.raw.pcm));
      return [pcm.length,pcm.every((sample,i) => sample === -1601-i),sent.length];
    """,
    ) == [14400, True, 0]
