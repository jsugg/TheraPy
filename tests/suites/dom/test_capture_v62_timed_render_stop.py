from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from playwright.sync_api import Page

from tests.suites.dom.capture_stop_timer import assert_stop_timer, observe_stop_timer
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.natural_stop_timing import assert_natural_stop
from tests.suites.dom.natural_stop_timing import (
    natural_stop_timing as natural_stop_timing,
)
from tests.suites.dom.ramp_microphone import hold, wait_for_phase, wire_turns
from tests.suites.dom.render_relay import RESOLVED_MAPPING_JS
from tests.suites.dom.scheduled_render_ramp import DEVICE_RAMP_PERIOD, DEVICE_RAMP_STEP
from tests.suites.dom.test_capture_v62_a_release_then_a_hide_on_the_app_page import (
    KEPT_SPY,
    VoiceTurnPosts,
    assert_kept_turn_let_go,
    kept_drafts,
)
from tests.suites.dom.test_capture_v62_a_released_turn_drains_only_on_proof import (
    _HIDE,  # pyright: ignore[reportPrivateUsage]
    _RELEASE,  # pyright: ignore[reportPrivateUsage]
    _render_clone_stop,  # pyright: ignore[reportPrivateUsage]
    _render_drain,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.worklet_capture import (
    RATE,
    RENDER_QUANTUM,
    assert_render_span,
    connect_worklet_ramp,
    open_worklet_ramp,
    simulate_render_device_rate,
)

pytestmark = pytest.mark.dom


def _observe_timed_stop(
    app: AppHarness, *, stall_at_hide: bool = False, worklet_source: str | None = None,
) -> None:
    source = worklet_source if worklet_source is not None else (
        Path(__file__).resolve().parents[3]
        / 'src/therapy/server/static/capture-v62/render-worklet.js').read_text()
    before = 'out.postMessage({type: "render-batch", protocolVersion:4, sequence:++this.sequence, source: this.sourceId,'
    assert source.count(before) == 1
    source = source.replace(before, """this.port.postMessage({type:'harness-natural-batch',source:this.sourceId,
      pcm:batch.pcm.slice(0,batch.samples),frames:batch.frames.slice(0,batch.filled),
      rawFrames:batch.rawFrames?.slice(0,batch.filled) ?? null,
      lengths:batch.lengths.slice(0,batch.filled),present:batch.present.slice(0,batch.filled),dropped:batch.dropped});
      """ + before)
    if stall_at_hide:
        source = source.replace('this.port.onmessage = ({data}) => {',
                                'this.port.onmessage = ({data}) => { if(data.harnessStall) this.harnessStalled=true;')
        source = source.replace('    if (!this.batcher) return true;',
                                '    if (!this.batcher || this.harnessStalled) return true;')
        app.page.add_init_script("""(() => {
          const dispatch=EventTarget.prototype.dispatchEvent;
          EventTarget.prototype.dispatchEvent=function(event) {
            if(event.type==='visibilitychange' && document.hidden) {
              captureGraph.ledger.renderNode.port.postMessage({harnessStall:true});
            }
            return Reflect.apply(dispatch,this,[event]);
          };
        })()""")
    app.page.context.route('**/capture-v62/render-worklet.js',
                           lambda route: route.fulfill(content_type='application/javascript', body=source))
    app.page.add_init_script("""(() => {
      RESOLVED_INPUT_HELPER
      const byNode=new WeakMap();
      const state=window.__timedStop={active:null,sourceId:null,cloneId:null,turnId:null,
        hiddenAt:null,releaseSample:null,stops:[],effects:[],ackStopped:null,hasHold:false};
      const Node=window.AudioWorkletNode, Worker=window.Worker, stop=MediaStreamTrack.prototype.stop;
      MediaStreamTrack.prototype.stop=function(...args) {
        state.stops.push({id:this.id,at:performance.now()});
        return Reflect.apply(stop,this,args);
      };
      const dispatch=EventTarget.prototype.dispatchEvent;
      EventTarget.prototype.dispatchEvent=function(event) {
        if(event.type==='therapy:voice-start') {
          state.hasHold=true;
          state.active=byNode.get(captureGraph?.ledger?.renderNode)??null;
          state.sourceId=state.active?.source;
          state.cloneId=window.__rampMic.input?.track?.id??window.__captureLedger.clones.at(-1)?.id??null;
          state.turnId=null;
        }
        if(event.type==='visibilitychange' && document.hidden) state.hiddenAt=performance.now();
        if(event.type==='therapy:voice-end') state.releaseSample=window.__rampMic.indexNow();
        return Reflect.apply(dispatch,this,[event]);
      };
      window.AudioWorkletNode=new Proxy(Node,{construct(target,args) {
        const node=Reflect.construct(target,args);
        if(args[1]!=='capture-render')return node;
        const record={rate:args[0].sampleRate,context:args[0],source:null,tailMs:null,
          batches:[],commands:[],receipts:[],ends:[],endReceipts:[],closes:[]};
        byNode.set(node,record);
        const post=node.port.postMessage.bind(node.port);
        node.port.postMessage=(message,...rest)=>{
          if(message?.port) {
            record.source=message.source;record.tailMs=message.tailMs;
            if(state.hasHold && state.active===null && captureGraph?.ledger?.renderNode===node)state.active=record;
            if(state.active===record) {
              state.sourceId??=message.source;
              state.cloneId??=window.__rampMic.input?.track?.id??window.__captureLedger.clones.at(-1)?.id??null;
            }
          }
          if(message?.close) record.closes.push({source:record.source,at:performance.now()});
          if(message?.end || message?.releaseFrames || message?.interruptFrames) {
            record.commands.push({source:message.source??record.source,end:message.end,
              endFrames:message.endFrames,releaseFrames:message.releaseFrames,interruptFrames:message.interruptFrames,at:performance.now()});
          }
          return post(message,...rest);
        };
        node.port.addEventListener('message',({data})=>{
          if(data.type==='frame-mark')record.receipts.push({...data});
          if(data.type==='harness-natural-batch')record.batches.push({source:data.source,
            pcm:Array.from(data.pcm),frames:Array.from(data.frames),rawFrames:data.rawFrames ? Array.from(data.rawFrames) : null,
            lengths:Array.from(data.lengths),
            present:Array.from(data.present),dropped:data.dropped});
          if(data.type==='render-source-ended') {
            record.ends.push(data.source);
            record.endReceipts.push({...data,arrivedMs:performance.now()});
            if(state.active===record && state.sourceId===data.source)setTimeout(()=>{
              state.ackStopped=window.__captureLedger.clones.find(c=>c.id===state.cloneId)?.readyState==='ended';
            },0);
          }
        }); node.port.start(); return node;
      }});
      window.Worker=new Proxy(Worker,{construct(target,args) {
        const worker=Reflect.construct(target,args);
        if(String(args[0]).includes('mic-capture-worker'))worker.addEventListener('message',({data})=>{
          const e=data.effect;
          if(e && ['armed','publication','sealed','draft','not-recorded','source-ended'].includes(e.type)) {
            state.effects.push({type:e.type,id:e.id,source:e.source,first:e.first,end:e.end,
              reason:e.reason,disposition:e.disposition,at:performance.now()});
            if(e.type==='armed' && state.turnId===null)state.turnId=e.id;
          }
        });return worker;
      }});
      state.snapshot=(full=false)=>{
        const record=state.active;
        const batches=(record?.batches??[]).filter(b=>b.source===state.sourceId);
        const resolve=(mapping,source)=>resolved_mapping(mapping,record?.receipts??[],null,source);
        const commands=(record?.commands??[]).filter(c=>c.source===state.sourceId).map(command=>({...command,
          releaseFrames:resolve(command.releaseFrames,command.source),
          interruptFrames:resolve(command.interruptFrames,command.source),
          endFrames:resolve(command.endFrames,command.source)}));
        const release=commands.filter(c=>c.releaseFrames?.mappingValid).at(-1);
        const interrupt=commands.filter(c=>c.interruptFrames?.mappingValid).at(-1);
        const end=commands.filter(c=>c.end && c.endFrames?.mappingValid).at(-1);
        const releaseFrame=release?.releaseFrames.frameHigh??null;
        const hideFrame=interrupt?.interruptFrames.frameHigh??end?.endFrames.frameHigh??null;
        const run=batches.flatMap(batch=>batch.frames.map((first,k)=>({
          first,end:first+batch.lengths[k],present:batch.present[k]})));
        const quantum=at=>at===null?-1:run.findIndex(block=>block.first<=at && at<block.end);
        const after=at=>quantum(at)<0?null:run.length-quantum(at)-1;
        const clone=window.__captureLedger.clones.find(c=>c.id===state.cloneId);
        const stopped=state.stops.find(s=>s.id===state.cloneId);
        const cap=commands.some(c=>c.end && !c.endFrames);
        const ended=record?.endReceipts.find(e=>e.source===state.sourceId);
        const closed=record?.closes.find(e=>e.source===state.sourceId);
        const sealed=state.effects.find(e=>e.id===state.turnId && e.type==='sealed');
        const closedAfterSeal=!!(closed && sealed && ended
          && sealed.at<=closed.at && closed.at<=ended.arrivedMs);
        const releaseBlock=run.find(block=>block.first<=releaseFrame && releaseFrame<block.end);
        const releaseTarget=releaseBlock ? releaseBlock.end+Math.ceil(record.rate/10) : null;
        const releaseEnd=releaseTarget===null ? null : run.find(block=>block.end>=releaseTarget)?.end??null;
        return {following:after(releaseFrame??hideFrame),atRelease:after(releaseFrame),atHide:after(hideFrame),
          closedAfterSeal,closed,sealed,ended,releaseEnd,processedThrough:run.at(-1)?.end??null,
          basis:releaseFrame===null?'hide':'release',releaseQuantum:quantum(releaseFrame)*128,
          hideQuantum:quantum(hideFrame)*128,cap,endObserved:record?.ends.includes(state.sourceId)??false,
          ackStopped:state.ackStopped,elapsed:stopped?.at-state.hiddenAt,clone:clone?.readyState,
          releaseSample:state.releaseSample,stopCount:state.stops.filter(s=>s.id===state.cloneId).length,
          source:state.sourceId,turnId:state.turnId,context:record?.context.state,rate:record?.rate,
          samples:run.length*128,commands:full?commands:undefined,receipts:full?record?.receipts:undefined,
          effects:full?state.effects:undefined,
          input:full?batches.flatMap(b=>b.pcm):undefined,batches:full?batches:undefined};
      };
    })()""".replace("RESOLVED_INPUT_HELPER", RESOLVED_MAPPING_JS))


def _stop_evidence(app: AppHarness) -> dict[str, Any]:
    return app.page.evaluate('() => window.__timedStop.snapshot(true)')


@pytest.mark.parametrize('following', [12, 13])
def test_a_hidden_silent_span_is_proved_by_its_following_quanta(static_page: Page, following: int) -> None:
    replay = Path(__file__).with_name('capture_turn_ledger_r52_hidden_silence.js').read_text()
    static_page.evaluate('''async ({replay, following}) => {
      const {TurnLedger}=await import('/capture-v62/turn-ledger.js');
      (0,eval)('('+replay+')')(TurnLedger,following);
    }''', {'replay': replay, 'following': following})


def _normalized_render_witness(raw: list[int], rate: int) -> np.ndarray:
    """Direct convolution at the witnessed source rate, with zero-padded edges."""
    output_rate = 16_000
    cutoff = 0.9 * (output_rate / rate)
    radius = math.ceil(16 / cutoff)
    out_size = (len(raw) * output_rate + rate // 2) // rate
    positions = np.arange(out_size, dtype=np.int64) * rate
    centers, fractional = np.divmod(positions, output_rate)
    offsets = np.arange(1 - radius, radius + 1, dtype=np.int64)
    distances = offsets[None, :] - fractional[:, None] / output_rate
    phase = math.pi * (1 + distances / radius)
    kernel = cutoff * np.sinc(cutoff * distances) * (0.42 - 0.5 * np.cos(phase) + 0.08 * np.cos(2 * phase))
    kernel /= kernel.sum(axis=1)[:, None]
    padded = np.pad(np.asarray(raw, dtype=np.int16), radius)
    filtered = (padded[centers[:, None] + offsets[None, :] + radius] * kernel).sum(axis=1)
    return np.clip(np.floor(filtered + 0.5), -32768, 32767).astype(np.int16)


def _assert_witnessed_device_pcm(app: AppHarness, pcm: list[int], evidence: dict[str, Any]) -> None:
    press: dict[str, Any] | None = app.page.evaluate("""() => performance.getEntriesByName('capture.frame_mapping')
      .map(mark => mark.detail).find(detail => detail.type === 'arm' && detail.mappingValid)
    """)
    assert press is not None, evidence
    release = next(command["releaseFrames"] for command in reversed(evidence["commands"])
                   if cast(dict[str, Any], command.get("releaseFrames") or {}).get("mappingValid"))
    rate = evidence["rate"]
    raw: dict[int, tuple[list[int], bool]] = {}
    for batch in evidence["batches"]:
        offset = 0
        for start, length, present in zip(batch["frames"], batch["lengths"], batch["present"], strict=True):
            samples = batch["pcm"][offset:offset + length]
            offset += length
            raw[start] = (samples, bool(present))
    blocks = sorted(raw)
    first = max(press["frameLow"], blocks[0])
    release_end = next(start + len(raw[start][0]) for start in blocks
                       if start <= release["frameHigh"] < start + len(raw[start][0]))
    required = release_end + math.ceil(rate / 10)
    tail_end = next(start + len(raw[start][0]) for start in blocks if start + len(raw[start][0]) >= required)
    selected: list[int] = []
    covered = first
    for start in blocks:
        samples, present = raw[start]
        end = start + len(samples)
        if end <= first or start >= tail_end:
            continue
        assert present, (start, covered)
        assert max(start, first) == covered, (covered, start)
        selected.extend(samples[max(0, first - start):])
        covered = end
    assert covered == tail_end
    scheduled = app.page.evaluate("() => window.__rampMic.input.scheduledRamp")
    assert scheduled is not None, evidence
    ramp_start, ramp_end = scheduled["first"], scheduled["first"] + scheduled["samples"]
    assert first <= ramp_start < tail_end, (first, ramp_start, tail_end)
    expected_raw = [
        -((scheduled["base"] + frame - ramp_start) % DEVICE_RAMP_PERIOD + 1) * DEVICE_RAMP_STEP
        if ramp_start <= frame < ramp_end else 0
        for frame in range(first, tail_end)
    ]
    mismatch = next((i for i, (sample, expected_sample) in
                     enumerate(zip(selected, expected_raw, strict=True)) if sample != expected_sample), None)
    assert mismatch is None, (mismatch, first, tail_end, scheduled)
    expected = _normalized_render_witness(expected_raw, rate)
    assert len(pcm) == len(expected), (len(pcm), len(expected), first, tail_end, rate)
    assert np.max(np.abs(np.asarray(pcm, dtype=np.int32) - expected)) <= 1


@pytest.mark.parametrize("device_rate", [RATE, 44_100, 48_000])
@pytest.mark.parametrize('run', [*range(20), pytest.param(20, id='gap-0'),
                                pytest.param(21, id='gap-24'), pytest.param(22, id='gap-200')])
def test_natural_worklet_hides_reach_their_rendered_tail(
    app: AppHarness, run: int, tmp_path: Path, device_rate: int,
    natural_stop_timing: Callable[[], dict[str, Any]],
) -> None:
    app.show_debug_notices()
    shape = ['silent', 'same-task', 'next-task', 'zero-gap'][run % 4] if run < 20 else 'fixed-gap'
    gap_ms = [0, 24, 200][run - 20] if run >= 20 else None
    phase, passed = 'setup', False
    try:
        _observe_timed_stop(app)
        open_worklet_ramp(app, device_rate=device_rate)
        connect_worklet_ramp(app)
        hold(app)
        wait_for_phase(app, 'begin')
        phase = 'input'
        if shape == 'silent':
            start = app.page.evaluate('() => window.__rampMic.input.context.currentTime')
            app.page.wait_for_function('start => window.__rampMic.input.context.currentTime >= start + 0.25', arg=start)
        else:
            app.page.evaluate('() => { void window.__rampMic.play(24000,0); }')
            app.page.wait_for_function('() => window.__rampMic.indexNow() >= 6400')
        phase = 'hide'
        if gap_ms is not None:
            app.page.evaluate('async () => {' + _RELEASE
                              + f'await new Promise(r=>setTimeout(r,{gap_ms}));' + _HIDE + '}')
        elif shape == 'next-task':
            app.page.evaluate('() => {' + _RELEASE + '}')
            app.page.evaluate('() => {' + _HIDE + '}')
        elif shape == 'zero-gap':
            app.page.evaluate('async () => {' + _RELEASE + 'await new Promise(r=>setTimeout(r,0));' + _HIDE + '}')
        else:
            app.page.evaluate('() => {' + ('' if shape == 'silent' else _RELEASE) + _HIDE + '}')
        phase = 'stop'
        app.page.wait_for_function("""() => {
          const s=window.__timedStop;
          return window.__captureLedger.clones.find(c=>c.id===s.cloneId)?.readyState==='ended';
        }""", timeout=5000)
        phase = 'input-proof'
        app.page.wait_for_function("""() => {
          const s=window.__timedStop,e=s.snapshot();
          return e.cap || (e.following!==null && e.following>=13)
            || s.effects.some(e=>e.id===s.turnId && ['draft','not-recorded'].includes(e.type));
        }""", timeout=3000)
        evidence = _stop_evidence(app)
        assert evidence['stopCount'] == 1, evidence
        assert_natural_stop(natural_stop_timing(), evidence)
        assert evidence['cap'] or (evidence['following'] is not None and evidence['following'] >= 13), evidence
        assert evidence['rate'] == device_rate, evidence
        if not evidence['cap']:
            expected_quanta = math.ceil(device_rate / 10 / RENDER_QUANTUM)
            if evidence['closedAfterSeal']:
                assert evidence['basis'] == 'release', evidence
                assert evidence['releaseEnd'] is not None, evidence
                assert evidence['processedThrough'] >= evidence['releaseEnd'], evidence
                assert evidence['ended']['processedThrough'] == evidence['processedThrough'], evidence
            else:
                assert evidence['atHide'] == expected_quanta, evidence
        phase = 'outcome'
        if evidence['cap']:
            app.page.wait_for_function("""() => document.querySelector('[data-voice-unsent],[data-voice-capture-failed]')!==null""", timeout=8000)
            assert not wire_turns(app)
            assert app.page.locator('[data-voice-no-sound]').count() == 0
        elif shape == 'silent':
            app.page.locator('[data-voice-no-sound]').wait_for(timeout=8000)
            assert not wire_turns(app)
            assert app.page.locator('[data-voice-unsent]').count() == 0
        elif device_rate == RATE:
            wait_for_phase(app, 'end')
            app.page.wait_for_function("() => captureRecoveryStore.items().length === 0")
            [pcm] = wire_turns(app).values()
            first, last = assert_render_span(pcm)
            assert first == 1
            assert last >= evidence['releaseSample'], (first, last, evidence)
            source_first = evidence['input'].index(-1) - pcm.index(-1)
            assert source_first >= 0, evidence
            assert pcm == evidence['input'][source_first:source_first + len(pcm)], evidence
        else:
            wait_for_phase(app, 'end')
            app.page.wait_for_function("() => captureRecoveryStore.items().length === 0")
            [pcm] = wire_turns(app).values()
            _assert_witnessed_device_pcm(app, pcm, evidence)
        passed = True
    finally:
        record: dict[str, Any] = {'run': run, 'shape': shape, 'gapMs': gap_ms, 'phase': phase, 'passed': passed}
        try:
            record.update(_stop_evidence(app))
            record['wire'] = wire_turns(app)
            record['drafts'] = app.page.evaluate("""() => captureRecoveryStore.items().map(({record})=>({
              id:record.id,type:record.effect.type,reason:record.effect.reason,
              pcm:Array.from(record.effect.pcm??[])}))""")
        except Exception as error:
            record['observationError'] = str(error)
        path = Path(os.getenv('PTT4_NATURAL_TRACE', str(tmp_path)))
        path.mkdir(parents=True, exist_ok=True)
        (path / f'{run}.json').write_text(json.dumps(record))
        print('NATURAL_TIMED_STOP', json.dumps({key:value for key,value in record.items()
              if key not in ['commands','effects','input','batches','wire','drafts']}), flush=True)


@pytest.mark.parametrize("device_rate", [RATE, 44_100, 48_000])
@pytest.mark.parametrize('stalled', ['worker', 'worklet', 'suspended'])
def test_a_timed_worklet_stop_releases_its_clone_without_a_render_or_worker_reply(
    app: AppHarness, stalled: str, tmp_path: Path, device_rate: int,
) -> None:
    simulate_render_device_rate(app, device_rate)
    _observe_timed_stop(app, stall_at_hide=stalled == 'worklet')
    app.page.add_init_script(KEPT_SPY)
    posts = VoiceTurnPosts(app)
    if stalled == 'suspended':
        app.page.add_init_script('''(() => {
          const dispatch=EventTarget.prototype.dispatchEvent;
          EventTarget.prototype.dispatchEvent=function(event) {
            if(event.type==='visibilitychange' && document.hidden) void captureGraph.ledger.renderContext.suspend();
            return Reflect.apply(dispatch,this,[event]);
          };
        })()''')
    with observe_stop_timer(app, tmp_path) as timing:
        _render_drain(app, stall_ms=3000 if stalled == 'worker' else 0, release=False)
        elapsed, state = _render_clone_stop(app)
    assert _stop_evidence(app)['rate'] == device_rate, state
    print('TIMED_STOP_STALL', stalled, elapsed, flush=True)
    if stalled == 'worklet':
        assert elapsed <= 300, state
        assert_stop_timer(timing)
    else:
        assert elapsed <= 250, state
    if stalled == 'worker':
        app.page.wait_for_function('() => window.__timedStop.ackStopped !== null', timeout=1000)
        assert app.page.evaluate('() => window.__timedStop.ackStopped') is True, state
    else:
        app.page.wait_for_function("() => window.__kept.some((effect) => effect.type === 'draft')", timeout=8000)
        [draft] = kept_drafts(app)
        assert draft['pcm'], 'the interrupted hold was kept without its audio'
        assert_kept_turn_let_go(app, posts, draft)
        assert not wire_turns(app)

    if directory := os.getenv('PTT4_NATURAL_TRACE'):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / f'stall-{stalled}.json').write_text(json.dumps({
            'stalled': stalled, 'elapsed': elapsed, **_stop_evidence(app),
        }))


@pytest.mark.parametrize(('clock', 'expected'), [('paced', 138), ('forward-step', 138), pytest.param('backward-clamp', 138, id='backward-clamp-141')])
def test_timed_worklet_coverage_uses_the_bounded_render_run(static_page: Page, clock: str, expected: int) -> None:
    result = static_page.evaluate('''async clock => {
      const texts=await Promise.all(['render-batcher.js','render-worklet.js']
        .map(async name=>(await fetch('/capture-v62/'+name)).text()));
      let Processor, stamp=0, endedAt=null, q=0;
      const frames={sampleRate:16000,currentFrame:0};
      class Host { constructor() { this.port={postMessage:()=>{}}; } }
      const code=texts[0].replace(/^export /gm,'')+'\\n'+texts[1].replace(/^import .*$/m,'');
      new Function('AudioWorkletProcessor','registerProcessor','sampleRate','Date','globalThis',code)(
        Host,(_,value)=>{Processor=value;},16000,{now:()=>stamp/1000},frames);
      const processor=new Processor();
      const out={postMessage:data=>{if(data.type==='render-end')endedAt=q;}};
      processor.port.onmessage({data:{port:out,source:1,tailMs:100,frameEpoch:'timed-input',sourceEpoch:'source-1'}});
      for(q=0;q<160 && endedAt===null;q++) {
        if(q===125)processor.port.onmessage({data:{end:true,source:1,endFrames:{
          epoch:'timed-input',mappingValid:true,rate:16000,frameLow:q*128,frameHigh:q*128}}});
        stamp=q*8000;
        if(clock==='forward-step' && q>=120)stamp+=50000;
        if(clock==='backward-clamp') {
          if(q>=126 && q<128)stamp+=100000;
          if(q>=128)stamp-=10000;
        }
        frames.currentFrame=q*128;
        processor.process([[new Float32Array(128)]]);
      }
      return endedAt;
    }''', clock)
    assert result == expected, (clock, result, expected)


def test_a_stopped_render_source_draft_keeps_exactly_its_inclusive_span(static_page: Page) -> None:
    """A stopped source keeps the inclusive draft span and assigns no later delivered audio to any outcome."""
    replay = Path(__file__).with_name('capture_turn_ledger_r52_timed_park_trace.js').read_text()
    static_page.evaluate("""async replay => {
      const {TurnLedger}=await import('/capture-v62/turn-ledger.js');
      (0,eval)('('+replay+')')(TurnLedger);
    }""", replay)
