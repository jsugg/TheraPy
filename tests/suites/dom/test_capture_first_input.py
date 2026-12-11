"""The first input must survive an unresolved or late opening (R74 2 and 10)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Page

pytestmark=pytest.mark.dom
_FOLDER=Path(__file__).parent

@pytest.fixture(scope="module")
def startup_cases() -> dict[str,dict[str,Any]]:
    result=subprocess.run(
        ["nice","-n","10","node",str(_FOLDER/"capture_first_input_cases.mjs")],
        cwd=_FOLDER.parents[2],capture_output=True,text=True,check=True,
    )
    return {row["name"]:row for row in json.loads(result.stdout)}

@pytest.mark.parametrize("delivery",["direct","batched"])
@pytest.mark.parametrize("case",["only-speech-late","only-speech-fast","sounded-start-late","sounded-start-fast","silent-first-start-late","already-running"])
def test_first_input_is_kept_with_the_opening_proof_it_has(startup_cases:dict[str,dict[str,Any]],case:str,delivery:str):
    row=startup_cases[f"{case}-{delivery}"]
    terminals=row["terminals"]
    evidence={key:value for key,value in row.items() if key not in {"expected","terminals"}}
    evidence["terminals"]=[{key:value for key,value in terminal.items() if key!="pcm"} for terminal in terminals]
    assert len(terminals)==1,evidence
    terminal=terminals[0]
    assert sum(sample!=0 for sample in terminal["pcm"])==row["deliveredSpeech"], (
        "the first processed block's delivered speech was discarded",evidence,
    )
    assert terminal["type"]==row["expectedKind"], (
        "a sounded opening awaiting its first block needs startup proof",evidence,
    )
    assert terminal["pcm"]==row["expected"],evidence
    if terminal["type"]=="sealed":
        assert terminal["publicationMatched"],evidence
    assert row["initialPress"]["lowerKnown"] is (case=="already-running"),evidence


def test_a_first_sounded_input_held_back_216ms_is_kept_as_a_draft(static_page:Page):
    result=static_page.evaluate(_BROWSER,{
        "batcher":(_FOLDER.parents[2]/"src/therapy/server/static/capture-v62/render-batcher.js").read_text(),
        "worklet":(_FOLDER.parents[2]/"src/therapy/server/static/capture-v62/render-worklet.js").read_text(),
    })
    evidence={key:value for key,value in result.items() if key not in {"expected","kept"}}
    print("FIRST_INPUT_STARTUP",evidence,flush=True)
    assert result["delayMs"]>=216,evidence
    assert result["expected"],evidence
    assert any(result["expected"]),evidence
    assert result["kind"]=="draft",("late first sounded input was certified complete",evidence)
    assert result["kept"]==result["expected"],evidence
    assert result["publications"]==0,evidence


def test_a_release_in_the_null_source_epoch_cannot_keep_the_next_microphone(startup_cases: dict[str, dict[str, Any]]):
    row = startup_cases["released-in-null-epoch"]
    evidence = {key: value for key, value in row.items() if key not in {"expected", "kept"}}
    release = row["releaseReceipt"]
    assert release["sourceEpoch"] is None
    assert release["mappingValid"] is True
    assert release["frameHigh"] == 4096
    assert row["first"] == 9728
    assert row["deliveredSpeech"] == 4224
    assert row["publicationCount"] == 0, evidence
    assert row["terminals"] == [
        {"type": "not-recorded", "reason": "unproved_capture", "first": None, "end": None},
    ], ("the released sourceless hold kept audio from the next microphone", evidence)
    assert row["draftSamples"] == 0, evidence


@pytest.mark.parametrize("case", ["same-source-delayed-bind", "source-attached-during-hold"])
def test_a_source_epoch_with_its_own_delivered_audio_keeps_the_exact_draft(startup_cases: dict[str, dict[str, Any]], case: str):
    row = startup_cases[case]
    evidence = {key: value for key, value in row.items() if key not in {"expected", "kept"}}
    release = row["releaseReceipt"]
    assert release["mappingValid"] is True, evidence
    assert release["sourceEpoch"] == "S", evidence
    assert row["deliveredSpeech"] == 80, evidence
    if case == "same-source-delayed-bind":
        assert row["bindFrame"] > row["release"], evidence
        assert release["frameHigh"] == row["first"], evidence
    else:
        assert row["bindFrame"] < row["first"] < row["release"], evidence
    assert row["publicationCount"] == 0, evidence
    assert row["terminals"] == [
        {"type": "draft", "reason": "late_source", "first": 0, "end": len(row["expected"])},
    ], evidence
    assert row["draftSamples"] == len(row["expected"]), evidence
    assert row["kept"] == row["expected"], evidence


@pytest.mark.parametrize("push_to_talk", [False, True], ids=["hands-free", "push-to-talk"])
def test_a_released_sourceless_hold_cannot_keep_a_microphone_attached_later(static_page: Page, push_to_talk: bool):
    result = static_page.evaluate(_SOURCE_EPOCH_BROWSER, push_to_talk)
    assert result["attachDelayMs"] >= 300, result
    assert result["release"]["sourceEpoch"] is None, result
    assert result["nextEpoch"] is not None, result
    assert result["rawSamples"] > 0, result
    if push_to_talk:
        assert result["cloneEnabledAtAttach"] is False, result
        assert result["cloneEnabledBeforeDetach"] is False, result
        assert result["soundedSamples"] == 0, result
    else:
        assert result["soundedSamples"] > 0, result
    assert result["publications"] == 0, result
    assert result["terminals"] == [{"type": "not-recorded", "reason": "unproved_capture"}], (
        "the released sourceless hold did not report capture failure", result,
    )
    assert result["draftSamples"] == 0, result


_SOURCE_EPOCH_BROWSER = r"""async pushToTalk => {
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
  const now = () => (performance.timeOrigin + performance.now()) * 1000;
  const effects = [], raw = [], receipts = [];
  let published = 0, running = false, releaseMark, nextEpoch;
  const Node = window.AudioWorkletNode;
  window.AudioWorkletNode = class extends Node {
    constructor(...args) {
      super(...args);
      const post = this.port.postMessage.bind(this.port);
      this.port.postMessage = (message, ...transfer) => {
        if (message.releaseFrames) releaseMark = message.releaseFrames.markId;
        return post(message, ...transfer);
      };
      this.port.addEventListener('message', ({data}) => {
        if (data.type === 'render-frame') running = true;
        if (data.type === 'frame-mark') receipts.push(data);
        if (data.type === 'render-source-opened') nextEpoch = data.sourceEpoch;
        if (data.type === 'fixture-source-input') raw.push(...data.pcm);
      });
      this.port.start();
    }
  };
  const read = async file => (await fetch('/capture-v62/' + file)).text();
  const batcher = (await read('render-batcher.js')).replace(/^export /gm, '');
  const worklet = (await read('render-worklet.js')).replace(/^import .*$/m, '');
  const anchor = 'if (!this.batcher.push(inputs[0]?.[0] ?? null, first, length, stamp)) {';
  if (!worklet.includes(anchor)) throw new Error('raw input tap did not match the worklet');
  const tapped = worklet.replace(anchor,
    "this.port.postMessage({type:'fixture-source-input',pcm:Array.from(inputs[0]?.[0]??[]," +
    "value=>Math.trunc(value*(value<0?32768:32767)))});" + anchor);
  const url = URL.createObjectURL(new Blob([batcher, '\n', tapped], {type:'text/javascript'}));
  const context = new AudioContext({sampleRate:16000});
  const graph = new CaptureGraph({
    route:()=>({owner:'O',session:'S'}),admit:()=>true,producer:'render',tailMs:100,pushToTalk:()=>pushToTalk,
    createContext:()=>context,workletSource:async()=>url,
    onEffect:effect=>effects.push(effect),publish:()=>{published++;return true;},
  });
  const wait = async predicate => {
    for (let i = 0; i < 300 && !predicate(); i++) await sleep(10);
    if (!predicate()) throw new Error('source epoch fixture timed out: ' + effects.map(e=>e.type));
  };
  const terminal = e => e.id === 'A' && ['not-recorded','draft','sealed'].includes(e.type);
  try {
    await context.resume();
    await wait(()=>running && effects.some(e=>e.type === 'ready'));
    const press = now();
    graph.input({type:'arm',id:'A',mode:'hold',pressUs:press,deliveredUs:press});
    graph.input({type:'promote',id:'A',mode:'hold'});
    await sleep(60);
    const released = now();
    graph.input({type:'release',id:'A',atUs:released});
    await sleep(320);
    const release = receipts.find(receipt=>receipt.markId === releaseMark);
    if (!release) throw new Error('no release receipt before the new microphone');
    const attached = now();
    const microphone = context.createMediaStreamDestination();
    const [track] = microphone.stream.getAudioTracks();
    const clone = track.clone.bind(track);
    let laterClone;
    track.clone = () => {laterClone = clone();return laterClone;};
    const tone = context.createOscillator();
    tone.frequency.value = 400;
    tone.connect(microphone);
    graph.attach(microphone.stream);
    const cloneEnabledAtAttach = laterClone?.enabled ?? null;
    tone.start();
    await sleep(380);
    const cloneEnabledBeforeDetach = laterClone?.enabled ?? null;
    graph.detach();
    await wait(()=>effects.some(terminal));
    const draft = effects.find(e=>e.id === 'A' && e.type === 'draft');
    const kept = Array.from(draft?.pcm ?? draft?.raw?.pcm ?? []);
    return {attachDelayMs:(attached-released)/1000,release,nextEpoch,rawSamples:raw.length,
      soundedSamples:raw.filter(Boolean).length,cloneEnabledAtAttach,cloneEnabledBeforeDetach,
      publications:published,terminals:effects.filter(terminal).map(({type,reason})=>({type,reason})),
      draftSamples:kept.length,draftIsNewInput:kept.length>0 && kept.every((sample,i)=>sample===raw[i])};
  } finally {
    graph.close();
    URL.revokeObjectURL(url);
    window.AudioWorkletNode = Node;
    await context.close().catch(()=>{});
  }
}"""

_BROWSER=r"""async ({batcher,worklet})=>{
  const {FrameClock}=await import('/capture-v62/frame-clock.js');
  const {TurnLedger}=await import('/capture-v62/turn-ledger.js');
  const held=worklet.replace('this.port.onmessage = ({data}) => {',
    'this.fixtureRun=false;this.port.onmessage = ({data}) => {if(data.fixtureRun){this.fixtureRun=true;return;}')
    .replace('const stamp = globalThis.currentFrame;',
      "if(!this.fixtureRun)return true;this.port.postMessage({type:'fixture-raw-input',first:globalThis.currentFrame,pcm:Array.from(inputs[0]?.[0]??[])});const stamp = globalThis.currentFrame;");
  const context=new AudioContext({sampleRate:16000}),clock=new FrameClock({epoch:'C',rate:16000}),ledger=new TurnLedger();
  const blob=URL.createObjectURL(new Blob([batcher.replace(/^export /gm,''),held.replace(/^import .*$/m,'')],{type:'text/javascript'}));
  const input=[],effects=[],mappings=[],channel=new MessageChannel();let firstAt=null,press;
  const send=(type,fields={})=>{for(const effect of ledger.accept({type,...fields})){
    effects.push(effect);if(effect.type==='publication')send('published',{id:effect.id,revision:effect.revision});
  }};
  try{
    await context.audioWorklet.addModule(blob);
    const node=new AudioWorkletNode(context,'capture-render');
    const source=context.createConstantSource();source.offset.value=.375;source.connect(node);node.connect(context.destination);source.start();
    node.port.onmessage=({data})=>{
      if(data.type==='fixture-raw-input'){firstAt??=performance.now();input.push({first:data.first,pcm:data.pcm.map(v=>Math.trunc(v<0?v*32768:v*32767))});}
      if(data.type==='render-frame')clock.observeBlock({...data,arrivedMs:performance.now()});
      if(data.type==='frame-mark'){const mapping=clock.receipt({...data,arrivedMs:performance.now()});mappings.push({...mapping});send('frame-mapping',{markId:data.markId,frameMapping:mapping});}
    };
    channel.port2.onmessage=({data})=>{if(data.type==='render-batch'){
      const pcm=data.pcm.slice(0,data.samples);
      send('read',{source:1,rate:16000,frameEpoch:'C',sourceEpoch:'S',pcm,
        frameBlocks:Array.from(data.frames.subarray(0,data.filled),(firstFrame,i)=>({firstFrame,rawFirstFrame:data.rawFrames[i],length:data.lengths[i],present:!!data.present[i]}))});
      channel.port2.postMessage({...data,type:'give-back'},[data.pcm.buffer,data.frames.buffer,data.rawFrames.buffer,data.lengths.buffer,data.present.buffer]);
    }};
    const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    await context.resume();
    send('attach',{source:1,epoch:'E',timeKind:'render',frameEpoch:'C',sourceEpoch:'S',tailUs:100000,atUs:performance.now()*1000});
    node.port.postMessage({port:channel.port1,source:1,frameEpoch:'C',sourceEpoch:'S',tailMs:100},[channel.port1]);
    const key=(type,ms)=>{
      const frameMapping=clock.map(ms,{markId:type,sourceEpoch:'S',postedMs:ms});
      send(type,{id:'A',owner:'O',session:'s',mode:'hold',pressUs:press*1000,deliveredUs:press*1000,atUs:ms*1000,frameMapping:structuredClone(frameMapping)});
      node.port.postMessage({frameMark:{epoch:'C',sourceEpoch:'S',markId:type},flush:true,...(type==='release'?{releaseFrames:frameMapping}:{})});
    };
    await sleep(32);press=performance.now();key('arm',press);send('promote',{id:'A'});send('policy',{id:'A',granted:true});
    await sleep(216);node.port.postMessage({fixtureRun:true});
    await sleep(330);key('release',performance.now());await sleep(250);
    send('input-barrier',{atUs:performance.now()*1000});node.port.postMessage({end:true,source:1});await sleep(80);
    send('eof',{source:1});send('deadline',{id:'A',atUs:(performance.now()+11000)*1000});
    const release=mappings.find(m=>m.markId==='release');
    const containing=input.find(b=>b.first<=release.frameHigh&&release.frameHigh<b.first+b.pcm.length);
    const target=containing.first+containing.pcm.length+1600;
    const finalBlock=input.find(b=>b.first+b.pcm.length>=target);
    const end=finalBlock.first+finalBlock.pcm.length;
    const expected=input.filter(b=>b.first<end).flatMap(b=>b.pcm);
    const terminal=effects.find(e=>['draft','sealed','not-recorded'].includes(e.type));
    const publication=effects.find(e=>e.type==='publication'&&terminal&&['id','revision','first','end'].every(k=>e[k]===terminal[k]));
    return {delayMs:firstAt-press,firstProcess:input[0]?.first,mappings,kind:terminal?.type,
      reason:terminal?.reason,publications:effects.filter(e=>e.type==='publication').length,
      expected,kept:Array.from(terminal?.pcm??publication?.pcm??[])};
  }finally{channel.port2.close();URL.revokeObjectURL(blob);await context.close();}
}"""
