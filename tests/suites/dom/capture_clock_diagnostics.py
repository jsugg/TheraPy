"""Passive clock/GUI evidence for named capture-readiness failures."""

from __future__ import annotations

import json
from collections.abc import Generator
from contextlib import contextmanager

from tests.suites.dom.harness import AppHarness

CLOCK_OBSERVER_SCRIPT = r"""(() => {
  if (window.__captureClockObservation) return;
  const state = {installed:true, constructors:[], outcomes:[], frames:[], turns:[], events:[], errors:[]};
  window.__captureClockObservation = state;
  const bounded = (array, value) => { if (array.length < 32) array.push(value); };
  const providers = [];
  const providerIds = new WeakMap();
  const promises = new WeakSet();
  const prototypes = new WeakSet();
  let observedProvider = null;
  const instrument = clock => {
    const prototype = clock?.Provider?.prototype;
    if (!prototype || prototypes.has(prototype)) return;
    prototypes.add(prototype);
    const ensure = prototype.ensure;
    prototype.ensure = function(...args) {
      observedProvider = this;
      if (!providerIds.has(this)) {
        providerIds.set(this, providers.length + 1);
        providers.push(this);
      }
      const id = providerIds.get(this);
      let promise;
      try { promise = Reflect.apply(ensure, this, args); }
      catch (error) {
        bounded(state.outcomes, {id,at:performance.now(),ok:false,error:String(error.message)});
        throw error;
      }
      if (!promises.has(promise)) {
        promises.add(promise);
        promise.then(evidence => bounded(state.outcomes,{id,at:performance.now(),ok:true,evidence}),
          error => bounded(state.outcomes,{id,at:performance.now(),ok:false,error:String(error.message),
            lowerUs:error.lowerUs,upperUs:error.upperUs,widthUs:error.widthUs}));
      }
      return promise;
    };
  };
  const watchModule = (name, install) => {
    if (window[name]) install(window[name]);
    else Object.defineProperty(window,name,{
      configurable:true,enumerable:true,get:()=>undefined,
      set(value) {
        Object.defineProperty(window,name,{configurable:true,enumerable:true,writable:true,value});
        install(value);
      },
    });
  };
  watchModule('NativeCaptureClock', instrument);
  watchModule('Turn', turn => turn.subscribe((next, reason, previous) => {
    bounded(state.turns,{at:performance.now(),state:next,reason,previous});
  }));
  for (const type of ['therapy:voice-start','therapy:voice-end']) {
    document.addEventListener(type,event=>bounded(state.events,{
      at:performance.now(),type,mode:event.detail?.mode??null,cancelled:event.detail?.cancelled??null,
    }),{capture:true});
  }
  const Native = window.MediaStreamTrackProcessor;
  if (Native) window.MediaStreamTrackProcessor = new Proxy(Native, {
    construct(target, args) {
      const at = performance.now();
      const processor = Reflect.construct(target, args, target);
      bounded(state.constructors,{at,after:performance.now(),providerId:providerIds.get(observedProvider)??null,
        status:observedProvider?.status??null});
      return processor;
    },
  });
  const copy = window.AudioData?.prototype.copyTo;
  if (copy) AudioData.prototype.copyTo = function(destination, options) {
    const result = Reflect.apply(copy, this, [destination, options]);
    if (observedProvider?.status==='measuring' && destination instanceof Float32Array) {
      const samples=Array.from(destination);
      bounded(state.frames,{at:performance.now(),timestampUs:this.timestamp,samples:samples.length,
        zeros:samples.filter(v=>v===0).length,markers:samples.filter(v=>v===0.125).length,
        min:Math.min(...samples),max:Math.max(...samples)});
    }
    return result;
  };
  window.__captureClockSnapshot = () => {
    const result = {...state, fields:{}};
    const read = (name, getter) => {
      try { result.fields[name] = getter(); }
      catch (error) { bounded(result.errors,{field:name,error:String(error.name)}); }
    };
    read('providers',()=>providers.map(provider=>({id:providerIds.get(provider),status:provider.status,
      evidence:provider.evidence,contextState:provider.context?.state??null})));
    read('supported',()=>window.NativeCaptureClock?.supported()??false);
    read('activeKind',()=>captureGraph?.kind??null);
    read('standbyKind',()=>captureStandbyGraph?.kind??null);
    read('evidence',()=>captureGraph?.clockEvidence??null);
    read('pinned',()=>captureWorkletPinned);
    read('captureActive',()=>captureGraph?.ledger
      ? nativeRows.get(nativeGesture)?.policyAdmitted === true : captureActive);
    read('captureStreamMode',()=>captureStreamMode);
    read('captureUnavailable',()=>captureUnavailable);
    read('turn',()=>Turn.state);
    read('turnReason',()=>Turn.reason);
    read('hydrationState',()=>audioTurnOutboxHydrationState);
    read('pendingAdmission',()=>pendingVoiceAdmission!==null);
    read('bufferedMode',()=>bufferedTurnMode);
    read('admissionReserved',()=>audioTurnAdmissionReserved);
    read('captureRequested',()=>captureRequested);
    read('failedGesturePending',()=>failedVoiceGesturePending
      || (typeof failedExternalNative !== 'undefined' && Boolean(failedExternalNative)));
    read('policyLease',()=>micInputPolicyLease);
    read('turnPolicyLease',()=>captureTurnPolicyLease);
    read('policyReady',()=>micInputPolicyReady());
    read('outboxSize',()=>audioTurnOutbox.size);
    read('draftsSize',()=>unsentAudioTurnDrafts.size);
    read('turnIdPresent',()=>audioTurnId!==null || nativeGesture!==null
      || Boolean(failedExternalNative?.id));
    read('beginsSent',()=> (window.__rtc.channel()?.sent??[]).map(JSON.parse)
      .filter(message=>message.type==='audio_turn'&&message.phase==='begin').length);
    read('micLive',()=>micTrack?.readyState??null);
    read('micEnabled',()=>micTrack?.enabled??null);
    read('channels',()=>window.Cues?.lastChannels??null);
    read('cue',()=>{const cue=document.getElementById('recording-cue');return cue?
      {hidden:cue.hidden,display:getComputedStyle(cue).display,visibility:getComputedStyle(cue).visibility}:null;});
    return result;
  };
})()"""


@contextmanager
def capture_clock_observation(app: AppHarness, label: str) -> Generator[None]:
    """Observe current/future pages, preserving any original test failure."""
    app.page.add_init_script(CLOCK_OBSERVER_SCRIPT)
    app.page.evaluate(CLOCK_OBSERVER_SCRIPT)
    try:
        yield
    finally:
        try:
            record = app.page.evaluate("() => window.__captureClockSnapshot()")
            print(
                "CAPTURE_CLOCK_GUI "
                + json.dumps({"label": label, "state": record}, sort_keys=True),
                flush=True,
            )
        except Exception as error:
            print("CAPTURE_CLOCK_GUI_UNAVAILABLE " + type(error).__name__, flush=True)
