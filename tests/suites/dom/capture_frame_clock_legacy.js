/* Test input translation only. Production capture never imports this module. */
export class FrameBridgeAuditError extends Error {constructor(message) {super(message); this.name = 'FrameBridgeAuditError';}}
const fail = message => { throw new FrameBridgeAuditError(message); };
const frameOf = us => us / 62.5;

export function frameSuiteSource(source) {
  const changes = [
    ['frames.push({src: first, phys: physOf(k), n, label, capUs});',
      'frames.push({src: first, phys: physOf(k), n, label, capUs, contextFrame: Math.round((capUs + (s.render ? s.lagUs : 0)) / US)});'],
    ['function run(s) {', 'function run(s, bridgeName = null) {'],
    ['const ledger = new TurnLedger();', 'const ledger = new PhysicalLedgerBridge(TurnLedger, s, bridgeName);'],
    ['const out = ledger.accept({type, ...props, ...(changed ? {revision: ++revision} : {})});',
      'if (type === "read") ledger.physicalBlock(frames.at(-1));\n      const out = ledger.accept({type, ...props, physicalReceiptFrame:Math.ceil(now / 62.5), ...(changed ? {revision: ++revision} : {})});'],
    ['return {effects, frames, hold, ids, outcomeAt, missing, readings, checkpoints, input, observed};',
      'ledger.audit(frames, hold, missing);\n    return {effects, frames, hold, ids, outcomeAt, missing, readings, checkpoints, input, observed, frameInput:ledger.inputs()};'],
    ['else bad = check(s, run(s));', 'else bad = check(s, run(s, name));'],
    ['} catch (error) {\n      bad =', '} catch (error) {\n      if (error.name === "FrameBridgeAuditError") throw error;\n      bad ='],
  ];
  let text = source;
  for (const [before, after] of changes) {
    if (text.split(before).length !== 2) fail(`fixture anchor missing or ambiguous: ${before}`);
    text = text.replace(before, after);
  }
  return text;
}

export function physicalLedgerBridge({auditRows = [], labelOnly = [], translate = true, captureInputs = false} = {}) {
  return class PhysicalLedgerBridge {
    constructor(Type, schedule, name) {
      this.ledger = new Type();
      this.schedule = schedule;
      this.name = name ?? String(schedule.seed);
      this.epoch = `fixture:${this.name}`;
      this.sourceEpoch = `${this.epoch}:source`;
      this.markSequence = 0;
      this.frames = [];
      this.keys = [];
      this.block = null;
      this.outcomes = [];
      this.inputEvents = [];
      const kinds = [];
      if (schedule.jump || schedule.labelSteps?.length) kinds.push('label-rise-or-clock-step');
      if (schedule.bunch) kinds.push('duplicate-stamp-component');
      if (kinds.length && schedule.render) labelOnly.push({id: this.name,
        status: 'label-only fault, vacuous on the frame clock', kinds,
        physicalDeliveryRetained: true});
    }
    physicalBlock(block) {
      if (!block || !Number.isInteger(block.phys) || !Number.isInteger(block.n)) fail('missing generator physical block');
      if (this.schedule.render && !Number.isSafeInteger(block.contextFrame)) fail('missing physical render position');
      this.block = {first: block.contextFrame ?? block.phys, captureFirst: block.phys, length: block.n};
    }
    apply(event) {
      { const {pcm, ...input} = event; this.inputEvents.push(input); }
      const effects = this.ledger.accept(event);
      for (const effect of effects) if (['sealed', 'draft', 'overlap', 'not-recorded', 'discarded', 'refused'].includes(effect.type)) {
        this.outcomes.push({kind: effect.type, id: effect.id, ids: effect.ids, reason: effect.reason,
          first: effect.first ?? effect.raw?.first, end: effect.end ?? effect.raw?.end,
          parts: effect.parts?.map(part => ({first:part.first,end:part.end,candidates:part.candidates})),
          ...(captureInputs ? {deliveredSamples:this.frames.reduce((n,b)=>n+b.length,0)} : {})});
      }
      return effects;
    }
    accept(event) {
      if (!this.schedule.render || !translate) {
        if (event.type === 'read') {
          if (!this.block || this.block.length !== event.pcm.length) fail(`${this.name}: native physical block count differs`);
          this.frames.push({firstFrame: this.block.first, captureFirst: this.block.captureFirst, length: this.block.length});
        }
        return this.apply(event);
      }
      const beforeRead = [];
      let converted = {...event};
      if (event.type === 'attach') converted = {...converted, frameClock: true, frameEpoch: this.epoch, sourceEpoch:this.sourceEpoch, rate: 16000};
      if (event.type === 'read') {
        const physical = this.block;
        if (!physical || physical.length !== event.pcm.length) fail(`${this.name}: physical block count differs`);
        const blocks = [];
        for (let offset = 0; offset < physical.length; offset += 128) {
          blocks.push({firstFrame: physical.first + offset,
            length: Math.min(128, physical.length - offset), present: true});
        }
        const prior = this.frames.at(-1);
        if (prior) for (let missing = prior.firstFrame + prior.length; missing < physical.first; missing += 128) {
          beforeRead.push(...this.apply({type: 'frame-gap', source: event.source, frameEpoch: this.epoch,
            firstFrame: missing, length: Math.min(128, physical.first - missing)}));
        }
        converted = {...converted, frameEpoch: this.epoch, sourceEpoch:this.sourceEpoch, frameBlocks: blocks};
        delete converted.renderUs;
        this.frames.push(...blocks.map((block, i) => ({...block, captureFirst: physical.captureFirst + i * 128})));
      }
      const keyUs = event.type === 'arm' || event.type === 'late-input' ? event.pressUs : event.atUs;
      if (Number.isFinite(keyUs) && ['arm', 'late-input', 'release', 'draft', 'interrupt', 'cancel', 'checkpoint', 'deadline'].includes(event.type)) {
        const physical = frameOf(keyUs);
        const physicalReceiptFrame = event.physicalReceiptFrame ?? Math.ceil(physical);
        converted.frameMapping = {epoch: this.epoch, mappingValid: true, rate: 16000,
          frameLow: Math.floor(physical), frameHigh: physicalReceiptFrame,
          widthFrames: physicalReceiptFrame - Math.floor(physical), blockFrames: 128, observationPeriodMs: 8};
        this.keys.push({id: event.id, type: event.type, physical, physicalReceiptFrame, mapping: converted.frameMapping});
      }
      if ('renderUs' in converted) fail(`${this.name}: a label entered the frame bridge`);
      const complete = converted.frameMapping && {...converted.frameMapping,
        markId:`${this.epoch}:mark:${++this.markSequence}`,sourceEpoch:this.sourceEpoch,mappingPending:false};
      if (complete) converted.frameMapping = {...complete,mappingValid:false,mappingPending:true,
        lowerKnown:true,frameHigh:undefined,widthFrames:undefined};
      return [...beforeRead, ...this.apply(converted), ...(complete ? this.apply({type:'frame-mapping',
        markId:complete.markId,frameMapping:complete}) : [])];
    }
    inputs() {
      return {rate:16000,epoch:this.epoch,blocks:this.frames,moments:this.keys,events:this.inputEvents,
        holds:this.holds,missingBlocks:this.missingBlocks,microphoneDelayFrames:frameOf(this.schedule.lagUs ?? 0)};
    }
    audit(physicalFrames, holds, missing = []) {
      this.holds = holds;
      this.missingBlocks = missing.map(at => ({firstFrame:frameOf(at+(this.schedule.lagUs ?? 0)),length:128,present:false}));
      const want = physicalFrames.flatMap(frame => Array.from({length: frame.n}, (_, i) => frame.phys + i));
      const got = this.frames.flatMap(frame => Array.from({length: frame.length}, (_, i) => (frame.captureFirst ?? frame.firstFrame) + i));
      if (got.length !== want.length) fail(`${this.name}: frame coverage count ${got.length} != ${want.length}`);
      for (let i = 0; i < want.length; i++) if (got[i] !== want[i]) fail(`${this.name}: physical position ${i}: ${got[i]} != ${want[i]}`);
      if (this.schedule.render && translate) {
        const physicalClock = physicalFrames.flatMap(frame => Array.from({length: frame.n}, (_, i) => frame.contextFrame + i));
        const emittedClock = this.frames.flatMap(frame => Array.from({length: frame.length}, (_, i) => frame.firstFrame + i));
        for (let i = 0; i < physicalClock.length; i++) if (physicalClock[i] !== emittedClock[i]) fail(`${this.name}: context position ${i} differs`);
      }
      if (!this.schedule.render || !translate) {
        auditRows.push({id: this.name, kind: this.schedule.render ? 'worklet' : 'processor', passthrough: true, samples: got.length,
          physicalPositionsExact: true, outcomes: this.outcomes,
          ...(captureInputs ? {inputFrames:this.frames,moments:this.keys,holds,inputEvents:this.inputEvents} : {})});
        return;
      }
      for (const key of this.keys) {
        const truth = key.type === 'arm' || key.type === 'late-input' ? frameOf(holds[key.id].press)
          : key.type === 'release' || key.type === 'draft' || key.type === 'cancel' ? frameOf(holds[key.id].end) : key.physical;
        if (truth < key.mapping.frameLow || truth > key.mapping.frameHigh
          || truth - key.mapping.frameLow > 128
          || key.mapping.frameHigh !== key.physicalReceiptFrame
          || key.mapping.widthFrames !== key.mapping.frameHigh - key.mapping.frameLow) fail(`${this.name}: physical key outside one block`);
      }
      auditRows.push({id: this.name, kind: 'worklet', samples: got.length, physicalPositionsExact: true,
        outcomes: this.outcomes, ...(captureInputs ? {inputFrames:this.frames,moments:this.keys,holds,inputEvents:this.inputEvents} : {}),
        keys: this.keys.length, maxMappingWidth: Math.max(0, ...this.keys.map(k => k.mapping.widthFrames))});
    }
  };
}

export function frameLifecycleSource(source) {
  const changes = [
    ['core.receive({type, ...props});', `const event = {type, ...props};
        if (render) {
          event.frameEpoch = 'lifecycle-clock';
          if (type === 'read') {
            event.frameBlocks = [{firstFrame: props.physicalFirstFrame, length: props.pcm.length, present: true}];
            for (let i = 0; i < props.pcm.length; i++) {
              if (props.pcm[i] !== props.physicalFirstFrame - lag * 16 + i + 1)
                throw Error('FrameBridgeAuditError: lifecycle physical position differs');
            }
            delete event.renderUs;
          }
          const keyUs = type === 'arm' ? props.pressUs : props.atUs;
          if (Number.isFinite(keyUs)) event.frameMapping = {epoch: 'lifecycle-clock', mappingValid: true,
            rate: 16000, frameLow: Math.floor(keyUs / 62.5), frameHigh: Math.ceil(keyUs / 62.5), blockFrames: 128};
        }
        core.receive(event);`],
    ['pcm: Int16Array.from({length: step * 16}, (_, i) => t * 16 + i + 1),',
      'physicalFirstFrame: (t + lag) * 16, pcm: Int16Array.from({length: step * 16}, (_, i) => t * 16 + i + 1),'],
    ['pcm: Int16Array.from({length: step * 16}, (_, i) => 16001 + i),',
      'physicalFirstFrame: (1000 + lag) * 16, pcm: Int16Array.from({length: step * 16}, (_, i) => 16001 + i),'],
  ];
  let text = source;
  for (const [before, after] of changes) {
    if (text.split(before).length !== 2) fail(`lifecycle fixture anchor missing: ${before}`);
    text = text.replace(before, after);
  }
  return text;
}

// Fixed browser hosts supply physicalBlocks alongside their independent waveform input.
export function frameHostLedger(Type) {
  if (Type.frameHostFixture) return Type;
  return class FrameHostLedger extends Type {
    static get frameHostFixture() {return true;}
    constructor(...args) {super(...args); this.frameSources = new Map(); this.markSequence=0; this.activeFrameSource=null;}
    accept(input) {
      const event = {...input};
      const beforeRead = [];
      if (event.type === 'attach' && event.timeKind === 'render') {
        event.frameEpoch = 'browser-fixture';
        if (Number.isFinite(event.microphoneDeliveredUs)) event.microphoneDeliveredFrames = {
          epoch:'browser-fixture',rate:16000,mappingValid:true,frameLow:Math.floor(event.microphoneDeliveredUs/62.5),
          frameHigh:Math.ceil(event.microphoneDeliveredUs/62.5),blockFrames:128};
        event.sourceEpoch=`browser-source:${event.source}`;
        this.activeFrameSource=event.source;
        this.frameSources.set(event.source, {end: null});
      }
      const source = this.frameSources.get(event.source);
      if (source && event.type === 'read') {
        if (!event.frameBlocks && !event.physicalBlocks) throw new FrameBridgeAuditError('browser input has no physical block positions');
        event.frameBlocks ??= event.physicalBlocks;
        event.frameEpoch = 'browser-fixture';
        event.sourceEpoch=`browser-source:${event.source}`;
        if (event.frameBlocks.reduce((n,b)=>n+b.length,0) !== event.pcm.length) throw new FrameBridgeAuditError('browser input physical count differs');
        for (const block of event.frameBlocks) {
          if (source.end !== null && block.firstFrame < source.end) throw new FrameBridgeAuditError('browser physical frames moved backwards');
          if (source.end !== null) for (let at = source.end; at < block.firstFrame; at += 128) {
            beforeRead.push(...super.accept({type:'frame-gap',source:event.source,frameEpoch:'browser-fixture',firstFrame:at,length:Math.min(128,block.firstFrame-at)}));
          }
          source.end = block.firstFrame + block.length;
        }
        delete event.renderUs;
      }
      const key = ['arm','late-input'].includes(event.type) ? event.pressUs : event.atUs;
      if (Number.isFinite(key)) event.frameMapping = {epoch:'browser-fixture',rate:16000,
        mappingValid:true,frameLow:Math.floor(key/62.5),frameHigh:Math.ceil(key/62.5),
        widthFrames:Math.ceil(key/62.5)-Math.floor(key/62.5),blockFrames:128};
      const complete = event.frameMapping && this.activeFrameSource !== null && {...event.frameMapping,
        markId:`browser-mark:${++this.markSequence}`,sourceEpoch:`browser-source:${this.activeFrameSource}`,mappingPending:false};
      if (complete) event.frameMapping = {...complete,mappingValid:false,mappingPending:true,
        lowerKnown:true,frameHigh:undefined,widthFrames:undefined};
      return [...beforeRead, ...super.accept(event), ...(complete ? super.accept({type:'frame-mapping',
        markId:complete.markId,frameMapping:complete}) : [])];
    }
  };
}

export function frameRenderSource(source) {
  const changes = [
    ['const ledger = new TurnLedger();', 'const ledger = new (PhysicalFrameHost(TurnLedger))();'],
    ['batcher.push(channel, s[q] / 1000);', 'batcher.push(channel, q * Q + Math.round(config.d / 62.5));'],
    ['pcm: batch.pcm.slice(0, batch.filled * Q), renderUs: Array.from(batch.stamps.subarray(0, batch.filled)).map(ms => ms * 1000),',
      `pcm: batch.pcm.slice(0, batch.samples), frameBlocks: Array.from(batch.frames.subarray(0,batch.filled),(firstFrame,i)=>({firstFrame,length:batch.lengths[i],present:batch.present[i]===1})),`],
    ['const {batch, quanta} = event;', `const {batch, quanta} = event;
        batch.stamps = batch.frames;
        if (batch.filled !== quanta.length) throw new FrameBridgeAuditError('render generator physical block count differs');
        for (let i=0;i<quanta.length;i++) {
          const q=quanta[i], want=q*Q+Math.round(config.d/62.5);
          if (batch.frames[i]!==want || batch.lengths[i]!==Q || batch.present[i]!==1)
            throw new FrameBridgeAuditError('render generator physical position differs');
          for (let j=0;j<Q;j++) if (batch.pcm[i*Q+j] !== (obs.inputLive[q] ? marker(q*Q+j) : 0))
            throw new FrameBridgeAuditError('render generator physical PCM differs');
        }`],
  ];
  let text=source;
  for(const [before,after] of changes) {
    if(text.split(before).length!==2) fail(`render fixture anchor missing: ${before}`);
    text=text.replace(before,after);
  }
  return text;
}
