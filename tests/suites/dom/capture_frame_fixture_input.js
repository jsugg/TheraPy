/* Unit fixtures own a physical block counter; old render labels are not frame evidence. */
export function frameFixtureLedger(Type) {
  if (Type.frameFixtureInput) return Type;
  return class FrameFixtureLedger extends Type {
    static get frameFixtureInput() { return true; }
    constructor(...args) {
      super(...args);
      this.fixtureSources = new Map();
      this.fixtureKind = null;
      this.fixtureRate = 16000;
      this.fixtureEpoch = 'physical-fixture';
      this.fixtureCurrentSource = null;
      this.fixtureMarkSequence = 0;
      this.fixtureInputs = [];
      (globalThis.__frameFixtureInputs ??= []).push(this.fixtureInputs);
    }
    fixtureMapping(us) {
      const physical = us * this.fixtureRate / 1e6;
      return physical >= 0 ? {epoch:this.fixtureEpoch, rate:this.fixtureRate, mappingValid:true,
        frameLow:Math.floor(physical), frameHigh:Math.ceil(physical),
        widthFrames:Math.ceil(physical)-Math.floor(physical), blockFrames:128}
        : {epoch:this.fixtureEpoch, rate:this.fixtureRate, mappingValid:false, reason:'frame-opening-unobserved'};
    }
    accept(input) {
      let event = input;
      const preceding = [];
      if (event.type === 'attach') {
        this.fixtureKind = event.timeKind;
        if (event.timeKind === 'render') {
          this.fixtureRate = event.rate ?? 16000;
          this.fixtureEpoch = event.frameEpoch ?? 'physical-fixture';
          this.fixtureCurrentSource = event.source;
          const origin = event.physicalFirstFrame ?? Math.floor(Math.max(0,event.atUs ?? 0)*this.fixtureRate/1e6/128)*128;
          this.fixtureSources.set(event.source,{next:origin,read:false});
          event = {...event, frameEpoch:this.fixtureEpoch, sourceEpoch:`fixture-source:${event.source}`};
          if (Number.isFinite(event.microphoneDeliveredUs)) event.microphoneDeliveredFrames=this.fixtureMapping(event.microphoneDeliveredUs);
        } else this.fixtureSources.delete(event.source);
      }
      const source = this.fixtureSources.get(event.source);
      if (event.type === 'read' && source) {
        this.fixtureRate = event.rate;
        // A counted pool drop consumes physical blocks; a changed label consumes none.
        const previous = source.next;
        source.next += (event.dropped ?? 0)*128;
        const blocks = event.frameBlocks ?? event.physicalBlocks ?? Array.from({length:Math.ceil(event.pcm.length/128)},(_,i)=>({
          firstFrame:source.next+i*128,length:Math.min(128,event.pcm.length-i*128),present:true}));
        if (blocks.length && (source.read || event.dropped)) {
          for(let at=previous;at<blocks[0].firstFrame;at+=128) {
            const gap={type:'frame-gap',source:event.source,frameEpoch:this.fixtureEpoch,
              firstFrame:at,length:Math.min(128,blocks[0].firstFrame-at)};
            this.fixtureInputs.push(gap);
            preceding.push(...super.accept(gap));
          }
        }
        if (blocks.length) source.next = blocks.at(-1).firstFrame + blocks.at(-1).length;
        source.read = true;
        event = {...event, frameEpoch:this.fixtureEpoch, sourceEpoch:`fixture-source:${event.source}`, frameBlocks:blocks};
        delete event.renderUs;
      }
      if (this.fixtureKind !== 'native') {
        const us = ['arm','late-input'].includes(event.type) ? event.pressUs : event.atUs;
        if (Number.isFinite(us) && ['arm','late-input','release','draft','cancel','interrupt','checkpoint','deadline'].includes(event.type)) {
          const mapping = this.fixtureKind === null && ['arm','late-input'].includes(event.type)
            ? {epoch:this.fixtureEpoch,rate:this.fixtureRate,mappingValid:false,reason:'frame-opening-unobserved'}
            : this.fixtureMapping(Number.isFinite(event.physicalFrame) ? event.physicalFrame*1e6/this.fixtureRate : us);
          event = {...event, frameMapping:event.frameMapping ?? mapping};
        }
      }
      if (this.fixtureKind === 'render' || this.fixtureKind === null) {
        const {pcm,...physicalInput}=event;
        this.fixtureInputs.push(physicalInput);
      }
      const complete = this.fixtureKind !== 'native' && event.frameMapping && !event.frameMapping.mappingPending
        ? {...event.frameMapping,markId:`unit-mark:${++this.fixtureMarkSequence}`,
          sourceEpoch:this.fixtureCurrentSource === null ? null : `fixture-source:${this.fixtureCurrentSource}`,mappingPending:false} : null;
      if (complete) event={...event,frameMapping:{...complete,mappingValid:false,mappingPending:true,
        lowerKnown:Number.isSafeInteger(complete.frameLow),frameHigh:undefined,widthFrames:undefined}};
      return [...preceding,...super.accept(event),...(complete ? super.accept({type:'frame-mapping',
        markId:complete.markId,frameMapping:complete}) : [])];
    }
  };
}
