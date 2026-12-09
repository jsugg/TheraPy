import assert from 'node:assert/strict';

export function checkDeadlineOwnership(result, {successor}) {
  const {inputs, effects, atDeadline} = result;
  const command = (type,id) => inputs.find(e => e.type === type && e.id === id);
  const mapped = event => {
    assert.ok(event?.frameMapping?.mappingValid, 'lifecycle command has its declared exact input mapping');
    return event.frameMapping;
  };
  const pressA=mapped(command('arm','A')), releaseA=mapped(command('release','A'));
  const pressB=mapped(command('arm','B'));
  const reads=inputs.filter(e => e.type === 'read');
  const blocks=reads.flatMap(e => e.frameBlocks);
  const positions=blocks.flatMap(b => Array.from({length:b.length},(_,i)=>b.firstFrame+i));
  const audio=reads.flatMap(e => e.pcm);
  assert.equal(positions.length,audio.length,'one physical position per input sample');
  const index=frame => {
    const i=positions.indexOf(frame);
    assert.ok(i >= 0, `input covers frame ${frame}`);
    return i;
  };
  const inclusive=mapping => {
    const block=blocks.find(b => b.firstFrame <= mapping.frameHigh && mapping.frameHigh < b.firstFrame+b.length);
    assert.ok(block,'input contains the latest mapped end');
    const target=block.firstFrame+block.length+Math.ceil(100000*mapping.rate/1000000);
    const last=blocks.find(b => b.firstFrame+b.length >= target);
    assert.ok(last,'processed input reaches the inclusive target');
    return last.firstFrame+last.length;
  };
  const exact=(part,first,end) => {
    assert.ok(part,'an audio outcome exists');
    assert.equal(part.first,index(first),'own-input start');
    assert.equal(part.end,index(end),'own-input exclusive end');
    assert.deepEqual(Array.from(part.pcm),audio.slice(index(first),index(end)),'sample-exact own input');
  };
  const final=e => ['draft','sealed','not-recorded','overlap','discarded'].includes(e.type);
  const a=atDeadline.filter(e => e.id === 'A' && final(e));
  assert.equal(a.length,1,'A has its outcome while B remains held');
  assert.equal(a[0].type,'draft');
  assert.equal(a[0].reason,'deadline');
  assert.equal(a[0].disposition,'unsent-incomplete');
  assert.equal(a[0].continuity,'unverified');
  // V62-ledger-rules.md, stated limit: later B cancel does not extend A's finalized draft.
  const cut=Math.min(inclusive(releaseA),pressB.frameLow);
  exact(a[0],pressA.frameLow,cut);
  assert.equal(atDeadline.some(e => e.id === 'B' && final(e)),false,'B has no final outcome before A disposition is acknowledged');
  const settledA=effects.filter(e => e.id === 'A' && final(e));
  assert.equal(settledA.length,1,'A is not replaced after B settles');
  exact(settledA[0],pressA.frameLow,cut);
  const b=effects.filter(e => e.id === 'B' && final(e));
  assert.equal(b.length,1,'B has one final outcome');
  assert.equal(effects.some(e => e.type === 'overlap'),false);
  if(successor === 'cancel') {
    assert.equal(b[0].type,'discarded');
    assert.equal(effects.some(e => e.id === 'B' && e.type === 'publication'),false,'cancelled B is never sent');
    const erasures=effects.filter(e => e.type === 'erase');
    assert.ok(erasures.length,'cancel erases its own range');
    for(const erasure of erasures) assert.ok(erasure.first >= index(pressB.frameLow),'erasure never precedes B press');
    assert.ok(erasures.some(e => e.first === index(pressB.frameLow) && e.end >= index(inclusive(releaseA))),
      'the stated-limit stretch is erased from B press');
    for(const e of effects.filter(e => final(e) && e.pcm)) assert.ok(e.end <= index(pressB.frameLow),
      'no final audio outcome carries samples from cancelled B');
  } else {
    assert.equal(b[0].type,'sealed');
    const publications=effects.filter(e => e.id === 'B' && e.type === 'publication');
    assert.equal(publications.length,1,'released B sends once');
    const publication=publications[0];
    if(successor === 'on-time-release') {
      assert.equal(publication.at,a[0].at,'B publishes at A disposition without another wait');
      assert.equal(atDeadline.some(e=>e.id==='B'&&e.type==='publication'),true,'on-time B is published at the deadline');
    }
    assert.deepEqual([publication.id,publication.revision,publication.first,publication.end],
      [b[0].id,b[0].revision,b[0].first,b[0].end],'sealed B matches its own publication');
    exact(publication,pressB.frameLow,inclusive(mapped(command('release','B'))));
    assert.equal(a[0].end,publication.first,'the contested stretch is delivered once in B');
  }
}
