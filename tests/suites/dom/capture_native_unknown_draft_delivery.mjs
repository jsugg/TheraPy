import assert from 'node:assert/strict';
import {test} from 'node:test';
import {RecoveryStore} from '../../../src/therapy/server/static/capture-v62/recovery-store.js';
import {VoiceOutbox} from '../../../src/therapy/server/static/capture-v62/voice-outbox.js';

// A released draft whose missing samples have unknown bounds is still the owner's message: the
// outbox sends what was captured, under the turn's own id, to its own conversation.
for(const at of [0,4]){
  test(`unknown ${at?'trailing':'leading'} PCM bounds still deliver the captured audio`,async t=>{
    const store=new RecoveryStore({open:async()=>{throw new Error('storage unavailable');}});
    t.after(()=>store.close());await store.ready;
    const pcm=Int16Array.of(4,3,-2,1),effect={type:'draft',id:'R',owner:'o',session:'s',rate:16000,
      granted:true,disposition:'unsent-incomplete',continuity:'unconfirmed',reason:'source_ended',
      frameClock:{},missingPcm:[{first:at,end:at,unknown:true}],pcm,memoryOnly:true};
    assert.equal(store.retain(effect),true);
    const posted=[];
    let delivered;const settled=new Promise(resolve=>{delivered=resolve;});
    const outbox=new VoiceOutbox({store,route:()=>({owner:'o',session:'s'}),
      post:async intent=>{posted.push(intent);return 'accepted';},settled:delivered});
    t.after(()=>outbox.close());
    assert.deepEqual(await settled,{id:'R',session:'s',outcome:'accepted'});
    assert.equal(posted.length,1);
    assert.deepEqual([...posted[0].pcm],[...pcm]);
    assert.deepEqual(store.items(),[]);
  });
}

test('an unreleased hold is let go without a send',async t=>{
  const store=new RecoveryStore({open:async()=>{throw new Error('storage unavailable');}});
  t.after(()=>store.close());await store.ready;
  store.retain({type:'draft',id:'P',owner:'o',session:'s',rate:16000,granted:true,
    disposition:'unsent-partial',pcm:Int16Array.of(1,2,3),memoryOnly:true});
  const posted=[];
  const outbox=new VoiceOutbox({store,route:()=>({owner:'o',session:'s'}),post:async intent=>{posted.push(intent);return 'accepted';}});
  t.after(()=>outbox.close());
  await new Promise(resolve=>setTimeout(resolve,20));
  assert.deepEqual(posted,[]);
  assert.deepEqual(store.items(),[]);
});

test('a send the server cannot take yet is retried, then settled once',async t=>{
  const store=new RecoveryStore({open:async()=>{throw new Error('storage unavailable');}});
  t.after(()=>store.close());await store.ready;
  store.retain({type:'draft',id:'T',owner:'o',session:'s',rate:16000,granted:true,
    disposition:'unsent-incomplete',pcm:Int16Array.of(5,6,7),memoryOnly:true});
  const answers=['retry','accepted'],posted=[];
  let delivered;const settled=new Promise(resolve=>{delivered=resolve;});
  const outbox=new VoiceOutbox({store,route:()=>({owner:'o',session:'s'}),
    post:async intent=>{posted.push(intent.id);return answers.shift();},settled:delivered});
  t.after(()=>outbox.close());
  await new Promise(resolve=>setTimeout(resolve,20));
  assert.deepEqual(posted,['T']);
  outbox.retryNow();
  assert.equal((await settled).outcome,'accepted');
  assert.deepEqual(posted,['T','T']);
  outbox.pump();
  await new Promise(resolve=>setTimeout(resolve,20));
  assert.deepEqual(posted,['T','T']);
});
