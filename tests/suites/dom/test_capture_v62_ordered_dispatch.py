"""Drive the v62 sender through peer replacement, backpressure and receipt order."""

from __future__ import annotations

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SETUP = """
const url = '/capture-v62/ordered-dispatch.js';
if (!(await (await fetch(url)).text()).includes('export class OrderedDispatch')) return {missing:'dispatcher'};
const {OrderedDispatch} = await import(url);
const dispatcher = new OrderedDispatch();
const peer = (lease, session='A', owner='owner-A') => {
  const sent = [];
  const channel = {readyState:'open',bufferedAmount:0,send(text){sent.push(JSON.parse(text));}};
  return {lease,session,owner,channel,sent};
};
const intent = (id, values = [1,2,3], session = 'A', owner = 'owner-A') => ({
  id, pcm:Int16Array.from(values), session, owner, rate:16000, digest:`digest-${id}`,
});
const reserve = (id,session='A',owner='owner-A') => dispatcher.reserve({id,session,owner});
const ack = (id, session='A', status='accepted', acceptance='durable_audio') => ({
  type:'audio_turn_ack', turn_id:id, session_id:session, status, acceptance,
});
const empty = id => ({type:'audio_turn_ack',turn_id:id,status:'rejected',reason:'empty'});
const frames = p => p.sent.map(({turn_id,phase,seq})=>`${turn_id}/${phase}/${seq}`);
const chunk = (p,id) => p.sent.find(message=>message.turn_id===id&&message.phase==='chunk')?.pcm;
"""


def _run(page: Page, body: str) -> object:
    return page.evaluate(f"async () => {{ {_SETUP}\n{body} }}")


def test_released_turn_posts_keep_their_capture_mode(static_page: Page) -> None:
    assert _run(static_page, """
      return ['hands_free','manual',undefined].map(captureMode => {
        const p = peer('live');
        let posted = null;
        const http = new OrderedDispatch({post: turn => {
          posted = Object.hasOwn(turn,'captureMode') ? {captureMode:turn.captureMode} : {};
          return true;
        }});
        http.join({v62:[],legacy:[]});http.setPeer(p);http.allowPosts(p.lease);
        http.reserve({id:'first',session:p.session,owner:p.owner,captureMode});
        http.released('first');
        const published = http.publish(intent('first'));
        return {published,posted};
      });
    """) == [{"published": True, "posted": {"captureMode": "hands_free"}},
             {"published": True, "posted": {"captureMode": "manual"}},
             {"published": True, "posted": {}}]


def test_successor_can_open_metadata_but_pcm_waits_for_matching_durable_ack(static_page: Page) -> None:
    assert _run(static_page, """
      const p = peer('live');dispatcher.setPeer(p);
      reserve('first');reserve('second');
      const beforeJoin=frames(p);
      dispatcher.join({v62:[],legacy:[]});
      const afterJoin=frames(p);
      const first = dispatcher.publish(intent('first'));
      const blocked = dispatcher.publish(intent('second'));
      const wrongSession = dispatcher.ack(ack('first','B'),p.lease);
      const volatile = dispatcher.ack(ack('first','A','accepted','receipt'),p.lease);
      const right = dispatcher.ack(ack('first'),p.lease);
      const second = dispatcher.publish(intent('second'));
      return {beforeJoin,afterJoin,first,blocked,wrongSession,volatile,right,second,wire:frames(p)};
    """) == {"beforeJoin": [], "afterJoin": ["first/begin/0"], "first": True, "blocked": False,
        "wrongSession": False, "volatile": False, "right": True, "second": True,
        "wire": ["first/begin/0", "first/chunk/1", "first/end/2", "second/begin/0", "second/chunk/1", "second/end/2"]}


def test_terminal_refusal_releases_the_ordered_frontier_without_replay(static_page: Page) -> None:
    assert _run(static_page, """
      const p=peer('active');
      dispatcher.join({v62:[],legacy:[]});dispatcher.setPeer(p);
      reserve('first');reserve('second');
      const first=dispatcher.publish(intent('first'));
      const refused={type:'audio_turn_ack',turn_id:'first',status:'rejected',reason:'unheard'};
      const foreign=dispatcher.ack(refused,'foreign-peer');
      const blocked=dispatcher.publish(intent('second'));
      const reported=dispatcher.ack(refused,p.lease);
      const second=dispatcher.publish(intent('second'));
      const replacement=peer('next');dispatcher.setPeer(replacement);
      return {first,foreign,blocked,reported,second,replay:frames(replacement)};
    """) == {"first": True, "foreign": False, "blocked": False, "reported": True,
             "second": True, "replay": ["second/begin/0", "second/chunk/1", "second/end/2"]}


def test_successor_can_publish_at_the_predecessors_delivery_deadline(static_page: Page) -> None:
    assert _run(static_page, """
      const p=peer('live');dispatcher.join({v62:[],legacy:[]});dispatcher.setPeer(p);
      reserve('first');reserve('second');
      const first=dispatcher.publish(intent('first'));
      const before=dispatcher.publish(intent('second'));
      const expired=dispatcher.expire?.('first') ?? false;
      const atDeadline=dispatcher.publish(intent('second'));
      const lateReceipt=dispatcher.ack(ack('first'),p.lease);
      return {first,before,expired,atDeadline,lateReceipt,wire:frames(p)};
    """) == {"first": True, "before": False, "expired": True, "atDeadline": True, "lateReceipt": True,
             "wire": ["first/begin/0", "first/chunk/1", "first/end/2", "second/begin/0", "second/chunk/1", "second/end/2"]}


def test_backpressured_old_peer_replays_the_exact_payload_from_begin_on_replacement(static_page: Page) -> None:
    assert _run(static_page, """
      const a = peer('old');dispatcher.join({v62:[],legacy:[]});dispatcher.setPeer(a);reserve('first');
      const pcm = intent('first', Array.from({length:12003},(_,i)=>i-6000));
      const send = a.channel.send;
      a.channel.send = wire => {
        send(wire);
        if (JSON.parse(wire).phase==='chunk') a.channel.bufferedAmount=5*1024*1024;
      };
      dispatcher.publish(pcm);
      const postedBefore = dispatcher.pendingEndIds(a.lease);
      pcm.pcm.fill(0);
      reserve('second');
      const b = peer('new');dispatcher.setPeer(b);
      const newWire = frames(b);
      const replayExact = chunk(b,'first') === chunk(a,'first');
      const postedNew = dispatcher.pendingEndIds(b.lease);
      const tooEarly = dispatcher.ack(ack('first'),a.lease);
      const earlier = dispatcher.ack(ack('first'),b.lease);
      const sentSecond = dispatcher.publish(intent('second'));
      return {oldWire:frames(a),newWire,replayExact,postedBefore,postedNew,tooEarly,earlier,sentSecond};
    """) == {"oldWire": ["first/begin/0", "first/chunk/1"], "newWire": ["first/begin/0", "first/chunk/1",
        "first/chunk/2", "first/chunk/3", "first/end/4", "second/begin/0"], "replayExact": True,
        "postedBefore": [], "postedNew": ["first"], "tooEarly": False, "earlier": True, "sentSecond": True}


def test_durable_receipt_for_a_completed_train_still_applies_after_peer_replacement(static_page: Page) -> None:
    assert _run(static_page, """
      const old = peer('retired');dispatcher.join({v62:[],legacy:[]});dispatcher.setPeer(old);
      reserve('first');dispatcher.publish(intent('first'));reserve('second');
      const latest = peer('live');dispatcher.setPeer(latest);
      const stranger = dispatcher.ack(ack('first'),'unrelated');
      const recognized = dispatcher.ack(ack('first'),old.lease);
      return {stranger,recognized,sent:dispatcher.publish(intent('second')),wire:frames(latest)};
    """) == {"stranger": False, "recognized": True, "sent": True,
        "wire": ["first/begin/0", "first/chunk/1", "first/end/2", "second/begin/0", "second/chunk/1", "second/end/2"]}


def test_replay_waits_for_empty_close_receipt_on_its_own_peer(static_page: Page) -> None:
    assert _run(static_page, """
      const p = peer('live');dispatcher.join({v62:[],legacy:[]});dispatcher.setPeer(p);
      reserve('first');dispatcher.publish(intent('first'));reserve('second');
      dispatcher.retry('first');
      const closing = frames(p);
      const stale = dispatcher.ack(empty('second'),'retired');
      const before = frames(p);
      const close = dispatcher.ack(empty('second'),p.lease);
      return {closing,stale,before,close,wire:frames(p),blocked:dispatcher.publish(intent('second'))};
    """) == {"closing": ["first/begin/0", "first/chunk/1", "first/end/2", "second/begin/0", "second/end/1"],
        "stale": False, "before": ["first/begin/0", "first/chunk/1", "first/end/2", "second/begin/0", "second/end/1"],
        "close": True, "wire": ["first/begin/0", "first/chunk/1", "first/end/2", "second/begin/0", "second/end/1",
            "first/begin/0", "first/chunk/1", "first/end/2", "second/begin/0"], "blocked": False}


def test_cold_intent_binds_to_its_owner_and_legacy_blocks_only_its_conversation(static_page: Page) -> None:
    assert _run(static_page, """
      const cold = peer('cold',null,'owner-B');dispatcher.setPeer(cold);
      reserve('new',null,'owner-B');
      const half = dispatcher.join({v62:[]});
      const mixed = dispatcher.join({v62:[], legacy:[{...intent('legacy'),ordinal:5,attempted:true}]});
      const heldUntilNamed = cold.sent.length === 0;
      const premature = dispatcher.publish(intent('new',[7],'B','owner-B'));
      const foreign = dispatcher.bind('owner-A','B');
      const bound = dispatcher.bind('owner-B','B');
      dispatcher.setPeer({...cold,session:'B'});
      const otherSession = dispatcher.publish(intent('new',[7],'B','owner-B'));
      return {half,mixed,heldUntilNamed,named:cold.sent[0]?.session_id ?? null,premature,foreign,bound,otherSession,
        wire:frames(cold),retired:dispatcher.pendingEndIds('cold')};
    """) == {"half": False, "mixed": True, "heldUntilNamed": True, "named": "B", "premature": False,
        "foreign": 0, "bound": 1, "otherSession": True,
        "wire": ["new/begin/0", "new/chunk/1", "new/end/2"], "retired": ["new"]}


def test_durable_history_settles_pin_when_page_dies_before_attempt_flag_commits(static_page: Page) -> None:
    assert _run(static_page, """
      const p = peer('replacement');dispatcher.setPeer(p);
      dispatcher.join({v62:[{...intent('first'),ordinal:1,attempted:false}],legacy:[]});
      reserve('second');
      const before = frames(p);
      const blocked = dispatcher.publish(intent('second'));
      const foreign = dispatcher.intake('B','first');
      const recognized = dispatcher.intake('A','first');
      return {before,blocked,foreign,recognized,sent:dispatcher.publish(intent('second')),wire:frames(p)};
    """) == {"before": ["second/begin/0"], "blocked": False, "foreign": False, "recognized": True,
        "sent": True, "wire": ["second/begin/0", "second/chunk/1", "second/end/2"]}


def test_worklet_and_ledger_share_the_peer_train_and_acceptance_frontier(static_page: Page) -> None:
    assert _run(static_page, """
      const p = peer('live');dispatcher.setPeer(p);
      dispatcher.reserveLegacy({id:'worklet',owner:'owner-A',session:'A'});
      dispatcher.join({v62:[],legacy:[]});
      const send = (phase, seq, fields={}) => dispatcher.sendLegacy({
        type:'audio_turn',turn_id:'worklet',rate:16000,phase,seq,...fields
      }, p.lease);
      const opened = send('begin',0,{session_id:'A'});
      reserve('next');
      const whileOpen = frames(p);
      const sentChunk = send('chunk',1,{pcm:'AQACAA=='});
      const closed = send('end',2);
      const blocked = dispatcher.publish(intent('next'));
      const legacyAckConsumed = dispatcher.ack(ack('worklet'),p.lease);
      const accepted = dispatcher.settleLegacy('worklet');
      const next = dispatcher.publish(intent('next'));
      return {opened,whileOpen,sentChunk,closed,blocked,legacyAckConsumed,accepted,next,wire:frames(p)};
    """) == {"opened": True, "whileOpen": ["worklet/begin/0"], "sentChunk": True, "closed": True,
        "blocked": False, "legacyAckConsumed": False, "accepted": True, "next": True,
        "wire": ["worklet/begin/0", "worklet/chunk/1", "worklet/end/2",
                 "next/begin/0", "next/chunk/1", "next/end/2"]}


def test_what_was_said_after_a_kept_turn_waits_until_that_turn_has_been_delivered(static_page: Page) -> None:
    """The first turn found no channel and is kept, to go another way; the channel comes back
    before it has gone. Mutation: forget a kept turn -> RED, the second one overtakes it."""
    assert _run(static_page, """
      dispatcher.join({v62:[],legacy:[]});
      reserve('first');reserve('second');
      const kept=dispatcher.handOver('first');
      const p=peer('back');dispatcher.setPeer(p);
      const waits=dispatcher.publish(intent('second'));
      const blocked=dispatcher.blockedByPrior({id:'second'});
      const before=frames(p);
      dispatcher.omit('first');
      const goes=dispatcher.publish(intent('second'));
      return {kept,waits,blocked,before,goes,wire:frames(p)};
    """) == {"kept": True, "waits": False, "blocked": True, "before": ["second/begin/0"], "goes": True,
             "wire": ["second/begin/0", "second/chunk/1", "second/end/2"]}
