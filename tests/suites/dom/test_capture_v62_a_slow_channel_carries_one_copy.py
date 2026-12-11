"""A released turn reaches the server once, however slowly the data channel drains.

Field, 2026-12-09: the owner's phone's data channel carried 21-32 KB/s, below the 43 KB/s a
turn's base64 train needs. The page armed its ten-second ack deadline when `end` was queued,
so every turn of 7 s or more was sent a second time behind the first, and at the next deadline
was drawn as never having reached the server, which had accepted it.

The channel here drains at 25 KB/s on a clock the test steps. At each ten-second deadline the
test does what the page does: it asks the dispatcher for an automatic retry."""

from __future__ import annotations

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SETUP = """
const {OrderedDispatch} = await import('/capture-v62/ordered-dispatch.js');
const states = [];
const posts = [];
let answerPost = null;
let failPost = null;
const signals = [];
const post = turn => {
  posts.push({id: turn.id, session: turn.session, samples: turn.pcm.length,
    same: turn.pcm.every((value, index) => value === pcm[index])});
  signals.push(turn.signal);
  return new Promise((resolve, reject) => { answerPost = resolve; failPost = reject; });
};
let clock = 0;
const dispatcher = new OrderedDispatch({onState: state => states.push(state.type), now: () => clock,
  ...(usePost ? {post} : {})});
const RATE = 25_000;
const wire = [];
const channel = {readyState: 'open', bufferedAmount: 0, send(text) {
  wire.push(JSON.parse(text));
  this.bufferedAmount += text.length;
}};
const lease = 'live';
dispatcher.join({v62: [], legacy: []});
dispatcher.setPeer({lease, session: 'A', owner: 'owner-A', channel});
if (usePost && serverTakesPosts) dispatcher.allowPosts(lease);
dispatcher.reserve({id: 'turn', session: 'A', owner: 'owner-A'});
const pcm = Int16Array.from({length: 16_000 * seconds}, (_, i) => (i % 2000) - 1000 || 1);
const published = dispatcher.publish({id: 'turn', owner: 'owner-A', session: 'A', rate: 16_000, pcm,
  digest: 'digest-turn'});
const elapse = (ms, rate = RATE) => {
  clock += ms;
  channel.bufferedAmount = Math.max(0, channel.bufferedAmount - rate * ms / 1000);
};
const flush = async () => {
  await new Promise(resolve => setTimeout(resolve, 0));
  await new Promise(resolve => setTimeout(resolve, 0));
};
const ackAccepted = id => ({type: 'audio_turn_ack', turn_id: id, session_id: 'A', status: 'accepted',
  acceptance: 'durable_audio'});
const ackEmpty = id => ({type: 'audio_turn_ack', turn_id: id, status: 'rejected', reason: 'empty'});
const trains = () => wire.filter(m => m.phase === 'chunk' && m.seq === 1).length;
"""


def _run(page: Page, body: str, *, seconds: int, use_post: bool, server_takes_posts: bool = True) -> object:
    return page.evaluate(
        f"async ([seconds, usePost, serverTakesPosts]) => {{ {_SETUP}\n{body} }}",
        [seconds, use_post, server_takes_posts],
    )


def test_a_draining_channel_carries_one_train_and_the_turn_is_never_failed(static_page: Page) -> None:
    """No POST route: the train goes on the channel, and a deadline that comes while it is still
    draining does not queue a second copy behind it."""
    result = _run(static_page, """
      elapse(10_000);
      const drainingAtDeadline = channel.bufferedAmount > 0;
      const retriedWhileDraining = dispatcher.retry('turn');
      let waited = 10_000;
      while (channel.bufferedAmount > 0) { elapse(1000); waited += 1000; }
      const accepted = dispatcher.ack({type: 'audio_turn_ack', turn_id: 'turn', session_id: 'A',
        status: 'accepted', acceptance: 'durable_audio'}, lease);
      return {published, drainingAtDeadline, retriedWhileDraining, trains: trains(), drainedBy: waited,
        accepted, failed: states.includes('publication-failed'), settled: states.at(-1)};
    """, seconds=10, use_post=False)
    assert result == {"published": True, "drainingAtDeadline": True, "retriedWhileDraining": False,
        "trains": 1, "drainedBy": 18_000, "accepted": True, "failed": False, "settled": "accepted"}


def test_a_drained_channel_with_no_answer_is_still_retried(static_page: Page) -> None:
    """The guard is about a train still leaving, not a licence to wait forever."""
    result = _run(static_page, """
      elapse(30_000);
      const retried = dispatcher.retry('turn');
      return {retried, trains: trains()};
    """, seconds=3, use_post=False)
    assert result == {"retried": True, "trains": 2}


@pytest.mark.parametrize("seconds", [3, 10, 35])
def test_a_posted_turn_puts_no_audio_on_the_channel_and_is_accepted_once(
    static_page: Page, seconds: int
) -> None:
    """With the POST route the audio goes once, over HTTP. The channel carries the turn's `begin`,
    and an empty `end` marked `posted` once the server holds it; a deadline while the post is in
    flight sends nothing more."""
    result = _run(static_page, """
      const whilePosting = wire.map(m => `${m.phase}/${m.seq}`);
      const retriedWhilePosting = dispatcher.retry('turn');
      const beforeAnswer = [...states];
      answerPost(true);
      await new Promise(resolve => setTimeout(resolve, 0));
      await new Promise(resolve => setTimeout(resolve, 0));
      const close = wire.at(-1);
      const empty = dispatcher.ack({type: 'audio_turn_ack', turn_id: 'turn', status: 'rejected',
        reason: 'empty'}, lease);
      return {published, whilePosting, retriedWhilePosting, posts, beforeAnswer,
        close: `${close.phase}/${close.seq}/${'pcm' in close}/${close.posted}`, empty,
        failed: states.includes('publication-failed'), settled: states.at(-1), after: wire.length};
    """, seconds=seconds, use_post=True)
    assert result == {
        "published": True,
        "whilePosting": ["begin/0"],
        "retriedWhilePosting": False,
        "posts": [{"id": "turn", "session": "A", "samples": 16_000 * seconds, "same": True}],
        "beforeAnswer": ["attempted", "completed-end"],
        "close": "end/1/false/true",
        "empty": True,
        "failed": False,
        "settled": "accepted",
        "after": 2,
    }


def test_a_post_the_server_refuses_falls_back_to_one_train_on_the_same_opening(static_page: Page) -> None:
    """A server without the route (or a conversation it has not stored yet) still gets the turn,
    once, on the wire it always got: one `begin`, the chunks, one `end`."""
    result = _run(static_page, """
      answerPost(false);
      await new Promise(resolve => setTimeout(resolve, 0));
      await new Promise(resolve => setTimeout(resolve, 0));
      const accepted = dispatcher.ack({type: 'audio_turn_ack', turn_id: 'turn', session_id: 'A',
        status: 'accepted', acceptance: 'durable_audio'}, lease);
      const sent = wire.filter(m => m.phase === 'chunk').reduce((n, m) => n + atob(m.pcm).length / 2, 0);
      return {posts: posts.length, begins: wire.filter(m => m.phase === 'begin').length, trains: trains(),
        ends: wire.filter(m => m.phase === 'end').map(m => m.posted === true), sent, accepted,
        settled: states.at(-1), failed: states.includes('publication-failed')};
    """, seconds=3, use_post=True)
    assert result == {"posts": 1, "begins": 1, "trains": 1, "ends": [False], "sent": 48_000,
        "accepted": True, "settled": "accepted", "failed": False}


def test_a_turn_whose_post_outlives_its_deadline_does_not_hold_the_next_turn(static_page: Page) -> None:
    """The page's budget expires a turn whose post has not answered. Its opening is closed then,
    so the next turn is not stuck behind a post that may never answer."""
    result = _run(static_page, """
      dispatcher.expire('turn');
      const closed = wire.map(m => `${m.phase}/${m.seq}`);
      dispatcher.ack({type: 'audio_turn_ack', turn_id: 'turn', status: 'rejected', reason: 'empty'}, lease);
      dispatcher.reserve({id: 'next', session: 'A', owner: 'owner-A'});
      const next = dispatcher.publish({id: 'next', owner: 'owner-A', session: 'A', rate: 16_000,
        pcm: Int16Array.from([1, 2, 3]), digest: 'digest-next'});
      answerPost(true);
      await new Promise(resolve => setTimeout(resolve, 0));
      await new Promise(resolve => setTimeout(resolve, 0));
      return {closed, next, posts: posts.map(p => p.id), settled: states.filter(s => s === 'accepted').length};
    """, seconds=3, use_post=True)
    assert result == {"closed": ["begin/0", "end/1"], "next": True, "posts": ["turn", "next"], "settled": 1}


def test_a_server_that_does_not_offer_the_route_gets_the_train_at_once(static_page: Page) -> None:
    """No `voice_turn_upload_v1` in this peer's session capabilities: nothing is posted and the train leaves in the publishing
    task, exactly as before the route was used."""
    result = _run(static_page, """
      return {posts: posts.length, trains: trains(), ends: wire.filter(m => m.phase === 'end').length};
    """, seconds=3, use_post=True, server_takes_posts=False)
    assert result == {"posts": 0, "trains": 1, "ends": 1}


def test_a_hide_while_a_post_is_in_flight_puts_the_turn_on_the_channel_at_once(static_page: Page) -> None:
    """A page going away may never finish its post. The turn goes on the still-open channel in the
    same task, once; a post that answers later adds nothing to the wire."""
    result = _run(static_page, """
      const before = trains();
      dispatcher.stopPosting();
      const sent = wire.filter(m => m.phase === 'chunk').reduce((n, m) => n + atob(m.pcm).length / 2, 0);
      const atHide = {trains: trains(), sent, ends: wire.filter(m => m.phase === 'end').length};
      answerPost(false);
      await new Promise(resolve => setTimeout(resolve, 0));
      await new Promise(resolve => setTimeout(resolve, 0));
      return {before, atHide, after: trains(), posts: posts.length};
    """, seconds=3, use_post=True)
    assert result == {"before": 0, "atHide": {"trains": 1, "sent": 48_000, "ends": 1}, "after": 1, "posts": 1}


def test_a_channel_that_stops_draining_is_not_waited_on_forever(static_page: Page) -> None:
    """Draining is progress: a buffer that has not shrunk for ten seconds no longer holds the
    deadlines off, so a stalled channel ends in the notice and the outbox's own delivery."""
    result = _run(static_page, """
      const seen = [];
      for (let second = 1; second <= 12; second++) {
        elapse(1000, second <= 2 ? RATE : 0);
        seen.push(dispatcher.draining('turn'));
      }
      return {seen, retried: dispatcher.retry('turn')};
    """, seconds=10, use_post=False)
    # It drained for two seconds, then stopped: ten seconds after the last shrink it is stalled.
    assert result == {"seen": [True] * 11 + [False], "retried": True}


@pytest.mark.parametrize("failure", ["5xx", "rejected", "lost-202"])
def test_a_post_that_fails_any_way_sends_one_train_on_the_opening(static_page: Page, failure: str) -> None:
    """A 5xx (post resolves false), a fetch rejection, and a 202 the page never saw (the fetch
    rejects although the server stored it): each sends one train on the open `begin`; the server
    answers the train durably (a stored copy is acknowledged as a duplicate) and the turn settles
    once."""
    result = _run(static_page, """
      if (failure === '5xx') answerPost(false);
      else failPost(new TypeError('network'));
      await flush();
      const settled = dispatcher.ack(ackAccepted('turn'), lease);
      return {begins: wire.filter(m => m.phase === 'begin').length, trains: trains(),
        ends: wire.filter(m => m.phase === 'end').length, settled,
        accepted: states.filter(s => s === 'accepted').length, failed: states.includes('publication-failed')};
    """.replace("failure", f"'{failure}'"), seconds=3, use_post=True)
    assert result == {"begins": 1, "trains": 1, "ends": 1, "settled": True, "accepted": 1, "failed": False}


def test_a_post_past_the_deadline_then_a_late_202_settles_the_turn_once(static_page: Page) -> None:
    """The page's budget expires the turn while its post hangs; its opening is closed as a plain
    empty end (not `posted`: nothing says the server has it). A 202 that lands later settles it."""
    result = _run(static_page, """
      dispatcher.expire('turn');
      const close = wire.at(-1);
      dispatcher.ack(ackEmpty('turn'), lease);
      answerPost(true);
      await flush();
      return {close: `${close.phase}/${close.seq}/${close.posted === true}`, states, trains: trains()};
    """, seconds=3, use_post=True)
    assert result == {"close": "end/1/false", "states": ["attempted", "completed-end", "publication-failed",
        "accepted"], "trains": 0}


def test_send_again_during_a_post_cancels_it_and_sends_on_the_channel(static_page: Page) -> None:
    """At the deadline the bubble offers Send again. A tap while the post still hangs is not
    swallowed: the post is aborted and the turn goes on the channel, once."""
    result = _run(static_page, """
      dispatcher.expire('turn');
      dispatcher.ack(ackEmpty('turn'), lease);
      const retried = dispatcher.retry('turn', true);
      const aborted = signals[0].aborted;
      answerPost(true);
      await flush();
      const early = states.filter(s => s === 'accepted').length;
      const settled = dispatcher.ack(ackAccepted('turn'), lease);
      return {retried, aborted, early, trains: trains(), settled,
        accepted: states.filter(s => s === 'accepted').length};
    """, seconds=3, use_post=True)
    assert result == {"retried": True, "aborted": True, "early": 0, "trains": 1, "settled": True, "accepted": 1}


def test_a_reconnect_during_a_post_sends_the_turn_on_the_new_channel(static_page: Page) -> None:
    """A new peer while the post hangs: the post is aborted and the turn goes on the new channel at
    once, rather than waiting for a fetch that may not answer."""
    result = _run(static_page, """
      const newWire = [];
      const fresh = {readyState: 'open', bufferedAmount: 0, send(text) { newWire.push(JSON.parse(text)); }};
      dispatcher.setPeer({lease: 'next', session: 'A', owner: 'owner-A', channel: fresh});
      const aborted = signals[0].aborted;
      answerPost(true);
      await flush();
      const settled = dispatcher.ack(ackAccepted('turn'), 'next');
      return {aborted, phases: [...new Set(newWire.map(m => m.phase))], settled,
        accepted: states.filter(s => s === 'accepted').length};
    """, seconds=3, use_post=True)
    assert result == {"aborted": True, "phases": ["begin", "chunk", "end"], "settled": True, "accepted": 1}


def test_discarding_a_turn_during_its_post_cancels_the_post(static_page: Page) -> None:
    result = _run(static_page, """
      const discarded = dispatcher.discard('turn', 'A');
      return {discarded, aborted: signals[0].aborted, last: states.at(-1)};
    """, seconds=3, use_post=True)
    assert result == {"discarded": True, "aborted": True, "last": "omitted"}


def test_a_second_press_during_a_post_waits_and_then_posts_in_order(static_page: Page) -> None:
    result = _run(static_page, """
      dispatcher.reserve({id: 'second', session: 'A', owner: 'owner-A'});
      const intent = {id: 'second', owner: 'owner-A', session: 'A', rate: 16_000,
        pcm: Int16Array.from([5, 6, 7]), digest: 'digest-second'};
      const whilePosting = dispatcher.publish(intent);
      answerPost(true);
      await flush();
      dispatcher.ack(ackEmpty('turn'), lease);
      const after = dispatcher.publish(intent);
      return {whilePosting, after, posts: posts.map(p => p.id), trains: trains()};
    """, seconds=3, use_post=True)
    assert result == {"whilePosting": False, "after": True, "posts": ["turn", "second"], "trains": 0}
