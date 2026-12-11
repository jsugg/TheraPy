"""A turn of only digital silence leaves nothing durable and nothing sendable, through any exit.

Ledger only, in a blank page: the worker's turn ledger driven with the producers' own inputs (a
render source of 128-sample quanta at 16 kHz, a processor source of 480-sample frames at 48 kHz).
Lead rulings on the R11 review of the first-sound change: nothing durable is written while a
turn's normalized range is all zero; an interrupted or overlapping turn whose known range is all
zero ends as `no_sound`; the cue judges the range the final decision does.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SCENARIO = """
const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
const scenario = (render, upperUs = 0) => {
  const ledger = new TurnLedger();
  const rate = render ? 16000 : 48000;
  const length = render ? 128 : 480;
  const step = length * 1e6 / rate;
  const events = [];
  let time = 0;
  const send = (type, props = {}) => {
    const result = ledger.accept({type, ...props});
    events.push(...result);
    return result;
  };
  const read = (pcm = new Int16Array(length)) => {
    const effects = send('read', {source: 'mic1', timestampUs: time, rate, pcm, renderUs: [time]});
    time += step;
    return effects;
  };
  const loud = () => new Int16Array(length).fill(2000);
  const arm = (id = 'A', props = {}) => {
    send('arm', {id, mode: 'hold', owner: 'owner', session: 'session', pressUs: time, deliveredUs: time, ...props});
    send('promote', {id});
    send('policy', {id, granted: true});
  };
  const release = (id = 'A', props = {atUs: time}) => send('release', {id, ...props});
  const barrier = () => send('input-barrier', {atUs: time + 1});
  if (!render) send('evidence', {lowerUs: 0, upperUs});
  send('attach', {source: 'mic1', epoch: 'mic1', atUs: 0, timeKind: render ? 'render' : 'native', tailUs: 100000});
  const outcome = id => events.filter(e => (e.id === id || e.ids?.includes(id))
    && ['publication', 'draft', 'overlap', 'not-recorded', 'discarded'].includes(e.type))
    .map(e => e.type === 'not-recorded' ? `not-recorded:${e.reason}` : e.type);
  return {ledger, send, read, loud, arm, release, barrier, events, outcome, get time() { return time; }};
};
"""


def _run(page: Page, body: str) -> dict[str, object]:
    return cast(
        "dict[str, object]", page.evaluate(f"async () => {{ {_SCENARIO}\n{body} }}")
    )


@pytest.mark.parametrize("render", [True, False], ids=["render", "processor"])
def test_a_silent_hold_writes_no_checkpoint_until_it_has_sound(
    static_page: Page, render: bool
) -> None:
    """Observation window: a 2.1 s silent hold, a checkpoint request, then sound and another.
    Reds when the silent hold writes a checkpoint, or when the sounded one never stores its sound."""
    result = _run(
        static_page,
        f"""
      const s = scenario({str(render).lower()});
      s.read();
      s.arm();
      while (s.time < 2_100_000) s.read();
      const silent = s.send('checkpoint', {{id: 'A', atUs: s.time}}).filter(e => e.type === 'checkpoint');
      s.read(s.loud());
      s.read();
      // The page acknowledges each write; a checkpoint holds at most 32,768 samples.
      const written = [];
      for (let i = 0; i < 4; i++) {{
        const checkpoint = s.send('checkpoint', {{id: 'A', atUs: s.time}}).find(e => e.type === 'checkpoint');
        if (!checkpoint) break;
        written.push(checkpoint);
        s.send('checkpoint-ack', {{id: 'A', checkpointRevision: checkpoint.revision, committed: true}});
      }}
      return {{silent: silent.length, written: written.length > 0,
        sounded: written.some(e => Array.prototype.some.call(e.raw.pcm, x => x !== 0))}};
    """,
    )
    assert result == {"silent": 0, "written": True, "sounded": True}, result


@pytest.mark.parametrize("render", [True, False], ids=["render", "processor"])
def test_a_hidden_silent_hold_ends_as_no_sound(static_page: Page, render: bool) -> None:
    """Observation window: a silent hold the page interrupts (a hide), then the producer's
    flush (render) or the stop deadline (processor). Reds when anything is kept for it."""
    result = _run(
        static_page,
        f"""
      const s = scenario({str(render).lower()});
      s.read();
      s.arm();
      while (s.time < 2_100_000) s.read();
      s.send('interrupt', {{atUs: s.time}});
      // The worklet renders on through T after a hide: the hold's end is captured (R46 finding 1).
      if ({str(render).lower()}) {{ const end = s.time; while (s.time - 8000 < end + 100000) s.read(); }}
      if ({str(render).lower()}) s.send('flush', {{source: 'mic1', reason: 'suspend'}});
      else s.send('deadline', {{id: 'A', atUs: s.time}});
      return {{outcome: s.outcome('A')}};
    """,
    )
    assert result == {"outcome": ["not-recorded:no_sound"]}, result


@pytest.mark.parametrize("render", [True, False], ids=["render", "processor"])
def test_two_overlapping_silent_holds_end_as_no_sound(
    static_page: Page, render: bool
) -> None:
    """Observation window: A released and B pressed one frame later, inside A's tail (render) or
    inside A's 20 ms clock width (processor), both silent. Reds when they become an overlap (a card whose audio is all zero) instead of
    two `no_sound` outcomes."""
    result = _run(
        static_page,
        f"""
      const s = scenario({str(render).lower()}, {0 if render else 20000});
      // Enough before the press for its earliest place on the 20 ms clock to be captured (R46 1).
      for (let i = 0; i < 3; i++) s.read();
      s.arm('A');
      for (let i = 0; i < 20; i++) s.read();
      s.release('A');
      s.read();
      s.arm('B');
      for (let i = 0; i < 20; i++) s.read();
      s.release('B');
      for (let i = 0; i < 40; i++) s.read();
      s.barrier();
      return {{a: s.outcome('A'), b: s.outcome('B')}};
    """,
    )
    assert result == {"a": ["not-recorded:no_sound"], "b": ["not-recorded:no_sound"]}, (
        result
    )


@pytest.mark.parametrize("sounded", ["A", "B", "after-first-end"],
                         ids=["before-successor-press", "after-successor-press-before-first-end", "after-first-end"])
def test_an_overlap_of_a_silent_and_a_sounded_hold_keeps_the_sound(
    static_page: Page, sounded: str
) -> None:
    """Sound before A's inclusive end belongs to A, even after B's press.

    Sound after that end belongs to B; each publication equals its own input span.
    """
    result = _run(
        static_page,
        f"""
      const s = scenario(true);
      const input = [];
      const read = s.read;
      s.read = pcm => {{
        const frame = pcm ?? new Int16Array(128);
        input.push(...frame);
        return read(frame);
      }};
      const loudFor = id => id === '{sounded}' || id === 'A' && '{sounded}' === 'after-first-end' ? s.loud() : undefined;
      s.read();
      s.arm('A');
      for (let i = 0; i < 20; i++) s.read(i === 10 ? loudFor('A') : undefined);
      s.release('A');
      s.read();
      s.arm('B');
      for (let i = 0; i < 20; i++) s.read('{sounded}' === 'after-first-end' ? (i === 14 ? s.loud() : undefined) : (i === 10 ? loudFor('B') : undefined));
      s.release('B');
      for (let i = 0; i < 40; i++) s.read();
      s.barrier();
      for (const p of s.events.filter(e => e.type === 'publication')) {{
        s.send('published', {{id: p.id, revision: p.revision}});
      }}
      s.barrier();
      let beforeBAck=null;
      if ('{sounded}' === 'after-first-end') {{
        const publications=s.events.filter(e=>e.type==='publication'&&e.id==='B');
        beforeBAck={{publications:publications.length,sealed:s.events.filter(e=>e.type==='sealed'&&e.id==='B').length}};
        for(const p of publications)s.send('published',{{id:p.id,revision:p.revision}});
      }}
      const sent = s.events.filter(e => e.type === 'publication');
      return {{a:s.outcome('A'), b:s.outcome('B'), input, beforeBAck,
        cards:s.events.filter(e=>e.type==='overlap').length,
        drafts:s.events.filter(e=>e.type==='draft').length,
        sealed:s.events.filter(e=>e.type==='sealed').map(e=>({{id:e.id,revision:e.revision,first:e.first,end:e.end}})),
        sent:sent.map(e=>({{id:e.id,revision:e.revision,first:e.first,end:e.end,pcm:Array.from(e.pcm)}}))}};
    """,
    )
    assert result["a"] == ["publication"], result
    expected_b = ["publication"] if sounded == "after-first-end" else ["not-recorded:no_sound"]
    assert result["b"] == expected_b, result
    assert result["cards"] == 0, result
    assert result["drafts"] == 0, result
    sent = cast(list[dict[str, Any]], result["sent"])
    assert [e["id"] for e in sent] == (["A", "B"] if sounded == "after-first-end" else ["A"]), result
    assert result["sealed"] == [{k: e[k] for k in ("id", "revision", "first", "end")} for e in sent], result
    assert (sent[0]["first"], sent[0]["end"]) == (128, 4480), result
    assert sent[0]["pcm"] == cast(list[int], result["input"])[128:4480], result
    assert 2000 in sent[0]["pcm"], result
    if sounded == "after-first-end":
        assert result["beforeBAck"] == {"publications": 1, "sealed": 0}, result
        assert (sent[1]["first"], sent[1]["end"]) == (4480, 7168), result
        assert sent[1]["pcm"] == cast(list[int], result["input"])[4480:7168], result
        assert 2000 in sent[1]["pcm"], result



def test_a_later_press_does_not_light_its_cue_on_the_earlier_turns_last_quantum(
    static_page: Page,
) -> None:
    """Observation window: A released at 245 ms; B pressed at 345 ms, outside A's overlap check;
    A's last rendered quantum (sound) is read after B arms; B is silent. Reds when B reports a
    first sound although its own outcome is `no_sound`."""
    result = _run(
        static_page,
        """
      const s = scenario(true);
      s.read();
      s.arm('A');
      while (s.time < 248_000) s.read();
      s.release('A', {atUs: 245_000});
      while (s.time < 344_000) s.read();
      s.arm('B', {pressUs: 345_000, deliveredUs: 345_000});
      s.read(s.loud());
      s.read();
      const published = s.barrier().find(e => e.id === 'A' && e.type === 'publication');
      if (published) s.send('published', {id: 'A', revision: published.revision});
      for (let i = 0; i < 10; i++) s.read();
      s.release('B');
      for (let i = 0; i < 20; i++) s.read();
      s.barrier();
      return {bSound: s.events.some(e => e.id === 'B' && e.type === 'sound'), b: s.outcome('B')};
    """,
    )
    assert result == {"bSound": False, "b": ["not-recorded:no_sound"]}, result


def test_sound_only_in_the_release_tail_is_sent_without_a_live_cue(
    static_page: Page,
) -> None:
    """The tail policy, pinned: audio stamped inside a released turn's tail is the turn's own and
    is sent, but no first sound is reported while the hold was live, so the dock shows no cue.
    Reds when the tail-only turn is not published or a sound is reported before the release."""
    result = _run(
        static_page,
        """
      const s = scenario(true);
      s.read();
      s.arm();
      for (let i = 0; i < 30; i++) s.read();
      s.release();
      const beforeRelease = s.events.some(e => e.type === 'sound');
      s.read(s.loud());
      for (let i = 0; i < 20; i++) s.read();
      s.barrier();
      return {beforeRelease, a: s.outcome('A')};
    """,
    )
    assert result == {"beforeRelease": False, "a": ["publication"]}, result


def test_the_sound_scan_reads_each_frame_once(static_page: Page) -> None:
    """Observation window: a 600-quantum silent hold. Counts how many retained frames the ledger
    visits while it reads; a scan that re-reads from the oldest frame on every batch visits
    about 180,000. Reds when the visits grow faster than the frames read."""
    result = _run(
        static_page,
        """
      const s = scenario(true);
      s.read();
      s.arm();
      const iterate = Array.prototype[Symbol.iterator];
      let visits = 0;
      Array.prototype[Symbol.iterator] = function () {
        const inner = iterate.call(this);
        if (!(this[0]?.pcm instanceof Int16Array) || !('first' in this[0])) return inner;
        return {next: () => { const step = inner.next(); if (!step.done) visits++; return step; },
          [Symbol.iterator]() { return this; }};
      };
      try {
        for (let i = 0; i < 600; i++) s.read();
      } finally {
        Array.prototype[Symbol.iterator] = iterate;
      }
      return {frames: 600, visits};
    """,
    )
    assert cast("int", result["visits"]) <= 4 * cast("int", result["frames"]), result


@pytest.mark.parametrize("render", [True, False], ids=["render", "processor"])
def test_a_checkpoint_before_the_samples_reach_the_press_writes_nothing(
    static_page: Page, render: bool
) -> None:
    """Observation window: a press 500 ms ahead of the last sample read (a stalled microphone),
    a checkpoint request, then sound past the press and another. Reds when the first request
    throws or writes, or when the later one does not store the sound."""
    result = _run(
        static_page,
        f"""
      const s = scenario({str(render).lower()});
      s.read();
      const pressUs = s.time + 500_000;
      s.arm('A', {{pressUs, deliveredUs: pressUs}});
      let early;
      try {{
        early = s.send('checkpoint', {{id: 'A', atUs: s.time}}).filter(e => e.type === 'checkpoint').length;
      }} catch (error) {{
        early = String(error);
      }}
      while (s.time < pressUs + 200_000) s.read(s.loud());
      const later = s.send('checkpoint', {{id: 'A', atUs: s.time}}).find(e => e.type === 'checkpoint');
      return {{early, sounded: Boolean(later && Array.prototype.some.call(later.raw.pcm, x => x !== 0))}};
    """,
    )
    assert result == {"early": 0, "sounded": True}, result


def test_sound_after_a_released_turns_tail_does_not_send_it(static_page: Page) -> None:
    """A silent hold released, its tail silent, sound arriving only after the tail: the sound is
    the next moment's, not the turn's. Reds when that later sound makes the turn sendable."""
    result = _run(
        static_page,
        """
      const s = scenario(true);
      s.read();
      s.arm();
      for (let i = 0; i < 30; i++) s.read();
      s.release();
      for (let i = 0; i < 20; i++) s.read();
      s.read(s.loud());
      for (let i = 0; i < 10; i++) s.read();
      s.barrier();
      return {a: s.outcome('A')};
    """,
    )
    assert result == {"a": ["not-recorded:no_sound"]}, result


def test_an_overlap_keeps_the_later_holds_sound_past_the_earlier_holds_end(
    static_page: Page,
) -> None:
    """B pressed inside A's tail, A silent, B's only sound after A's range ends. Clean sources split
    (R48 4): B is sent with its sound, A has none. Reds when B's sound is not sent."""
    result = _run(
        static_page,
        """
      const s = scenario(true);
      s.read();
      s.arm('A');
      for (let i = 0; i < 20; i++) s.read();
      s.release('A');
      s.read();
      s.arm('B');
      for (let i = 0; i < 20; i++) s.read(i === 18 ? s.loud() : undefined);
      s.release('B');
      for (let i = 0; i < 40; i++) s.read();
      s.barrier();
      for (const p of s.events.filter(e => e.type === 'publication')) {
        s.send('published', {id: p.id, revision: p.revision});
      }
      s.barrier();
      const sent = s.events.filter(e => e.type === 'publication');
      return {a: s.outcome('A'), b: s.outcome('B'),
        heard: sent.some(p => p.id === 'B' && Array.prototype.some.call(p.pcm, x => x !== 0))};
    """,
    )
    assert result == {
        "a": ["not-recorded:no_sound"],
        "b": ["publication"],
        "heard": True,
    }, result


_UNPROVED = {
    # The microphone delivers nothing after the press: none of the hold's samples exist.
    "no-samples-after-the-press": (
        0,
        """
      for (let i = 0; i < 20; i++) s.read();
      s.arm();
      s.send('deadline', {id: 'A', atUs: s.time + 2_000_000});
    """,
    ),
    # Without a clock, zeros from before the press say nothing about the hold.
    "no-samples-after-the-press-without-a-clock": (
        -1,
        """
      for (let i = 0; i < 20; i++) s.read();
      s.arm();
      s.send('deadline', {id: 'A', atUs: s.time + 2_000_000});
    """,
    ),
    "interrupted-with-no-samples-after-the-press-without-a-clock": (
        -1,
        """
      for (let i = 0; i < 20; i++) s.read();
      s.arm();
      s.send('interrupt', {atUs: s.time + 2_000_000});
      s.send('eof', {source: 'mic1'});
    """,
    ),
    # Without a clock the hold cannot be told apart from a cancelled gesture's omitted samples.
    "omission-without-a-clock": (
        -1,
        """
      s.read();
      s.arm('X');
      for (let i = 0; i < 20; i++) s.read();
      s.send('cancel', {id: 'X', atUs: s.time});
      s.read();
      s.arm();
      for (let i = 0; i < 20; i++) s.read();
      s.send('deadline', {id: 'A', atUs: s.time});
    """,
    ),
}


@pytest.mark.parametrize("case", list(_UNPROVED))
def test_a_silent_hold_with_missing_samples_is_unproved_not_silent(
    static_page: Page, case: str
) -> None:
    """Observation window: a silent processor hold ended by its deadline whose samples are
    missing or unplaceable. Unproved input is not silence: reds when the hold ends as `no_sound`
    instead of `unproved_capture`."""
    upper_us, body = _UNPROVED[case]
    result = _run(
        static_page,
        f"""
      const s = scenario(false, {upper_us});
      {body}
      return {{outcome: s.outcome('A')}};
    """,
    )
    assert result == {"outcome": ["not-recorded:unproved_capture"]}, result
