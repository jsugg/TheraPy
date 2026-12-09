"""`no_sound` is a claim about the microphone and a checkpoint a claim about the hold: both need proof.

Ledger only, in a blank page, rebuilt from the R39 re-check's replays (army/R39-logs/replay.mjs).
Lead ruling on R39: `no_sound` only when the hold's samples are known to have been captured from
the press to the end, continuously and with no loss evidence, and are all zero in what would be
sent. Without that proof a turn with sound keeps its incomplete draft and one without ends as
`unproved_capture` with nothing kept.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SCENARIO = """
const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
const scenario = ({render = false, clock = 'valid', pre = 0, counter, upperUs = 0, preFrames = 20} = {}) => {
  const ledger = new TurnLedger();
  const rate = render ? 16000 : 48000, n = render ? 128 : 480, dt = n * 1e6 / rate;
  const events = [];
  const reads = [];
  let t = 0;
  const send = (type, props = {}) => {
    const out = ledger.accept({type, ...props});
    events.push(...out);
    return out;
  };
  const read = (value = 0, options = {}) => {
    const pcm = value instanceof Int16Array ? value : new Int16Array(n).fill(value);
    const at = options.timestampUs ?? t;
    reads.push({at, n: pcm.length});
    const out = send('read', {source: 'mic', timestampUs: at, renderUs: [at], pcm, rate, ...options});
    t = at + dt;
    return out;
  };
  const arm = (id = 'A', props = {}) => {
    send('arm', {id, pressUs: t, deliveredUs: t, owner: 'o', session: 's', mode: 'hold', ...props});
    send('promote', {id});
    send('policy', {id, granted: true});
  };
  // The page answers every discard-counter check with the counter it reads.
  const answer = (discardedFrames = counter) => {
    for (const check of events.filter(e => e.type === 'check-discard-counter' && !e.answered)) {
      check.answered = true;
      send('discard-counter', {id: check.id, source: check.source, discardedFrames,
        atUs: t, readThroughUs: t, revisionAtCut: check.revisionAtCut});
    }
  };
  const seal = () => {
    send('input-barrier', {atUs: t + 1e6});
    if (counter !== undefined) answer();
    for (const proposal of events.filter(e => e.type === 'publication' && !e.answered)) {
      proposal.answered = true;
      send('published', {id: proposal.id, revision: proposal.revision});
    }
  };
  const outcome = id => events.filter(e => (e.id === id || e.ids?.includes(id))
    && ['publication', 'draft', 'overlap', 'not-recorded', 'discarded'].includes(e.type))
    .map(e => e.type === 'not-recorded' || e.type === 'draft' ? `${e.type}:${e.reason}` : e.type);
  const checkpoints = id => events.filter(e => e.type === 'checkpoint' && e.id === id);
  if (clock === 'valid') send('evidence', {lowerUs: 0, upperUs});
  else if (clock === 'invalid') send('evidence', {lowerUs: 0, upperUs: -1});
  else send('clock-refused');
  send('attach', {source: 'mic', epoch: 'mic', atUs: 0, timeKind: render ? 'render' : 'native',
    tailUs: 100000, discardedFrames: counter});
  for (let i = 0; i < preFrames; i++) read(pre);
  // Every read began where the one before it ended.
  const continuous = () => reads.every((r, i) => i === 0 || r.at === reads[i - 1].at + reads[i - 1].n * 1e6 / rate);
  return {send, read, arm, answer, seal, outcome, checkpoints, events, n, dt, continuous,
    get t() { return t; }};
};
"""


def _run(page: Page, body: str) -> dict[str, object]:
    return cast(
        "dict[str, object]", page.evaluate(f"async () => {{ {_SCENARIO}\n{body} }}")
    )


_CLOCKLESS = ["invalid", "refused"]

_CLOCKLESS_EXITS = {
    "release": """
      s.send('release', {id: 'A', atUs: s.t});
      for (let i = 0; i < 20; i++) s.read();
      s.seal();
      s.send('deadline', {id: 'A', atUs: s.t + 1e6});
    """,
    "hide": """
      s.send('interrupt', {atUs: s.t + 100000});
      s.send('eof', {source: 'mic'});
      s.send('deadline', {id: 'A', atUs: s.t + 1e6});
    """,
    "deadline": "s.send('deadline', {id: 'A', atUs: s.t + 100000});",
}


@pytest.mark.parametrize("exit_", list(_CLOCKLESS_EXITS))
@pytest.mark.parametrize("clock", _CLOCKLESS)
def test_zeros_after_a_press_without_a_clock_are_unproved(
    static_page: Page, clock: str, exit_: str
) -> None:
    """R39 matrix rows processor x invalid/refused x zeros: without a clock nothing places the
    zeros inside the hold. Reds when the hold ends as `no_sound` or keeps anything."""
    result = _run(
        static_page,
        f"""
      const s = scenario({{clock: '{clock}'}});
      s.arm();
      for (let i = 0; i < 24; i++) s.read();
      {_CLOCKLESS_EXITS[exit_]}
      return {{outcome: s.outcome('A')}};
    """,
    )
    assert result == {"outcome": ["not-recorded:unproved_capture"]}, result


def test_zeros_received_after_the_press_but_captured_before_it_are_unproved(
    static_page: Page,
) -> None:
    """R39 edge: an invalid clock, a press 100 ms ahead of the samples, five zero frames
    received after the arm that were all captured before the press. Reception order is not
    capture time: reds when the hold ends as `no_sound`."""
    result = _run(
        static_page,
        """
      const s = scenario({clock: 'invalid'});
      const press = s.t + 100000;
      s.arm('A', {pressUs: press, deliveredUs: press});
      for (let i = 0; i < 5; i++) s.read();
      s.send('checkpoint', {id: 'A', atUs: press + 10000});
      s.send('deadline', {id: 'A', atUs: press + 1e6});
      return {outcome: s.outcome('A')};
    """,
    )
    assert result == {"outcome": ["not-recorded:unproved_capture"]}, result


@pytest.mark.parametrize("clock", _CLOCKLESS)
def test_sound_after_a_press_without_a_clock_keeps_its_draft(
    static_page: Page, clock: str
) -> None:
    """The other half of the rule: without a clock, surviving sound is still the existing raw
    incomplete draft. Reds when it is dropped or judged silent."""
    result = _run(
        static_page,
        f"""
      const s = scenario({{clock: '{clock}'}});
      s.arm();
      for (let i = 0; i < 24; i++) s.read(2000);
      s.send('deadline', {{id: 'A', atUs: s.t + 100000}});
      const draft = s.events.find(e => e.type === 'draft');
      return {{outcome: s.outcome('A'), raw: Boolean(draft?.raw), granted: draft?.granted}};
    """,
    )
    assert result == {
        "outcome": ["draft:deadline"],
        "raw": True,
        "granted": False,
    }, result


def test_processor_zeros_with_discard_counter_loss_in_the_turn_are_unproved(
    static_page: Page,
) -> None:
    """R39 edge: a valid clock, the discard counter showing one dropped frame inside the hold,
    then zeros through the release. Loss evidence is read before silence is judged: reds when
    the hold ends as `no_sound`."""
    result = _run(
        static_page,
        """
      const s = scenario({counter: 0});
      s.arm();
      for (let i = 0; i < 10; i++) s.read();
      s.send('discard-counter', {source: 'mic', discardedFrames: 1, atUs: s.t + 100000, readThroughUs: s.t});
      s.read(0, {timestampUs: s.t + 100000});
      for (let i = 0; i < 10; i++) s.read();
      s.send('release', {id: 'A', atUs: s.t});
      for (let i = 0; i < 20; i++) s.read();
      s.seal();
      s.answer(1);
      return {outcome: s.outcome('A')};
    """,
    )
    assert result == {"outcome": ["not-recorded:unproved_capture"]}, result


def test_processor_zeros_with_an_unchanged_discard_counter_are_no_sound(
    static_page: Page,
) -> None:
    """Control for the loss case: the counter checked and unchanged, zeros from press to
    release. Reds when proved silence is no longer `no_sound`."""
    result = _run(
        static_page,
        """
      const s = scenario({counter: 0});
      s.arm();
      for (let i = 0; i < 21; i++) s.read();
      s.send('release', {id: 'A', atUs: s.t});
      for (let i = 0; i < 20; i++) s.read();
      s.seal();
      return {outcome: s.outcome('A')};
    """,
    )
    assert result == {"outcome": ["not-recorded:no_sound"]}, result


def test_worklet_zeros_with_a_dropped_quantum_in_the_turn_are_unproved(
    static_page: Page,
) -> None:
    """R39 edge: the worklet reports a dropped quantum inside a hold of zeros. Reds when the
    hold ends as `no_sound`."""
    result = _run(
        static_page,
        """
      const s = scenario({render: true});
      s.arm();
      for (let i = 0; i < 10; i++) s.read();
      s.read(0, {dropped: 1, timestampUs: s.t + 8000});
      s.send('release', {id: 'A', atUs: s.t});
      for (let i = 0; i < 20; i++) s.read();
      s.seal();
      return {outcome: s.outcome('A')};
    """,
    )
    assert result == {"outcome": ["not-recorded:unproved_capture"]}, result


def test_processor_zeros_across_a_timestamp_gap_are_unproved(static_page: Page) -> None:
    """A source without a discard counter, a 100 ms hole in the frame timestamps inside a hold
    of zeros: the gap is discontinuity evidence. Reds when the hold ends as `no_sound`."""
    result = _run(
        static_page,
        """
      const s = scenario();
      s.arm();
      for (let i = 0; i < 10; i++) s.read();
      s.read(0, {timestampUs: s.t + 100000});
      for (let i = 0; i < 10; i++) s.read();
      s.send('release', {id: 'A', atUs: s.t});
      for (let i = 0; i < 20; i++) s.read();
      s.seal();
      return {outcome: s.outcome('A')};
    """,
    )
    assert result == {"outcome": ["not-recorded:unproved_capture"]}, result


@pytest.mark.parametrize("producer", ["processor", "render"])
def test_a_hold_with_no_samples_of_its_own_writes_no_checkpoint(
    static_page: Page, producer: str
) -> None:
    """R39 edge: pre-press noise, a press 100 ms ahead of the last read, no read after it (an
    invalid clock on processor, no stamped quantum at the press on worklet). A checkpoint keeps
    only audio proved to be the hold's: reds when the ring start is checkpointed."""
    render = "true" if producer == "render" else "false"
    result = _run(
        static_page,
        f"""
      const s = scenario({{clock: 'invalid', render: {render}, pre: 1}});
      const press = s.t + 100000;
      s.arm('A', {{pressUs: press, deliveredUs: press}});
      s.send('checkpoint', {{id: 'A', atUs: press + 100000}});
      s.send('deadline', {{id: 'A', atUs: press + 1e6}});
      return {{checkpoints: s.checkpoints('A').length, outcome: s.outcome('A')}};
    """,
    )
    assert result == {"checkpoints": 0, "outcome": ["not-recorded:unproved_capture"]}, (
        result
    )


@pytest.mark.parametrize("clock", _CLOCKLESS)
def test_sound_after_a_press_without_a_clock_writes_no_checkpoint(
    static_page: Page, clock: str
) -> None:
    """Without a clock nothing places received frames inside the hold, so none of them is
    checkpointed; the deadline still keeps the raw draft. Reds when a clockless checkpoint is
    written."""
    result = _run(
        static_page,
        f"""
      const s = scenario({{clock: '{clock}', pre: 2000}});
      s.arm();
      for (let i = 0; i < 24; i++) s.read(2000);
      s.send('checkpoint', {{id: 'A', atUs: s.t}});
      s.send('deadline', {{id: 'A', atUs: s.t + 100000}});
      return {{checkpoints: s.checkpoints('A').length, outcome: s.outcome('A')}};
    """,
    )
    assert result == {"checkpoints": 0, "outcome": ["draft:deadline"]}, result


@pytest.mark.parametrize("producer", ["processor", "render"])
def test_a_checkpoint_starts_at_the_holds_own_first_sample(
    static_page: Page, producer: str
) -> None:
    """Control: pre-press noise, then sound after the press. The checkpoint starts at the
    hold's range, never at the ring start. Reds when pre-press audio is checkpointed."""
    render = "true" if producer == "render" else "false"
    result = _run(
        static_page,
        f"""
      const s = scenario({{render: {render}, pre: 2000}});
      const press = 20 * s.n;
      s.arm();
      for (let i = 0; i < 24; i++) s.read(3000);
      s.send('bind-session', {{id: 'A', session: 's'}});
      s.send('checkpoint', {{id: 'A', atUs: s.t}});
      const [c] = s.checkpoints('A');
      return {{first: c?.raw.first >= press - ({render} ? 16 : 0), pre: c ? [...c.raw.pcm].includes(2000) : null}};
    """,
    )
    assert result == {"first": True, "pre": False}, result


@pytest.mark.parametrize("render", [False, True], ids=["processor", "render"])
def test_the_first_checkpoint_of_a_hold_that_starts_silent_holds_sound(
    static_page: Page, render: bool
) -> None:
    """R39 finding 4: 2 s of zeros (3 s on render, past its 32768-sample chunk), then speech. The first checkpoint written was a capped
    all-zero prefix (marked safe), so a reload between chunks saw silence and revoked a live
    turn. Every checkpoint is acknowledged; the first must have sound in its raw samples and, when
    it carries a safe slice, in that slice. Reds when the first one is zero in either."""
    result = _run(
        static_page,
        f"""
      const s = scenario({{render: {str(render).lower()}}});
      const quanta = Math.round({"3 * 16000" if render else "2 * 48000"} / s.n);
      const tick = () => {{
        for (const e of s.send('checkpoint', {{id: 'A', atUs: s.t}}))
          if (e.type === 'checkpoint') s.send('checkpoint-ack', {{id: 'A', checkpointRevision: e.revision, committed: true}});
      }};
      s.arm();
      for (let i = 0; i < quanta; i++) {{ s.read(); tick(); }}
      for (let i = 0; i < 40; i++) {{ s.read(900); tick(); }}
      const heard = pcm => pcm.some(v => v !== 0);
      const [first] = s.checkpoints('A');
      const slice = first?.safe && first.raw.pcm.slice(first.safe.first - first.raw.first, first.safe.end - first.raw.first);
      return {{written: Boolean(first), raw: Boolean(first) && heard(first.raw.pcm),
        safe: first?.safe ? heard(slice) : null}};
    """,
    )
    assert result["written"], result
    assert result["raw"], result
    assert result["safe"] in (True, None), result


@pytest.mark.parametrize("render", [False], ids=["processor"])
def test_a_successor_whose_only_sound_was_read_while_its_start_waited_lights_its_cue(
    static_page: Page, render: bool
) -> None:
    """R39 finding 5 (replay "worklet successor has one sounded batch while waiting"): B's only
    sounded batch is read while A, released, still owns the frontier. When A commits, B's start
    is known and what was already read is scanned. Reds when B has no sound effect before its
    release."""
    result = _run(
        static_page,
        f"""
      const s = scenario({{render: {str(render).lower()}}});
      s.arm('A');s.read(2000);
      for (let i = 0; i < 10; i++) s.read();
      s.send('release', {{id: 'A', atUs: s.t}});
      for (let i = 0; i < 13; i++) s.read();
      s.arm('B');s.read(2000);
      const waiting = s.events.filter(e => e.type === 'sound' && e.id === 'B').length;
      s.seal();
      const beforeRelease = s.events.filter(e => e.type === 'sound' && e.id === 'B').length;
      s.send('release', {{id: 'B', atUs: s.t}});
      for (let i = 0; i < 20; i++) s.read();
      s.seal();
      return {{waiting, beforeRelease, a: s.outcome('A'), b: s.outcome('B')}};
    """,
    )
    assert result == {
        "waiting": 0,
        "beforeRelease": 1,
        "a": ["publication"],
        "b": ["publication"],
    }, result


_RENDER_SUCCESSOR_CUE = """
 // frameFixtureLedger, capture_frame_fixture_input.js:17-21, maps these moments exactly.
 const s=scenario({render:true,preFrames:0}),input=[];
 const read=(value=0)=>{input.push(...new Int16Array(128).fill(value));s.read(value);};
 for(let i=0;i<20;i++)read();
 const pressA=s.t/62.5;s.arm('A');read(2000);for(let i=0;i<10;i++)read();
 const releaseA=s.t/62.5;s.send('release',{id:'A',atUs:s.t});
 for(let i=0;i<13;i++)read();
 const pressB=s.t/62.5;s.arm('B');if(ownSound)read();read(2000);
 const waiting=s.events.filter(e=>e.type==='sound'&&e.id==='B').length;
 s.seal();
 const beforeRelease=s.events.filter(e=>e.type==='sound'&&e.id==='B').length;
 const releaseB=s.t/62.5;s.send('release',{id:'B',atUs:s.t});for(let i=0;i<20;i++)read();s.seal();
 const end=frame=>Math.ceil(((Math.floor(frame/128)+1)*128+1600)/128)*128;
 const ea=end(releaseA),eb=end(releaseB);
 const pubs=s.events.filter(e=>e.type==='publication');
 const exact=(id,first,last)=>{const p=pubs.find(e=>e.id===id),seal=s.events.find(e=>e.type==='sealed'&&e.id===id);
 return Boolean(p&&seal&&p.revision===seal.revision&&p.first===seal.first&&p.end===seal.end&&p.first===first&&p.end===last&&p.pcm.length===last-first&&p.pcm.every((v,i)=>v===input[first+i]));};
 return {waiting,beforeRelease,a:s.outcome('A'),b:s.outcome('B'),aExact:exact('A',pressA,ea),bExact:ownSound?exact('B',Math.max(pressB,ea),eb):!pubs.some(e=>e.id==='B'),
 input:{pressA,releaseA,pressB,releaseB,ea,eb,soundedBlocks:input.flatMap((v,i)=>v&&i%128===0?[i,i+128]:[])},publications:pubs.map(e=>({id:e.id,first:e.first,end:e.end}))};"""


def _render_successor_cue(page: Page, *, own_sound: bool) -> dict[str, object]:
    return _run(page, f"const ownSound = {str(own_sound).lower()};\n" + _RENDER_SUCCESSOR_CUE)


def test_a_successor_whose_only_sound_belongs_to_the_sent_first_hold_stays_quiet(
    static_page: Page,
) -> None:
    result = _render_successor_cue(static_page, own_sound=False)
    assert result["waiting"] == 0, result
    assert result["beforeRelease"] == 0, result
    assert result["a"] == ["publication"], result
    assert result["b"] == ["not-recorded:no_sound"], result
    assert result["aExact"] is True, result
    assert result["bExact"] is True, result


def test_a_successor_with_its_own_sound_read_while_its_start_waited_lights_its_cue(
    static_page: Page,
) -> None:
    result = _render_successor_cue(static_page, own_sound=True)
    assert result["waiting"] == 0, result
    assert result["beforeRelease"] == 1, result
    assert result["a"] == ["publication"], result
    assert result["b"] == ["publication"], result
    assert result["aExact"] is True, result
    assert result["bExact"] is True, result


def test_a_one_lsb_pulse_lost_to_clock_refinement_lights_the_cue_then_ends_as_no_sound(
    static_page: Page,
) -> None:
    """R39 finding 5, registered and not chased (lead ruling on R39 6): the processor's clock
    narrows after a two-sample +1 LSB pulse was scanned. The start moves by one input sample, the
    16 kHz phase shifts, and the pulse normalizes to zero. The cue lit on what was then the turn's
    start; the outcome is decided on what would be sent. Pins both."""
    result = _run(
        static_page,
        """
      const s = scenario({upperUs: 21, preFrames: 1});
      s.arm('A', {pressUs: 20000, deliveredUs: 20000});
      s.read();
      const pcm = new Int16Array(s.n);pcm.set([1, 1], 91);
      s.read(pcm);
      s.send('evidence', {lowerUs: 0, upperUs: 0});
      for (let i = 0; i < 10; i++) s.read();
      // Read through the release's 20 ms allowance (lead ruling Q3 on the v62 join).
      s.send('release', {id: 'A', atUs: s.t});s.read();s.read();s.read();s.seal();
      return {sound: s.events.filter(e => e.type === 'sound').length, outcome: s.outcome('A')};
    """,
    )
    assert result == {"sound": 1, "outcome": ["not-recorded:no_sound"]}, result


_LATE_START = """
  const ledger = new TurnLedger();
  const events = [];
  const send = (type, props = {}) => events.push(...ledger.accept({type, ...props}));
  const press = 1000000;
  const arm = () => {
    send('arm', {id: 'A', pressUs: press, deliveredUs: press, owner: 'o', session: 's', mode: 'hold'});
    send('promote', {id: 'A'});
    send('policy', {id: 'A', granted: true});
  };
  if (ARMED_FIRST) arm();
  send('attach', {source: 'mic', epoch: 'e', atUs: press - WARM * 8000, timeKind: 'render', tailUs: 100000,
    physicalFirstFrame:Math.round((press+(WARM ? -WARM*8000 : 80000))/62.5)});
  for (let i = 0; i < WARM; i++) send('read', {source: 'mic', rate: 16000,
    renderUs: [press - (WARM - i) * 8000], pcm: new Int16Array(128)});
  if (!ARMED_FIRST) arm();
  for (let i = 0; i < 300; i++) send('read', {source: 'mic', rate: 16000,
    renderUs: [press + 80000 + i * 8000], pcm: new Int16Array(128).fill(i === 280 ? 1 : 0)});
  send('release', {id: 'A', atUs: press + 2350000});
  send('input-barrier', {atUs: press + 2500000});
  if (WARM) {
    const resolved = () => events.some(e => ['publication', 'draft', 'not-recorded'].includes(e.type));
    if (resolved()) throw Error('warm capture resolved before its rendered tail');
    const releaseHigh = Math.ceil((press + 2350000) / 62.5);
    const inclusiveEnd = Math.ceil(((Math.floor(releaseHigh / 128) + 1) * 128 + 1600) / 128) * 128;
    for (let i = 300; i < 307; i++) {
      send('read', {source: 'mic', rate: 16000,
        renderUs: [press + 80000 + i * 8000], pcm: new Int16Array(128)});
      const processedThrough = press / 62.5 + (i + 1) * 128;
      if (resolved() !== (processedThrough >= inclusiveEnd)) throw Error('warm capture resolution differs from its physical inclusive end');
    }
    send('read', {source: 'mic', rate: 16000,
      renderUs: [press + 80000 + 307 * 8000], pcm: new Int16Array(128)});
  }
  const sent = events.find(e => e.type === 'publication' && e.id === 'A');
  return {outcome: events.filter(e => e.id === 'A' && ['publication', 'draft', 'not-recorded'].includes(e.type))
    .map(e => e.type === 'publication' ? e.type : `${e.type}:${e.reason}`),
    length: sent?.pcm.length ?? null, sound: sent ? sent.pcm.findIndex(x => x !== 0) : null};
"""


@pytest.mark.parametrize("warm", [0, 25], ids=["cold", "warm"])
def test_a_first_zero_quantum_after_the_press_is_the_start_up_window_not_a_late_source(
    static_page: Page, warm: int
) -> None:
    """R39 finding 6 (replay "worklet first source frame 80ms after press, first sound another 2s
    later"), lead ruling on R39 7: a source attached before the press whose first quantum, at press
    + 80 ms, is digital silence is the microphone starting up (spec decisions, "2026-11-26
    (push-to-talk enable)"), not a late source. Cold and warm streams end the same way, with every
    sample from the first rendered one (warm: the press cut less the margin) to the release cut
    sent and none invented or trimmed. Reds when the cold stream drafts as `late_source`."""
    result = _run(
        static_page,
        _LATE_START.replace("ARMED_FIRST", "false").replace("WARM", str(warm)),
    )
    assert result == {
        "outcome": ["publication"],
        "length": (307 if warm else 297) * 128,
        "sound": 280 * 128,
    }, result


def test_a_press_armed_before_its_source_attached_is_still_a_late_source(
    static_page: Page,
) -> None:
    """The control for the start-up window: a press the page held before the microphone was
    attached (no delivery time) did lose its opening, digital zeros or not."""
    result = _run(
        static_page, _LATE_START.replace("ARMED_FIRST", "true").replace("WARM", "0")
    )
    assert result["outcome"] == ["draft:late_source"], result


_MATRIX_CLOCKS = ["valid", "invalid", "refused", "worklet"]
_MATRIX_SAMPLES = {
    "none": "[]",
    "zeros": "[0]",
    "nonzero": "[2000]",
    "zeros-then-sound": "[0, 2000]",
    "sound-then-zeros": "[2000, 0]",
}
_MATRIX_EXITS = {
    "release": """
      s.send('release', {id: 'A', atUs: s.t + (values.length ? 0 : 100000)});
      if (values.length) for (let i = 0; i < 20; i++) s.read();
      s.seal();
      s.send('deadline', {id: 'A', atUs: s.t + 1e6});
    """,
    "cancel": "s.send('cancel', {id: 'A', atUs: s.t});",
    # The hold ends where its capture does; the worklet renders on through T (R46 finding 7).
    "hide": """
      const endAt = s.t;
      s.send('interrupt', {atUs: endAt});
      if (render && values.length) for (let i = 0; i < 14; i++) s.read();
      if (render) s.send('flush', {source: 'mic', reason: 'suspend'});
      s.send('eof', {source: 'mic'});
      s.send('deadline', {id: 'A', atUs: s.t + 1e6});
    """,
    "deadline": """
      const endAt = s.t;
      if (render) s.send('interrupt', {atUs: endAt});
      if (render && values.length) for (let i = 0; i < 14; i++) s.read();
      s.send('deadline', {id: 'A', atUs: endAt});
    """,
    "reload": "s.send('checkpoint', {id: 'A', atUs: s.t + 100000});",
}

# What each cell must end as. F capture failed, N no sound, X discarded, S sent, D kept draft,
# U unconfirmed raw draft, C checkpoint whose safe slice has sound, - nothing recoverable yet.
_MATRIX_ENDS: dict[str, dict[str, object]] = {
    "F": {"outcome": ["not-recorded:unproved_capture"], "checkpoints": 0},
    "N": {"outcome": ["not-recorded:no_sound"], "checkpoints": 0},
    "X": {"outcome": ["discarded"], "checkpoints": 0},
    "S": {"outcome": ["publication"], "checkpoints": 0},
    "D": {"outcome": ["draft"], "raw": False, "granted": True, "checkpoints": 0},
    "U": {"outcome": ["draft"], "raw": True, "granted": False, "checkpoints": 0},
    "C": {"outcome": [], "checkpoints": 1, "safeSound": True},
    "-": {"outcome": [], "checkpoints": 0},
}


def _matrix_end(clock: str, samples: str, exit_: str) -> str:
    """The lead's R39 ruling, cell by cell. The worklet has no clock of its own to lose and
    follows the valid rows."""
    proved = clock in ("valid", "worklet")
    if exit_ == "cancel":
        return "X"
    if exit_ == "reload":
        return "C" if proved and samples not in ("none", "zeros") else "-"
    if samples == "none":
        return "F"
    if samples == "zeros":
        return "N" if proved else "F"
    if not proved:
        return "U"
    return "S" if exit_ == "release" else "D"


@pytest.mark.parametrize("exit_", list(_MATRIX_EXITS))
@pytest.mark.parametrize("samples", list(_MATRIX_SAMPLES))
@pytest.mark.parametrize("clock", _MATRIX_CLOCKS)
def test_the_silence_and_unproved_matrix(
    static_page: Page, clock: str, samples: str, exit_: str
) -> None:
    """R39 'Silence versus unproved', every cell: clock x samples after the press x exit, zeros
    before the press. Reds on any cell that ends otherwise than the ruling says."""
    render = clock == "worklet"
    result = _run(
        static_page,
        f"""
      const render = {str(render).lower()};
      const values = {_MATRIX_SAMPLES[samples]};
      const s = scenario({{render, clock: '{"valid" if render else clock}'}});
      s.arm();
      for (const value of values) for (let i = 0; i < 24; i++) s.read(value);
      {_MATRIX_EXITS[exit_]}
      const covered = typeof endAt === 'undefined' || !values.length
        || (render ? s.t - s.dt >= endAt + 100000 : s.t >= endAt);
      if (!covered || !s.continuous()) return {{precondition: {{covered, continuous: s.continuous()}}}};
      const draft = s.events.find(e => e.type === 'draft');
      const checkpoints = s.checkpoints('A');
      const safe = c => c.safe && c.raw.pcm.slice(c.safe.first - c.raw.first, c.safe.end - c.raw.first);
      return {{
        outcome: s.outcome('A').map(o => o.startsWith('draft:') ? 'draft' : o),
        ...(draft ? {{raw: Boolean(draft.raw), granted: draft.granted}} : {{}}),
        checkpoints: checkpoints.length,
        ...(checkpoints.length ? {{safeSound: checkpoints.every(c => safe(c)?.some(v => v !== 0))}} : {{}}),
      }};
    """,
    )
    assert result == _MATRIX_ENDS[_matrix_end(clock, samples, exit_)], result


# The four cells R46 finding 7 named, as they were: the hold ends 100 ms after its last sample.
_CUT_SHORT_EXITS = {
    "hide": """
      s.send('interrupt', {atUs: s.t + 100000});
      if (render) s.send('flush', {source: 'mic', reason: 'suspend'});
      s.send('eof', {source: 'mic'});
      s.send('deadline', {id: 'A', atUs: s.t + 1e6});
    """,
    "deadline": "s.send('deadline', {id: 'A', atUs: s.t + 100000});",
}


@pytest.mark.parametrize("value", [0, 2000], ids=["zeros", "sound"])
@pytest.mark.parametrize("exit_", list(_CUT_SHORT_EXITS))
@pytest.mark.parametrize("clock", ["valid", "worklet"])
def test_a_hold_that_ends_100_ms_after_its_last_sample_is_not_complete(
    static_page: Page, clock: str, exit_: str, value: int
) -> None:
    """R46 finding 7: the hold's last 100 ms were never captured. Reds when its zeros end as
    `no_sound` (they are a capture failure, nothing kept) or its sound as anything but a draft."""
    render = clock == "worklet"
    result = _run(
        static_page,
        f"""
      const render = {str(render).lower()};
      const s = scenario({{render, clock: 'valid'}});
      s.arm();
      for (let i = 0; i < 24; i++) s.read({value});
      {_CUT_SHORT_EXITS[exit_]}
      return {{outcome: s.outcome('A').map(o => o.startsWith('draft:') ? 'draft' : o)}};
    """,
    )
    expected = "not-recorded:unproved_capture" if value == 0 else "draft"
    assert result == {"outcome": [expected]}, result


@pytest.mark.parametrize("end", ["none", "lost-reply"])
@pytest.mark.parametrize("value", [0, 2000], ids=["zeros", "sound"])
def test_worklet_deadline_without_an_end_receipt_never_claims_no_sound(
    static_page: Page, end: str, value: int,
) -> None:
    result = _run(static_page, f"""
      const s=scenario({{render:true}});
      s.arm();
      for(let i=0;i<24;i++)s.read({value});
      if ({str(end == 'lost-reply').lower()}) s.send('interrupt',{{atUs:s.t,frameMapping:{{
        epoch:'physical-fixture',sourceEpoch:'fixture-source:mic',rate:16000,blockFrames:128,
        markId:'lost-end',mappingValid:false,mappingPending:true,lowerKnown:true,frameLow:s.t/62.5,
      }}}});
      for(let i=0;i<14;i++)s.read();
      s.send('deadline',{{id:'A',atUs:s.t}});
      const draft=s.events.find(e=>e.type==='draft');
      return {{outcome:s.outcome('A'),sent:s.events.some(e=>e.type==='publication'||e.type==='sealed'),
        pcm:draft?Array.from(draft.pcm):null}};
    """)
    assert result["sent"] is False
    assert result["outcome"] != ["not-recorded:no_sound"]
    if value == 0:
        assert result["outcome"] == ["not-recorded:unproved_capture"]
        assert result["pcm"] is None
    else:
        assert len(cast(list[str], result["outcome"])) == 1
        assert cast(list[str], result["outcome"])[0].startswith("draft:")
        assert result["pcm"] == [value] * (24 * 128) + [0] * (14 * 128)

@pytest.fixture(scope="module")
def capped_checkpoint_cases() -> dict[str, dict[str, Any]]:
    probe = Path(__file__).with_name("capture_checkpoint_cap_cases.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", str(probe)],
        cwd=probe.parents[3], capture_output=True, text=True, check=True,
    )
    return {row["schedule"]: row for row in json.loads(result.stdout)}


@pytest.mark.parametrize("case", ["control", "checkpoint", "send"])
def test_capped_render_proof_covers_the_saved_pcm(capped_checkpoint_cases: dict[str, dict[str, Any]], case: str):
    row = capped_checkpoint_cases[case]
    if case == "send":
        assert row["publication"] == [1920, 34688]
    else:
        assert row["safe"] == {"first": 1920, "end": 34688}, (
            "the stale callback begins at the exclusive end of the saved prefix", row["fault"],
        )
