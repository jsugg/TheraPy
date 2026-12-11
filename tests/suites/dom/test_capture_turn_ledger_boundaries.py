"""What a checkpoint holds, when a worklet turn is late, and when a hold is complete, judged on the
hold's proved bounds.

Ledger only, in a blank page, rebuilt from the R46 re-check's replays
(army/R46-logs/ledger-boundaries.mjs): findings 1, 2, 3, 4 and 5. A hold truncated at either edge,
or with loss evidence inside, is never complete and never `no_sound`: with sound in what survives
it is an incomplete draft, with only zeros a capture failure with nothing kept.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SETUP = """
const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
const {normalizePcm} = await import('/capture-v62/capture-pcm.js');
const setup = ({render = false, attached = true, attachUs = 0, width = 0, rate = 16000, counter} = {}) => {
  const ledger = new TurnLedger();
  const events = [];
  const send = (type, props = {}) => events.push(...ledger.accept({type, ...props}));
  const n = render ? 128 : rate / 100;
  const step = n * 1e6 / rate;
  const read = (at, value = 0, dropped = 0) => send('read', {source: 'mic', timestampUs: at, renderUs: [at],
    pcm: value instanceof Int16Array ? value : new Int16Array(n).fill(value), rate, dropped});
  const series = (from, until, value = 0) => { for (let t = from; t < until; t += step) read(t, value); };
  const attach = () => send('attach', {source: 'mic', epoch: 'mic', atUs: attachUs,
    timeKind: render ? 'render' : 'native', tailUs: 100000, discardedFrames: counter});
  const arm = (id, pressUs, extra = {}) => {
    send('arm', {id, pressUs, deliveredUs: pressUs, owner: 'o', session: 's', mode: 'hold', ...extra});
    send('promote', {id});
    send('policy', {id, granted: true});
  };
  const checkpoints = () => events.filter(e => e.type === 'checkpoint').map(e => ({
    first: e.raw.first, end: e.raw.end, safe: e.safe,
    heard: normalizePcm(e.raw.pcm, rate).some(x => x !== 0)}));
  const outcome = () => events.filter(e => ['publication', 'draft', 'not-recorded', 'overlap'].includes(e.type))
    .map(e => e.type === 'overlap' ? `overlap:${e.merge ? 'merge' : 'apart'}`
      : e.type === 'publication' ? e.type : `${e.type}:${e.reason}`);
  // The page answers each discard-counter check with what the counter reads.
  const answer = (discardedFrames, atUs) => {
    for (const check of events.filter(e => e.type === 'check-discard-counter' && !e.answered)) {
      check.answered = true;
      send('discard-counter', {id: check.id, source: 'mic', discardedFrames, atUs, readThroughUs: atUs,
        revisionAtCut: check.revisionAtCut});
    }
  };
  if (!render) send('evidence', {lowerUs: 0, upperUs: width});
  if (attached) attach();
  return {send, read, series, attach, arm, checkpoints, outcome, answer, events,
    barrier: () => send('input-barrier', {atUs: 1e9})};
};
"""


def _run(page: Page, body: str) -> dict[str, object]:
    return cast("dict[str, object]", page.evaluate(f"async () => {{ {_SETUP}\n{body} }}"))


def test_a_processor_checkpoint_never_holds_audio_from_before_the_press(static_page: Page) -> None:
    """R46 finding 3: with 40 ms of clock width, sound only in the 30 ms before the press and
    zeros from the press to the release. Nothing inside the proved press and release bounds has
    sound, so nothing is written. Reds on any checkpoint (head wrote 2,240 samples starting 40 ms
    before the press, its only sound the pre-press frames)."""
    result = _run(static_page, """
      const s = setup({width: 40000});
      s.series(0, 170000); s.series(170000, 200000, 2000);
      s.arm('A', 200000); s.series(200000, 300000); s.send('release', {id: 'A', atUs: 300000});
      s.send('checkpoint', {id: 'A', atUs: 310000}); s.barrier();
      return {checkpoints: s.checkpoints()};
    """)
    assert result == {"checkpoints": []}, result


def test_a_late_worklet_source_is_never_offered_for_retry(static_page: Page) -> None:
    """R46 finding 3, worklet: the source attached 80 ms after the press, so the hold lost its
    opening and ends as `draft:late_source`. A checkpoint taken while it is held must not be
    marked safe (eligible for explicit retry). Reds when a checkpoint carries a safe slice."""
    result = _run(static_page, """
      const s = setup({render: true, attached: false, attachUs: 280000});
      s.arm('A', 200000); s.attach(); s.series(280000, 480000, 2400);
      s.send('checkpoint', {id: 'A', atUs: 480000}); s.send('release', {id: 'A', atUs: 480000});
      s.series(480000, 680000); s.barrier();
      return {safe: s.checkpoints().map(c => c.safe), outcome: s.outcome()};
    """)
    assert result["outcome"] == ["draft:late_source"], result
    safe = cast("list[object]", result["safe"])
    assert safe, ("no checkpoint was taken", result)
    assert all(slice_ is None for slice_ in safe), result


@pytest.mark.parametrize("phase", [0, 1, 2])
def test_an_inaudible_sample_before_speech_does_not_stop_the_checkpoints(
    static_page: Page, phase: int
) -> None:
    """R46 finding 4: 48 kHz, 840 ms of zeros, one +1 LSB sample that rounds to zero at 16 kHz,
    then speech 1.8 s into the hold, checkpointed three times. Reds when no checkpoint holds
    audible sound (head wrote none for every phase, the inaudible sample its anchor)."""
    result = _run(static_page, f"""
      const s = setup({{rate: 48000}});
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 1040000);
      const pcm = new Int16Array(480); pcm[{phase}] = 1;
      s.read(1040000, pcm);
      s.series(1050000, 2000000); s.series(2000000, 2400000, 2000);
      for (const atUs of [2100000, 2200000, 2400000]) s.send('checkpoint', {{id: 'A', atUs}});
      s.send('release', {{id: 'A', atUs: 2400000}}); s.series(2400000, 2500000); s.barrier();
      return {{heard: s.checkpoints().some(c => c.heard), outcome: s.outcome()}};
    """)
    assert result == {"heard": True, "outcome": ["publication"]}, result


def test_a_worklet_source_attached_after_the_press_is_late_whatever_the_order(
    static_page: Page,
) -> None:
    """R46 finding 5: the source attaches at 280 ms; the press at 200 ms reaches the ledger after
    the attach (delivered at 285 ms). The first quantum is zero and later ones have sound. The
    opening before the attach was never captured. Reds when the turn is published as complete
    (head did, treating the 80 ms as start-up)."""
    result = _run(static_page, """
      const s = setup({render: true, attachUs: 280000});
      s.arm('A', 200000, {deliveredUs: 285000});
      s.series(280000, 360000); s.series(360000, 488000, 2400);
      s.send('release', {id: 'A', atUs: 480000}); s.series(488000, 640000); s.barrier();
      return {outcome: s.outcome()};
    """)
    assert result == {"outcome": ["draft:late_source"]}, result


# R46 finding 1: each replay of a hold whose capture stops short of an edge. SOUND is the value of
# every sample that survives: 0 for the silent side, 2000 for the sounded one.
_TRUNCATED = {
    "processor-start-before-the-first-sample": """
      const s = setup({attached: false, attachUs: 200000});
      s.arm('A', 100000); s.attach(); s.series(200000, 450000, SOUND);
      s.send('release', {id: 'A', atUs: 400000}); s.barrier();
    """,
    "processor-deadline-after-the-samples-stop": """
      const s = setup();
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 300000, SOUND);
      s.send('release', {id: 'A', atUs: 400000}); s.send('deadline', {id: 'A', atUs: 500000});
    """,
    "processor-hide-after-the-samples-stop": """
      const s = setup();
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 300000, SOUND);
      s.send('interrupt', {atUs: 400000}); s.send('eof', {source: 'mic'});
    """,
    "worklet-deadline-without-the-release-tail": """
      const s = setup({render: true});
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 296000, SOUND);
      s.send('release', {id: 'A', atUs: 400000}); s.send('deadline', {id: 'A', atUs: 600000});
    """,
    "worklet-source-ends-while-held": """
      const s = setup({render: true});
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 296000, SOUND);
      s.send('interrupt', {atUs: 400000}); s.send('eof', {source: 'mic'});
    """,
    "worklet-suspend-before-the-release": """
      const s = setup({render: true});
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 296000, SOUND);
      s.send('release', {id: 'A', atUs: 400000});
      s.send('flush', {source: 'mic', reason: 'suspend'}); s.send('eof', {source: 'mic'});
    """,
}

# R46 finding 2: each replay of loss evidence an exit could pass over.
_LOSSY = {
    "processor-overlap-with-a-counter-increase-before-the-cut-receipt": """
      const s = setup({counter: 0, width: 40000});
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 300000, SOUND);
      s.send('release', {id: 'A', atUs: 300000});
      // The counted frame is missing from the stream: one 10 ms label hole in the overlap (ruling 11).
      s.arm('B', 320000); s.series(300000, 310000, SOUND); s.series(320000, 420000, SOUND);
      s.send('release', {id: 'B', atUs: 420000});
      s.series(420000, 550000); s.barrier();
      s.answer(1, 550000);
    """,
    "processor-timestamp-hole-before-the-first-retained-sample": """
      const s = setup();
      s.series(0, 200000); s.arm('A', 200000); s.series(240000, 450000, SOUND);
      s.send('release', {id: 'A', atUs: 400000}); s.barrier();
    """,
    "processor-counter-loss-inside-a-held-hide": """
      const s = setup({counter: 0});
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 260000, SOUND);
      s.send('discard-counter', {source: 'mic', discardedFrames: 0, atUs: 260000, readThroughUs: 260000});
      s.series(260000, 320000, SOUND);
      s.send('discard-counter', {source: 'mic', discardedFrames: 1, atUs: 320000, readThroughUs: 320000});
      s.series(320000, 400000, SOUND); s.send('interrupt', {atUs: 400000}); s.send('eof', {source: 'mic'});
    """,
    "processor-timestamp-hole-with-an-unchanged-counter": """
      const s = setup({counter: 0});
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 270000, SOUND); s.series(350000, 480000, SOUND);
      s.send('release', {id: 'A', atUs: 400000}); s.barrier(); s.answer(0, 480000);
    """,
    "worklet-drop-reported-only-at-the-end-of-stream": """
      const s = setup({render: true});
      const labels = Array.from({length: 60}, (_, q) => q * 8000);
      for (const at of labels.filter(at => at < 200000)) s.read(at);
      s.arm('A', 200000);
      for (const at of labels.filter(at => at >= 200000)) s.read(at, SOUND);
      const interruptedAt = 360000;
      const sourceEnd = 488000;
      const dropped = 1;
      const hole = [labels.at(-1) + 8000, sourceEnd];
      s.send('interrupt', {atUs: interruptedAt});
      s.send('eof', {source: 'mic', dropped, atUs: sourceEnd});
    """,
}


def _ends(static_page: Page, body: str, sound: int) -> list[str]:
    result = _run(static_page, body.replace("SOUND", str(sound)) + "return {outcome: s.outcome()};")
    return ["draft" if end.startswith("draft:") else end for end in cast("list[str]", result["outcome"])]


@pytest.mark.parametrize("case", list(_TRUNCATED))
def test_a_silent_hold_cut_short_is_a_capture_failure(static_page: Page, case: str) -> None:
    """R46 finding 1, silent side: only zeros survive a hold whose capture stops short of an edge.
    Reds on `no_sound` (head) or anything kept: the samples never captured are not silence."""
    assert _ends(static_page, _TRUNCATED[case], 0) == ["not-recorded:unproved_capture"]


@pytest.mark.parametrize("case", list(_TRUNCATED))
def test_a_sounded_hold_cut_short_is_an_incomplete_draft(static_page: Page, case: str) -> None:
    """R46 finding 1, sounded side: what survives has sound. Reds when it is sent as complete or
    ends as anything but one incomplete draft."""
    assert _ends(static_page, _TRUNCATED[case], 2000) == ["draft"]


@pytest.mark.parametrize("case", list(_LOSSY))
def test_a_silent_hold_with_loss_evidence_is_a_capture_failure(static_page: Page, case: str) -> None:
    """R46 finding 2, silent side. Reds on `no_sound` (head) or anything kept."""
    expected = ["not-recorded:unproved_capture"]
    if case.startswith("processor-overlap"):
        expected = expected * 2
    body = _LOSSY[case]
    if case == "worklet-drop-reported-only-at-the-end-of-stream":
        body = body.replace("const interruptedAt = 360000", "const interruptedAt = 392000")
    assert _ends(static_page, body, 0) == expected


def test_a_counted_worklet_end_drop_after_the_hold_has_a_matching_stamp_hole(static_page: Page) -> None:
    body = _LOSSY["worklet-drop-reported-only-at-the-end-of-stream"].replace("SOUND", "0")
    result = _run(static_page, body + """
      return {outcome: s.outcome(), hole, dropped, spanEnd: interruptedAt + 100000};
    """)
    assert result == {"outcome": ["not-recorded:no_sound"], "hole": [480000, 488000],
                      "dropped": 1, "spanEnd": 460000}, result
    hole = cast("list[int]", result["hole"])
    assert hole[1] - hole[0] == cast("int", result["dropped"]) * 8000, result
    assert hole[0] > cast("int", result["spanEnd"]), result


@pytest.mark.parametrize("case", [case for case in _LOSSY if not case.startswith("processor-overlap")])
def test_a_sounded_hold_with_loss_evidence_is_not_complete(static_page: Page, case: str) -> None:
    """R46 finding 2, sounded side: the loss may hold the owner's words. Reds when the hold is sent
    as complete; one incomplete draft, or for the overlap a card that does not offer the two as
    one message."""
    expected = ["draft"]
    assert _ends(static_page, _LOSSY[case], 2000) == expected


def test_a_native_counted_loss_drafts_its_successor_without_drafting_the_complete_first_hold(
    static_page: Page,
) -> None:
    body = _LOSSY["processor-overlap-with-a-counter-increase-before-the-cut-receipt"].replace("SOUND", "2000")
    result = _run(static_page, body + """
      for(const proposal of s.events.filter(e=>e.type==='publication'))
        s.send('published',{id:proposal.id,revision:proposal.revision});
      s.barrier();s.answer(1,550000);
      const final=s.events.filter(e=>['sealed','draft','overlap','not-recorded'].includes(e.type));
      const publication=s.events.filter(e=>e.type==='publication');
      return {final:final.map(e=>({...e,pcm:e.pcm?Array.from(e.pcm):undefined})),
        publication:publication.map(e=>({...e,pcm:Array.from(e.pcm)}))};
    """)
    final = cast(list[dict[str, Any]], result["final"])
    publication = cast(list[dict[str, Any]], result["publication"])
    assert len(final) == 2, result
    assert [(e["id"], e["type"]) for e in final] == [("A", "sealed"), ("B", "draft")], result
    assert len(publication) == 1, result
    sent = publication[0]
    sealed, draft = final
    assert [sent[k] for k in ("id", "revision", "first", "end")] == [sealed[k] for k in ("id", "revision", "first", "end")], result
    assert (sent["first"], sent["end"]) == (2560, 4960), result
    assert (draft["first"], draft["end"]) == (4960, 6880), result
    assert draft["continuity"] == "unconfirmed", result
    # Declared 10 ms native blocks omit [310,320) ms; the clock interval is 40 ms.
    own_input = [0] * 3200 + [2000] * 1760 + [2000] * 1600 + [0] * 2080
    assert sent["pcm"] == own_input[2560:4960], result
    assert draft["pcm"] == own_input[4960:6880], result
    assert sent["end"] == draft["first"], result


# The shipped worklet processor, run on the page with a stand-in for its global scope, feeding the
# shipped capture core over a real MessagePort: its pool is exhausted (the core reads nothing until
# the loop yields), the next quanta are dropped, and the source ends with no batch left to carry
# the count (army/R46-logs/render-end-probe.mjs).
_WORKLET_TO_LEDGER = """
  let Processor;
  globalThis.AudioWorkletProcessor = class { constructor() { this.port = {}; } };
  globalThis.registerProcessor = (_, processor) => { Processor = processor; };
  await import('/capture-v62/render-worklet.js?' + Math.random());
  const {createCaptureCore} = await import('/capture-v62/capture-core.js');
  const effects = [];
  // An effect that carries PCM comes as effect-start, its samples and effect-end.
  const core = createCaptureCore({post: message => {
    if (['effect', 'effect-start'].includes(message.type)) effects.push(message.effect);
  }, host: 'page'});
  const channel = new MessageChannel();
  const worklet = new Processor();
  worklet.port.onmessage({data: {port: channel.port1}});
  const press = 1000000;
  core.receive({type: 'attach', source: 'mic', port: channel.port2, rate: 16000, epoch: 'e', atUs: 0,
    timeKind: 'render', tailUs: 100000});
  core.receive({type: 'arm', id: 'A', pressUs: press, deliveredUs: press, owner: 'o', session: 's', mode: 'hold'});
  core.receive({type: 'promote', id: 'A'});
  core.receive({type: 'policy', id: 'A', granted: true});
  const now = Date.now;
  let t = 1000;
  try {
    Date.now = () => t;
    let quanta = 0;
    while (worklet.batcher.stats().pendingDropped === 0) {
      worklet.process([[new Float32Array(128).fill(quanta++ < 160 ? SOUND : 0)]]);
      t += 8;
    }
    worklet.process([[new Float32Array(128).fill(0.5)]]);
  } finally { Date.now = now; }
  const settle = () => new Promise(resolve => setTimeout(resolve, 50));
  while (worklet.batcher.stats().free < worklet.batcher.stats().allocated) await settle();
  // The page hides: the hold ends where rendering is already past T.
  core.receive({type: 'interrupt', atUs: (t - 120) * 1000});
  worklet.port.onmessage({data: {end: true}});
  while (!effects.some(e => e.type === 'source-ended')) await settle();
  core.receive({type: 'input-barrier', atUs: 1e12});
  return {outcome: effects.filter(e => ['publication', 'draft', 'not-recorded'].includes(e.type))
    .map(e => e.type === 'draft' ? 'draft' : e.type === 'publication' ? e.type : `${e.type}:${e.reason}`)};
"""


@pytest.mark.parametrize(("sound", "expected"), [(0, "not-recorded:unproved_capture"), (0.25, "draft")],
                         ids=["silent", "sounded"])
def test_a_quantum_the_worklet_dropped_at_its_end_reaches_the_ledger(
    static_page: Page, sound: float, expected: str
) -> None:
    """R46 finding 2, worklet end of stream: the pool was exhausted and the last quanta, one with
    sound, were dropped; the page hid and the source ended with no batch to report them on. The
    held turn spans the drop. Reds when its zeros end as `no_sound` (head: the drop was never
    reported) or it ends as anything but one draft."""
    body = _WORKLET_TO_LEDGER.replace("SOUND", str(sound))
    if sound == 0:
        body = body.replace("(t - 120)", "(t - 104)")
    result = _run(static_page, body)
    assert result == {"outcome": [expected]}, result


def test_a_worklet_pool_drop_after_the_hold_has_a_matching_stamp_hole(static_page: Page) -> None:
    body = _WORKLET_TO_LEDGER.replace("SOUND", "0")
    body = body.replace("let t = 1000;", "let t = 1000; const missingStamps = [];")
    body = body.replace(
        "worklet.process([[new Float32Array(128).fill(quanta++ < 160 ? 0 : 0)]]);",
        """worklet.process([[new Float32Array(128).fill(quanta++ < 160 ? 0 : 0)]]);
      if (worklet.batcher.stats().pendingDropped) missingStamps.push(t * 1000);""",
    ).replace(
        "worklet.process([[new Float32Array(128).fill(0.5)]]);",
        "worklet.process([[new Float32Array(128).fill(0.5)]]); missingStamps.push(t * 1000);",
    ).replace(
        "return {outcome:",
        """return {hole: [missingStamps[0], missingStamps.at(-1) + 8000],
      missingStamps, dropped: missingStamps.length, spanEnd: (t - 20) * 1000, outcome:""",
    )
    result = _run(static_page, body)
    assert result["outcome"] == ["not-recorded:no_sound"], result
    assert result["dropped"] == 2, result
    hole = cast("list[int]", result["hole"])
    stamps = cast("list[int]", result["missingStamps"])
    assert stamps[1] - stamps[0] == 8000, result
    assert hole[1] - hole[0] == cast("int", result["dropped"]) * 8000, result
    assert hole[0] > cast("int", result["spanEnd"]), result


@pytest.mark.parametrize(("sound", "expected"), [(0, "not-recorded:no_sound"), (2000, "draft")],
                         ids=["silent", "sounded"])
def test_a_held_processor_hide_lets_its_source_end_once_its_capture_reaches_the_hide(
    static_page: Page, sound: int, expected: str
) -> None:
    """R46 finding 1, its other side: the page hid while the hold was held and the source went on
    delivering. Once what was read reaches the hide, and not before, the ledger lets the source end;
    at its end the hold, captured at both edges, ends: silence as `no_sound`, sound as a draft. Reds
    when the source is kept or let go at the wrong time, or the hold ends otherwise."""
    result = _run(static_page, f"""
      const s = setup();
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 380000, {sound});
      const released = () => s.events.filter(e => e.type === 'release-source').length;
      s.send('interrupt', {{atUs: 400000}});
      const beforeReach = released();
      s.series(380000, 420000);
      const atReach = released();
      s.send('eof', {{source: 'mic'}});
      return {{beforeReach, atReach, outcome: s.outcome().map(o => o.startsWith('draft:') ? 'draft' : o)}};
    """)
    assert result == {"beforeReach": 0, "atReach": 1, "outcome": [expected]}, result


# Lead ruling on R46 Q1: a timestamp hole makes a hold with sound incomplete only when it is longer
# than one rebuffering burst of a WebAudio-fed track (capture_turn_ledger_cases.js, "burst": at
# most 4 pushes of 128 samples at 16 kHz, 32 ms); silence is unproved by any hole.
@pytest.mark.parametrize(
    ("hole_us", "sound", "expected"),
    [
        (24000, 2000, "publication"),
        (40000, 2000, "draft"),
        (24000, 0, "not-recorded:unproved_capture"),
        (40000, 0, "not-recorded:unproved_capture"),
    ],
    ids=["24ms-sound", "40ms-sound", "24ms-zeros", "40ms-zeros"],
)
def test_a_timestamp_hole_longer_than_a_rebuffering_burst_makes_sound_incomplete(
    static_page: Page, hole_us: int, sound: int, expected: str
) -> None:
    """Observation window: a processor hold with one timestamp hole inside it, released and read
    past its cut. Reds when a hole within a burst's reach drafts a sounded hold, when a longer one
    sends it as complete, or when silence across either hole ends as `no_sound`."""
    result = _run(static_page, f"""
      const s = setup();
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 270000, {sound});
      s.series(270000 + {hole_us}, 500000, {sound});
      s.send('release', {{id: 'A', atUs: 400000}}); s.barrier();
      return {{outcome: s.outcome().map(o => o.startsWith('draft:') ? 'draft' : o)}};
    """)
    assert result == {"outcome": [expected]}, result


@pytest.mark.parametrize(("sound", "expected"), [(0, "not-recorded:unproved_capture"), (2000, "draft")],
                         ids=["silent", "sounded"])
def test_a_quantum_dropped_just_before_a_suspend_reaches_the_ledger(
    static_page: Page, sound: int, expected: str
) -> None:
    """Lead ruling on R46 Q2: a suspend seals the turn at its flush, without waiting for the end
    of stream, and that flush carries the quanta the worklet dropped with no batch to count them.
    Reds when the drop is not seen: zeros as `no_sound`, sound sent as complete."""
    result = _run(static_page, f"""
      const s = setup({{render: true}});
      s.series(0, 200000); s.arm('A', 200000); s.series(200000, 480000, {sound});
      s.send('release', {{id: 'A', atUs: 400000}});
      s.send('flush', {{source: 'mic', reason: 'suspend', dropped: 1}}); s.barrier();
      return {{outcome: s.outcome().map(o => o.startsWith('draft:') ? 'draft' : o)}};
    """)
    assert result == {"outcome": [expected]}, result


# The frame-label model's burst schedule 4/2 (capture_turn_ledger_cases.js frameLabels): its first
# frame is labelled 24 ms early, so by the envelope measure the stream's second frame lies 24 ms past
# where the first predicts it, the one place a burst passes the 20 ms allowance (lead ruling Q1 on the
# v62 join). In samples at 16 kHz.
_BURST_START_LABELS = [-384, 160, 192, 224, 640, 672, 704, 736, 1152, 1184, 1216, 1248, 1664, 1696,
                       1728, 1760, 2176, 2208, 2240, 2272]


@pytest.mark.parametrize(("release_ms", "expected"), [(10, "draft:stamp_discontinuity"), (100, "publication")],
                         ids=["end-zone-at-the-stream-start", "end-zone-later"])
def test_a_burst_at_the_stream_start_trips_the_envelope_only_when_the_end_zone_is_there(
    static_page: Page, release_ms: int, expected: str
) -> None:
    """Observation window: a hold with sound from the stream's first sample, on the model's 4/2
    burst labels, released at 10 ms (the end zone holds the second frame) or at 100 ms. A burst
    elsewhere trips neither jump rule: sent whole. At the stream's start the second frame passes the
    envelope by 24 ms, so the cut cannot be placed and the hold is a draft of what was delivered."""
    result = _run(static_page, f"""
      const s = setup({{width: 20000, attached: true}});
      s.arm('A', 0);
      const labels = {_BURST_START_LABELS};
      for (const [i, label] of labels.entries()) s.read(label * 62.5 + 0, new Int16Array(160).fill(2000));
      s.send('release', {{id: 'A', atUs: {release_ms * 1000}}});
      for (let i = labels.length; i < labels.length + 40; i++) s.read(i * 10000 + 2272 * 62.5 - 19 * 10000);
      s.barrier();
      return {{outcome: s.outcome()}};
    """)
    assert result == {"outcome": [expected]}, result
