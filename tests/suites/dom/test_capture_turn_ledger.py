"""Drive the worker's capture ledger with indexed native samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_FIXTURE = """
const url = '/capture-v62/turn-ledger.js';
const module = await fetch(url);
if (!module.ok || !(await module.clone().text()).includes('export class TurnLedger')) {
  return {missing: 'worker turn ledger'};
}
const {TurnLedger} = await import(url);
const ledger = new TurnLedger();
const effects = [];
const send = (type, fields = {}) => {
  const result = ledger.accept({type, ...fields});
  effects.push(...result);
  return result;
};
const arm = (id, pressUs, fields = {}) => send('arm', {
  id, pressUs, deliveredUs: pressUs, owner: 'original', session: 'session', mode: 'manual', ...fields,
});
const grant = id => {
  send('promote', {id});
  send('policy', {id, granted: true});
};
const release = (id, atUs) => send('release', {id, atUs});
const frame = (first, end) => send('read', {
  source: 1, rate: 16000, timestampUs: first * 62.5,
  pcm: Int16Array.from({length: end - first}, (_, i) => first + i + 1),
});
let reading = false;
const read = (first, end) => {
  if (!reading && first) frame(0, first);
  reading = true;
  return frame(first, end);
};
const clock = (lowerUs, upperUs) => send('evidence', {lowerUs, upperUs});
const barrier = atUs => send('input-barrier', {atUs});
const by = type => effects.filter(effect => effect.type === type);
const publish = id => {
  const proposal = by('publication').findLast(effect => effect.id === id);
  if (proposal) send('published', {id, revision: proposal.revision});
  return proposal;
};
const span = proposal => proposal && [proposal.first, proposal.end];
send('attach', {source: 1, discardedFrames: discardedAtAttach, atUs:0});
"""


def _run(page: Page, body: str, *, counter: bool = False) -> object:
    result: object = page.evaluate(
        f"async () => {{ const discardedAtAttach = {'0' if counter else 'null'}; {_FIXTURE}\n{body} }}",
    )
    assert result != {"missing": "worker turn ledger"}, result
    return result


def test_release_waits_for_both_clock_coverage_and_input_barrier(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 16000);
      barrier(1020000);
      const atEquality = by('publication').length;
      barrier(1020001);
      const beforeCoverage = by('publication').length;
      read(16000, 16400);
      const a = publish('A');
      return {beforeCoverage, atEquality, span: span(a), pcm: [a?.pcm[0], a?.pcm.at(-1)]};
    """) == {"beforeCoverage": 0, "atEquality": 0, "span": [12480, 16320], "pcm": [12481, 16320]}


def test_release_waits_for_the_input_barrier_past_its_equality_when_reads_cover_the_allowance(
    static_page: Page,
) -> None:
    """Reads already cover the release's latest mapping plus the allowance, so only the barrier holds
    the cut: reds when the barrier check is removed."""
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 16400);
      barrier(1020000);
      const atEquality = by('publication').length;
      barrier(1020001);
      return {atEquality, span: span(publish('A')), drafts: by('draft').length};
    """) == {"atEquality": 0, "span": [12480, 16320], "drafts": 0}


def test_release_waits_for_reads_through_the_allowance_when_the_clock_is_narrower_than_it(
    static_page: Page,
) -> None:
    """With a 5 ms clock the barrier's read reach (16080) falls short of the allowance (16320), so the
    reads alone hold the cut: when the read wait stops at the barrier's reach, the turn is judged at
    16160, before its allowance arrives, and drafted short."""
    assert _run(static_page, """
      clock(0, 5000);
      arm('A', 800000);grant('A');release('A', 1000000);
      barrier(1100000);
      read(12000, 16160);
      const beforeAllowance = by('publication').length;
      read(16160, 16320);
      return {beforeAllowance, span: span(publish('A')), drafts: by('draft').length};
    """) == {"beforeAllowance": 0, "span": [12720, 16320], "drafts": 0}


def test_a_detector_endpoint_in_source_time_is_sent_without_waiting_for_the_allowance(static_page: Page) -> None:
    """Ruling (i): a native end carries no stamp lag, so it gets no allowance and no extra read wait.
    Reads stop at the endpoint; reds when the ledger waits for 20 ms more."""
    assert _run(static_page, """
      clock(0, 0);
      arm('A', 800000, {mode: 'auto'});grant('A');
      read(0, 16000);
      send('release', {id: 'A', source: 1, nativeUs: 1000000});barrier(1000010);
      const a = publish('A');
      return {end: a?.end, last: a?.pcm.at(-1), sealed: by('sealed').map(effect => effect.id),
        drafts: by('draft').length};
    """) == {"end": 16000, "last": 16000, "sealed": ["A"], "drafts": 0}


def test_b8_pre_read_frame_starting_at_the_cut_cannot_enter_the_message(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 0);
      arm('A', 800000);grant('A');
      read(0, 16000);read(16000, 16160);read(16160, 16320);read(16320, 16480);
      release('A', 1000000);barrier(1000010);
      const sent = publish('A');
      return {span:span(sent), last:sent.pcm.at(-1), count:sent.pcm.length,
        terminal:by('sealed').map(e=>e.id), drafts:by('draft').length};
    """) == {"span": [12800, 16320], "last": 16320, "count": 3520, "terminal": ["A"], "drafts": 0}


def test_ordinary_close_press_takes_a_legal_split_before_publish(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      arm('B', 1045000);grant('B');release('B', 1100000);
      read(12000, 18100);barrier(1121000);
      const a = publish('A');const b = publish('B');
      return {a:span(a), b:span(b), overlaps:by('overlap').length};
    """) == {"a": [12480, 16320], "b": [16320, 17920], "overlaps": 0}


def test_a_press_past_the_zone_inside_the_stop_margin_starts_at_the_sealed_end(static_page: Page) -> None:
    """F-1: a press 60 ms after a release, past the 40 ms zone but inside the 100 ms stop margin,
    after the first turn is sealed: nothing between the turns is dropped, and no successor
    diagnostic is reported outside the zone."""
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 18100);barrier(1021000);
      const a = publish('A');
      arm('B', 1060000);grant('B');release('B', 1100000);
      read(18100, 19900);barrier(1121000);
      const b = publish('B');
      return {a:span(a), b:span(b), drafts:by('draft').length, overlaps:by('overlap').length,
        diagnostics:by('diagnostic').filter(e=>e.name==='capture.successor_after_publish').length};
    """) == {"a": [12480, 16320], "b": [16320, 17920], "drafts": 0, "overlaps": 0, "diagnostics": 0}


@pytest.mark.parametrize("after_seal", [False, True], ids=["armed-before-seal", "armed-after-seal"])
@pytest.mark.parametrize("since_release_us", [60_000, 100_000, 105_000], ids=["inside", "edge", "just-past"])
def test_a_press_in_the_stop_margin_continues_the_ramp_where_the_turn_before_it_ended(
    static_page: Page, since_release_us: int, after_seal: bool,
) -> None:
    """As v61's window (BOUNDARY_MARGIN_MS, sealAtMs = stop + margin + one 10 ms frame): a press at
    the margin's edge or just past it, inside that frame, still opens where the turn before it
    ended. The two turns' samples are one ramp, none twice and none missing."""
    press = 1_000_000 + since_release_us
    assert _run(static_page, f"""
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      {"read(12000, 18100);barrier(1021000);const a = publish('A');" if after_seal else ""}
      arm('B', {press});grant('B');release('B', 1200000);
      read({18100 if after_seal else 12000}, 19900);barrier(1221000);
      {"" if after_seal else "const a = publish('A');"}
      const b = publish('B');
      const union = [...a.pcm, ...b.pcm];
      return {{a:span(a), bFirst:b.first, unbroken:union.every((v, i) => i === 0 || v === union[i - 1] + 1),
        count:union.length, spanned:union.at(-1) - union[0] + 1, overlaps:by('overlap').length}};
    """) == {"a": [12480, 16320], "bFirst": 16320, "unbroken": True,
             "count": 19520 - 12480, "spanned": 19520 - 12480, "overlaps": 0}


def test_a_press_past_the_stop_margin_keeps_its_own_start(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      arm('B', 1110000);grant('B');release('B', 1200000);
      read(12000, 19900);barrier(1221000);
      const a = publish('A');const b = publish('B');
      return {a:span(a), b:span(b)};
    """) == {"a": [12480, 16320], "b": [17440, 19520]}


def test_b3_observed_conflict_splits_at_the_second_press_and_sends_both(static_page: Page) -> None:
    """F-1: the samples A and B can both own go to B, from the earliest B may own."""
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      arm('B', 1005000);grant('B');release('B', 1100000);
      read(12000, 18100);barrier(1121000);
      const a = publish('A');const b = publish('B');
      return {a:span(a), b:span(b), sealed:by('sealed').map(e=>e.id), overlaps:by('overlap').length};
    """) == {"a": [12480, 15760], "b": [15760, 17920], "sealed": ["A", "B"], "overlaps": 0}


def test_late_touch_starts_at_the_already_published_cut(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 18100);barrier(1021000);
      const a = publish('A');
      send('late-input', {id:'B', pressUs:1005000, deliveredUs:1203000,
        owner:'original', session:'session', mode:'manual'});
      grant('B');release('B', 1220000);
      read(18100, 19900);barrier(1241000);
      const b = publish('B');
      return {a:span(a), b:span(b), bFirst:b?.pcm[0], overlaps:by('overlap').length,
        diagnostics:by('diagnostic').filter(e=>e.name==='capture.successor_after_publish')
          .map(({name, deliveryDelayUs, contestedWidthUs})=>
          [name, deliveryDelayUs, contestedWidthUs])};
    """) == {
        "a": [12480, 16320], "b": [16320, 19840], "bFirst": 16321, "overlaps": 0,
        "diagnostics": [["capture.successor_after_publish", 198000, 15000]],
    }


def test_a_late_touch_inside_the_allowance_reports_no_clock_ambiguity_and_the_zone_left(
    static_page: Page,
) -> None:
    """A press 30 ms after the release, past the 20 ms clock but inside the allowance: the clock no
    longer makes it ambiguous (0) and 10 ms of the 40 ms zone remain. Neither is ever negative."""
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 18100);barrier(1021000);
      publish('A');
      send('late-input', {id:'B', pressUs:1030000, deliveredUs:1203000,
        owner:'original', session:'session', mode:'manual'});
      return by('diagnostic').filter(e=>e.name==='capture.successor_after_publish')
        .map(({deliveryDelayUs, contestedWidthUs, zoneWidthUs})=>({deliveryDelayUs, contestedWidthUs, zoneWidthUs}));
    """) == [{"deliveryDelayUs": 173000, "contestedWidthUs": 0, "zoneWidthUs": 10000}]


@pytest.mark.parametrize("gap_us", [0, 2])
def test_a_press_at_the_release_splits_without_a_gap_or_a_card(static_page: Page, gap_us: int) -> None:
    assert _run(static_page, f"""
      clock(-5, 5);
      arm('A', 800000);grant('A');release('A', 1000000);
      arm('B', 1000000 + {gap_us});grant('B');release('B', 1100000);
      read(12000, 18100);barrier(1121000);
      const a = publish('A');const b = publish('B');
      return {{contiguous: a.end === b.first, overlaps: by('overlap').length, sealed: by('sealed').length}};
    """) == {"contiguous": True, "overlaps": 0, "sealed": 2}


def test_arm_pins_recorded_prefix_through_release_before_grant(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 0);
      arm('A', 10000);
      read(0, 160);read(160, 10720);release('A', 650000);barrier(650001);
      const beforeGrant = by('publication').length;
      grant('A');
      const a = publish('A');
      return {beforeGrant, span:span(a), length:a?.pcm.length};
    """) == {"beforeGrant": 0, "span": [160, 10720], "length": 10560}


def test_arm_pins_recorded_prefix_past_the_idle_reach(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 0);
      arm('A', 10000);
      read(0, 160);
      for (let at = 160; at < 208320; at += 1600) read(at, Math.min(at + 1600, 208320));
      release('A', 13000000);barrier(13000001);
      const beforeGrant = by('publication').length;
      grant('A');
      const a = publish('A');
      return {beforeGrant, span:span(a), length:a?.pcm.length, first:a?.pcm[0]};
    """) == {"beforeGrant": 0, "span": [160, 208320], "length": 208160, "first": 161}


def test_cancelled_candidate_revokes_shared_audio(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      arm('B', 1005000);grant('B');release('B', 1100000);
      read(12000, 18100);barrier(1121000);
      send('cancel', {id:'B', atUs:1100000});
      const a = publish('A');
      return {cancelled:by('discarded').map(effect=>effect.id), a:span(a), drafts:by('draft').length};
    """) == {"cancelled": ["B"], "a": [12480, 16320], "drafts": 0}


@pytest.mark.parametrize("seed", [0xB1B8, 0x10501100, 0xC6153F4], ids=lambda seed: f"{seed:#x}")
def test_generated_capture_timing_has_one_owner_for_every_sample(static_page: Page, seed: int) -> None:
    cases = Path(__file__).with_name("capture_turn_ledger_cases.js").read_text()
    sweep = seed == 0xB1B8
    result = cast("dict[str, object]", _run(static_page, f"""
      const {{InputJournal}} = await import('/capture-v62/input-journal.js');
      return ({cases})(TurnLedger, InputJournal, [{seed}], {str(sweep).lower()});
    """))
    assert result.get("count") == 4096 + (641 if sweep else 0), result
    assert all(value > 0 for value in cast("dict[str, int]", result["coverage"]).values()), result


@pytest.mark.parametrize("seed", [0xB1B8, 0x10501100, 0xC6153F4], ids=lambda seed: f"{seed:#x}")
def test_generated_frame_labels_place_every_sample_by_its_own_frame(static_page: Page, seed: int) -> None:
    """Each sample's native time is its frame's own label plus its offset, not the first frame's."""
    cases = Path(__file__).with_name("capture_turn_ledger_cases.js").read_text()
    result = cast("dict[str, object]", _run(static_page, f"""
      const {{InputJournal}} = await import('/capture-v62/input-journal.js');
      return ({cases})(TurnLedger, InputJournal, [{seed}], false, true);
    """))
    assert "failure" not in result, result
    coverage = cast("dict[str, int]", result["coverage"])
    assert cast("int", result["count"]) + coverage["labelConflict"] == 2048, result
    assert all(coverage[key] > 0 for key in ("burst", "missingFrame", "legal", "overlap")), result


# The worklet producer's ledger runs in the capture worker, or on the page when no worker can run
# (the lead's ruling of 2026-11-25): the same cases in both hosts.
_IN_WORKER = """
const origin = location.origin;
const source = `import {TurnLedger} from '${origin}/capture-v62/turn-ledger.js';
import {InputJournal} from '${origin}/capture-v62/input-journal.js';
import {RenderBatcher} from '${origin}/capture-v62/render-batcher.js';
self.onmessage = ({data}) => {
  const run = (0, eval)('(' + data.cases + ')');
  self.postMessage(run(TurnLedger, InputJournal, data.seeds, RenderBatcher));
};`;
const worker = new Worker(URL.createObjectURL(new Blob([source], {type: 'text/javascript'})), {type: 'module'});
try {
  return await new Promise((resolve, reject) => {
    worker.onmessage = ({data}) => resolve(data);
    worker.onerror = event => reject(Error(event.message || 'worker failed'));
    worker.postMessage({cases: CASES, seeds: SEEDS});
  });
} finally { worker.terminate(); }
"""


@pytest.mark.parametrize("host", ["page", "worker"])
@pytest.mark.parametrize("seed", [0xB1B8, 0x10501100, 0xC6153F4], ids=lambda seed: f"{seed:#x}")
def test_generated_render_producer_follows_the_worklet_rules(static_page: Page, seed: int, host: str) -> None:
    """The worklet producer: quanta stamped on the render clock, batched, with D drawn up to past T.

    Rules (design revision 9 and its closure): a turn is the quanta stamped from its press
    less 1 ms to its release plus T; a press inside the previous tail splits at the second
    press's cut when both are sent (F-1), and leaves the previous turn whole otherwise; hands-free edges are sample indices;
    a stopped source is complete only with T rendered after its release quantum. The shipped RenderBatcher
    batches the quanta; a worker stall that exhausts its pool drops quanta, counted, and a
    turn spanning them is drafted, never sent.
    """
    cases = Path(__file__).with_name("capture_turn_ledger_render_cases.js").read_text()
    if host == "worker":
        body = _IN_WORKER.replace("CASES", json.dumps(cases)).replace("SEEDS", f"[{seed}]")
    else:
        body = f"""
      const {{InputJournal}} = await import('/capture-v62/input-journal.js');
      const {{RenderBatcher}} = await import('/capture-v62/render-batcher.js');
      return ({cases})(TurnLedger, InputJournal, [{seed}], RenderBatcher);
    """
    result = cast("dict[str, object]", _run(static_page, body))
    assert "failure" not in result, result
    assert cast("int", result["count"]) >= 1200, result
    assert all(value > 0 for value in cast("dict[str, int]", result["coverage"]).values()), result


@pytest.mark.parametrize(
    ("engine", "base_us", "input_us", "verified", "reason"),
    [
        ("chromium", 10_000, 10_000, True, "verified"),
        ("chromium", 21_333, 10_000, False, "platform-buffer-over-10ms"),
        ("chromium", None, 10_000, False, "platform-buffer-unknown"),
        ("chromium", 10_000, None, False, "device-latency-unknown"),
        ("chromium", 10_000, 40_000, False, "device-latency-over-allowance"),
        ("webkit", 10_000, 10_000, False, "engine-unmeasured"),
    ],
)
def test_the_worklet_tail_claim_rests_on_what_the_platform_reports(
    static_page: Page, engine: str, base_us: int | None, input_us: int | None, verified: bool, reason: str,
) -> None:
    """T covers D only on Chromium with a platform buffer of at most 10 ms and a device latency
    within T less Chromium's own bound at that buffer (10 ms source buffer + 50 ms sink FIFO +
    10 ms render): read at attach, otherwise the claim is reported unverified (design R9.3, F6)."""
    base = "null" if base_us is None else base_us
    device = "null" if input_us is None else input_us
    assert _run(static_page, f"""
      const fresh = new TurnLedger();
      const out = fresh.accept({{type: 'attach', source: 2, timeKind: 'render', tailUs: 100000, epoch: 'e',
        engine: '{engine}', baseLatencyUs: {base}, inputLatencyUs: {device}}});
      return out.filter(e => e.name === 'capture.tail_claim').map(e => [e.verified, e.reason, e.engine]);
    """) == [[verified, reason, engine]]


def test_a_render_turn_released_before_any_audio_fails_out_loud(static_page: Page) -> None:
    """A press and release before the worklet delivered a sample: the source ends empty and the
    turn is reported not recorded at once, not left to its 11 s deadline."""
    assert _run(static_page, """
      const fresh = new TurnLedger();
      const out = [];
      const put = e => out.push(...fresh.accept(e));
      put({type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs:1000, deliveredUs:1000, revision:1});
      put({type:'promote', id:'A', revision:2});put({type:'policy', id:'A', granted:true, revision:3});
      put({type:'release', id:'A', atUs:400000, revision:4});
      put({type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'});
      put({type:'eof', source:9});
      return out.filter(e => ['not-recorded','draft','sealed'].includes(e.type)).map(e => [e.type, e.id, e.reason ?? null]);
    """) == [["not-recorded", "A", "unproved_capture"]]


def test_a_render_hold_released_before_its_source_began_recorded_nothing(static_page: Page) -> None:
    """Pressed and released while no source existed (a rebuild): the source's first quantum comes
    after the release, so nothing of the hold was captured. It is reported not recorded, not sent
    as the audio that followed the release."""
    assert _run(static_page, """
      const fresh = new TurnLedger();
      const out = [];
      const put = e => out.push(...fresh.accept(e));
      put({type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs:1000000, deliveredUs:1000000, revision:1});
      put({type:'promote', id:'A', revision:2});put({type:'policy', id:'A', granted:true, revision:3});
      put({type:'release', id:'A', atUs:1400000, revision:4});
      put({type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'});
      for (let batch = 0; batch < 3; batch++) {
        const renderUs = Array.from({length: 16}, (_, k) => 1420000 + (batch * 16 + k) * 8000);
        put({type:'read', source:9, rate:16000, pcm: new Int16Array(16 * 128).fill(5), renderUs, dropped: 0});
      }
      put({type:'input-barrier', atUs: 2000000});
      return out.filter(e => ['not-recorded','draft','sealed','publication'].includes(e.type))
        .map(e => [e.type, e.id, e.reason ?? null]);
    """) == [["not-recorded", "A", "unproved_capture"]]


@pytest.mark.parametrize(
    ("first_after_press_ms", "outcome"),
    # Exactly the window (800 samples, 50 ms) is sent; one sample (62.5 us) more is a draft.
    [(40, "publication"), (50, "publication"), (50.0625, "draft"), (60, "draft")],
)
def test_a_render_turn_whose_source_began_after_its_press_window_is_kept_as_incomplete(
    static_page: Page, first_after_press_ms: int, outcome: str,
) -> None:
    """A source whose first quantum is stamped later than the press plus the AC-1 start-up window
    (800 samples) missed the turn's start: what it captured is kept as an unsent, incomplete
    draft, not sent as complete. Inside the window the turn is complete."""
    result = _run(static_page, f"""
      const fresh = new TurnLedger();
      const out = [];
      const put = e => out.push(...fresh.accept(e));
      put({{type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs:1000000, deliveredUs:1000000, revision:1}});
      put({{type:'promote', id:'A', revision:2}});put({{type:'policy', id:'A', granted:true, revision:3}});
      put({{type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'}});
      for (let batch = 0; batch < 6; batch++) {{
        const renderUs = Array.from({{length: 16}}, (_, k) => 1000000 + {first_after_press_ms} * 1000 + (batch * 16 + k) * 8000);
        put({{type:'read', source:9, rate:16000, pcm: new Int16Array(16 * 128).fill(5), renderUs, dropped: 0}});
      }}
      put({{type:'release', id:'A', atUs:1400000, revision:4}});
      put({{type:'input-barrier', atUs: 2000000}});
      const e = out.find(e => ['not-recorded','draft','publication'].includes(e.type));
      return e && [e.type, e.disposition ?? null, e.continuity ?? null, e.pcm ? e.pcm.length > 0 : null];
    """)
    expected = (
        ["publication", None, None, True]
        if outcome == "publication"
        else ["draft", "unsent-incomplete", "unconfirmed", True]
    )
    assert result == expected


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        ("eof-before-reaching-release", ["draft", "unsent-incomplete", "source_ended"]),
        ("eof-after-reaching-release", ["publication", None, None]),
        ("eof-between-release-and-its-tail", ["draft", "unsent-incomplete", "source_ended"]),
        ("suspend-then-eof", ["draft", "unsent-incomplete", "source_ended"]),
        ("eof-then-suspend", ["draft", "unsent-incomplete", "source_ended"]),
        ("release-after-source-ended", ["draft", "unsent-incomplete", "source_ended"]),
        ("release-after-source-ended-then-suspend", ["draft", "unsent-incomplete", "source_ended"]),
    ],
)
def test_coverage_decides_a_render_turn_whose_source_ended(
    static_page: Page, order: str, expected: list[object],
) -> None:
    """A released turn is complete only if delivered audio reaches its release plus T; an end of stream
    only ends the wait, and the outcome is the idle timeout's draft of what was delivered. A
    suspend flush processed before the end keeps F4's seal only if what was rendered reaches the
    release: here it stops 26 ms short, so the hold is an incomplete draft (R46 finding 1). One
    processed after the end does not seal. A release the page saw after the microphone ended is a
    draft even if quanta reached it."""
    result = _run(static_page, f"""
      const fresh = new TurnLedger();
      const out = [];
      const put = e => out.push(...fresh.accept(e));
      const order = '{order}';
      put({{type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'}});
      put({{type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs:1000000, deliveredUs:1000000, revision:1}});
      put({{type:'promote', id:'A', revision:2}});put({{type:'policy', id:'A', granted:true, revision:3}});
      // 3 batches reach 1.374 s, before the release at 1.4 s; 4 reach 1.494 s, before its tail at
      // 1.5 s; 6 reach 1.758 s.
      const flagged = order.startsWith('release-after-source-ended');
      const batches = order === 'eof-after-reaching-release' || flagged ? 6
        : order === 'eof-between-release-and-its-tail' ? 4 : 3;
      for (let batch = 0; batch < batches; batch++) {{
        const renderUs = Array.from({{length: 16}}, (_, k) => 990000 + (batch * 16 + k) * 8000);
        put({{type:'read', source:9, rate:16000, pcm: new Int16Array(16 * 128).fill(5), renderUs, dropped: 0}});
      }}
      if (order === 'suspend-then-eof') put({{type:'flush', source:9, reason:'suspend'}});
      if (!flagged) put({{type:'eof', source:9}});
      if (order === 'eof-then-suspend') put({{type:'flush', source:9, reason:'suspend'}});
      put({{type:'release', id:'A', atUs:1400000, revision:4,
        afterSourceEnded: flagged}});
      // The page saw the end first; its end of stream reaches the ledger after the release, and
      // after a suspend flush sent in the same task.
      if (order === 'release-after-source-ended-then-suspend') put({{type:'flush', source:9, reason:'suspend'}});
      if (flagged) put({{type:'eof', source:9}});
      put({{type:'input-barrier', atUs: 2000000}});
      const e = out.find(e => ['not-recorded','draft','publication'].includes(e.type));
      return e && [e.type, e.disposition ?? null, e.reason ?? null];
    """)
    assert result == expected


@pytest.mark.parametrize("replayed", [False, True])
def test_a_render_press_replayed_across_a_rebuild_is_kept_as_incomplete(
    static_page: Page, replayed: bool,
) -> None:
    """The page marks a press it held while the graph was rebuilt and replayed into the new one:
    the new source's start-up zeros cover the press, so the turn is an unsent, incomplete draft,
    whatever the first quantum's stamp says."""
    result = _run(static_page, f"""
      const fresh = new TurnLedger();
      const out = [];
      const put = e => out.push(...fresh.accept(e));
      put({{type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'}});
      put({{type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs:1000000,
        deliveredUs:1000000, revision:1, replayed: {str(replayed).lower()}}});
      put({{type:'promote', id:'A', revision:2}});put({{type:'policy', id:'A', granted:true, revision:3}});
      for (let batch = 0; batch < 6; batch++) {{
        const renderUs = Array.from({{length: 16}}, (_, k) => 1009000 + (batch * 16 + k) * 8000);
        put({{type:'read', source:9, rate:16000, pcm: new Int16Array(16 * 128).fill(5), renderUs, dropped: 0}});
      }}
      put({{type:'release', id:'A', atUs:1400000, revision:4}});
      put({{type:'input-barrier', atUs: 2000000}});
      const e = out.find(e => ['not-recorded','draft','publication'].includes(e.type));
      return e && [e.type, e.disposition ?? null, e.reason ?? null];
    """)
    assert result == (
        ["draft", "unsent-incomplete", "replayed_press"] if replayed else ["publication", None, None]
    )


@pytest.mark.parametrize("delivered", [False, True])
def test_a_render_start_window_runs_from_the_browsers_microphone_delivery(
    static_page: Page, delivered: bool,
) -> None:
    """The press at 1.0 s, the browser delivering the microphone at 1.2 s and the page attaching it
    in that task: the start window runs from the delivery, so a first quantum at 1.209 s is in
    time. Without the delivery time it runs from the press and the turn's start was missed."""
    attach_extra = ", microphoneDeliveredUs: 1200000" if delivered else ""
    result = _run(static_page, f"""
      const fresh = new TurnLedger();
      const out = [];
      const put = e => out.push(...fresh.accept(e));
      put({{type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'{attach_extra}}});
      put({{type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs:1000000,
        deliveredUs:1000000, revision:1}});
      put({{type:'promote', id:'A', revision:2}});put({{type:'policy', id:'A', granted:true, revision:3}});
      for (let batch = 0; batch < 6; batch++) {{
        const renderUs = Array.from({{length: 16}}, (_, k) => 1209000 + (batch * 16 + k) * 8000);
        put({{type:'read', source:9, rate:16000, pcm: new Int16Array(16 * 128).fill(5), renderUs, dropped: 0}});
      }}
      put({{type:'release', id:'A', atUs:1600000, revision:4}});
      put({{type:'input-barrier', atUs: 2200000}});
      const e = out.find(e => ['not-recorded','draft','publication'].includes(e.type));
      return e && [e.type, e.disposition ?? null, e.reason ?? null];
    """)
    assert result == (
        ["publication", None, None] if delivered else ["draft", "unsent-incomplete", "late_source"]
    )


def test_a_render_hold_checkpoint_is_safe_from_its_press_through_what_was_delivered(
    static_page: Page,
) -> None:
    """A killed worklet hold comes back sendable: every delivered quantum was rendered before the
    checkpoint ran, so the safe range runs from the press cut to the end of what was read. A drop
    inside it leaves the checkpoint unsafe."""
    assert _run(static_page, """
      const run = dropped => {
        const fresh = new TurnLedger();
        const out = [];
        const put = e => out.push(...fresh.accept(e));
        put({type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'});
        put({type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs:1000000, deliveredUs:1000000, revision:1});
        put({type:'promote', id:'A', revision:2});put({type:'policy', id:'A', granted:true, revision:3});
        for (let batch = 0; batch < 2; batch++) {
          const renderUs = Array.from({length: 16}, (_, k) => 900000 + (batch * 16 + k) * 8000);
          put({type:'read', source:9, rate:16000, pcm: new Int16Array(16 * 128).fill(1), renderUs,
            dropped: batch === 1 ? dropped : 0});
        }
        put({type:'checkpoint', id:'A', atUs:1200000});
        const checkpoint = out.find(e => e.type === 'checkpoint');
        return checkpoint && checkpoint.safe;
      };
      return {clean: run(0), dropped: run(1)};
    """) == {"clean": {"first": 1728, "end": 32 * 128}, "dropped": None}


def test_missing_clock_retains_unverified_audio_without_authorizing_send(static_page: Page) -> None:
    assert _run(static_page, """
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 18100);barrier(1121000);
      send('deadline', {id:'A', atUs:12000000});
      const [draft] = by('draft');
      return {pcm: draft?.raw?.pcm.length, permission:draft?.granted,
        disposition:draft?.disposition, publications:by('publication').length};
    """) == {"pcm": 18100, "permission": False, "disposition": "unsent-incomplete", "publications": 0}


@pytest.mark.parametrize("manual_first", [True, False])
def test_b4_admission_keeps_the_incumbent_lease(static_page: Page, manual_first: bool) -> None:
    first = "manual" if manual_first else "auto"
    second = "auto" if manual_first else "manual"
    assert _run(static_page, f"""
      clock(0, 0);
      arm('A', 800000, {{mode:'{first}'}});grant('A');
      arm('B', 900000, {{mode:'{second}'}});grant('B');release('B', 950000);
      release('A', 1000000);read(12000, 18100);barrier(1121000);
      return {{publications:by('publication').map(item=>item.id), refused:by('refused').map(item=>item.id)}};
    """) == {"publications": ["A"], "refused": ["B"]}


def test_b5_hiding_without_a_proved_cut_cannot_publish_the_read_prefix(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 0);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 18100);send('interrupt', {atUs:1001000});send('eof', {source:1});
      send('deadline', {id:'A', atUs:12000000});
      const [draft] = by('draft');
      return {span:span(draft), end:draft?.pcm.at(-1), publications:by('publication').length};
    """) == {"span": [12800, 16320], "end": 16320, "publications": 0}


def test_b6_completed_source_range_survives_a_later_manual_press(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 0);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 18100);barrier(1110000);const a = publish('A');
      arm('B', 1150000);grant('B');release('B', 1200000);
      read(18100, 19600);barrier(1210000);const b = publish('B');
      return {a:span(a), b:span(b), diagnostics:by('diagnostic')
        .filter(e=>e.name==='capture.successor_after_publish').length};
    """) == {"a": [12800, 16320], "b": [18400, 19520], "diagnostics": 0}


def test_discard_counter_scopes_a_loss_to_the_affected_turn(static_page: Page) -> None:
    assert _run(static_page, """
      const observe = (discardedFrames, atUs, readThroughUs, request = {}) => {
        const {id, revisionAtCut} = request;
        send('discard-counter', {source:1, id, revisionAtCut, discardedFrames, atUs, readThroughUs});
      };
      clock(0, 0);
      arm('A', 800000);grant('A');read(0, 14080);observe(0, 900000, 880000);
      observe(1, 950000, 880000);
      release('A', 1000000);
      arm('B', 1300000);grant('B');release('B', 1500000);
      read(14080, 25280);barrier(1550000);
      const checkA = by('check-discard-counter').at(-1);
      observe(1, 1590000, checkA?.readThroughUs, checkA);
      const checkB = by('check-discard-counter').at(-1);
      observe(1, 1590000, checkB?.readThroughUs, checkB);
      const b = publish('B');
      const draft = by('draft').find(e=>e.id==='A');
      return {after:by('publication').map(e=>e.id), retained:span(draft), b:span(b),
        report:by('diagnostic').map(e=>[e.continuity,e.discardedFrames])};
    """, counter=True) == {"after": ["B"], "retained": [12800, 16320], "b": [20800, 24320],
        "report": [["unconfirmed", 1], ["confirmed", 0]]}


def test_page_rejects_a_publication_proposed_before_a_delivered_press(static_page: Page) -> None:
    assert _run(static_page, """
      const journalModule = await fetch('/capture-v62/input-journal.js');
      if (!(await journalModule.text()).includes('export class InputJournal')) return {missing:'input journal'};
      const {InputJournal} = await import('/capture-v62/input-journal.js');
      const queued = [], frames = [], seen = [];
      const page = new InputJournal({post:entry=>queued.push(entry),
        requestFrame:fn=>frames.push(fn), timeOriginMs:0});
      const pump = () => {
        while (queued.length) seen.push(...ledger.accept(queued.shift()));
      };
      clock(0, 20000);
      page.evidence({lowerUs:0, upperUs:20000});
      page.record({type:'arm', id:'A', owner:'original', session:'session', mode:'manual',
        pressUs:800000, deliveredUs:800012});
      page.record({type:'promote', id:'A'});
      page.record({type:'policy', id:'A', granted:true});
      page.record({type:'release', id:'A', atUs:1000000});
      pump();read(12000, 18100);
      frames.shift()(1020);pump();
      const before = seen.filter(item=>item.type==='publication').length;
      frames.shift()(1021);pump();
      const proposed = seen.find(item=>item.type==='publication');
      page.record({type:'arm', id:'B', owner:'original', session:'session', mode:'manual',
        pressUs:1005000, deliveredUs:1021001});
      let sent = 0;
      const committed = page.publish(proposed, ()=>{sent++;return true;});
      page.record({type:'promote', id:'B'});
      page.record({type:'policy', id:'B', granted:true});
      page.record({type:'release', id:'B', atUs:1100000});
      pump();
      // Reads and a barrier until B's proof arrives: the split is re-proposed only then (R48 4).
      read(18100, 18400);
      while (frames.length) frames.shift()(1200);
      pump();
      const split = seen.filter(item=>item.type==='publication').map(item=>[item.id, item.first, item.end]);
      return {before, proposed:proposed?.id, sent, committed, split};
    """) == {"before": 0, "proposed": "A", "sent": 0, "committed": False,
             "split": [["A", 12480, 16320], ["A", 12480, 15760]]}


# Frames stamped 8 ms after their audio was captured, read on a clock whose lower bound is 3 ms
# under the true offset (0): the sample said at page time t is t * 16 / 1000. Frames arrive one
# 10 ms frame at a time after the barrier, so a cut is taken as soon as the ledger may take it.
_LATE_STAMPS = """
const lateUs = 8000;
const releaseUs = 1000000;
const late = (first, end) => send('read', {source: 1, rate: 16000, timestampUs: first * 62.5 + lateUs,
  pcm: Int16Array.from({length: end - first}, (_, i) => first + i + 1)});
const stream = (from, to) => { for (let at = from; at < to; at += 160) late(at, Math.min(to, at + 160)); };
const cutEnd = (upperUs, gesture, lower = -3000) => {
  clock(lower, upperUs);
  arm('A', 800000);grant('A');
  if (gesture === 'release') release('A', releaseUs);
  else send('draft', {id: 'A', atUs: releaseUs, reason: 'composer'});
  late(0, 12000);
  barrier(releaseUs + 2 * (upperUs - lower) + 1000);
  stream(12000, 24000);
  const a = gesture === 'release' ? publish('A') : by('draft').find(e => e.id === 'A');
  return {end: a?.end ?? null, kind: by('draft').length ? 'draft' : by('publication').length ? 'publication' : null,
    saidThroughRelease: releaseUs * 16 / 1000,
    latestMapped: Math.ceil((releaseUs - lower - lateUs) * 16 / 1000)};
};
"""

_LATE_CUTS = pytest.mark.parametrize(
    ("gesture", "lower_us", "upper_us", "kind"),
    [
        ("release", -3_000, 7_000, "publication"),
        ("draft", -3_000, 7_000, "draft"),
        ("draft", -3_000, 147_000, "draft"),
        ("draft", -147_000, 3_000, "draft"),
    ],
    ids=[
        "release", "composer-draft-proved", "composer-draft-wide-clock",
        "composer-draft-wide-clock-true-offset-at-upper",
    ],
)


@_LATE_CUTS
def test_a_processor_end_keeps_what_was_said_through_the_release_when_frames_are_stamped_late(
    static_page: Page, gesture: str, lower_us: int, upper_us: int, kind: str,
) -> None:
    result = cast("dict[str, int | str | None]", _run(static_page, f"""{_LATE_STAMPS}
      return cutEnd({upper_us}, '{gesture}', {lower_us});
    """))
    assert result["kind"] == kind, result
    assert cast("int", result["end"]) >= cast("int", result["saidThroughRelease"]), (
        "the cut lost audio said before the release", result)


@_LATE_CUTS
def test_a_processor_end_runs_at_most_the_latency_allowance_past_the_latest_mapped_sample(
    static_page: Page, gesture: str, lower_us: int, upper_us: int, kind: str,
) -> None:
    result = cast("dict[str, int | str | None]", _run(static_page, f"""{_LATE_STAMPS}
      return cutEnd({upper_us}, '{gesture}', {lower_us});
    """))
    assert result["kind"] == kind, result
    assert cast("int", result["end"]) - cast("int", result["latestMapped"]) <= 20 * 16, (
        "the cut ran more than 20 ms past the latest sample the release maps to", result)


@pytest.mark.parametrize(
    ("upper_us", "expected"),
    [(7_000, [12560, 16240]), (147_000, [10320, 16240])],
    ids=["proved", "wide-clock-true-offset-at-upper"],
)
def test_a_composer_draft_keeps_everything_from_the_earliest_press_mapping_to_the_latest_click_mapping(
    static_page: Page, upper_us: int, expected: list[int],
) -> None:
    """Ruling (iii): nothing said before the click is lost on either edge. The draft starts at the
    earliest sample the press can map to (offset upper) and ends at the latest the click can map
    to (offset lower) plus the allowance; the overrun bound, clock width plus allowance, is in the
    draft. With a 150 ms clock whose true offset is its upper end, the press was said at sample
    10448: reds when the wide-clock fallback starts at the latest press mapping (12720)."""
    assert _run(static_page, f"""{_LATE_STAMPS}
      cutEnd({upper_us}, 'draft');
      const draft = by('draft').find(effect => effect.id === 'A');
      return {{disposition: draft?.disposition, span: span(draft), overrunBoundUs: draft?.overrunBoundUs}};
    """) == {"disposition": "unsent-partial", "span": expected, "overrunBoundUs": upper_us + 3_000 + 20_000}


@pytest.mark.parametrize(
    ("lower_us", "upper_us"),
    [(-3_000, 147_000), (-147_000, 3_000)],
    ids=["true-offset-near-lower", "true-offset-near-upper"],
)
def test_a_wide_clock_composer_draft_overruns_the_said_release_by_at_most_its_recorded_bound(
    static_page: Page, lower_us: int, upper_us: int,
) -> None:
    """The frames' true offset is 0, so the click was said at sample 16000. Measured against that,
    not against a mapping, the draft runs at most its recorded bound (clock width plus allowance)
    past it. Only a true offset near the upper end of the clock exposes an end that maps one clock
    width too late."""
    result = cast("dict[str, float]", _run(static_page, f"""{_LATE_STAMPS}
      const {{saidThroughRelease}} = cutEnd({upper_us}, 'draft', {lower_us});
      const draft = by('draft').find(effect => effect.id === 'A');
      return {{overrunUs: (draft.end - saidThroughRelease) * 1000 / 16, boundUs: draft.overrunBoundUs}};
    """))
    assert 0 <= result["overrunUs"] <= result["boundUs"] == upper_us - lower_us + 20_000, result


# A second press 10 ms after the first's release: inside the processor end's allowance. F-1:
# split at the second press, both sent whole and contiguous, no card.
_SPLIT = """
clock(0, {upper_us});
arm('A', 800000);grant('A');release('A', 1000000);
arm('B', {press_b_us});grant('B');release('B', 1100000);
read(12000, 18100);barrier(1121000);
const a = publish('A');const b = publish('B');
const pcm = [...(a?.pcm ?? []), ...(b?.pcm ?? [])];
return {{a: span(a), b: span(b), sealed: by('sealed').map(e => e.id), overlaps: by('overlap').length,
  drafts: by('draft').length, contiguous: pcm.every((value, i) => value === pcm[0] + i)}};
"""


@pytest.mark.parametrize(
    ("upper_us", "press_b_us", "first", "split"),
    [(5_000, 1_010_000, 12720, 16080), (20_000, 1_025_000, 12480, 16080)],
    ids=["armed-10ms-after", "ordinary-close-press-25ms-width-20ms"],
)
def test_an_armed_press_inside_the_first_turns_end_zone_splits_both_sent(
    static_page: Page, upper_us: int, press_b_us: int, first: int, split: int,
) -> None:
    assert _run(static_page, _SPLIT.format(upper_us=upper_us, press_b_us=press_b_us)) == {
        "a": [first, split], "b": [split, 17920], "sealed": ["A", "B"], "overlaps": 0,
        "drafts": 0, "contiguous": True,
    }


def test_a_late_press_inside_the_allowance_is_sent_from_the_first_turns_end(static_page: Page) -> None:
    assert _run(static_page, """
      clock(0, 5000);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 18100);barrier(1011000);
      const a = publish('A');
      send('late-input', {id:'B', pressUs:1010000, deliveredUs:1203000,
        owner:'original', session:'session', mode:'manual'});
      grant('B');release('B', 1220000);
      read(18100, 19900);barrier(1231000);
      const b = publish('B');
      const pcm = [...(a?.pcm ?? []), ...(b?.pcm ?? [])];
      return {aEnd: a?.end, bFirst: b?.first, sealed: by('sealed').map(e => e.id),
        drafts: by('draft').length, overlaps: by('overlap').length,
        contiguous: pcm.every((value, i) => value === pcm[0] + i), saidThroughRelease: a && a.pcm.at(-1) >= 16000};
    """) == {"aEnd": 16320, "bFirst": 16320, "sealed": ["A", "B"], "drafts": 0, "overlaps": 0,
             "contiguous": True, "saidThroughRelease": True}


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_generated_idle_render_audio_is_kept_only_for_the_ring(static_page: Page, seed: int) -> None:
    """Idle worklet audio, while no turn is open, is kept no longer than the render ring
    (`RENDER_RING_US`, 528 ms; design R9.1 row 10), so hands-free idle keeps no more than that
    before a turn opens. Each quantum carries its own index; after a generated idle stretch, a
    press dated at the source's first quantum reaches back only as far as the ledger kept."""
    cases = _run(static_page, f"""
      let state = {seed} >>> 0;
      const random = n => {{ state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) % n; }};
      const RING_QUANTA = Math.ceil(528000 / 8000);
      const out = [];
      for (let i = 0; i < 40; i++) {{
        const idleQuanta = 1 + random(400);
        const fresh = new TurnLedger();
        const effects = [];
        const put = e => effects.push(...fresh.accept(e));
        put({{type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'}});
        const origin = 1000000;
        let q = 0;
        const feed = count => {{
          while (count > 0) {{
            const n = Math.min(16, count);
            const pcm = new Int16Array(n * 128);
            const renderUs = [];
            for (let k = 0; k < n; k++) {{ pcm.fill(-(q + 1), k * 128, (k + 1) * 128); renderUs.push(origin + q * 8000); q++; }}
            put({{type:'read', source:9, rate:16000, pcm, renderUs, dropped: 0}});
            count -= n;
          }}
        }};
        feed(idleQuanta);
        const nowUs = origin + q * 8000;
        put({{type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs: origin, deliveredUs: nowUs, revision:1}});
        put({{type:'promote', id:'A', revision:2}});put({{type:'policy', id:'A', granted:true, revision:3}});
        feed(20);
        put({{type:'release', id:'A', atUs: nowUs + 100000, revision:4}});
        feed(20);
        put({{type:'input-barrier', atUs: nowUs + 400000}});
        const e = effects.find(e => ['publication','draft'].includes(e.type) && e.id === 'A');
        const firstQuantum = e && e.pcm && e.pcm.length ? -e.pcm[0] - 1 : null;
        out.push({{idleQuanta, firstQuantum, ring: RING_QUANTA, type: e ? e.type : null}});
      }}
      return out;
    """)
    assert isinstance(cases, list)
    for case in cast("list[dict[str, int]]", cases):
        kept = case["idleQuanta"] - case["firstQuantum"]
        # Reclaimed per read: a whole batch (16 quanta) may sit beyond the ring until the next read.
        assert kept <= case["ring"] + 16, ("idle audio kept past the render ring", case)
        if case["idleQuanta"] <= case["ring"]:
            assert case["firstQuantum"] == 0, ("idle audio inside the ring was not kept", case)


@pytest.mark.parametrize("fate", ["interrupted", "cancelled"])
def test_a_press_just_after_a_release_never_blocks_or_erases_the_released_turn(
    static_page: Page, fate: str,
) -> None:
    """Release, then a press inside the clock's width, then a hide (item 35, review R7 §2). B never
    becomes a sent turn: interrupted before its promotion, or cancelled. Its fate must neither block
    A nor erase any of A: A's audio, every sample that may be A's (12480..16000), is either published
    or kept in a draft, whole."""
    result = _run(static_page, f"""
      clock(0, 20000);
      arm('A', 800000);grant('A');
      read(0, 16000);
      release('A', 1000000);
      arm('B', 1005000);
      if ('{fate}' === 'cancelled') send('cancel', {{id: 'B', atUs: 1006000}});
      else send('interrupt', {{atUs: 1006000}});
      read(16000, 20000);
      barrier(1100000);
      return effects.filter(e => e.id === 'A' && ['publication', 'draft', 'not-recorded'].includes(e.type))
        .map(e => [e.type, e.first ?? null, e.end ?? null]);
    """)
    outcomes = cast("list[list[object]]", result)
    assert outcomes, "the released turn has no outcome: blocked by B"
    kind, first, end = outcomes[0]
    assert kind in ("publication", "draft"), outcomes
    assert cast("int", first) <= 12480, ("A lost its start", outcomes)
    assert cast("int", end) >= 16000, ("A lost its end", outcomes)


def test_a_press_cancelled_inside_the_allowance_erases_none_of_the_turn_before_it(static_page: Page) -> None:
    """R7 4b with the processor allowance: B, pressed 10 ms after A's release and cancelled, erases
    only what follows A's cut, which runs 20 ms past the release (16320). Reds when the erased span
    starts at A's release and A is drafted short."""
    assert _run(static_page, """
      clock(0, 0);
      arm('A', 800000);grant('A');release('A', 1000000);
      arm('B', 1010000);grant('B');
      send('cancel', {id:'B', atUs:1050000});
      read(12000, 18000);barrier(1060000);
      const a = publish('A');
      return {span: span(a), drafts: by('draft').map(effect => [effect.id, ...span(effect)]),
        sealed: by('sealed').map(effect => effect.id)};
    """) == {"span": [12800, 16320], "drafts": [], "sealed": ["A"]}


def test_a_press_cancelled_inside_an_undelivered_allowance_erases_none_of_what_was_delivered(
    static_page: Page,
) -> None:
    """R7 4b with ruling (ii): B is pressed 10 ms after A's release and cancelled, and the source ends
    at 16240, inside A's allowance and past B's press. A is cut at what was delivered and sealed. Reds
    when the erased span starts at A's release (A drafted at 16000) or when A waits for the tail."""
    assert _run(static_page, """
      clock(0, 0);
      arm('A', 800000);grant('A');release('A', 1000000);
      arm('B', 1010000);grant('B');
      send('cancel', {id:'B', atUs:1050000});
      read(12000, 16240);send('eof', {source: 1});barrier(1060000);
      const a = publish('A');
      return {span: span(a), drafts: by('draft').map(effect => [effect.id, ...span(effect)]),
        sealed: by('sealed').map(effect => effect.id)};
    """) == {"span": [12800, 16240], "drafts": [], "sealed": ["A"]}


@pytest.mark.parametrize("gap_us", [0, 10000, 50000])
def test_a_press_just_after_a_cancel_is_sent_whole(static_page: Page, gap_us: int) -> None:
    """F-1: A is cancelled and B pressed within the clock's 20 ms width of the cancel. The cancel
    erases A's own span only, so B is sealed from the earliest sample its press may own (16000 +
    gap less the 320-sample width) to its release plus the allowance. Reds when the erased span reaches the latest sample the
    cancel may map to and B is kept unsent."""
    assert _run(static_page, f"""
      clock(0, 20000);
      arm('A', 800000);grant('A');
      send('cancel', {{id:'A', atUs:1000000}});
      arm('B', 1000000 + {gap_us});grant('B');release('B', 1200000);
      read(12000, 20000);barrier(1221000);
      const b = publish('B');
      return {{b: span(b), drafts: by('draft').length, sealed: by('sealed').map(e => e.id),
        discarded: by('discarded').map(e => e.id)}};
    """) == {"b": [15680 + gap_us * 16 // 1000, 19520], "drafts": 0, "sealed": ["B"], "discarded": ["A"]}


def test_a_released_turn_read_through_its_release_is_sealed_after_the_hide_bumps_the_revision(
    static_page: Page,
) -> None:
    """Lead ruling (hide drain): a released turn is settled by whether its source has been read
    through what it needs, never by whether its proposal's revision is still current. The page
    hides: its interrupt arrives at a newer revision and the ledger asks for the discard counter
    again; the microphone ends before the answer. The capture core then asks `idleDrainSource`
    and posts `idle-deadline` when it names a source. Reds when the covered turn is drafted
    instead of sealed once the counter answers."""
    assert _run(
        static_page,
        """
      const observe = (discardedFrames, atUs, readThroughUs, request = {}) => {
        const {id, revisionAtCut} = request;
        send('discard-counter', {source:1, id, revisionAtCut, discardedFrames, atUs, readThroughUs});
      };
      clock(0, 20000);
      arm('A', 800000);grant('A');release('A', 1000000);
      read(12000, 16400);
      barrier(1020001);
      let check = by('check-discard-counter').at(-1);
      observe(0, 1020500, check?.readThroughUs, check);
      const proposed = by('publication').findLast(effect => effect.id === 'A');
      send('interrupt', {atUs: 1030000, revision: (proposed?.revision ?? 0) + 1});
      send('eof', {source: 1});
      const drain = ledger.idleDrainSource('A');
      if (drain !== null) send('idle-deadline', {id: 'A', source: drain, atUs: 1040000});
      check = by('check-discard-counter').at(-1);
      observe(0, 1040500, check?.readThroughUs, check);
      publish('A');
      return {proposed: span(proposed), drafts: by('draft').map(effect => effect.reason),
        sealed: by('sealed').map(effect => span(effect))};
    """,
        counter=True,
    ) == {"proposed": [12480, 16320], "drafts": [], "sealed": [[12480, 16320]]}


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("eofWithExactClockAndCompleteSpeech", [12800, 16080]),
        ("eofAtOldCut", [12592, 16032]),
        ("hideEofAtOldCut", [12592, 16032]),
        ("readsStop", [12592, 16032]),
    ],
)
def test_a_tail_that_cannot_arrive_ends_the_turn_at_what_was_delivered(
    static_page: Page, mode: str, expected: list[int],
) -> None:
    """Ruling (ii): the allowance is a best-effort tail. The source ends, the page hides or reads
    stop (the core's idle drain) after delivery covers the release's lower-bound cut (16000 with
    exact stamps, 15872 with frames stamped 8 ms late) but before the extra 20 ms: the turn is
    sent through what was delivered, never drafted at a cut that drops it. Reds when the tail
    keeps the turn waiting until the hard deadline drafts it."""
    assert _run(static_page, f"""
      const mode = '{mode}';
      const lateUs = mode === 'eofWithExactClockAndCompleteSpeech' ? 0 : 8000;
      const delivered = lateUs ? 16032 : 16080;
      clock(0, lateUs ? 5000 : 0);
      arm('A', 800000);grant('A');release('A', 1000000);
      for (let at = 0; at < delivered; at += 160) {{
        const end = Math.min(delivered, at + 160);
        send('read', {{source: 1, rate: 16000, timestampUs: at * 62.5 + lateUs,
          pcm: Int16Array.from({{length: end - at}}, (_, i) => at + i + 1)}});
      }}
      barrier(1010001);
      if (mode === 'hideEofAtOldCut') {{
        send('interrupt', {{atUs: 1030000, revision: 1 + (by('publication').at(-1)?.revision ?? 0)}});
      }}
      if (mode !== 'readsStop') send('eof', {{source: 1}});
      const drain = ledger.idleDrainSource('A');
      if (drain !== null) send('idle-deadline', {{id: 'A', source: drain, atUs: 1040000}});
      if (!by('publication').length) send('deadline', {{id: 'A', atUs: 12000000}});
      const a = publish('A');
      return {{sealed: by('sealed').map(effect => [effect.id, ...span(effect)]),
        drafts: by('draft').map(effect => [effect.id, effect.disposition, ...span(effect)]),
        last: a?.pcm.at(-1)}};
    """) == {"sealed": [["A", *expected]], "drafts": [], "last": expected[1]}


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("stampStallBeforeReference", {"sealed": [], "drafts": [["A", "unsent-incomplete", 12560, 16240]]}),
        ("composerStampStall", {"sealed": [], "drafts": [["A", "unsent-partial", 12560, 16240]]}),
        ("lateBSealsShortOnStampStall",
         {"sealed": [["A", 12560, 16240]], "drafts": [["B", "unsent-incomplete", 16240, 17840]]}),
    ],
)
def test_a_stamp_jump_past_the_allowance_in_the_end_zone_drafts_everything_delivered_through_it(
    static_page: Page, mode: str, expected: dict[str, list[list[object]]],
) -> None:
    """Ruling (iv): frames are stamped 8 ms late and one frame near the turn's release 53 ms later
    still. Its label puts the end's cut at its own first sample (15680 for A, 17440 for a B pressed
    10 ms after A's release and delivered after A is sent), dropping delivered speech. The cut is
    unproved: the turn is a draft through the latest sample any frame places before its release's
    latest mapping plus the allowance, never sent short. Reds when the jump is not detected."""
    assert _run(static_page, f"""
      const mode = '{mode}';
      const jumpAt = mode === 'lateBSealsShortOnStampStall' ? 17440 : 15680;
      const late = at => send('read', {{source: 1, rate: 16000,
        timestampUs: at * 62.5 + 8000 + (at === jumpAt ? 53000 : 0),
        pcm: Int16Array.from({{length: 160}}, (_, i) => at + i + 1)}});
      clock(-3000, 7000);
      arm('A', 800000);grant('A');
      if (mode === 'composerStampStall') send('draft', {{id: 'A', atUs: 1000000, reason: 'composer'}});
      else release('A', 1000000);
      for (let at = 0; at < 20000; at += 160) {{
        late(at);
        if (at !== 16320) continue;
        barrier(1200000);
        publish('A');
        if (mode === 'lateBSealsShortOnStampStall') {{
          arm('B', 1010000, {{deliveredUs: 1200000}});grant('B');release('B', 1100000);
        }}
      }}
      barrier(1300000);
      publish('A');publish('B');
      return {{sealed: by('sealed').map(effect => [effect.id, ...span(effect)]),
        drafts: by('draft').map(effect => [effect.id, effect.disposition, ...span(effect)])}};
    """) == expected


def test_a_press_stamped_before_the_sent_turns_release_drafts_its_audio_through_its_own_release(
    static_page: Page,
) -> None:
    """Ruling (v): any draft holds exactly the audio delivered for it, through its release. B is
    stamped 1 ms before A's release but delivered after A is sent, so it is no late successor and
    is drafted from A's end. Its draft runs to its release's latest mapping plus the allowance,
    17792 with frames stamped 8 ms late; reds when it stops at the earliest mapping, 17392, and
    drops B's last 400 delivered samples."""
    assert _run(static_page, """
      const late = at => send('read', {source: 1, rate: 16000, timestampUs: at * 62.5 + 8000,
        pcm: Int16Array.from({length: 160}, (_, i) => at + i + 1)});
      clock(0, 5000);
      arm('A', 800000);grant('A');release('A', 1000000);
      for (let at = 0; at < 20000; at += 160) {
        late(at);
        if (at !== 16320) continue;
        barrier(1050000);
        publish('A');
        arm('B', 999000, {deliveredUs: 1050000});grant('B');release('B', 1100000);
      }
      barrier(1300000);
      publish('B');
      return {sealed: by('sealed').map(effect => [effect.id, ...span(effect)]),
        drafts: by('draft').map(effect => [effect.id, effect.disposition, ...span(effect)])};
    """) == {"sealed": [["A", 12592, 16192]], "drafts": [["B", "unsent-incomplete", 16192, 17792]]}


def test_a_render_turn_read_through_its_tail_is_sealed_after_the_hide_bumps_the_revision(
    static_page: Page,
) -> None:
    """The worklet twin of the ruling above: a render turn whose quanta reach its release plus T is
    read through, so the capture core's idle drain never names its source, before or after the
    hide's interrupt. Reds when the covered turn is drafted instead of sealed."""
    assert _run(
        static_page,
        """
      const fresh = new TurnLedger();
      const out = [];
      const put = e => out.push(...fresh.accept(e));
      put({type:'attach', source:9, timeKind:'render', tailUs:100000, epoch:'e'});
      put({type:'arm', id:'A', owner:'original', session:'session', mode:'manual', pressUs:1000000,
        deliveredUs:1000000, revision:1});
      put({type:'promote', id:'A', revision:2});put({type:'policy', id:'A', granted:true, revision:3});
      put({type:'release', id:'A', atUs:1400000, revision:4});
      for (let batch = 0; batch < 6; batch++) {
        const renderUs = Array.from({length: 16}, (_, k) => 990000 + (batch * 16 + k) * 8000);
        put({type:'read', source:9, rate:16000, pcm: new Int16Array(16 * 128).fill(5), renderUs, dropped: 0});
      }
      put({type:'input-barrier', atUs: 2000000});
      const drains = [fresh.idleDrainSource('A')];
      put({type:'interrupt', atUs: 2010000, revision: 5});
      put({type:'eof', source:9});
      drains.push(fresh.idleDrainSource('A'));
      for (const source of drains) {
        if (source !== null) put({type:'idle-deadline', id:'A', source, atUs: 2020000});
      }
      const proposal = out.filter(e => e.type === 'publication' && e.id === 'A').at(-1);
      if (proposal) put({type:'published', id:'A', revision: proposal.revision});
      return {drains, drafts: out.filter(e => e.type === 'draft').map(e => e.reason ?? null),
        sealed: out.filter(e => e.type === 'sealed').length};
    """,
    ) == {"drains": [None, None], "drafts": [], "sealed": 1}
