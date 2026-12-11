"""Terminal recovery owns only input provably inside an admitted gesture.

Known input clocks, complete pending history and resampler support make the
outward-bound and reader-receipt shortcuts falsifiable without a real timer.
"""

from __future__ import annotations

import json
from typing import cast

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_MODULES = """
const {SourceTimeline,CaptureRunWindow}=await import('/capture-v61/mic-capture-boundaries.js');
const {PcmResampler}=await import('/capture-v61/mic-capture-pcm.js');
const frame=(timeline,k,extra={})=>timeline.observeFrame({
  timestampUs:k*10000,durationUs:10000,readAtUs:20000000,...extra},k);
const recover=(run,bounds)=>run.recoverInterior?.(bounds)??null;
"""


def _case(page: Page, script: str) -> dict[str, object]:
    result = cast(
        "dict[str,object]", page.evaluate("async()=>{" + _MODULES + script + "}")
    )
    print("TERMINAL_RECOVERY_RULE " + json.dumps(result, sort_keys=True), flush=True)
    return result


@pytest.mark.parametrize(("lower_ms", "upper_ms"), [(0, 160), (-160, 0), (-80, 80)])
def test_recovery_uses_inward_bounds_and_excludes_twelve_seconds_of_idle(
    static_page: Page,
    lower_ms: int,
    upper_ms: int,
) -> None:
    result = _case(
        static_page,
        """
      const timeline=new SourceTimeline();
      for(let k=0;k<1200;k++)frame(timeline,k);
      const run=new CaptureRunWindow({run:1,atMs:10000,receivedAtMs:12000});
      run.bind(timeline);
      const bounds={lowerUs:LOWER*1000,upperUs:UPPER*1000,atMs:11000};
      const emitted=recover(run,bounds);
      return {bounds,pressMs:10000,offered:1200,emitted,complete:run.complete,
        clockObserved:timeline.clock.observed,again:recover(run,bounds)};
    """.replace("LOWER", str(lower_ms)).replace("UPPER", str(upper_ms)),
    )
    assert result["offered"] == 1200, result
    expected = list(range(1000 - lower_ms // 10, 1100 - upper_ms // 10))
    assert expected, result
    assert result["emitted"] == expected, result
    assert all(k >= 1000 and k + 1 <= 1100 for k in expected), result
    assert result["complete"] is True, result
    assert result["clockObserved"] is False, result
    assert result["again"] == [], result


def test_recovery_uses_input_support_across_a_gap_and_excludes_converter_tail(
    static_page: Page,
) -> None:
    result = _case(
        static_page,
        """
      const timeline=new SourceTimeline();
      frame(timeline,110,{supportStartUs:900000,supportEndUs:1110000});
      frame(timeline,130,{supportStartUs:1290000,supportEndUs:1310000});
      timeline.observeTail(1000,999);
      const run=new CaptureRunWindow({run:1,atMs:1000,receivedAtMs:2000});run.bind(timeline);
      return {offered:run.pending.length,emitted:recover(run,{lowerUs:0,upperUs:160000,atMs:2000})};
    """,
    )
    assert result["offered"] == 3, result
    assert result["emitted"] == [130], result


def test_recovery_keeps_two_gestures_disjoint(static_page: Page) -> None:
    result = _case(
        static_page,
        """
      const timeline=new SourceTimeline();for(let k=0;k<120;k++)frame(timeline,k);
      const first=new CaptureRunWindow({run:1,atMs:0,receivedAtMs:1200});first.bind(timeline);
      first.requestStop({atMs:400,receivedAtMs:1200});
      const second=new CaptureRunWindow({run:2,atMs:500,receivedAtMs:1200});second.bind(timeline);
      second.follow(first);
      const bounds={lowerUs:-80000,upperUs:80000,atMs:1100};
      return {first:recover(first,bounds),second:recover(second,bounds)};
    """,
    )
    assert result["first"] == list(range(8, 32)), result
    assert result["second"] == list(range(58, 102)), result
    assert not set(cast("list[int]", result["first"])).intersection(
        cast("list[int]", result["second"])
    ), result


def test_recovery_respects_an_already_emitted_predecessor_tail(
    static_page: Page,
) -> None:
    result = _case(
        static_page,
        """
      const timeline=new SourceTimeline();for(let k=0;k<120;k++)frame(timeline,k);
      const run=new CaptureRunWindow({run:2,atMs:450,receivedAtMs:1200});run.bind(timeline);
      run.follow({timeline,lastTimestampUs:490000});
      return {emitted:recover(run,{lowerUs:0,upperUs:160000,atMs:1100})};
    """,
    )
    assert result["emitted"] == list(range(50, 94)), result


def test_an_already_started_window_does_not_add_coarse_interior_to_its_prefix(
    static_page: Page,
) -> None:
    result = _case(
        static_page,
        """
      const timeline=new SourceTimeline({clockEvidence:{lowerUs:0,upperUs:1000}});
      const run=new CaptureRunWindow({run:1,atMs:0,receivedAtMs:0});run.bind(timeline);
      for(let k=0;k<10;k++)run.offer(frame(timeline,k));
      const before=run.advance(100).emit;
      for(let k=10;k<40;k++)run.offer(frame(timeline,k));
      const pending=run.pending.length;
      return {before,pending,emitted:recover(run,{lowerUs:0,upperUs:160000,atMs:400})};
    """,
    )
    assert result["before"] == list(range(10)), result
    assert result["pending"] == 30, result
    assert result["emitted"] == [], result


def test_a_gesture_shorter_than_the_interval_has_no_known_interior(
    static_page: Page,
) -> None:
    result = _case(
        static_page,
        """
      const timeline=new SourceTimeline();for(let k=0;k<40;k++)frame(timeline,k);
      const run=new CaptureRunWindow({run:1,atMs:100,receivedAtMs:400});run.bind(timeline);
      return {pending:run.pending.length,emitted:recover(run,{lowerUs:0,upperUs:160000,atMs:200})};
    """,
    )
    assert result["pending"] == 40, result
    assert result["emitted"] == [], result


def test_recovery_limits_a_long_running_hands_free_preroll_to_its_admission(
    static_page: Page,
) -> None:
    result = _case(
        static_page,
        """
      const timeline=new SourceTimeline();for(let k=0;k<200;k++)frame(timeline,k);
      const run=new CaptureRunWindow({run:1,atMs:0,receivedAtMs:0});run.bind(timeline);
      return {pending:run.pending.length,emitted:recover(run,{
        lowerUs:0,upperUs:160000,atMs:2000,notBeforeMs:1000})};
    """,
    )
    assert result["pending"] == 200, result
    assert result["emitted"] == list(range(100, 184)), result


@pytest.mark.parametrize(
    "bounds",
    [
        "{lowerUs:NaN,upperUs:0,atMs:1000}",
        "{lowerUs:0,upperUs:Infinity,atMs:1000}",
        "{lowerUs:1,upperUs:0,atMs:1000}",
        "{lowerUs:0,upperUs:1,atMs:NaN}",
    ],
)
def test_recovery_rejects_invalid_bounds_before_assigning_audio(
    static_page: Page,
    bounds: str,
) -> None:
    result = _case(
        static_page,
        """
      const timeline=new SourceTimeline();frame(timeline,0);
      const run=new CaptureRunWindow({run:1,atMs:0,receivedAtMs:0});run.bind(timeline);
      try{return {error:null,result:recover(run,BOUNDS)};}
      catch(error){return {error:error.name,pending:run.pending.length,complete:run.complete};}
    """.replace("BOUNDS", bounds),
    )
    assert result["error"] in {"TypeError", "RangeError"}, result
    assert result["pending"] == 1, result
    assert result["complete"] is False, result


@pytest.mark.parametrize("rate", [8000, 24000, 48000])
def test_resampler_reports_the_older_input_that_can_influence_a_new_payload(
    static_page: Page,
    rate: int,
) -> None:
    result = _case(
        static_page,
        """
      const rate=RATE,n=rate/100;
      const old=new Int16Array(n).fill(20000),now=new Int16Array(n);
      const r=new PcmResampler(rate);r.push(old);const payload=r.push(now);
      return {rate,n,nonzero:payload.filter(value=>value!==0).length,
        support:r.lastInputRange??null,oldest:r.oldestInputNeeded??null};
    """.replace("RATE", str(rate)),
    )
    assert cast("int", result["nonzero"]) > 0, result
    support = cast("dict[str,int]|None", result["support"])
    assert support is not None, result
    n = cast("int", result["n"])
    assert 0 <= support["first"] < n <= support["last"] < 2 * n, result
    assert 0 <= cast("int", result["oldest"]) <= 2 * n, result


def test_identity_resampling_reports_exact_input_indices(static_page: Page) -> None:
    result = _case(
        static_page,
        """
      const r=new PcmResampler(16000);
      const first=r.push(new Int16Array(160).fill(7));const firstRange=r.lastInputRange??null;
      const second=r.push(new Int16Array(160).fill(9));
      return {first:Array.from(first),second:Array.from(second),firstRange,
        secondRange:r.lastInputRange??null,oldest:r.oldestInputNeeded??null};
    """,
    )
    assert result["first"] == [7] * 160, result
    assert result["second"] == [9] * 160, result
    assert result["firstRange"] == {"first": 0, "last": 159}, result
    assert result["secondRange"] == {"first": 160, "last": 319}, result
    assert result["oldest"] == 320, result
