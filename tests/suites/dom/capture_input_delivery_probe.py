"""Measure Chrome input delivery against a candidate animation-frame barrier.

The experiment uses headless Google Chrome and CDP touch injection. It does
not measure physical touchscreen input.

Run with `uv run --locked python -m pytest -s tests/suites/dom/capture_input_delivery_probe.py`.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Protocol, cast

import pytest
from playwright.async_api import Page, async_playwright

pytestmark = pytest.mark.dom


class _InputSession(Protocol):
    async def send(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]: ...


_PAGE = """
<!doctype html><body style="height:100vh"><input id="target" autofocus>
<script>
(() => {
  const records = [];
  function spin(until) {
    while (performance.now() < until) { /* Deliberate main-thread load. */ }
  }
  for (const kind of ['pointerdown', 'keydown']) {
    addEventListener(kind, event => {
      const at = performance.now();
      const load = event.key === 'j';
      records.push({kind: load ? 'load' : kind, at,
                    stamp: event.timeStamp, trusted: event.isTrusted});
      if (load) spin(at + 24);
    }, true);
  }
  window.arm = ({duration, phase, margin}) => {
    records.length = 0;
    let start;
    function stall() {
      start = performance.now();
      records.push({kind: 'stall-start', at: start});
      console.log(`stall:${performance.timeOrigin + start}`);
      spin(start + duration);
      records.push({kind: 'stall-end', at: performance.now()});
    }
    function frame(stamp) {
      const at = performance.now();
      records.push({kind: 'frame', at, stamp});
      if (!records.some(entry => entry.trusted && entry.kind !== 'load')
          || !(stamp > start + margin)) requestAnimationFrame(frame);
    }
    if (phase === 'frame') requestAnimationFrame(stall);
    else setTimeout(stall, 0);
    requestAnimationFrame(frame);
  };
  window.records = records;
})();
</script>
"""


async def _key(session: _InputSession, key: str, timestamp: float) -> None:
    await session.send("Input.dispatchKeyEvent", {
        "type": "rawKeyDown", "key": key, "code": "Enter" if key == "Enter" else "KeyJ",
        "windowsVirtualKeyCode": 13 if key == "Enter" else 74, "timestamp": timestamp,
    })


async def _press(session: _InputSession, kind: str, timestamp: float) -> None:
    if kind == "keydown":
        await _key(session, "Enter", timestamp)
    elif kind == "touch":
        await session.send("Input.dispatchTouchEvent", {
            "type": "touchStart", "touchPoints": [{"x": 50, "y": 18}],
            "timestamp": timestamp,
        })
    else:
        await session.send("Input.dispatchMouseEvent", {
            "type": "mousePressed", "x": 50, "y": 18, "button": "left",
            "buttons": 1, "clickCount": 1, "timestamp": timestamp,
        })


async def _trial(page: Page, session: _InputSession, kind: str, phase: str, load: int) -> dict[str, object]:
    margin = 60
    duration = 160
    input_kind = "pointerdown" if kind == "touch" else kind
    await page.set_content(_PAGE)
    await page.locator("#target").focus()
    async with page.expect_console_message(predicate=lambda entry: entry.text.startswith("stall:")) as started:
        await page.evaluate("arm", {"duration": duration, "phase": phase, "margin": margin})
    stall_epoch_ms = float((await started.value).text.split(":")[1])
    timestamp = time.time()
    await asyncio.gather(*(_key(session, "j", timestamp) for _ in range(load)), _press(session, kind, timestamp))
    await page.wait_for_function(
        """({kind, margin}) => {
          const start = records.find(entry => entry.kind === 'stall-start')?.at;
          return records.some(entry => entry.kind === kind)
            && records.some(entry => entry.kind === 'frame' && entry.stamp > start + margin);
        }""", arg={"kind": input_kind, "margin": margin}, timeout=2000,
    )
    records = cast("list[dict[str, float | str | bool]]", await page.evaluate("records"))
    origin = cast("float", await page.evaluate("performance.timeOrigin"))
    if kind == "touch":
        await session.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    elif kind == "pointerdown":
        await session.send("Input.dispatchMouseEvent", {
            "type": "mouseReleased", "x": 50, "y": 18, "button": "left", "clickCount": 1,
        })

    input_event = next(entry for entry in records if entry["kind"] == input_kind)
    stamp = float(input_event["stamp"])
    start = next(float(entry["at"]) for entry in records if entry["kind"] == "stall-start")
    end = next(float(entry["at"]) for entry in records if entry["kind"] == "stall-end")
    barrier = next(entry for entry in records if entry["kind"] == "frame"
                   and float(entry["stamp"]) > start + margin)
    assert input_event["trusted"] is True, records
    assert start < timestamp * 1000 - origin < start + margin < end <= float(input_event["at"]), records
    return {
        "phase": phase, "kind": kind, "load": load, "margin_ms": margin, "records": records,
        "host_input_after_stall_ms": timestamp * 1000 - stall_epoch_ms,
        "stamp_error_ms": stamp - (timestamp * 1000 - origin),
        "qualifying_frame_before_input": start < stamp < start + margin
        and records.index(barrier) < records.index(input_event),
    }


async def _measure() -> None:
    async with asyncio.timeout(30), async_playwright() as play:
        browser = await play.chromium.launch(channel="chrome")
        try:
            page = await browser.new_page()
            session = cast("_InputSession", await page.context.new_cdp_session(page))
            version = (await session.send("Browser.getVersion"))["product"]
            print(version)
            for load in (0, 6, 12):
                for kind in ("keydown", "pointerdown", "touch"):
                    for phase in ("task", "frame"):
                        result = await _trial(page, session, kind, phase, load)
                        print(json.dumps(result))
        finally:
            await browser.close()


def test_measure_input_delivery_at_the_next_frame() -> None:
    """Observe from stall start through trusted dispatch and a qualifying frame."""
    asyncio.run(_measure())
