"""A gain-0 keep-alive for page-audio microphones, and the check that it is exact.

A page `MediaStreamDestination` stands in for the microphone in many fixtures,
and it delivers frames only while something renders into it: Chromium drops a
destination with no rendering input from its automatic pull. A real microphone
keeps delivering through silence, so each such fixture renders a constant
source through `GainNode(0)` into its destination. Its output is exactly 0.0,
so the samples the fixture delivers are the stimulus's own, bit for bit; each
keep-alive is tapped so a test can assert that it rendered nothing else.
"""

from __future__ import annotations

from typing import Final, cast

from playwright.sync_api import Page

#: Defines `window.__keepMicAlive(context, destination)`, called once per
#: destination a fixture creates, and `window.__micKeepAliveReport()`.
MIC_KEEP_ALIVE_JS: Final = """
window.__keepMicAlive = (context, destination) => {
  const hum = context.createConstantSource();
  const mute = context.createGain();
  mute.gain.value = 0;
  const tap = context.createAnalyser();
  hum.connect(mute);
  mute.connect(destination);
  mute.connect(tap);
  hum.start();
  (window.__micKeepAlives ||= []).push({ mute, tap });
};
window.__micKeepAliveReport = () => {
  const alives = window.__micKeepAlives || [];
  return {
    count: alives.length,
    exact: alives.every(({ mute, tap }) => {
      const rendered = new Float32Array(tap.fftSize);
      tap.getFloatTimeDomainData(rendered);
      return mute.gain.value === 0 && rendered.every((sample) => sample === 0);
    }),
  };
};
"""


def assert_mic_keep_alive_is_exact(page: Page) -> None:
    """The fixture's keep-alive exists and has rendered nothing but exact zeros."""
    report = cast(
        "dict[str, object]",
        page.evaluate("() => window.__micKeepAliveReport?.() ?? null"),
    )
    assert report is not None, "the microphone fixture installed no keep-alive"
    assert cast("int", report["count"]) >= 1, f"no keep-alive was rendered: {report}"
    assert report["exact"] is True, (
        f"a microphone keep-alive rendered something other than 0.0: {report}"
    )
