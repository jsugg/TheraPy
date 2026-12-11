"""A hands-free turn ends when its microphone stops delivering frames after speech.

The track-processor producer reports the level from the frames it reads, so a
source that stops delivering (here a page-audio microphone whose only input, a
spoken tone, has ended) leaves no frame to report silence with. The dock must
still see the level fall and endpoint the turn, as it does on the worklet, whose
analyser keeps reading the silence.
"""

from __future__ import annotations

import json
from typing import Final, cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import WAIT_MS, go_live

pytestmark = pytest.mark.dom

# The dock's quick endpoint window (`voice-dock.js` ENDPOINT_TIMINGS.quick), the
# level's staleness rule (3 x the worker's 50 ms LEVEL_INTERVAL_MS) and slack for
# animation-frame sampling: the turn ends within this of the tone's end.
_ENDPOINT_MS: Final = 700
_STALE_LEVEL_MS: Final = 150
_SLACK_MS: Final = 450
_ENDS_WITHIN_MS: Final = _ENDPOINT_MS + _STALE_LEVEL_MS + _SLACK_MS

# A page-audio microphone with nothing connected but the tone: once the tone
# ends, the destination is no longer pulled and its track delivers no frames.
_PAGE_AUDIO_MICROPHONE: Final = """(() => {
  const context = new AudioContext();
  const destination = context.createMediaStreamDestination();
  navigator.mediaDevices.getUserMedia = async () => destination.stream;
  window.__playPageTone = async (seconds) => {
    await context.resume();
    const frames = Math.ceil(context.sampleRate * seconds);
    const buffer = context.createBuffer(1, frames, context.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < frames; i += 1) {
      data[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / context.sampleRate);
    }
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(destination);
    source.start();
    await new Promise((resolve) => { source.onended = resolve; });
    window.__toneEndedAt = performance.now();
  };
})();"""

_SPEAK: Final = """async () => {
  window.__voiceEvents = [];
  if (captureGraph.ledger) {
    const worker = captureGraph.worker;
    const post = worker.postMessage.bind(worker);
    const auto = new Set();
    worker.postMessage = (event,...args) => {
      if (event.type === 'promote' && event.mode === 'hands-free') {
        auto.add(event.id);
        window.__voiceEvents.push({type:'therapy:voice-start',id:event.id,
          at:performance.now(),mode:'hands-free'});
      } else if (event.type === 'release' && auto.has(event.id)) {
        window.__voiceEvents.push({type:'therapy:voice-end',id:event.id,
          at:performance.now(),mode:'hands-free'});
      }
      return post(event,...args);
    };
  } else {
    for (const type of ["therapy:voice-start", "therapy:voice-end"]) {
      document.addEventListener(type, (event) => window.__voiceEvents.push({
        type, at: performance.now(), mode: event.detail?.mode ?? null,
      }));
    }
  }
  window.__levels = [];
  const sampleLevel = () => {
    window.__levels.push({ at: performance.now(), level: captureGraph?.level ?? null });
    if (window.__levels.length < 400) requestAnimationFrame(sampleLevel);
  };
  requestAnimationFrame(sampleLevel);
  await window.__playPageTone(0.8);
}"""


def test_a_hands_free_turn_ends_when_the_microphone_stops_delivering(
    app: AppHarness,
) -> None:
    """The dock's voice-end follows the tone's end within the endpoint window,
    the level's staleness rule and slack (1300 ms)."""
    app.page.add_init_script(_PAGE_AUDIO_MICROPHONE)
    app.reopen()
    go_live(app)
    app.page.evaluate("() => VoiceDock.setEndpoint('quick')")
    app.page.click("#hands-free")
    app.page.wait_for_function(
        """() => captureGraph.ledger ? !pushToTalk && captureSource !== null
          : captureStreamMode === 'pre-roll'""", timeout=WAIT_MS
    )
    app.page.evaluate(_SPEAK)
    try:
        app.page.wait_for_function(
            """() => (window.__voiceEvents || []).some(
                (event) => event.type === "therapy:voice-end"
            )""",
            timeout=_ENDS_WITHIN_MS + 2_000,
        )
    except Exception:  # noqa: BLE001 - the measurement below says what happened
        pass
    measured = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
              const ended = window.__toneEndedAt;
              const events = window.__voiceEvents.map((event) => ({
                ...event, sinceToneEndMs: event.at - ended,
              }));
              const end = events.find((event) => event.type === "therapy:voice-end");
              const after = window.__levels.filter((item) => item.at >= ended);
              return {
                events,
                endSinceToneEndMs: end ? end.sinceToneEndMs : null,
                levelAtToneEnd: after[0]?.level ?? null,
                levelsAfterToneEnd: after.filter((_, i) => i % 15 === 0).map(
                  (item) => [Math.round(item.at - ended), item.level],
                ),
                captureKind: window.__therapyCaptureKind,
              };
            }"""
        ),
    )
    evidence = json.dumps(measured, sort_keys=True)
    print(f"HANDS_FREE_FRAMES_STOP {evidence}", flush=True)
    events = cast("list[dict[str, object]]", measured["events"])
    assert any(
        event["type"] == "therapy:voice-start" and event["mode"] == "hands-free"
        for event in events
    ), f"the tone never opened a hands-free turn: {evidence}"
    end = measured["endSinceToneEndMs"]
    assert end is not None, f"the hands-free turn never ended: {evidence}"
    assert cast("float", end) <= _ENDS_WITHIN_MS, (
        f"the hands-free turn ended late: {evidence}"
    )
