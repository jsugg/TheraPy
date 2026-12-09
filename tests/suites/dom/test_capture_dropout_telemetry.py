"""A suspected fallback dropout is sent with the recording and counted separately."""

import itertools

import pytest

from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    go_live,
    hold,
    release,
    wait_for_phase,
    wire_turns,
)

pytestmark = [pytest.mark.dom, pytest.mark.realtime_audio]

_RENDER_INPUT = """(() => {
  const Context = AudioContext;
  window.AudioContext = class extends Context {
    constructor(options) { super({sampleRate: DEVICE_RATE, ...options}); }
  };
})();"""

_PLAY = """async ({rate, plantDropouts}) => {
  const active = captureGraph.ledger.renderContext;
  const {context, node: input} = window.__rampMic.inputs.find(entry => entry.context === active);
  if (context.sampleRate !== rate) throw Error('fixture must use the device rate');
  const buffer = context.createBuffer(1, rate / 2, rate);
  const samples = buffer.getChannelData(0);
  samples.fill(-0.25);
  // The long pause is a control. Both short pauses span render quantum boundaries.
  const pauses = plantDropouts ? [[100, 110], [220, 230], [340, 400]] : [[340, 400]];
  for (const [start, end] of pauses) {
    samples.fill(0, Math.round(rate * start / 1000), Math.round(rate * end / 1000));
  }
  const player = context.createBufferSource();
  player.buffer = buffer;
  player.connect(input);
  await new Promise(resolve => {
    player.onended = resolve;
    player.start();
  });
}"""


@pytest.mark.parametrize("rate", [44_100, 48_000])
@pytest.mark.parametrize(
    "plant_dropouts", [True, False], ids=["two-dropouts", "long-pause"]
)
def test_a_fallback_turn_is_sent_and_reports_its_likely_dropouts(
    app: AppHarness, rate: int, plant_dropouts: bool
) -> None:
    exact_rate_guard = "this.sampleRate !== RATE || "
    assert RAMP_IN_THE_CAPTURE_CONTEXT.count(exact_rate_guard) == 1
    app.page.add_init_script(
        ";\n".join(
            (
                PIN_WORKLET_CAPTURE,
                _RENDER_INPUT.replace("DEVICE_RATE", str(rate)),
                RAMP_MICROPHONE,
                RAMP_IN_THE_CAPTURE_CONTEXT.replace(exact_rate_guard, ""),
            )
        )
    )
    app.reopen()
    go_live(app, "worklet")
    app.page.wait_for_function(
        """() => window.__rampMic?.inputs?.some(
            entry => entry.context === captureGraph?.ledger?.renderContext)""",
        timeout=8000,
    )
    hold(app)
    wait_for_phase(app, "begin")
    app.page.evaluate(_PLAY, {"rate": rate, "plantDropouts": plant_dropouts})
    release(app)
    wait_for_phase(app, "end")
    [(turn_id, pcm)] = wire_turns(app).items()
    assert app.page.evaluate(
        """id => !captureRecoveryStore.items().some(({record}) =>
            record.id === id && record.effect.type === 'draft')""",
        turn_id,
    )

    # Trim opening and tail silence, then verify the sent PCM still contains every planted pause.
    first = next(i for i, sample in enumerate(pcm) if sample < -3000)
    last = max(i for i, sample in enumerate(pcm) if sample < -3000)
    zero_runs = [
        sum(1 for _ in run)
        for zero, run in itertools.groupby(
            pcm[first : last + 1], key=lambda value: value == 0
        )
        if zero
    ]
    short = [length for length in zero_runs if 100 <= length <= 160]
    assert len(short) == (2 if plant_dropouts else 0), zero_runs
    assert len([length for length in zero_runs if 850 <= length <= 960]) == 1, zero_runs

    app.page.wait_for_function(
        "() => performance.getEntriesByName('capture.continuity').length > 0"
    )
    app.page.evaluate("() => window.telemetry.flush()")
    dropout_events = [
        event
        for event in app.telemetry_events
        if event["name"] == "audio_capture_dropout"
    ]
    assert dropout_events == (
        [{"name": "audio_capture_dropout", "outcome": "success", "dropout_count": 2}]
        if plant_dropouts
        else []
    )
