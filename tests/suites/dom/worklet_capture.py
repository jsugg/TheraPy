from __future__ import annotations

from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    RATE,
    WAIT_MS,
    go_live,
    open_ramp_microphone,
    ramp_span,
)
from tests.suites.dom.scheduled_render_ramp import DEVICE_RAMP_PERIOD, DEVICE_RAMP_STEP

RENDER_QUANTUM = 128
RENDER_TAIL = RATE // 10


_DEFAULT_CONTEXT_RATE = """(() => {
  const Platform = AudioContext;
  window.AudioContext = class extends Platform {
    constructor(options) { super({sampleRate: DEVICE_RATE, ...options}); }
  };
})();"""

_RENDER_CONTEXTS = """const captureContexts = new WeakSet();
const Platform = AudioWorkletNode;
window.AudioWorkletNode = class extends Platform {
  constructor(context, name, options) {
    super(context, name, options);
    if (name === 'capture-render') captureContexts.add(context);
  }
};"""


def simulate_render_device_rate(app: AppHarness, rate: int) -> None:
    app.page.add_init_script(_DEFAULT_CONTEXT_RATE.replace("DEVICE_RATE", str(rate)))


def _device_rate_ramp(source: str) -> str:
    changes = (
        (
            "-(base + 1 + i) / 32768",
            f"-((base + i) % {DEVICE_RAMP_PERIOD} + 1) * {DEVICE_RAMP_STEP} / 32768",
        ),
        (
            "const buffer = context.createBuffer(1, samples, RATE);",
            "const buffer = context.createBuffer(1, samples, context.sampleRate);",
        ),
        (
            "source.start(0, offset / RATE);\n    input.startedAt = context.currentTime - offset / RATE;",
            """const first = Math.round(context.currentTime * context.sampleRate) + 512;
    source.start(first / context.sampleRate, offset / context.sampleRate);
    input.scheduledRamp = {first: first - offset, samples, base};
    input.startedAt = (first - offset) / context.sampleRate;""",
        ),
        (
            "(mic.context.currentTime - mic.startedAt) * RATE",
            "(mic.context.currentTime - mic.startedAt) * this.sampleRate",
        ),
        (
            "(mic.input.context.currentTime - mic.input.startedAt) * RATE",
            "(mic.input.context.currentTime - mic.input.startedAt) * mic.input.context.sampleRate",
        ),
    )
    for original, replacement in changes:
        assert source.count(original) == 1
        source = source.replace(original, replacement)
    return source


def open_worklet_ramp(app: AppHarness, *, device_rate: int | None = None) -> None:
    if device_rate is None:
        open_ramp_microphone(app, "worklet", in_capture_context=True)
        return
    rate_guard = "this.sampleRate !== RATE"
    assert RAMP_IN_THE_CAPTURE_CONTEXT.count(rate_guard) == 1
    capture_input = RAMP_IN_THE_CAPTURE_CONTEXT.replace(rate_guard, "!captureContexts.has(this)")
    if device_rate != RATE:
        capture_input = _device_rate_ramp(capture_input)
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    simulate_render_device_rate(app, device_rate)
    app.page.add_init_script(RAMP_MICROPHONE)
    app.page.add_init_script(f"(() => {{\n{_RENDER_CONTEXTS}\n{capture_input}\n}})();")
    app.reopen()


def connect_worklet_ramp(app: AppHarness) -> None:
    go_live(app, "worklet")
    wait_for_render_input(app)


def wait_for_render_input(app: AppHarness) -> None:
    app.page.wait_for_function(
        """() => {
          const input = window.__rampMic.input;
          return input?.context === captureGraph?.ledger?.renderContext
            && captureGraph?.source && window.__captureLedger.clones.includes(input.track);
        }""",
        timeout=WAIT_MS,
    )


def assert_render_span(
    pcm: list[int], *, start: int | None = None, stop: int | None = None,
    manual_tail: bool = False, frame_end: dict[str, object] | None = None,
) -> tuple[int, int]:
    first, last, unbroken = ramp_span(pcm)
    assert unbroken, ("missing, inserted or repeated PCM", first, last, len(pcm))
    if start is not None:
        assert start - RENDER_QUANTUM - RATE // 1_000 <= first <= start + RENDER_QUANTUM, (
            "recording start outside the render quantum at press", start, first, last,
        )
    if stop is not None:
        tail = RENDER_TAIL if manual_tail else 0
        if frame_end is not None:
            assert frame_end["proved"], frame_end
            assert frame_end["actual"] == frame_end["expected"], (
                "recording end differs from the inclusive input end", stop, first, last, frame_end,
            )
        else:
            assert stop - RENDER_QUANTUM <= last <= stop + tail + RENDER_QUANTUM, (
                "recording end outside the release and render tail", stop, first, last, tail,
            )
    return first, last
