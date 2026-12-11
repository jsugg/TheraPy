"""A held turn is live from its first real sound, and one with none is kept, not sent.

Real browser, real v62 app and worker, on both producers. The microphone is the
ramp source: exact zeros until a ramp plays, as a device that has not delivered
sound yet. Spec decisions, "2026-11-26 (push-to-talk enable)", AMENDED: the
recording cue waits for the turn's first non-zero sample, and only a turn with no
non-zero sample at all is kept as an unsent draft.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    MSTP_WITH_WORKLET_TWIN,
    WORKLET_ONLY,
    AppHarness,
    use_capture_kind,
)
from tests.suites.dom.ramp_microphone import (
    RAMP_MICROPHONE,
    RATE,
    assert_judged_input_had_no_gap,
    assert_whole_ramp,
    feed_continuous_input,
    go_live,
    hold,
    open_ramp_microphone,
    play,
    release,
    wait_for_phase,
    wire_turns,
    zero_runs,
)
from tests.suites.dom.render_relay import frame_turn_input
from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RAMP_PERIOD,
    DEVICE_RAMP_STEP,
    DEVICE_RATES,
    assert_scheduled_render_pcm,
    observe_scheduled_render,
    simulate_default_audio_rate,
)
from tests.suites.dom.voice_capture_observer import observe_native_capture
from tests.utils.ramp_clips import (
    STARTUP_WINDOW_SAMPLES,
    locate_with_whole_buffer_inserts,
)

pytestmark = pytest.mark.dom

_RAMP = 8_000
# 300 ms of the microphone's zeros inside the turn before any sound.
_ZEROS = 4_800

_WATCH_CUE = """() => {
  window.__cueShownAt = null;
  const cue = document.getElementById("recording-cue");
  new MutationObserver(() => {
    if (!cue.hidden && window.__cueShownAt === null) window.__cueShownAt = performance.now();
  }).observe(cue, {attributes: true});
}"""

_NO_SOUND = "[data-voice-no-sound]"

# What the capture database holds once every pending write has landed.
_STORED = """async () => {
  await captureRecoveryStore.flush();
  const db = await new Promise((resolve, reject) => {
    const request = indexedDB.open("therapy-voice-capture-v62");
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  const names = ["records", "checkpoints", "checkpoint-pcm", "publications"];
  const transaction = db.transaction(names, "readonly");
  const counts = await Promise.all(names.map((name) => new Promise((resolve) => {
    const request = transaction.objectStore(name).count();
    request.onsuccess = () => resolve([name, request.result]);
  })));
  db.close();
  return {kept: captureRecoveryStore.items().length, ...Object.fromEntries(counts)};
}"""


@pytest.fixture(params=CAPTURE_KIND_PARAMS)
def producer(request: pytest.FixtureRequest) -> str:
    return cast("str", request.param)


def _live(
    app: AppHarness, producer: str, *, continuous: bool = False, device_rate: int | None = None,
) -> None:
    open_ramp_microphone(app)
    if device_rate is not None:
        observe_scheduled_render(app, device_rate, direct_mic=device_rate != RATE)
    use_capture_kind(app, producer)
    if continuous:
        feed_continuous_input(app)
    go_live(app, producer)
    observe_native_capture(app)
    app.page.evaluate(_WATCH_CUE)


@pytest.mark.parametrize(
    ("producer", "device_rate"),
    [
        pytest.param("mstp", None, id="mstp", marks=MSTP_WITH_WORKLET_TWIN),
        *(pytest.param("worklet", rate, id="worklet" if rate == RATE else f"worklet-{rate}")
          for rate in DEVICE_RATES),
    ],
)
def test_the_cue_waits_for_the_first_sound_and_the_turn_is_sent_whole(
    app: AppHarness, producer: str, device_rate: int | None
) -> None:
    """Observation window: from the hold through the turn's `end`. Reds when the cue
    shows before the ramp starts (300 ms of zeros into the turn), when it has not
    shown within 1 s of the ramp's start, or when the sent turn lacks the ramp."""
    _live(app, producer, device_rate=device_rate)
    hold(app)
    wait_for_phase(app, "begin")
    _microphone_ran(app, _ZEROS / 16_000)
    assert app.page.evaluate("() => window.__cueShownAt") is None, (
        "the cue showed while the microphone delivered only zeros"
    )
    played_at = cast("float", app.page.evaluate("() => performance.now()"))
    play(app, _RAMP, 0)
    app.page.wait_for_function("() => window.__cueShownAt !== null", timeout=1_000)
    shown_at = cast("float", app.page.evaluate("() => window.__cueShownAt"))
    assert shown_at >= played_at, (played_at, shown_at)
    release(app)
    wait_for_phase(app, "end")
    (turn,) = wire_turns(app).values()
    if device_rate not in (None, RATE):
        _assert_scheduled_opening(app, turn, device_rate)
        return
    if producer == "mstp":
        assert_whole_ramp(turn, 0, _RAMP)
    else:
        _assert_no_opening_loss(turn, _RAMP)


@pytest.mark.parametrize(
    ("producer", "device_rate"),
    [
        pytest.param("mstp", None, id="mstp", marks=MSTP_WITH_WORKLET_TWIN),
        *(pytest.param("worklet", rate, id="worklet" if rate == RATE else f"worklet-{rate}")
          for rate in DEVICE_RATES),
    ],
)
def test_the_zeros_before_the_first_sound_are_sent(
    app: AppHarness, producer: str, device_rate: int | None
) -> None:
    """Observation window: from the hold through the turn's `end`, 300 ms of the microphone's
    zeros held before the ramp. Reds when the sent turn begins with less than those 300 ms:
    leading zeros are the turn's own audio and are not trimmed (lead ruling, round 2 item 1)."""
    _live(app, producer, device_rate=device_rate)
    hold(app)
    wait_for_phase(app, "begin")
    _microphone_ran(app, _ZEROS / 16_000)
    play(app, _RAMP, 0)
    app.page.wait_for_function("() => window.__cueShownAt !== null", timeout=1_000)
    release(app)
    wait_for_phase(app, "end")
    (turn,) = wire_turns(app).values()
    if device_rate not in (None, RATE):
        _assert_scheduled_opening(app, turn, device_rate)
        return
    assert -1 in turn, "the ramp never reached the turn"
    lead = turn.index(-1)
    print(
        f"LEADING_ZEROS_SENT {lead} nonzero_before={sum(1 for x in turn[:lead] if x)}",
        flush=True,
    )
    assert lead >= _ZEROS, (lead, zero_runs(turn))
    assert not any(turn[:lead]), (
        "the turn's leading prefix is not all zero",
        zero_runs(turn[:lead]),
    )


@pytest.mark.parametrize(
    ("producer", "device_rate"),
    [
        pytest.param("mstp", None, id="mstp", marks=MSTP_WITH_WORKLET_TWIN),
        *(pytest.param("worklet", rate, id="worklet" if rate == RATE else f"worklet-{rate}")
          for rate in DEVICE_RATES),
    ],
)
def test_the_turn_holds_everything_from_the_press_on(
    app: AppHarness, producer: str, device_rate: int | None
) -> None:
    """Observation window: from the hold through the turn's `end`, read on the microphone's
    clock. Reds when the turn's first sample comes after the press: the cut lost the opening.
    The press is the microphone's position just after the press is dispatched, as in the
    re-press tests; zeros before the ramp place the turn's start on that clock."""
    _live(app, producer, device_rate=device_rate)
    app.page.wait_for_function("() => voiceCaptureWasLive", timeout=8_000)
    pressed_at = cast(
        "float",
        app.page.evaluate("""() => {
          document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}));
          return window.__rampMic.context.currentTime;
        }"""),
    )
    wait_for_phase(app, "begin")
    _microphone_ran(app, _ZEROS / 16_000)
    play(app, _RAMP, 0)
    app.page.wait_for_function("() => window.__cueShownAt !== null", timeout=1_000)
    release(app)
    wait_for_phase(app, "end")
    (turn,) = wire_turns(app).values()
    if device_rate not in (None, RATE):
        _assert_scheduled_opening(app, turn, device_rate)
        return
    assert -1 in turn, "the ramp never reached the turn"
    started_at = cast("float", app.page.evaluate("() => window.__rampMic.startedAt"))
    after_press = round((started_at - pressed_at) * 16_000)
    lead = turn.index(-1)
    print(f"PRESS_TO_RAMP {after_press} LEADING_ZEROS_SENT {lead}", flush=True)
    assert lead >= after_press, ("the turn starts after the press", lead, after_press)


# The capture's own input, fed inside the capture context (the D3 ramp input): on the worklet
# the graph's clone of the microphone becomes a gain node in the render context, so the ramp
# reaches the worklet without Chromium's cross-context MediaStream FIFO; the processor reads the
# microphone track itself. The ramp plays from before the press.
_CAPTURE_RAMP = """([producer, devicePeriod, deviceStep]) => {
  const PERIOD = 32000;
  const feed = (context, connect) => {
    const rate = context.sampleRate;
    const buffer = context.createBuffer(1, PERIOD * 4, rate);
    const data = buffer.getChannelData(0);
    const period = rate === 16000 ? PERIOD : devicePeriod;
    const step = rate === 16000 ? 1 : deviceStep;
    for (let i = 0; i < data.length; i += 1) data[i] = -((i % period) + 1) * step / 32768;
    const ramp = context.createBufferSource();
    ramp.buffer = buffer;
    connect(ramp);
    const first = Math.round(context.currentTime * rate) + 512;
    const schedule = {first, end: first + buffer.length, base: 0, rate};
    window.__captureRamp = {context, startedAt: first / rate, schedule};
    ramp.start(first / rate);
  };
  if (producer === "mstp") {
    // Give the raw processor a running ramp before the press, including while
    // push-to-talk would ordinarily mute the capture clone.
    const clone = window.__captureLedger.clones.findLast(track => track.readyState === "live");
    clone.enabled = true;
    const mic = window.__rampMic;
    void mic.play(PERIOD, 0);
    window.__captureRamp = {context: mic.context, get startedAt() { return mic.startedAt; }};
    return;
  }
  const native = AudioContext.prototype.createMediaStreamSource;
  AudioContext.prototype.createMediaStreamSource = function (stream) {
    const track = stream?.getAudioTracks?.()[0] ?? null;
    if (this === window.__rampMic.context || !window.__captureLedger.clones.includes(track)) {
      return native.call(this, stream);
    }
    const input = this.createGain();
    feed(this, (ramp) => ramp.connect(input));
    return input;
  };
}"""


@pytest.mark.parametrize(
    ("producer", "device_rate"),
    [
        pytest.param("mstp", None, id="mstp", marks=MSTP_WITH_WORKLET_TWIN),
        *(pytest.param("worklet", rate, id="worklet" if rate == RATE else f"worklet-{rate}") for rate in DEVICE_RATES),
    ],
)
def test_every_sample_of_the_turn_from_its_cut_on_is_sent(
    app: AppHarness, producer: str, device_rate: int | None
) -> None:
    """Observation window: from the press through the turn's `end`, a ramp playing inside the
    capture context since before the press. Reds when the sent turn is not exactly the samples of
    the interval the ledger selected (a sample dropped, inserted or replaced anywhere, the
    opening included), or when that interval starts after the press. Sample identity, not a
    prefix length: an inserted zero cannot hide a deletion (R39 finding 7, lead ruling 8)."""
    if device_rate is not None:
        observe_scheduled_render(app, device_rate)
    open_ramp_microphone(app)
    use_capture_kind(app, producer)
    if producer == "worklet":
        app.page.evaluate(_CAPTURE_RAMP, [producer, DEVICE_RAMP_PERIOD, DEVICE_RAMP_STEP])
    go_live(app, producer)
    observe_native_capture(app)
    app.page.evaluate(_WATCH_CUE)
    if producer == "mstp":
        app.page.wait_for_function("() => voiceCaptureWasLive", timeout=8_000)
        app.page.evaluate(_CAPTURE_RAMP, [producer, DEVICE_RAMP_PERIOD, DEVICE_RAMP_STEP])
    app.page.wait_for_function(
        "() => window.__captureRamp?.startedAt !== undefined", timeout=8_000
    )
    app.page.wait_for_function(
        "() => window.__captureRamp.context.currentTime >= window.__captureRamp.startedAt + 0.3",
        timeout=8_000,
    )
    pressed = cast(
        "int",
        app.page.evaluate("""() => {
          document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}));
          const ramp = window.__captureRamp;
          return ramp.schedule
            ? Math.round(ramp.context.currentTime * ramp.context.sampleRate)
            : Math.round((ramp.context.currentTime - ramp.startedAt) * 16000);
        }"""),
    )
    wait_for_phase(app, "begin")
    app.page.wait_for_function("() => window.__cueShownAt !== null", timeout=2_000)
    _microphone_ran(app, 0.5)
    release(app)
    wait_for_phase(app, "end")
    (turn,) = wire_turns(app).values()
    publications = cast(
        "list[dict[str, int]]",
        app.page.evaluate("""() => window.__captureLedger.workers
            .flatMap((worker) => worker.effects).filter((effect) => effect.type === "publication")"""),
    )
    print(
        f"CUT_IDENTITY pressed={pressed} first={-turn[0]} sent={len(turn)} {publications}",
        flush=True,
    )
    (publication,) = publications
    if device_rate is not None:
        schedule = cast("dict[str, int]", app.page.evaluate("() => window.__captureRamp.schedule"))
        assert schedule["rate"] == device_rate, schedule
        first, end = assert_scheduled_render_pcm(app, turn, publication, schedule)
        assert schedule["first"] <= first < end <= schedule["end"], (first, end, schedule)
        assert first <= pressed, ("the turn starts after the press", first, pressed)
        return
    assert len(turn) == publication["end"] - publication["first"], (
        "the turn did not send every sample of its interval",
        len(turn),
        publication,
    )
    indexes = [-sample for sample in turn]
    assert all(0 < index <= 32_000 for index in indexes), (
        "a foreign sample in the turn",
        zero_runs(turn),
    )
    expected = [((indexes[0] - 1 + offset) % 32_000) + 1 for offset in range(len(turn))]
    broken = next(
        (
            at
            for at, (got, want) in enumerate(zip(indexes, expected, strict=True))
            if got != want
        ),
        None,
    )
    assert broken is None, (
        "the turn is not one unbroken run of the ramp",
        broken,
        indexes[max(0, (broken or 0) - 3) : (broken or 0) + 3],
    )
    # `pressed` counts the samples rendered before the press; the next one is the press's own.
    assert indexes[0] <= pressed + 1, (
        "the turn starts after the press",
        indexes[0],
        pressed,
    )


def _assert_scheduled_opening(app: AppHarness, turn: list[int], rate: int) -> None:
    (turn_id,) = wire_turns(app)
    cut = frame_turn_input(app, turn_id)
    assert cut is not None, "the input witness cannot prove the press and release"
    schedule = app.page.evaluate("() => window.__rampMic.input.scheduledRamp")
    assert schedule["rate"] == rate
    coordinates = {key: cast("int", cut[key]) for key in ("source", "first", "end")}
    first, end = assert_scheduled_render_pcm(app, turn, coordinates, schedule)
    assert first == cut["frameFirst"], (first, cut)
    assert first <= schedule["first"] < schedule["end"] <= end, (first, end, schedule)
    # The source remains exactly silent for the independently held 300 ms before the ramp.
    assert schedule["first"] - first >= round(_ZEROS * rate / RATE), (first, schedule)


def _assert_no_opening_loss(turn: list[int], length: int) -> None:
    """The worklet's ramp read by the ruled matcher (spec decisions 2026-10-09 to 2026-10-29):
    whole 10 ms inserts are reported, a dropped block is allowed only after the start-up window
    and is reported too. Nothing may be lost at the opening."""
    located = locate_with_whole_buffer_inserts(turn, [-(i + 1) for i in range(length)])
    print(f"FIRST_SOUND_RAMP_READ {located}", flush=True)
    # `mismatch` is the ramp index not found where expected: what follows the last one that was
    # names the skip or the insert.
    mismatch = located["mismatch"]
    last = -mismatch if isinstance(mismatch, int) and -mismatch in turn else None
    after = turn[turn.index(last) : turn.index(last) + 6] if last is not None else None
    assert mismatch is None, (located, zero_runs(turn), {"after_last_matched": after})
    opening = [
        d for d in located["drops"] if int(d.split("@")[1]) < STARTUP_WINDOW_SAMPLES
    ]
    assert not opening, ("the opening lost a block", located, zero_runs(turn))


def _microphone_ran(app: AppHarness, seconds: float) -> None:
    """Wait until the ramp microphone has delivered `seconds` of its zeros since now: a silent
    hold writes no checkpoint, so capture progress cannot be read from checkpoints."""
    start = app.page.evaluate("() => window.__rampMic.context.currentTime")
    app.page.wait_for_function(
        "(until) => window.__rampMic.context.currentTime >= until",
        arg=start + seconds,
        timeout=int(seconds * 1000) + 8_000,
    )


def _silent_hold(app: AppHarness) -> None:
    begins = len(_begins(app))
    hold(app)
    wait_for_phase(app, "begin", count=begins + 1)
    # Past the app's 500 ms brief-press allowance: a shorter silent press is a tap and says nothing.
    _microphone_ran(app, 0.8)
    release(app)


def _begins(app: AppHarness) -> list[dict[str, object]]:
    return [m for m in app.sent_on_every_peer() if m.get("phase") == "begin"]


def test_a_hold_with_no_sound_keeps_and_sends_nothing_and_says_so(
    app: AppHarness, producer: str
) -> None:
    """Observation window: from the hold through the no-sound notice. Spec decisions,
    "2026-11-26 (push-to-talk enable)", as ruled by the lead: an all-zero turn is neither
    stored nor sendable, and one notice says no sound reached the microphone. Reds when the
    turn's audio reaches the wire, when anything of it stays in the capture database or as
    a card, when the cue showed at all, when the release played the stop cue for a cue that
    never started, or when the turn is left waiting or failed."""
    app.show_debug_notices()
    _live(app, producer, continuous=True)
    app.page.evaluate("() => { window.Cues.sound = true; }")
    _silent_hold(app)
    assert_judged_input_had_no_gap(app, producer)
    app.page.locator(_NO_SOUND).wait_for(timeout=8_000)
    assert app.page.evaluate(_STORED) == {
        "kept": 0,
        "records": 0,
        "checkpoints": 0,
        "checkpoint-pcm": 0,
        "publications": 0,
    }, "a turn with no sound left something in the capture database"
    assert app.page.locator("[data-voice-unsent]").count() == 0
    assert app.page.evaluate("() => window.Turn.state") == "idle"
    assert not any(
        m.get("phase") == "chunk" and m.get("pcm") for m in app.sent_on_every_peer()
    ), "a turn with no sound put audio on the wire"
    assert app.page.evaluate("() => window.__cueShownAt") is None, (
        "the cue showed for a turn that never had sound"
    )
    assert app.page.evaluate("() => window.Cues.lastChannels") == {
        "visual": False,
        "audio": False,
        "haptic": False,
    }, "the release played the stop cue for a turn whose cue never started"


def test_silent_presses_leave_one_notice_and_do_not_fill_the_recording_limit(
    app: AppHarness, producer: str
) -> None:
    """Observation window: three silent holds in a row. Reds when more than one no-sound
    notice is on the page, when any silent turn counts toward the unresolved-recording
    limit, or when the recording-paused notice appears."""
    _live(app, producer, continuous=True)
    for press in range(1, 4):
        _silent_hold(app)
        assert_judged_input_had_no_gap(app, producer, press)
        app.page.wait_for_function(
            f"() => !nativeRows.size && document.querySelector('{_NO_SOUND}')",
            timeout=8_000,
        )
        wait_for_phase(app, "end", count=press)
        # What the server answers an `end` that carried no audio.
        app.receive(
            {
                "type": "audio_turn_ack",
                "turn_id": _begins(app)[-1]["turn_id"],
                "status": "rejected",
                "reason": "empty",
            }
        )
    assert app.page.locator(_NO_SOUND).count() == 1
    assert app.page.evaluate("() => unresolvedAudioTurnCount()") == 0
    assert app.page.locator("[data-voice-storage-full]").count() == 0


def test_sound_before_the_hold_is_decided_shows_the_cue_once_it_is(
    app: AppHarness, producer: str
) -> None:
    """Observation window: from the arm through the turn's `end`. The ramp starts after
    the arm and the hold is decided only once the ledger has reported its first sound.
    Reds when the cue shows before the hold is decided or has not shown within 1 s of it."""
    _live(app, producer)
    app.page.evaluate("""() => {
        document.dispatchEvent(new CustomEvent("therapy:voice-arm"));
        void window.__rampMic.play(16_000, 0);
    }""")
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture)?.sounded === true", timeout=8_000
    )
    assert app.page.evaluate("() => window.__cueShownAt") is None, (
        "the cue showed before the hold was decided"
    )
    hold(app)
    app.page.wait_for_function("() => window.__cueShownAt !== null", timeout=1_000)
    release(app)
    wait_for_phase(app, "end")


def test_a_hands_free_turn_on_the_live_fallback_shows_the_cue_at_its_start(
    app: AppHarness, producer: str
) -> None:
    """Observation window: from a hands-free start made while the failed graph's rebuild has
    not begun (the live RTP fallback, which has no ledger to report a first sound) through 1 s
    later. Reds when the cue has not shown by then."""
    _live(app, producer)
    app.page.evaluate("() => Companion.onMicMode('open')")
    app.page.wait_for_function("() => pushToTalk === false", timeout=8_000)
    fallback = app.page.evaluate("""() => {
        handleCaptureGraphFailure(captureGraph, "processor_error");
        document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hands-free"}}));
        return {unavailable: captureUnavailable, state: window.Turn.state};
    }""")
    assert fallback == {"unavailable": True, "state": "capturing"}, fallback
    app.page.wait_for_function("() => window.__cueShownAt !== null", timeout=1_000)


# The ramp microphone at 48 kHz.
_MICROPHONE_48K = RAMP_MICROPHONE.replace(
    "const RATE = 16000;", "const RATE = 48000;", 1
)

# Isolated samples of 1.5/32767 every 10 ms of the 48 kHz input: each is 1 as a 48 kHz 16-bit
# sample and rounds to 0 in the 16 kHz samples the app sends.
_WHISPER = {"period": 480, "at": 240, "value": 1.5 / 32767}


@pytest.mark.mstp
def test_what_is_judged_is_what_is_sent_at_16_khz(app: AppHarness) -> None:
    """Observation window: a 48 kHz hold on the processor path whose only signal rounds to zero
    when resampled to the 16 kHz the app sends. Reds when the cue shows for it, when its audio
    reaches the wire, or when the no-sound notice does not appear."""
    app.show_debug_notices()
    app.page.add_init_script(_MICROPHONE_48K)
    app.reopen()
    use_capture_kind(app, "mstp")
    feed_continuous_input(app, _WHISPER)
    go_live(app, "mstp")
    observe_native_capture(app)
    app.page.evaluate(_WATCH_CUE)
    hold(app)
    wait_for_phase(app, "begin")
    _microphone_ran(app, 0.5)
    release(app)
    assert_judged_input_had_no_gap(app, "mstp")
    try:
        app.page.locator(_NO_SOUND).wait_for(timeout=8_000)
    finally:
        sent = {
            key: (len(pcm), max(map(abs, pcm), default=0))
            for key, pcm in wire_turns(app).items()
        }
        print(f"WHISPER_WIRE {sent}", flush=True)
    assert app.page.evaluate("() => window.__cueShownAt") is None, (
        "the cue showed for samples that round to zero in what is sent"
    )
    assert not any(
        m.get("phase") == "chunk" and m.get("pcm") for m in app.sent_on_every_peer()
    ), "a turn that sends only zeros put audio on the wire"


@WORKLET_ONLY
def test_worklet_what_is_judged_is_what_is_sent_at_16_khz(app: AppHarness) -> None:
    app.show_debug_notices()
    simulate_default_audio_rate(app, RATE)
    app.page.add_init_script(RAMP_MICROPHONE)
    feed_continuous_input(app, {"period": 160, "at": 80, "value": 0.5 / 32767})
    go_live(app, "worklet")
    assert app.page.evaluate("() => captureGraph.ledger.renderContext.sampleRate") == 16_000
    app.page.evaluate(_WATCH_CUE)
    hold(app)
    wait_for_phase(app, "begin")
    _microphone_ran(app, 0.5)
    release(app)
    assert_judged_input_had_no_gap(app, "worklet")
    app.page.locator(_NO_SOUND).wait_for(timeout=8_000)
    assert app.page.evaluate("() => window.__cueShownAt") is None
    assert not wire_turns(app)
