import math
from typing import Any, cast

import pytest

from tests.suites.dom.capture_input_observer import observe_capture_input
from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_MICROPHONE,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.render_relay import render_sources
from tests.suites.dom.scheduled_render_ramp import (
    assert_scheduled_render_pcm,
    input_audibility,
    observe_scheduled_render,
)
from tests.suites.dom.worklet_capture import connect_worklet_ramp


def _input_span(observed: dict[str, Any], turn: str, rate: int, previous_end: int) -> tuple[int, int, list[int]]:
    press = next(c for c in observed["commands"] if c["type"] == "arm" and c["id"] == turn)
    release = next(c for c in observed["commands"] if c["type"] == "release" and c["id"] == turn)
    epoch = press["frameMapping"]["sourceEpoch"]
    press_ms = press["pressUs"] / 1000 - observed["origin"]
    prior = [block for block in observed["blocks"]
             if block["sourceEpoch"] == epoch and block["arrivedMs"] < press_ms]
    assert prior, (turn, press)
    first = max(previous_end, prior[-1]["endFrame"] - prior[-1]["length"])
    reply = next(r for r in observed["replies"] if r["markId"] == release["frameMapping"]["markId"])
    pcm: dict[int, int] = {}
    blocks: list[tuple[int, int]] = []
    through = 0
    for block in observed["raw"]:
        if block["sourceEpoch"] != epoch:
            continue
        start = max(through, block["stamp"])
        through = start + block["length"]
        blocks.append((start, through))
        assert block["channel"] is not None, (turn, block)
        for offset, value in enumerate(block["channel"]):
            pcm[start + offset] = int(max(-1, min(1, value)) * (32768 if value < 0 else 32767))
    release_end = next(end for start, end in blocks if start <= reply["frame"] < end)
    required = release_end + math.ceil(rate / 10)
    end = next(end for _, end in blocks if end >= required)
    return first, end, [pcm[frame] for frame in range(first, end)]


def _assert_gated_input_pcm(
    app: AppHarness, pcm: list[int], first: int, end: int, schedule: dict[str, int], source_epoch: str,
) -> None:
    [source] = [row for row in cast(list[dict[str, Any]], render_sources(app, include_pcm=False))
                if row["sourceEpoch"] == source_epoch]
    positions = [frame + offset
                 for frame, length in zip(source["frames"], source["lengths"], strict=True)
                 for offset in range(length)]
    cut: dict[str, int] = {"source": source["source"], "first": positions.index(first),
           "end": positions.index(end - 1) + 1}
    witness = input_audibility(app, first, end)
    assert assert_scheduled_render_pcm(
        app, pcm, cut, schedule, audibility=witness,
    ) == (first, end)


@pytest.mark.dom
@pytest.mark.parametrize("rate", [44_100, 48_000])
@pytest.mark.parametrize(
    ("first_action", "gap_ms"), [("cancel", 0), ("cancel", 10), ("cancel", 50), ("release", 50)],
)
def test_device_rate_quick_repress_preserves_the_input_and_turn_ownership(
    app: AppHarness, rate: int, first_action: str, gap_ms: int,
) -> None:
    from tests.suites.dom.test_v62_quick_repress import (
        _QUICK_REPRESS_SCRIPT,  # pyright: ignore[reportPrivateUsage]
        _ack_turn,  # pyright: ignore[reportPrivateUsage]
    )

    observe_capture_input(app)
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    observe_scheduled_render(app, rate, direct_mic=True, tap_input=True)
    app.reopen()
    connect_worklet_ramp(app)
    app.page.evaluate("""() => {
      const state = window.__deviceRepress = {commands:[], failures:[], spans:{}};
      const worker = captureGraph.worker, post = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        if (['arm','release'].includes(message.type)) {
          const {type,id,frameMapping,pressUs,atUs} = message;
          state.commands.push({type,id,frameMapping,pressUs,atUs});
        }
        return post(message, ...rest);
      };
      worker.addEventListener('message', ({data}) => {
        if (['effect','effect-start'].includes(data.type) && data.effect?.type === 'publication') {
          const effect = data.effect;
          const first = effect.frameClock?.blocks.find(block => block.delivered)?.firstFrame;
          state.spans[effect.id] = {first,end:first + effect.end - effect.first};
        }
        if (['effect','effect-start'].includes(data.type)
          && ['draft','overlap','not-recorded'].includes(data.effect?.type)) {
          state.failures.push({type:data.effect.type,id:data.effect.id,reason:data.effect.reason});
        }
      });
    }""")
    actual_rate = app.page.evaluate("() => window.__rampMic.input.context.sampleRate")
    assert actual_rate == rate
    marks = app.page.evaluate(_QUICK_REPRESS_SCRIPT, {"firstAction": first_action, "gapMs": gap_ms})
    wait_for_phase(app, "end")
    first_id = wire_turn_order(app)[0]
    _ack_turn(app, first_id, empty=first_action == "cancel")
    app.page.wait_for_function("""() => {
      return window.__deviceRepress.failures.length > 0
        || window.__rtc.peers.flatMap(p => p.channels || []).flatMap(c => c.sent || [])
          .map(JSON.parse).filter(m => m.type === 'audio_turn' && m.phase === 'end').length >= 2;
    }""", timeout=8000)
    observed: dict[str, Any] = app.page.evaluate("""() => ({...window.__captureInputObservation,
      commands:window.__deviceRepress.commands, failures:window.__deviceRepress.failures,
      spans:window.__deviceRepress.spans,
      origin:performance.timeOrigin,
      scheduled:window.__rampMic.input.scheduledRamp})""")
    turns = wire_turns(app)
    order = wire_turn_order(app)
    failures = observed["failures"]
    assert not failures, (marks, failures)
    assert app.page.locator("[data-voice-unsent], [data-capture-overlap]").count() == 0
    assert len(order) == 2, (order, marks)
    assert len(turns) == (1 if first_action == "cancel" else 2), (turns.keys(), marks)
    if first_action == "cancel":
        assert first_id not in turns

    schedule = observed["scheduled"]
    assert schedule is not None
    previous_end = 0
    for turn in order:
        if turn not in turns:
            continue
        first, end, _ = _input_span(observed, turn, rate, previous_end)
        assert observed["spans"][turn] == {"first": first, "end": end}, (turn, first, end, observed["spans"])
        epoch = next(command["frameMapping"]["sourceEpoch"] for command in observed["commands"]
                     if command["type"] == "arm" and command["id"] == turn)
        _assert_gated_input_pcm(app, turns[turn], first, end, schedule, epoch)
        assert first >= previous_end, (turn, first, previous_end)
        previous_end = end
