"""Endpoint oracle: raw recorder input, with a separate coarse fixture guard."""
import json
import os
from pathlib import Path
from typing import Any

from tests.suites.dom.capture_input_observer import (
    observe_capture_input,
    raw_render_span,
)
from tests.suites.dom.harness import AppHarness

_COUNTER = Path(__file__).with_name("capture_endpoint_counter.js").read_text()
_POWER = {
    "never-done": {"A": [512, 768, 1920, 640], "B": [256, 512, 1920, 384]},
    "fresh-worker": {"A": [384, 640, 1920, 512], "B": [384, 640, 1920, 384]},
    "later-ready": {"A": [384, 640, 2048, 512], "B": [256, 512, 2048, 512]},
}


_PROCESSOR_REPLY_LIMIT = {
    "knownUndetectedPositiveShiftsFrames": [128, 384],
    "detectionThresholdFrames": None,
    "reason": "The raw reference trusts the processor reply; the coarse width moves with that reply.",
    "independentCase": "capture_frame_clock_receipts.mjs: next process entry without worker progress",
    "declaredInputGate": "Checks the declared span geometry, not the processor's reply emission.",
}


def observe_endpoint_input(app: AppHarness) -> None:
    observe_capture_input(app)
    app.page.add_init_script(_COUNTER)


def assert_endpoint_input(app: AppHarness, hold_id: str, pcm: list[int], *, case: str, hold: str) -> None:
    observation: dict[str, Any] = app.page.evaluate("() => ({...__captureInputObservation,origin:performance.timeOrigin})")
    counter: dict[str, Any] = app.page.evaluate("() => ({edges:__endpointCounter.edges,nodes:__endpointCounter.nodes.map(({port,...node})=>node)})")
    own = raw_render_span(observation, hold_id)
    folder = Path(".e2e-tmp/suite4/r74-endpoint-input")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{case}-{hold_id}.json").write_text(json.dumps({
        "case": case, "hold": hold, "execution": os.environ.get("PYTEST_CURRENT_TEST"), "observation": observation, "counter": counter, "pcm": pcm, "own": own, "processorReplyLimit": _PROCESSOR_REPLY_LIMIT,
    }))
    ids = list(dict.fromkeys(k["id"] for k in observation["commands"] if k["type"] == "arm"))
    if hold_id != ids[0]:
        prior = raw_render_span(observation, ids[ids.index(hold_id) - 1])
        assert own["first"] >= prior["end"], ("input presses inside predecessor tail", case, hold)
    assert pcm == own["pcm"], ("endpoint PCM differs from raw input before the batcher", case, hold)
    press = next(k for k in observation["commands"] if k["id"] == hold_id and k["type"] == "arm")
    release = next(k for k in observation["commands"] if k["id"] == hold_id and k["type"] == "release")
    epoch = own["sourceEpoch"]
    high_press = next(r["frame"] for r in observation["replies"] if r["markId"] == press["frameMapping"]["markId"])
    release_ms = release["atUs"] / 1000 - observation["origin"]
    low_release_block = [b for b in observation["blocks"] if b["sourceEpoch"] == epoch and b["arrivedMs"] < release_ms][-1]
    high_release = next(r["frame"] for r in observation["replies"] if r["markId"] == release["frameMapping"]["markId"])
    widths = [high_press - own["first"], high_release - low_release_block["endFrame"] + low_release_block["length"]]
    edges = [e for e in counter["edges"] if e["id"] == hold_id]
    opening = next(e for e in edges if e["type"] in ["therapy:voice-arm", "therapy:voice-start"])
    ending = next(e for e in edges if e["type"] == "therapy:voice-end")
    node = next(n for n in counter["nodes"] if n["id"] == opening["counter"])
    assert node["copies"], node
    assert node["controls"], node
    first_input = next((i for i, c in enumerate(node["copies"]) if c["inputLength"] > 0), len(node["copies"]))
    assert first_input < len(node["copies"]), ("counter never received input", node)
    assert all(c["equal"] and c["inputLength"] == (0 if i < first_input else c["length"])
               for i, c in enumerate(node["copies"])), ("counter changed a block", node)
    assert all(c["zeroEqual"] and c["unityEqual"] and all(n == c["length"] for n in c["lengths"])
               for c in node["controls"]), "identical reference gates differ"
    q = max(c["length"] for c in node["copies"])
    at = next(i for i, value in enumerate(pcm) if value < 0)
    first = -pcm[at] - at + node["rampOffset"]
    last = first + len(pcm) - 1
    first_bound = [opening["lo"]["cursor"] - widths[0] - q + 1, opening["hi"]["cursor"] + q + 1]
    last_bound = [ending["lo"]["cursor"], ending["hi"]["cursor"] + widths[1] + 1600 + 2 * q]
    measured = _POWER[case][hold]
    evidence = {"case": case, "hold": hold, "id": hold_id, "first": first, "last": last,
                "coarseFirst": first_bound, "coarseLast": last_bound,
                "gestureWidths": [opening["hi"]["cursor"] - opening["lo"]["cursor"],
                                  ending["hi"]["cursor"] - ending["lo"]["cursor"]],
                "historicalTenRunsSmallestShiftRejectedEveryRun": {
                    "firstEarly": measured[0], "firstLate": measured[1],
                    "lastEarly": measured[2], "lastLate": measured[3]},
                "measurementIsNotAPromise": True, "processorReplyLimit": _PROCESSOR_REPLY_LIMIT}
    print("ENDPOINT_RAW_AND_COARSE", json.dumps(evidence), flush=True)
    assert first_bound[0] <= first <= first_bound[1], evidence
    assert last_bound[0] <= last <= last_bound[1], evidence
