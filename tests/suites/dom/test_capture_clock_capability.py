from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests

_CASES = {
    "capture_clock_capability.mjs": (
        "clock eligibility uses APIs with navigator {}",
        'clock eligibility uses APIs with navigator {"userAgentData":{"brands":[]}}',
        'clock eligibility uses APIs with navigator {"userAgentData":{"brands":[{"brand":"Unlisted","version":"149"}]}}',
        "a native turn settles when relay clock acquisition rejects",
        "a native turn settles when relay clock acquisition throws",
        "a native turn settles when relay clock acquisition invalid-uncertains",
    ),
    "capture_native_clock_precision.mjs": (
        "current Chrome, Chromium and Edge pass the runtime check and calibrate",
        "a browser without the runtime capture APIs stays on the worklet",
        "a Chrome 158 calibration that fails is refused",
        "native calibration refines an independent offset to an eight ms bracket",
        "native calibration refuses unwitnessed quanta and silent packets",
        "fresh native observations vary their phase instead of repeating the full packet wait",
        "native press ownership survives independent timer clamp errors",
        "native clock calibrates without UA-CH rather than accepting API presence as proof",
    ),
}


@pytest.mark.dom
@pytest.mark.parametrize("script", tuple(_CASES))
def test_clock_capability_and_rejections_resolve_native_turns(script: str) -> None:
    runner = Path(__file__).with_name(script)
    cases = _CASES[script]
    check_node_tests(runner, len(cases), required=cases, cwd=runner.parents[3])
