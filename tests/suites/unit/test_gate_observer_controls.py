import ast
import inspect
import json
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from tests.suites.dom import test_capture_v62_hide_timer_edges as timer
from tests.suites.dom import test_gate_observer_fidelity as fidelity
from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.e2e import (
    test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation as carrier,
)

ROOT = Path(__file__).resolve().parents[3]
REPLAY = Path(__file__).with_name("gate_observer_controls.mjs")


def replay(**request: Any) -> Any:
    result = subprocess.run(["node", str(REPLAY)], cwd=ROOT, input=json.dumps(request),
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def wait_predicates() -> list[Any]:
    source = ast.parse(inspect.getsource(carrier.speak))
    return [ast.literal_eval(node.args[0]) for node in ast.walk(source)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "wait_for_function"]


@pytest.mark.parametrize("action", ["release", "cancel", "refused", "draft", "discarded",
                                    "not-recorded", "hands-free", "early-release", "early-pointer-up", "foreign-release",
                                    "policy-refusal", "wrong-pointer"])
def test_carrier_requires_the_held_gestures_own_release_after_pointer_up(action: str) -> None:
    start, release = wait_predicates()
    report = replay(kind="gesture", action=action, instrument=carrier.INSTRUMENT,
                    startPredicate=start, releasePredicate=release)
    assert report["started"] is (action != "hands-free"), report
    assert report["released"] is (action == "release"), report
    assert report["transparent"] is True, report


@pytest.mark.parametrize(("scenario", "preparation", "handler_delay", "wrong_origin"), [
    ("negative", 20, 0, False),
    ("nan", 0, 6, False), ("symbol", 0, 6, False),
    ("delayed-valid", 12, 0, False),
    ("delayed-valid", 12, 0, True), ("delayed-valid", 60, 0, False),
    ("overdue", 0, 0, False),
])
def test_timer_assertions_use_the_event_or_handler_origin(
    monkeypatch: pytest.MonkeyPatch, scenario: str, preparation: int, handler_delay: int, wrong_origin: bool,
) -> None:
    graph = (ROOT / "src/therapy/server/static/capture-v62/capture-graph.js").read_text()
    functions = graph[graph.index("const PARKED_TAIL_MS"):graph.index("const RENDER_RATE")]
    report = replay(kind="timer", scenario=timer._SCENARIO, scenarioName=scenario,  # pyright: ignore[reportPrivateUsage]
                    preparation=preparation, handlerDelay=handler_delay,
                    wrongOrigin=wrong_origin, clockFunctions=functions)
    report.setdefault("late", 0)  # The replayed timer fires when it is due.
    if handler_delay:
        assert report["observedAt"] - report["dispatchBegin"] == handler_delay, report
        assert report["timerAt"] > report["observedAt"], report
        assert report["fromDispatch"] == 253, report
    if wrong_origin:
        assert report["occurrenceToDue"] == 259, report
    def fake_edge(*args: Any, **kwargs: Any) -> Any:
        return report
    monkeypatch.setattr(timer, "_edge", fake_edge)
    def check() -> None:
        timer.test_hide_timer_validates_the_event_clock(cast(AppHarness, None), "mstp", False, scenario)
    if wrong_origin:
        with pytest.raises(AssertionError):
            check()
    else:
        check()
    if handler_delay:
        assert report["begin"] == report["observedAt"], report


def test_preparation_regression_has_both_producer_nodes() -> None:
    test = cast(Any, fidelity.test_hide_clock_observer_excludes_event_preparation)
    assert "producer" in inspect.signature(test).parameters
    [parameterization] = [mark for mark in test.pytestmark if mark.name == "parametrize"]
    assert parameterization.args == ("producer", CAPTURE_KIND_PARAMS)
