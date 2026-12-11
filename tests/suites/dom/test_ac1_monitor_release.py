"""The AC-1 probe times its release through a discontinuity in its own monitor.

The harness monitor is itself a WebAudio sink: a zero buffer it inserts inside
the exact anchor's 320-sample window must not leave the gesture unreleased
(`ramp-unheld-2`, 120 s timeout at `291e232`). The release then keys on where
the insert-tolerant full match completed; a monitor with neither match fails
fast under its own name.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Final, cast

import pytest
from playwright.sync_api import Page, Route
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import AC1_PROBE
from tests.utils.ac1_release import (
    EXACT_ANCHOR_BOUNDARY,
    MONITOR_DRAIN_SAMPLES,
    MONITOR_UNMATCHED,
    TOLERANT_MATCH_BOUNDARY,
    print_release_witness,
    release_drain_checks,
    release_witness,
)
from tests.utils.monitor_glitch import GlitchPlan, monitor_glitch_injector
from tests.utils.ramp_clips import SOURCE_BUFFER_SAMPLES, ramp_wav

pytestmark = pytest.mark.dom

_WAIT_MS: Final = 15_000
# Inside the exact anchor's 320-sample window, past the tolerant matcher's first sample.
_GLITCH_AT: Final = 100


def _mapping(value: object, label: str) -> dict[str, object]:
    assert isinstance(value, dict), f"{label} is not an object"
    raw = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in raw), f"{label} has non-string keys"
    return cast("dict[str, object]", raw)


def _count(value: object, label: str) -> int:
    assert isinstance(value, int), f"{label} is not an integer: {value!r}"
    assert not isinstance(value, bool), f"{label} is a boolean"
    assert value >= 0, f"{label} is negative: {value}"
    return value


def _probe_page(load_ui: Callable[..., Page]) -> Page:
    """Open a trustworthy blank origin carrying the injector, then the AC-1 probe."""
    page = load_ui()

    def serve(route: Route) -> None:
        route.fulfill(
            status=200,
            content_type="text/html",
            body="<!doctype html><title>ac1 monitor release</title>",
        )

    page.route("http://localhost/**", serve)
    page.add_init_script(
        monitor_glitch_injector("ac1-exact-monitor") + "\n" + AC1_PROBE
    )
    page.goto("http://localhost/")
    assert page.evaluate("() => window.isSecureContext") is True
    assert page.evaluate("() => window.__monitorGlitchInstalled") is True
    return page


def _release(page: Page, plan: GlitchPlan | None) -> tuple[dict[str, object], int]:
    """Run the source-release contract once and return its evidence and stimulus length."""
    page.evaluate(
        "clips => window.__ac1BeginPrepare(clips)",
        [ramp_wav(16_000, 0), ramp_wav(8_064, 20_000)],
    )
    page.wait_for_function("() => window.__ac1Probe.preparation.done", timeout=_WAIT_MS)
    preparation = _mapping(
        page.evaluate("() => window.__ac1Probe.preparation"), "preparation"
    )
    assert preparation["error"] is None, preparation
    expected_samples = _count(
        _mapping(preparation["result"], "prepared")["expectedSamples"],
        "expected samples",
    )
    page.evaluate(
        """plan => {
          window.__monitorGlitch.plan = plan;
          window.__ac1StartSourceReleaseContract();
        }""",
        plan,
    )
    timed_out = False
    try:
        page.wait_for_function(
            """() => window.__ac1Probe.scenario.pointerReleased
              || window.__ac1Probe.scenario.error !== null""",
            timeout=_WAIT_MS,
        )
    except PlaywrightTimeoutError:
        timed_out = True
    evidence = _mapping(
        page.evaluate(
            """() => ({
              scenario: window.__ac1Probe.scenario,
              monitor: window.__ac1Probe.monitor,
              pointerUps: window.__ac1Probe.sourceReleasePointerUps,
              glitchAppliedAt: window.__monitorGlitch.appliedAt,
            })"""
        ),
        "release evidence",
    )
    witness = release_witness(
        _mapping(evidence["scenario"], "scenario"),
        _mapping(evidence["monitor"], "monitor"),
        expected_samples,
    )
    print_release_witness(os.environ.get("PYTEST_CURRENT_TEST", "dom"), witness)
    assert not timed_out, (
        f"neither a release nor a named failure within {_WAIT_MS} ms: "
        + json.dumps(witness, sort_keys=True, default=str)
    )
    return evidence, expected_samples


def test_an_exact_monitor_releases_a_drain_past_its_full_match(
    load_ui: Callable[..., Page],
) -> None:
    """Control: an undisturbed monitor anchors exactly and releases from completion."""
    page = _probe_page(load_ui)
    evidence, expected_samples = _release(page, None)
    scenario = _mapping(evidence["scenario"], "scenario")
    monitor = _mapping(evidence["monitor"], "monitor")
    checks = release_drain_checks(scenario, monitor, expected_samples)

    assert scenario["error"] is None, evidence
    assert scenario["releaseBoundary"] == EXACT_ANCHOR_BOUNDARY, evidence
    assert all(checks.values()), checks
    _count(monitor["anchorAt"], "anchor")
    completed = _count(monitor["fullMatchCompletedAt"], "full-match completion")
    assert _count(scenario["monitorSamplesAtRelease"], "release") >= (
        completed + MONITOR_DRAIN_SAMPLES
    ), evidence
    assert monitor["anchorBreak"] is None, evidence
    assert evidence["glitchAppliedAt"] is None, evidence
    assert evidence["pointerUps"] == 1, evidence


def test_a_zero_buffer_in_the_anchor_window_releases_on_the_tolerant_match(
    load_ui: Callable[..., Page],
) -> None:
    """The ramp-unheld-2 shape: no exact anchor, a complete tolerant match, one release."""
    page = _probe_page(load_ui)
    plan: GlitchPlan = {
        "kind": "insert",
        "at": _GLITCH_AT,
        "samples": SOURCE_BUFFER_SAMPLES,
    }
    evidence, expected_samples = _release(page, plan)
    scenario = _mapping(evidence["scenario"], "scenario")
    monitor = _mapping(evidence["monitor"], "monitor")
    checks = release_drain_checks(scenario, monitor, expected_samples)
    applied_at = _count(evidence["glitchAppliedAt"], "glitch position")

    assert scenario["error"] is None, evidence
    assert scenario["pointerReleased"] is True, evidence
    assert scenario["releaseBoundary"] == TOLERANT_MATCH_BOUNDARY, evidence
    assert all(checks.values()), checks
    assert monitor["anchorAt"] is None, evidence
    completed = _count(monitor["fullMatchCompletedAt"], "full-match completion")
    assert _count(scenario["monitorSamplesAtRelease"], "release") >= (
        completed + MONITOR_DRAIN_SAMPLES
    ), evidence
    assert monitor["fullMatchAt"] == applied_at - _GLITCH_AT, evidence
    assert {"buffers": 1, "expectedAt": _GLITCH_AT, "monitorAt": applied_at} in cast(
        "list[object]", monitor["insertPositions"]
    ), evidence
    anchor_break = _mapping(monitor["anchorBreak"], "anchor break")
    assert anchor_break["monitorAt"] == applied_at, anchor_break
    assert anchor_break["anchorProgress"] == _GLITCH_AT, anchor_break
    assert anchor_break["got"] == 0, anchor_break
    assert evidence["pointerUps"] == 1, evidence


@pytest.mark.parametrize(
    "plan",
    [
        {"kind": "insert", "at": _GLITCH_AT, "samples": 3 * SOURCE_BUFFER_SAMPLES},
        {"kind": "drop", "at": _GLITCH_AT, "samples": SOURCE_BUFFER_SAMPLES},
    ],
    ids=["three_buffer_insert", "anchor_window_drop"],
)
def test_a_monitor_with_neither_match_fails_fast_as_monitor_unmatched(
    load_ui: Callable[..., Page], plan: GlitchPlan
) -> None:
    """No exact anchor and no tolerant match: a named failure, never a release."""
    page = _probe_page(load_ui)
    evidence, expected_samples = _release(page, plan)
    scenario = _mapping(evidence["scenario"], "scenario")
    monitor = _mapping(evidence["monitor"], "monitor")
    applied_at = _count(evidence["glitchAppliedAt"], "glitch position")
    start = _count(monitor["startSamples"], "monitor samples at start")

    assert scenario["error"] == MONITOR_UNMATCHED, evidence
    assert scenario["pointerReleased"] is False, evidence
    assert scenario["releaseBoundary"] is None, evidence
    assert evidence["pointerUps"] == 0, evidence
    assert monitor["anchorAt"] is None, evidence
    assert monitor["fullMatchAt"] is None, evidence
    assert monitor["fullMatchCompletedAt"] is None, evidence
    assert _count(monitor["unmatchedAt"], "unmatched at") >= (
        start + expected_samples + 2 * MONITOR_DRAIN_SAMPLES
    ), evidence
    anchor_break = _mapping(monitor["anchorBreak"], "anchor break")
    assert anchor_break["monitorAt"] == applied_at, anchor_break
    assert anchor_break["anchorProgress"] == _GLITCH_AT, anchor_break
