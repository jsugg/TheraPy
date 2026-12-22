"""Diagnostic AC-1 source-to-capture boundary experiment."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
from os import getenv
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

import pytest

from tests.suites.dom.capture_boundary_observer import DOM_CAPTURE_BOUNDARY_PROBE
from tests.suites.dom.harness import AppHarness
from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import (
    AC1_PROBE,
    ac1_fixture,
)
from tests.utils.ac1_release import release_drain_checks
from tests.utils.capture_boundary_probe import (
    CAPTURE_BOUNDARY_PROBE as CAPTURE_BOUNDARY_PROBE,
)
from tests.utils.ramp_clips import (
    SOURCE_BUFFER_SAMPLES,
    locate_with_whole_buffer_inserts,
    ramp_wav,
    startup_oracle,
)

type Arm = Literal[
    "cold",
    "pre_attached",
    "cold_ramp",
    "cold_click_ramp",
    "pre_attached_ramp",
    "pre_attached_aged_ramp",
]

pytestmark = pytest.mark.dom

_ARTIFACT_ROOT = Path(__file__).parents[3] / ".e2e-tmp"
_WAIT_MS = 15_000
_GAP_SAMPLES = 1_600
_RENDER_QUANTUM = 128
# Never-zero index ramps: a lost prefix sample cannot hide inside a zero lead.
_RAMP_A_SAMPLES = 16_000
_RAMP_B_SAMPLES = 8_064


def _dict(value: object, label: str) -> dict[str, object]:
    assert isinstance(value, dict), f"{label} is not an object: {type(value).__name__}"
    raw = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in raw), f"{label} has a non-string key"
    return cast("dict[str, object]", raw)


def _list(value: object, label: str) -> list[object]:
    assert isinstance(value, list), f"{label} is not a list: {type(value).__name__}"
    return cast("list[object]", value)


def _str(value: object, label: str) -> str:
    assert isinstance(value, str), f"{label} is not a string: {type(value).__name__}"
    return value


def _int(value: object, label: str) -> int:
    assert isinstance(value, int), f"{label} is not an integer: {value!r}"
    assert not isinstance(value, bool), f"{label} is a boolean: {value!r}"
    return value


def _samples(pcm: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(pcm) // 2}h", pcm))


def _pcm(encoded: object, label: str) -> bytes:
    return base64.b64decode(_str(encoded, label), validate=True)


def _pcm_location(haystack: bytes, needle: bytes) -> int:
    """Return the first sample-aligned PCM location, or -1."""
    if not needle:
        return 0
    byte_offset = haystack.find(needle)
    while byte_offset >= 0 and byte_offset % 2:
        byte_offset = haystack.find(needle, byte_offset + 1)
    return byte_offset // 2 if byte_offset >= 0 else -1


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _start_connection(page_script: str, app: AppHarness) -> None:
    app.page.evaluate(page_script)


def _clips(arm: Arm) -> list[str]:
    if arm.endswith("_ramp"):
        return [ramp_wav(_RAMP_A_SAMPLES, 0), ramp_wav(_RAMP_B_SAMPLES, 20_000)]
    return [ac1_fixture("como-estas.wav"), ac1_fixture("dia-largo.wav")]


def _prepare_exact_source(app: AppHarness, arm: Arm) -> None:
    app.page.evaluate("clips => window.__ac1BeginPrepare(clips)", _clips(arm))
    app.page.wait_for_function(
        "() => window.__ac1Probe.preparation.done",
        timeout=_WAIT_MS,
    )
    preparation = _dict(
        app.page.evaluate("() => window.__ac1Probe.preparation"),
        "source preparation",
    )
    assert preparation.get("error") is None, preparation
    # The AppHarness owns the transport hold for this diagnostic.
    app.page.evaluate("() => window.__ac1ReleaseOffers()")


def _arm(app: AppHarness, arm: Arm) -> None:
    if arm.startswith("pre_attached"):
        _start_connection(
            """() => {
              window.__ac1TrackBoundaryConnection(
                startConversation({ newSession: true }),
              );
              // Opening a chat leaves the microphone alone until voice is asked for.
              void startVoiceInput();
            }""",
            app,
        )
        # Chromium's default producer reads the track itself: attached is ready.
        app.page.wait_for_function(
            """() => captureSource !== null
              && window.__therapyCaptureKind === "mstp" """,
            timeout=_WAIT_MS,
        )
        if arm == "pre_attached_aged_ramp":
            # Producer age control: one more second of source audio flows into
            # the attached producer before the press (observed, not a sleep).
            attached_at = app.page.evaluate("() => window.__ac1Probe.monitor.samples")
            app.page.wait_for_function(
                "(since) => window.__ac1Probe.monitor.samples >= since + 16000",
                arg=attached_at,
                timeout=_WAIT_MS,
            )
        app.page.evaluate(
            """(arm) => {
              window.__ac1CaptureBoundaryOpen(arm);
              window.__ac1CaptureBoundaryPointerDown();
              window.__ac1StartSourceReleaseContract();
            }""",
            arm,
        )
        return

    if arm == "cold_click_ramp":
        # The binding carrier enters through the shipped conversation-new
        # control, not a direct startConversation call.
        app.page.evaluate(
            """() => {
              window.__ac1CaptureBoundaryOpen("cold_click_ramp");
              const control = document.getElementById("session-new");
              if (!control) throw new Error("the shipped conversation-new control is missing");
              control.click();
              window.__ac1TrackBoundaryConnection(
                connectionAttempt?.promise
                  ?? Promise.reject(new Error("no connection attempt after session-new")),
              );
              window.__ac1CaptureBoundaryPointerDown();
              window.__ac1StartSourceReleaseContract();
            }"""
        )
        return
    app.page.evaluate(
        """(arm) => {
          window.__ac1CaptureBoundaryOpen(arm);
          window.__ac1TrackBoundaryConnection(
            startConversation({ newSession: true }),
          );
          window.__ac1CaptureBoundaryPointerDown();
          window.__ac1StartSourceReleaseContract();
        }""",
        arm,
    )


def _select_run(
    boundary: dict[str, object],
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    release = _int(boundary.get("pointerReleaseOrdinal"), "pointer release ordinal")
    candidates: list[dict[str, object]] = []
    for index, raw_run in enumerate(_list(boundary.get("runs"), "boundary runs")):
        run = _dict(raw_run, f"boundary run {index}")
        start = _int(run.get("startOrdinal"), f"boundary run {index} start")
        stop = run.get("stopOrdinal")
        source_ids = _list(run.get("sourceIds"), f"boundary run {index} sources")
        if (
            run.get("done") is True
            and isinstance(stop, int)
            and not isinstance(stop, bool)
            and start <= release <= stop
            and source_ids
        ):
            candidates.append(run)
    return (candidates[0] if len(candidates) == 1 else None), candidates


def _pending_analysis() -> dict[str, object]:
    """Represent unmeasured values without manufacturing empty PCM."""
    return {
        "analysis_outcome": "pending",
        "candidate_run_ids": None,
        "selected_run_id": None,
        "expected_samples": None,
        "expected_sha256": None,
        "source_a_samples": None,
        "source_a_sha256": None,
        "source_b_samples": None,
        "source_b_sha256": None,
        "selected_samples": None,
        "selected_sha256": None,
        "full_location": None,
        "exact_with_inserts": None,
        "a_location": None,
        "b_location": None,
    }


def _analyze_evidence(
    boundary: dict[str, object], exact: dict[str, object]
) -> dict[str, object]:
    """Compare available browser PCM, leaving incomplete measurements unknown."""
    analysis = _pending_analysis()
    analysis["analysis_outcome"] = "unavailable"
    if "unavailable" in boundary or "unavailable" in exact:
        analysis["unavailable_reason"] = "snapshot_unavailable"
        return analysis
    try:
        expected = _pcm(exact.get("expected"), "browser expected PCM")
        source_a = _pcm(exact.get("a"), "browser source A PCM")
        source_b = _pcm(exact.get("b"), "browser source B PCM")
        for pcm in (expected, source_a, source_b):
            assert pcm, "browser source PCM is empty"
            assert len(pcm) % 2 == 0, "browser source PCM is not sample-aligned"
        analysis.update(
            expected_samples=len(expected) // 2,
            expected_sha256=_sha256(expected),
            source_a_samples=len(source_a) // 2,
            source_a_sha256=_sha256(source_a),
            source_b_samples=len(source_b) // 2,
            source_b_sha256=_sha256(source_b),
        )
        if boundary.get("pointerReleaseOrdinal") is None:
            analysis["unavailable_reason"] = "release_not_observed"
            return analysis
        selected, candidates = _select_run(boundary)
        analysis["candidate_run_ids"] = [run.get("id") for run in candidates]
        if selected is None:
            analysis["unavailable_reason"] = "selected_run_not_unique"
            return analysis
        selected_pcm = _pcm(selected.get("pcm"), "selected run PCM")
        assert len(selected_pcm) % 2 == 0, "selected PCM is not sample-aligned"
    except (AssertionError, ValueError) as exc:
        analysis["unavailable_reason"] = "invalid_observation"
        analysis["analysis_error"] = {
            "error_type": type(exc).__name__,
            "message": str(exc)[:512],
        }
        return analysis
    analysis.update(
        analysis_outcome="evaluated",
        selected_run_id=selected.get("id"),
        selected_samples=len(selected_pcm) // 2,
        selected_sha256=_sha256(selected_pcm),
        full_location=_pcm_location(selected_pcm, expected),
        exact_with_inserts=locate_with_whole_buffer_inserts(
            _samples(selected_pcm), _samples(expected)
        ),
        a_location=_pcm_location(selected_pcm, source_a),
        b_location=_pcm_location(selected_pcm, source_b),
    )
    return analysis


def persist_capture_boundary_evidence(
    arm: Arm,
    boundary: dict[str, object],
    exact: dict[str, object],
    source: dict[str, object],
    app_state: dict[str, object] | None = None,
) -> tuple[Path, dict[str, object]]:
    """Preserve raw state before optional analysis, including incomplete runs.

    Args:
        arm: Registered ordering/entry/clip arm.
        boundary: Raw worklet/graph observation or explicit unavailability.
        exact: Browser-produced source PCM or explicit unavailability.
        source: Raw source/connection state and any original waiter failure.
        app_state: Independent app snapshot; optional for pure helper callers.

    Returns:
        The immutable primary path and analysis, including its on-disk SHA-256.

    Raises:
        OSError: If artifact creation or atomic replacement fails.
        TypeError: If supplied raw state cannot be serialized as JSON.
        Exception: If optional analysis unexpectedly fails after raw persistence.
    """
    payload: dict[str, object] = {
        "schema": 1,
        "arm": arm,
        "boundary": boundary,
        "exact_audio": exact,
        "source": source,
        "app_state": app_state,
        "analysis": _pending_analysis(),
    }
    _ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    path = _ARTIFACT_ROOT / f"ac1-capture-boundary-{arm}-{uuid4().hex}.json"
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    with path.open("xb") as output:
        output.write(encoded)
    analysis = _analyze_evidence(boundary, exact)
    payload["analysis"] = analysis
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    pending = path.with_suffix(".pending")
    try:
        with pending.open("xb") as output:
            output.write(encoded)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    analysis["artifact_sha256"] = _sha256(encoded)
    return path, analysis


def _failure_record(failure: BaseException) -> dict[str, object]:
    return {"error_type": type(failure).__name__, "message": str(failure)[:512]}


def _browser_component(
    app: AppHarness, expression: str, label: str
) -> dict[str, object]:
    """Retain a component's failure without blinding the other readers."""
    try:
        return _dict(app.page.evaluate(expression), label)
    except Exception as exc:
        return {"unavailable": _failure_record(exc)}


def _missing_prefix(analysis: dict[str, object]) -> int | None:
    """Prefix samples absent before B when the full source is not contained."""
    full = analysis["full_location"]
    b_location = analysis["b_location"]
    a_samples = analysis["source_a_samples"]
    if not isinstance(full, int) or not isinstance(b_location, int):
        return None
    if full >= 0:
        return 0
    if b_location < 0 or not isinstance(a_samples, int):
        return None
    return a_samples + _GAP_SAMPLES - b_location


def _event_ms(boundary: dict[str, object], kind: str, **match: object) -> float:
    """`performanceNow` of the one boundary event of `kind` matching `match`."""
    found = [
        event
        for raw in _list(boundary.get("events"), "boundary events")
        if (event := _dict(raw, "boundary event")).get("kind") == kind
        and all(event.get(key) == value for key, value in match.items())
    ]
    assert len(found) == 1, f"expected one {kind} {match}: {found}"
    moment = found[0].get("performanceNow")
    assert isinstance(moment, (int, float)), found[0]
    return float(moment)


def _speech_onset_oracle(
    artifact: Path,
    boundary: dict[str, object],
    selected: dict[str, object],
    capture_kind: object,
) -> dict[str, object]:
    """A speech arm on the track processor (lead RCA: upstream onset).

    Push-to-talk opens the microphone at the press, so the capture may begin into
    the stimulus: by up to one source buffer, one render quantum of the relay and,
    from cold, the press-to-attach latency. It passes when the run holds
    `expected[k:]` exactly, with nothing dropped or inserted, `expected[:k]` is all
    silence, and `k` is within that bound.
    """
    exact = _dict(
        json.loads(artifact.read_text(encoding="utf-8"))["exact_audio"], "exact audio"
    )
    expected = _samples(_pcm(exact.get("expected"), "browser expected PCM"))
    run_pcm = _pcm(selected.get("pcm"), "selected run PCM")
    run = _samples(run_pcm)
    first_sound = next(index for index, sample in enumerate(expected) if sample)
    tail = struct.pack(f"<{len(expected) - first_sound}h", *expected[first_sound:])
    position = _pcm_location(run_pcm, tail)
    lead = 0
    while lead < position and run[position - lead - 1] == 0:
        lead += 1
    k = max(0, first_sound - lead) if position >= 0 else None
    source_id = _list(selected.get("sourceIds"), "selected sources")[0]
    source_created_ms = _event_ms(boundary, "source-created", sourceId=source_id)
    pointerdown_ms = _event_ms(boundary, "mic-pointerdown-dispatched")
    attach_ms = max(0.0, source_created_ms - pointerdown_ms)
    bound = SOURCE_BUFFER_SAMPLES + _RENDER_QUANTUM + math.ceil(attach_ms * 16)
    checks = {
        "producer_is_mstp": capture_kind == "mstp",
        "exact_after_k": k is not None,
        "lost_lead_is_silence": k is not None and not any(expected[:k]),
        "k_within_bound": k is not None and k <= bound,
    }
    return {
        "k": k,
        "bound": bound,
        "source_created_ms": source_created_ms,
        "pointerdown_dispatched_ms": pointerdown_ms,
        "capture_kind": capture_kind,
        "first_sound": first_sound,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _collect_evidence(
    app: AppHarness, arm: Arm, failure: BaseException | None
) -> tuple[Path, dict[str, object], dict[str, object], dict[str, object]]:
    """Persist independent raw observations before analysis or cleanup."""
    boundary = _browser_component(
        app, "() => window.__ac1CaptureBoundarySnapshot()", "capture-boundary snapshot"
    )
    exact = _browser_component(
        app, "() => window.__ac1ExactAudio()", "browser exact audio"
    )
    source = _browser_component(
        app,
        "() => window.__ac1CaptureBoundarySourceSnapshot()",
        "source snapshot",
    )
    app_state = _browser_component(
        app,
        """() => ({
          status: status.textContent,
          captureActive, captureRequested, captureArmRequested, captureUnavailable,
          captureStreamMode,
          captureContextState: captureContext?.state ?? null,
          captureNodePresent: captureNode !== null,
          captureSourcePresent: captureSource !== null,
          capturedSamples: capturedChunks.reduce((sum, chunk) => sum + chunk.length, 0),
          peerState: pc?.connectionState ?? null,
          channelState: channel?.readyState ?? null,
        })""",
        "application state",
    )
    if failure is not None:
        source["wait_failure"] = _failure_record(failure)
    artifact, analysis = persist_capture_boundary_evidence(
        arm, boundary, exact, source, app_state
    )
    compact = {
        "arm": arm,
        "artifact": str(artifact.resolve().relative_to(Path(__file__).parents[3])),
        "artifact_sha256": analysis["artifact_sha256"],
        "analysis_outcome": analysis["analysis_outcome"],
        "selected_run_id": analysis["selected_run_id"],
        "candidate_run_ids": analysis["candidate_run_ids"],
        "expected_samples": analysis["expected_samples"],
        "selected_samples": analysis["selected_samples"],
        "full_location": analysis["full_location"],
        "a_location": analysis["a_location"],
        "b_location": analysis["b_location"],
        "missing_prefix_samples": _missing_prefix(analysis),
        "overflow": boundary.get("overflow"),
        "wait_failure": source.get("wait_failure"),
    }
    print(f"AC1_CAPTURE_BOUNDARY {json.dumps(compact, sort_keys=True)}", flush=True)
    return artifact, boundary, source, analysis


def _persist_cleanup_evidence(
    app: AppHarness, primary: Path, failure: BaseException | None
) -> None:
    """Retain cleanup errors separately without changing primary evidence."""
    boundary = _browser_component(
        app,
        """() => {
          const snapshot = window.__ac1CaptureBoundarySnapshot();
          return {
            errors: snapshot.errors,
            overflow: snapshot.overflow,
            observedEvents: snapshot.events.length,
            observedAt: performance.now(),
          };
        }""",
        "post-cleanup errors",
    )
    primary_sha256 = _sha256(primary.read_bytes())
    payload = {
        "schema": 1,
        "phase": "post-cleanup",
        "primary_artifact": primary.name,
        "primary_sha256": primary_sha256,
        "cleanup_failure": _failure_record(failure) if failure is not None else None,
        "boundary": boundary,
    }
    directory = primary.parent / "post-cleanup"
    directory.mkdir(parents=True, exist_ok=True)
    companion = directory / primary.name
    pending = companion.with_suffix(".pending")
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    try:
        with pending.open("xb") as output:
            output.write(encoded)
        pending.replace(companion)
    finally:
        pending.unlink(missing_ok=True)
    print(
        "AC1_CAPTURE_BOUNDARY_CLEANUP "
        + json.dumps(
            {
                "artifact": str(
                    companion.resolve().relative_to(Path(__file__).parents[3])
                ),
                "artifact_sha256": _sha256(encoded),
                "primary_sha256": primary_sha256,
                "cleanup_failure": payload["cleanup_failure"],
                "unavailable": boundary.get("unavailable"),
            },
            sort_keys=True,
        ),
        flush=True,
    )


@pytest.mark.parametrize(
    "arm",
    [
        "cold",
        "pre_attached",
        "cold_ramp",
        "cold_click_ramp",
        "pre_attached_ramp",
        "pre_attached_aged_ramp",
    ],
)
def test_exact_capture_source_boundary(app: AppHarness, arm: Arm) -> None:
    """Retain exact browser PCM across cold and pre-attached capture ordering."""
    failure: BaseException | None = None
    evidence: (
        tuple[Path, dict[str, object], dict[str, object], dict[str, object]] | None
    ) = None
    try:
        app.page.add_init_script(AC1_PROBE + "\n" + DOM_CAPTURE_BOUNDARY_PROBE)
        app.reopen()
        app.hang("/api/offer")
        _prepare_exact_source(app, arm)
        _arm(app, arm)
        app.page.wait_for_function(
            "() => window.__ac1CaptureBoundaryComplete()",
            timeout=_WAIT_MS,
        )
    except BaseException as exc:
        failure = exc
    try:
        evidence = _collect_evidence(app, arm, failure)
    except Exception as exc:
        if failure is None:
            failure = exc
        else:
            failure.add_note(
                f"capture-boundary evidence failed: {type(exc).__name__}: {exc}"
            )
    cleanup_failure: Exception | None = None
    try:
        app.page.evaluate("() => disconnectVoice()")
    except Exception as exc:
        cleanup_failure = exc
        if failure is None:
            failure = exc
        else:
            failure.add_note(
                f"capture-boundary cleanup failed: {type(exc).__name__}: {exc}"
            )
    if evidence is not None:
        try:
            _persist_cleanup_evidence(app, evidence[0], cleanup_failure)
        except Exception as exc:
            if failure is None:
                failure = exc
            else:
                failure.add_note(
                    f"capture-boundary cleanup evidence failed: {type(exc).__name__}: {exc}"
                )
    if failure is not None:
        raise failure
    assert evidence is not None
    artifact, boundary, source, analysis = evidence
    capture_kind = app.page.evaluate("() => window.__therapyCaptureKind")
    expected_capture_kind = "worklet" if getenv("THERAPY_DOM_CAPTURE_WORKLET") else "mstp"
    assert capture_kind == expected_capture_kind

    monitor = _dict(source.get("monitor"), "source monitor")
    scenario = _dict(source.get("scenario"), "source scenario")
    overflow = _dict(boundary.get("overflow"), "boundary overflow")
    source_overflow = _dict(source.get("overflow"), "source overflow")
    selected, candidates = _select_run(boundary)
    assert _int(analysis["expected_samples"], "expected source samples") > 0, analysis
    assert _int(analysis["source_a_samples"], "source A samples") > 0, analysis
    assert _int(analysis["source_b_samples"], "source B samples") > 0, analysis
    assert scenario.get("sourceBEnded") is True, source
    assert scenario.get("error") is None, source
    # The carrier's named release conjuncts: a tolerant release passes only its own margin.
    release_checks = release_drain_checks(
        scenario, monitor, _int(analysis["expected_samples"], "expected source samples")
    )
    assert all(release_checks.values()), {"checks": release_checks, "source": source}
    assert source.get("sourceReleasePointerUps") == 1, source
    assert not any(
        _int(value, f"boundary overflow {key}") for key, value in overflow.items()
    ), boundary
    assert not any(
        _int(value, f"source overflow {key}") for key, value in source_overflow.items()
    ), source
    assert len(candidates) == 1, boundary
    assert selected is not None, boundary
    assert _int(selected.get("pcmMessages"), "selected PCM messages") > 0, selected
    assert selected.get("done") is True, selected
    assert _list(selected.get("sourceIds"), "selected sources"), selected
    if not arm.endswith("_ramp") and capture_kind == "mstp":
        speech = _speech_onset_oracle(artifact, boundary, selected, capture_kind)
        print(f"AC1_EXACT_SOURCE {arm} {json.dumps(speech, sort_keys=True)}", flush=True)
        assert speech["passed"] is True, speech
        return
    if not arm.endswith("_ramp"):
        # Exact except whole 10 ms inserts, which are reported (spec Decisions
        # 2026-10-13); `full_location` stays the strict, insert-free reading.
        exact = _dict(analysis["exact_with_inserts"], "insert-tolerant reading")
        print(f"AC1_EXACT_SOURCE {arm} {json.dumps(exact)}", flush=True)
        assert _int(exact["location"], "full-source location") >= 0, analysis
        return
    # Ramp arms are judged from the first delivered sample with start-up
    # artifacts allowed (spec Decisions 2026-10-09, AC-1 option C).
    run_pcm = _pcm(selected.get("pcm"), "selected run PCM")
    samples = list(struct.unpack(f"<{len(run_pcm) // 2}h", run_pcm))
    reading = startup_oracle(samples, _RAMP_A_SAMPLES, 20_000, _RAMP_B_SAMPLES)
    print(f"AC1_STARTUP_ORACLE {arm} {json.dumps(reading)}", flush=True)
    assert reading["passed"] is True, reading
