"""Static contracts for the AC-1 real-E2E TURN carrier."""

from __future__ import annotations

import ast
from pathlib import Path

_CARRIER = Path("tests/suites/e2e/test_press_at_t0_delivers_exact_audio.py")
_TIMELINE_CARRIER = Path(
    "tests/suites/e2e/test_server_page_press_task_capture_timeline.py"
)


def _source() -> str:
    """Return the AC-1 carrier source."""
    return _CARRIER.read_text(encoding="utf-8")


def _probe() -> str:
    """Return the literal browser probe installed by the carrier."""
    tree = ast.parse(_source())
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "_PROBE"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, str)
            return value
    raise AssertionError("missing '_PROBE' assignment")


def _dict_keys(assignment: str) -> set[str]:
    """Return literal keys from one named dictionary assignment."""
    tree = ast.parse(_source())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == assignment
            for target in node.targets
        ):
            continue
        assert isinstance(node.value, ast.Dict)
        return {
            key.value
            for key in node.value.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
    raise AssertionError(f"missing {assignment!r} assignment")


def _function_source(name: str) -> str:
    """Return one top-level function's source."""
    source = _source()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            segment = ast.get_source_segment(source, node)
            assert segment is not None
            return segment
    raise AssertionError(f"missing {name!r} function")


def _assignment_expression(assignment: str) -> str:
    """Return a normalized expression for one named assignment."""
    tree = ast.parse(_source())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == assignment
            for target in node.targets
        ):
            return ast.unparse(node.value)
    raise AssertionError(f"missing {assignment!r} assignment")


def test_probe_forces_relay_only_without_discarding_shipped_configuration() -> None:
    """The test-owned peer wrapper makes the mandated TURN lane deterministic."""
    probe = _probe()

    assert 'iceTransportPolicy: "relay"' in probe
    assert "...(args[0] || {})" in probe
    assert "[configuration, ...args.slice(1)]" in probe


def test_turn_admissibility_is_not_a_product_behavior_check() -> None:
    """A missing TURN lane reports a setup hole rather than an AC-1 product red."""
    setup_keys = _dict_keys("setup_checks")
    product_keys = _dict_keys("checks")

    assert setup_keys >= {
        "relay_policy_forced",
        "carrier_observed_at_every_send",
        "selected_pair_uses_relay",
    }
    assert not setup_keys & product_keys
    assert "turn_sent_over_relay" not in product_keys


def test_pointer_release_waits_a_drain_past_the_stimulus_end_on_either_match() -> None:
    """A monitor discontinuity cannot deadlock or shorten the test-owned release."""
    probe = _probe()
    basis = probe.split("const releaseBasis = () => {", 1)[1].split(
        "const maybeReleasePointer = () => {", 1
    )[0]
    release = probe.split("const maybeReleasePointer = () => {", 1)[1].split(
        "const noteAppPcm =", 1
    )[0]

    assert "monitor.fullMatchCompletedAt !== null" in basis
    assert "end: monitor.fullMatchCompletedAt" in basis
    assert '"monitor_count_drain_tolerant"' in basis
    assert "monitor.anchorAt + expected.length" in basis
    assert "probe.scenario.sourceBEnded" in release
    assert "probe.monitor.samples < basis.end + MONITOR_DRAIN_SAMPLES" in release
    assert "probe.scenario.releaseBoundary = basis.boundary" in release
    assert "expected.length + 2 * MONITOR_DRAIN_SAMPLES" in release
    assert 'probe.scenario.error = "monitor_unmatched"' in release
    for landmark in ("tailQuietSamples", "appAMatchAt", "appBMatchAt"):
        assert landmark not in basis + release
    assert "if (probe.scenario.app" not in release


def test_monitor_completion_and_discontinuity_positions_are_retained() -> None:
    """The artifact keeps where the monitor inserted, dropped, and broke the anchor."""
    probe = _probe()

    assert "probe.monitor.fullMatchCompletedAt = probe.monitor.samples" in probe
    assert "probe.monitor.startSamples = probe.monitor.samples" in probe
    assert "state.insertAt.push({ at: state.matched, held })" in probe
    assert "state.dropAt.push(state.matched)" in probe
    assert "keepPosition(probe.monitor.insertPositions" in probe
    assert "keepPosition(probe.monitor.dropPositions" in probe
    assert "probe.monitor.anchorBreak ??=" in probe
    assert "const MAX_MONITOR_POSITIONS = 64;" in probe


def test_the_tolerant_boundary_binds_only_through_its_named_conjunct() -> None:
    """The verdict names each release margin; the release is printed per run."""
    source = _source()
    exercise = _function_source("_exercise_press_at_t0_delivers_exact_audio")

    assert "release_drain_checks(scenario, monitor, len(expected_pcm) // 2)" in source
    assert '"tolerant_match_release_margin": release_checks[' in source
    assert '"exact_anchor_release_margin": release_checks[' in source
    assert "print_release_witness(" in exercise
    assert "MONITOR_UNMATCHED" in exercise


def test_monitor_anchor_and_pcm_window_are_bounded_and_exported() -> None:
    """Attribution retains one fixed count-drain window from the source anchor."""
    probe = _probe()

    assert "const ANCHOR_SAMPLES = 320;" in probe
    assert "const MAX_MONITOR_PCM_SAMPLES = 256000;" in probe
    assert "firstNonzero, firstNonzero + ANCHOR_SAMPLES" in probe
    assert "probe.monitor.anchorAt = probe.monitor.samples" in probe
    assert "expected.length + MONITOR_DRAIN_SAMPLES" in probe
    assert "window.__ac1MonitorPcm" in probe


def test_step_match_reports_one_or_two_whole_zero_buffers_in_buffer_units() -> None:
    """The carrier accepts only the owner-ruled sink inserts and counts buffers."""
    probe = _probe()
    matcher = probe.split("const stepMatch =", 1)[1].split("let source = null", 1)[0]

    assert "const MAX_INSERT_BUFFERS = 2;" in probe
    assert "state.insertZeros < MAX_INSERT_BUFFERS * SOURCE_BUFFER_SAMPLES" in matcher
    assert "held <= MAX_INSERT_BUFFERS * SOURCE_BUFFER_SAMPLES" in matcher
    assert "held % SOURCE_BUFFER_SAMPLES === 0" in matcher
    assert "state.inserts += held / SOURCE_BUFFER_SAMPLES" in matcher


def test_step_match_reports_at_most_one_whole_source_buffer_drop() -> None:
    """The carrier applies the owner-ruled drop bound across app A and B."""
    probe = _probe()
    matcher = probe.split("const stepMatch =", 1)[1].split("let source = null", 1)[0]

    assert "const MAX_REPORTED_DROPS = 1;" in probe
    assert "state.dropBudget.reported < MAX_REPORTED_DROPS" in matcher
    assert "target[state.matched + SOURCE_BUFFER_SAMPLES]" in matcher
    assert "state.matched += SOURCE_BUFFER_SAMPLES" in matcher
    assert (
        "state.drops.push(`drop${SOURCE_BUFFER_SAMPLES}@${state.matched}`)" in matcher
    )
    assert "const appDropBudget = { reported: 0 };" in probe
    assert "const appAMatch = newMatch(appDropBudget" in probe
    assert "const appBMatch = newMatch(appDropBudget" in probe


def test_app_match_locations_apply_opposite_insert_and_drop_adjustments() -> None:
    """A reported drop shortens capture while an insert lengthens it."""
    probe = _probe()

    assert "- SOURCE_BUFFER_SAMPLES * appAMatch.inserts" in probe
    assert "+ SOURCE_BUFFER_SAMPLES * appAMatch.drops.length" in probe
    assert "- SOURCE_BUFFER_SAMPLES * appBMatch.inserts" in probe
    assert "+ SOURCE_BUFFER_SAMPLES * appBMatch.drops.length" in probe
    assert "appReportedDrops.push(...appAMatch.drops)" in probe
    assert "appReportedDrops.push(...appBMatch.drops)" in probe
    # The in-page matcher's drops order the window but are not reported (8e87f40).
    assert '"app_reported_drops"' not in _source()


def test_step_match_replays_long_partial_or_wrongly_continued_zero_runs() -> None:
    """Unruled zero runs return to the exact matcher instead of being accepted."""
    probe = _probe()
    matcher = probe.split("const stepMatch =", 1)[1].split("let source = null", 1)[0]

    assert "sample === target[state.matched]" in matcher
    assert "for (let index = 0; index < held; index += 1)" in matcher
    assert "advanceMatch(state, 0, target, prefix, onBreak, index + 1)" in matcher
    assert "return advanceMatch(state, sample, target, prefix, onBreak, 0)" in matcher


def test_admissibility_maps_are_separate_from_product_behavior() -> None:
    """Source, instrumentation, setup, and product failures stay classifiable."""
    source_keys = _dict_keys("source_checks")
    instrumentation_keys = _dict_keys("instrumentation_checks")
    setup_keys = _dict_keys("setup_checks")
    product_keys = _dict_keys("checks")

    assert source_keys >= {
        "source_live_witness",
        "source_b_ended",
        "release_on_source_drain",
        "exact_anchor_release_margin",
        "tolerant_match_release_margin",
    }
    assert "source_exact" not in source_keys
    assert "monitor_drain_complete" not in source_keys
    assert instrumentation_keys >= {
        "microphone_requested",
        "microphone_resolved",
        "live_microphone_track",
        "capture_source_attached",
        "mic_worklet_built",
        "mic_worklet_started",
        "mic_worklet_emitted_pcm",
        "probe_not_overflowed",
    }
    assert setup_keys >= {
        "offer_was_held",
        "pre_release_channel_observed",
        "channel_not_open_before_release",
        "relay_policy_forced",
        "carrier_observed_at_every_send",
        "selected_pair_uses_relay",
    }
    assert not (source_keys | instrumentation_keys | setup_keys) & product_keys


def test_monitor_exactness_is_reported_without_becoming_a_pass_conjunct() -> None:
    """Full-match and quiet-tail readings remain evidence, not admissibility."""
    source = _source()

    assert '"source_exact": monitor["fullMatchAt"] is not None' in source
    assert '"monitor_drain_complete": monitor["drainComplete"] is True' in source
    assert '"source_evidence": source_evidence' in source


def test_only_correlated_consumer_loss_can_declare_a_stimulus_void() -> None:
    """The provisional witness-only verdict can no longer void an AC-1 run."""
    source = _source()
    reporter = _function_source("report_source_delivery")

    assert source.count("declare_void_stimulus(") == 1
    assert 'if capture_attribution.kind == "upstream_loss":' in source
    assert "declare_void_stimulus(" not in reporter


def test_timeline_void_is_also_limited_to_correlated_consumer_loss() -> None:
    """The ramp carrier reports monitor exactness and voids only shared loss."""
    source = _TIMELINE_CARRIER.read_text(encoding="utf-8")

    assert source.count("declare_void_stimulus(") == 1
    assert 'if attribution.kind == "upstream_loss":' in source
    assert '"monitor_full_match_at"' in source
    assert "judge_failed_source_delivery" not in source


def test_failure_summary_preserves_capture_and_turn_liveness() -> None:
    """An early carrier failure still emits enough evidence to classify K=0."""
    summary = _function_source("_failure_summary")

    for field in (
        "offerHeldCount",
        "iceTransportPolicy",
        "workletNodeCount",
        "workletRunCount",
        "pcmMessages",
        "pcmSamples",
        "mediaRequests",
        "mediaResolved",
        "liveAudioTracks",
        "captureSourceAttachments",
        "voiceErrors",
        "preparation",
    ):
        assert field in summary


def test_capture_source_probe_accepts_both_construction_orders() -> None:
    """Attachment liveness survives source-before-node and node-before-source."""
    probe = _probe()
    source_wrapper = probe.split(
        "AudioContextClass.prototype.createMediaStreamSource = function (stream) {",
        1,
    )[1].split("window.AudioWorkletNode =", 1)[0]
    node_wrapper = probe.split(
        "window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {",
        1,
    )[1].split("navigator.mediaDevices.getUserMedia", 1)[0]

    assert "captureSourceContexts.has(this)" in source_wrapper
    assert "noteSourceAttached()" in source_wrapper
    assert "mediaSourcesByContext.get(context)" in node_wrapper
    assert "noteSourceAttached(sources.length)" in node_wrapper


def test_the_delivering_press_waits_for_the_capture_source() -> None:
    """Shard 44: the AC-1 press lands once a microphone is attached (R138c, ruling 1h)."""
    probe = _probe()
    start = probe.split("window.__ac1Start = ", 1)[1].split("\n  };\n", 1)[0]
    attached = probe.split("const noteSourceAttached = ", 1)[1].split("\n  };\n", 1)[0]

    assert probe.count("probe.capture.sourceAttachments +=") == 1
    assert "probe.capture.sourceAttachments += count" in attached
    assert "queueMicrotask(press)" in attached
    assert "pressAfterAttach = true" in start
    assert start.index("pressOnAttach = press") < start.index("sessionNew.click()")
    exercise = _function_source("_exercise_press_at_t0_delivers_exact_audio")
    assert 'page.evaluate("() => window.__ac1Start()")' in exercise
    assert "press_after_source_attach" in _dict_keys("setup_checks")


def test_a_press_before_the_microphone_stays_a_late_source_draft() -> None:
    """R138c's T+0 contract has its own node: exact post-press PCM, kept unsent."""
    node = _function_source(
        "test_a_press_before_the_microphone_is_kept_only_as_a_late_source_draft"
    )
    exercise = _function_source("_exercise_press_before_the_microphone")

    assert "_exercise_press_before_the_microphone(" in node
    assert "__ac1Start({pressAfterAttach: false, delayMs})" in exercise
    assert "press_at < attached_at" in exercise
    assert "__ac1ReleaseOffers()" in exercise
    assert '("draft", "late_source")' in exercise
    assert 'message.get("phase") == "chunk"' in exercise
    assert "locate_with_whole_buffer_inserts(" in exercise
    assert "_outside_exact_source_is_quiet(" in exercise


def test_capture_command_diagnostics_are_bounded() -> None:
    """A capture retry storm cannot grow the assertion payload without notice."""
    probe = _probe()

    assert "workletCommands:" in probe
    assert 'appendBounded(nodeRecord.commands, command, "workletCommands")' in probe


def test_missing_server_dump_still_reaches_full_gate_payload() -> None:
    """A diagnostic-dump timeout remains a product check, not an early HOLE."""
    exercise = _function_source("_exercise_press_at_t0_delivers_exact_audio")

    assert "dump_available =" in exercise
    assert "_wait_until_or_false(" in exercise
    assert '"server_dump_present": dump_available and bool(dump_paths)' in exercise


def test_pass_requires_every_admissibility_map_and_product_checks() -> None:
    """No product green can escape an unevaluated or incomplete carrier."""
    expression = _assignment_expression("passed")

    assert expression == (
        "gate_state['evaluated'] and all(source_checks.values()) and "
        "all(instrumentation_checks.values()) and all(setup_checks.values()) "
        "and all(checks.values())"
    )


def _ordered_window(**overrides: int | None) -> dict[str, object]:
    window: dict[str, object] = {
        "openedAt": 1,
        "sessionNewAt": 2,
        "pointerDownAt": 3,
        "sourceAAt": 4,
        "sourceBAt": 5,
        "pointerReleasedAt": 7,
        "offersReleasedAt": 8,
        "terminalAt": 9,
    }
    window.update(overrides)
    return window


def test_the_observation_window_does_not_require_the_monitor_to_match() -> None:
    """A monitor that never fully matched leaves no mark, and that is in order."""
    from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import (
        _observation_window_is_ordered,  # pyright: ignore[reportPrivateUsage]
    )

    assert _observation_window_is_ordered(_ordered_window())
    assert _observation_window_is_ordered(_ordered_window(monitorCompleteAt=6))
    assert not _observation_window_is_ordered(_ordered_window(monitorCompleteAt=10))
    assert not _observation_window_is_ordered(_ordered_window(pointerReleasedAt=None))
