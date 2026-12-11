"""DOM contracts for the nonbinding raw source/RTC diagnostic probe."""

from __future__ import annotations

import ast
import base64
import importlib
import importlib.util
import io
import json
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Final, Protocol, cast

import pytest
from playwright.sync_api import Page, Route

from tests.utils.ac1_release import (
    MONITOR_UNMATCHED,
    TOLERANT_MATCH_BOUNDARY,
    release_drain_checks,
)
from tests.utils.monitor_glitch import GlitchPlan, monitor_glitch_injector
from tests.utils.ramp_clips import SOURCE_BUFFER_SAMPLES, ramp_wav

_MODULE: Final = "tests.utils.native_capture_source"
_RATE: Final = 16_000
_GAP_SAMPLES: Final = 1_600
_QUIET_SAMPLES: Final = 4_096
_WAIT_MS: Final = 8_000


class _ProbeModule(Protocol):
    SOURCE_RTC_PROBE: str


def _probe_module() -> _ProbeModule:
    """Import lazily so feature absence is a test failure, not collection error."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    return cast("_ProbeModule", importlib.import_module(_MODULE))


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AssertionError(f"{label} is not an object")
    raw = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in raw):
        raise AssertionError(f"{label} has non-string keys")
    return cast("dict[str, object]", raw)


def _wav(pattern: tuple[int, ...], samples: int = 2_048) -> str:
    """Return deterministic mono 16-kHz PCM WAV as browser-decodable base64."""
    frames = bytearray()
    for index in range(samples):
        value = pattern[index % len(pattern)]
        frames.extend(int(value).to_bytes(2, "little", signed=True))
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(_RATE)
        target.writeframes(frames)
    return base64.b64encode(output.getvalue()).decode("ascii")


def _clips() -> list[str]:
    return [_wav((1_000, -1_000)), _wav((2_000, 0, -2_000, 0))]


def _trusted_page(load_ui: Callable[..., Page], before_probe: str = "") -> Page:
    """Open a blank trustworthy localhost document without a backend.

    `before_probe` runs after the native-API witnesses and before the probe, so the
    probe captures whatever it wraps.
    """
    page = load_ui()

    def serve(route: Route) -> None:
        route.fulfill(
            status=200,
            content_type="text/html",
            body="<!doctype html><title>native capture source probe</title>",
        )

    page.route("http://localhost/**", serve)
    page.add_init_script(
        r"""
        (() => {
          window.__testOriginalGetUserMedia = navigator.mediaDevices.getUserMedia;
          window.__testNativePeerConnection = window.RTCPeerConnection;
          window.__testNativePeerConstructions = 0;
          window.__testNativeChannelConstructions = 0;
          const NativePeerConnection = window.RTCPeerConnection;
          window.RTCPeerConnection = new Proxy(NativePeerConnection, {
            construct(target, args) {
              const peer = Reflect.construct(target, args, target);
              window.__testNativePeerConstructions += 1;
              const createDataChannel = peer.createDataChannel.bind(peer);
              peer.createDataChannel = (...channelArgs) => {
                const channel = createDataChannel(...channelArgs);
                window.__testNativeChannelConstructions += 1;
                return channel;
              };
              return peer;
            },
          });
          window.__testSourceMonitorWitness = {
            messages: 0, nativeInt16Messages: 0, samples: 0, maxZeroRun: 0,
          };
          const NativeAudioWorkletNode = window.AudioWorkletNode;
          const NativeInt16Array = window.Int16Array;
          window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {
            construct(target, args) {
              const node = Reflect.construct(target, args, target);
              if (String(args[1] || "") !== "native-source-monitor") return node;
              window.__testSourceMonitorNode = node;
              let zeroRun = 0;
              node.port.addEventListener("message", (event) => {
                const values = event.data;
                window.__testSourceMonitorWitness.messages += 1;
                if (!(values instanceof NativeInt16Array)) return;
                window.__testSourceMonitorWitness.nativeInt16Messages += 1;
                window.__testSourceMonitorWitness.samples += values.length;
                for (const value of values) {
                  zeroRun = value === 0 ? zeroRun + 1 : 0;
                  window.__testSourceMonitorWitness.maxZeroRun = Math.max(
                    window.__testSourceMonitorWitness.maxZeroRun, zeroRun,
                  );
                }
              });
              node.port.start();
              return node;
            },
          });
        })();
        """
        + before_probe
        + "\n"
        + _probe_module().SOURCE_RTC_PROBE
    )
    page.goto("http://localhost/")
    assert page.evaluate("() => window.isSecureContext") is True
    return page


def _snapshot(page: Page) -> dict[str, object]:
    return _mapping(
        page.evaluate("() => window.__nativeCaptureSnapshot()"), "source snapshot"
    )


def _prepare(page: Page, clips: list[str] | None = None) -> dict[str, object]:
    raw: object = page.evaluate(
        """async ([clips, timeoutMs]) => {
          let timeout = null;
          try {
            const deadline = new Promise((_, reject) => {
              timeout = setTimeout(
                () => reject(new Error("source preparation deadline")),
                timeoutMs,
              );
            });
            const preparation = await Promise.race([
              window.__nativeCapturePrepare(clips), deadline,
            ]);
            const witness = window.__testSourceMonitorWitness;
            const helper = window.__nativeCaptureSnapshot().monitor;
            return {
              ...preparation,
              helperMonitorWitness: {
                chunks: helper.chunks,
                silenceWitnessed: helper.silenceWitnessed,
                preStartQuietSamples: helper.preStartQuietSamples,
              },
              externalMonitorWitness: {
                messages: witness.messages,
                nativeInt16Messages: witness.nativeInt16Messages,
                samples: witness.samples,
                maxZeroRun: witness.maxZeroRun,
              },
            };
          } finally {
            if (timeout !== null) clearTimeout(timeout);
          }
        }""",
        [clips or _clips(), _WAIT_MS],
    )
    return _mapping(raw, "preparation result")


def _pcm(value: object, label: str) -> bytes:
    """Decode one source-owned base64 Int16 payload."""
    if not isinstance(value, str):
        raise AssertionError(f"{label} is not base64 text")
    decoded = base64.b64decode(value, validate=True)
    if not decoded or len(decoded) % 2:
        raise AssertionError(f"{label} is empty or not Int16-aligned")
    return decoded


def _count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AssertionError(f"{label} is not a nonnegative integer")
    return value


def _match_with_inserted_silence(
    page: Page, inserted_zeros: int, *, wrong_after_insert: bool = False
) -> tuple[int, dict[str, object]]:
    """Feed the native matcher an exact source with one synthetic zero run."""
    prepared = _prepare(page)
    assert prepared["done"] is True
    assert prepared["error"] is None
    raw: object = page.evaluate(
        """([insertedZeros, wrongAfterInsert]) => {
          const before = window.__nativeCaptureSnapshot().monitor.samples;
          const encoded = window.__nativeCaptureSourceAudio().expected;
          const bytes = Uint8Array.from(atob(encoded), (value) => value.charCodeAt(0));
          const expected = new Int16Array(bytes.buffer);
          const at = 1024;
          const wrongSamples = wrongAfterInsert ? 1 : 0;
          const captured = new Int16Array(
            expected.length + insertedZeros + wrongSamples,
          );
          captured.set(expected.slice(0, at));
          if (wrongAfterInsert) captured[at + insertedZeros] = 321;
          captured.set(expected.slice(at), at + insertedZeros + wrongSamples);
          window.__ac1Probe.scenario.started = true;
          window.__testSourceMonitorNode.port.onmessage({ data: captured });
          return { before, monitor: window.__nativeCaptureSnapshot().monitor };
        }""",
        [inserted_zeros, wrong_after_insert],
    )
    result = _mapping(raw, "synthetic monitor result")
    return _count(result["before"], "pre-match samples"), _mapping(
        result["monitor"], "synthetic monitor"
    )


def test_one_whole_buffer_of_inserted_silence_is_reported_not_failed_by_monitor(
    load_ui: Callable[..., Page],
) -> None:
    page = _trusted_page(load_ui)
    before, monitor = _match_with_inserted_silence(page, 160)
    assert monitor["fullMatchAt"] == before
    assert monitor["inserts"] == [{"buffers": 1, "at": 1024}]


def test_two_whole_buffers_of_inserted_silence_are_reported_not_failed_by_monitor(
    load_ui: Callable[..., Page],
) -> None:
    page = _trusted_page(load_ui)
    before, monitor = _match_with_inserted_silence(page, 320)
    assert monitor["fullMatchAt"] == before
    assert monitor["inserts"] == [{"buffers": 2, "at": 1024}]


def test_three_whole_buffers_of_inserted_silence_fail_the_native_monitor(
    load_ui: Callable[..., Page],
) -> None:
    page = _trusted_page(load_ui)
    _, monitor = _match_with_inserted_silence(page, 480)
    assert monitor["fullMatchAt"] is None
    assert monitor["inserts"] == []


def test_a_partial_buffer_of_inserted_silence_fails_the_native_monitor(
    load_ui: Callable[..., Page],
) -> None:
    page = _trusted_page(load_ui)
    _, monitor = _match_with_inserted_silence(page, 200)
    assert monitor["fullMatchAt"] is None
    assert monitor["inserts"] == []


def test_two_inserted_buffers_followed_by_a_wrong_sample_fail_the_native_monitor(
    load_ui: Callable[..., Page],
) -> None:
    page = _trusted_page(load_ui)
    _, monitor = _match_with_inserted_silence(page, 320, wrong_after_insert=True)
    assert monitor["fullMatchAt"] is None
    assert monitor["inserts"] == []


def _observed_mapping(value: object) -> tuple[bool, dict[str, object]]:
    if not isinstance(value, dict):
        return False, {}
    raw = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in raw):
        return False, {}
    return True, cast("dict[str, object]", raw)


def _observed_count(value: object) -> tuple[bool, int | None]:
    if not isinstance(value, bool) and isinstance(value, int) and value >= 0:
        return True, value
    return False, None


def test_source_probe_static_surface_has_no_binding_or_content_oracle() -> None:
    """The neutral script exposes raw lifecycle APIs and no app/wire matcher machinery."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    assert spec.origin is not None
    source = Path(spec.origin).read_text(encoding="utf-8")
    tree = ast.parse(source)
    module = _probe_module()
    script = module.SOURCE_RTC_PROBE

    for export in (
        "__nativeCapturePrepare",
        "__nativeCaptureStart",
        "__nativeCaptureSnapshot",
        "__nativeCaptureCleanup",
        "__nativeCaptureSourceAudio",
        "__nativeCaptureMonitorPcm",
        "__nativeCaptureProbeInstalled",
    ):
        assert export in script
    for forbidden in (
        "tests.suites",
        "appAMatchAt",
        "appBMatchAt",
        "expectedAPrefix",
        "expectedBPrefix",
        "noteAppPcm",
        "workletEncoded",
        "WireEvidence",
        "wirePCM",
        "wire_pcm",
        "__ac1ExactAudio",
        "audio_turn",
        "transcript",
        "terminalChain",
        "GATE_ASSERTION",
        "_pcm_location",
    ):
        assert forbidden not in source
        assert forbidden not in script
    imports = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not any(
        name == "tests.suites" or name.startswith("tests.suites.") for name in imports
    )


def test_source_probe_release_waits_a_drain_past_either_match() -> None:
    """The gesture releases from the monitor's count, never from app or quiet-tail state."""
    script = _probe_module().SOURCE_RTC_PROBE
    basis = script.split("const releaseBasis = () => {", 1)[1].split(
        "const maybeRelease = () => {", 1
    )[0]
    release = script.split("const maybeRelease = () => {", 1)[1].split(
        "const advanceMonitorMatch", 1
    )[0]

    assert "probe.monitor.fullMatchCompletedAt" in basis
    assert '"monitor_count_drain_tolerant"' in basis
    assert '"monitor_count_drain"' in basis
    assert "probe.monitor.anchorAt + expectedSource.length" in basis
    assert "basis.end + QUIET_SAMPLES" in release
    assert "releaseBoundary = basis.boundary" in release
    assert "expectedSource.length + 2 * QUIET_SAMPLES" in release
    assert '"monitor_unmatched"' in release
    assert "tailQuietSamples" not in basis + release


def test_probe_installs_completely_with_capture_boundary_compatible_shape(
    load_ui: Callable[..., Page],
) -> None:
    """Published APIs and the compatibility object witness complete installation."""
    page = _trusted_page(load_ui)
    installed: object = page.evaluate(
        """() => ({
          installed: window.__nativeCaptureProbeInstalled === true,
          prepare: typeof window.__nativeCapturePrepare,
          start: typeof window.__nativeCaptureStart,
          snapshot: typeof window.__nativeCaptureSnapshot,
          cleanup: typeof window.__nativeCaptureCleanup,
          sourceAudio: typeof window.__nativeCaptureSourceAudio,
        })"""
    )
    exports = _mapping(installed, "installed exports")
    assert exports == {
        "installed": True,
        "prepare": "function",
        "start": "function",
        "snapshot": "function",
        "cleanup": "function",
        "sourceAudio": "function",
    }
    probe_raw: object = page.evaluate("() => window.__ac1Probe")
    probe = _mapping(probe_raw, "capture-boundary compatibility")
    assert {
        "preparation",
        "scenario",
        "monitor",
        "capture",
        "overflow",
        "peers",
        "channels",
        "sourceReleasePointerUps",
    } <= probe.keys()
    assert "appAMatchAt" not in _mapping(probe["scenario"], "scenario")
    assert "appBMatchAt" not in _mapping(probe["scenario"], "scenario")


def test_native_source_monitor_observes_full_source_gap_quiet_and_one_release(
    load_ui: Callable[..., Page],
) -> None:
    """A real media graph matches only the controlled source and releases once."""
    page = _trusted_page(load_ui)
    prepared = _prepare(page)
    assert prepared["done"] is True
    assert prepared["error"] is None
    helper_valid, helper_monitor = _observed_mapping(
        prepared.get("helperMonitorWitness")
    )
    external_valid, external_monitor = _observed_mapping(
        prepared.get("externalMonitorWitness")
    )
    helper_chunks_valid, helper_chunks = _observed_count(helper_monitor.get("chunks"))
    helper_quiet_valid, helper_quiet = _observed_count(
        helper_monitor.get("preStartQuietSamples")
    )
    native_messages_valid, native_messages = _observed_count(
        external_monitor.get("nativeInt16Messages")
    )
    native_samples_valid, native_samples = _observed_count(
        external_monitor.get("samples")
    )
    native_quiet_valid, native_quiet = _observed_count(
        external_monitor.get("maxZeroRun")
    )
    silence_field_valid = isinstance(helper_monitor.get("silenceWitnessed"), bool)
    pre_start_admission = {
        "helperMappingValid": helper_valid,
        "externalMappingValid": external_valid,
        "helperChunksValid": helper_chunks_valid,
        "helperChunks": helper_chunks,
        "helperSilenceFieldValid": silence_field_valid,
        "helperSilenceWitnessed": helper_monitor.get("silenceWitnessed") is True,
        "helperQuietValid": helper_quiet_valid,
        "helperQuietSamples": helper_quiet,
        "nativeMessagesValid": native_messages_valid,
        "nativeMessages": native_messages,
        "nativeSamplesValid": native_samples_valid,
        "nativeSamples": native_samples,
        "nativeQuietValid": native_quiet_valid,
        "nativeQuietSamples": native_quiet,
        "expectedMinimumQuietSamples": _GAP_SAMPLES,
    }
    print(
        "SOURCE_PREP_ASSERTION "
        + json.dumps(pre_start_admission, sort_keys=True, separators=(",", ":")),
        flush=True,
    )
    assert helper_valid, "helper_monitor_witness_missing"
    assert external_valid, "external_monitor_witness_missing"
    assert helper_chunks_valid, "prepare_monitor_chunks_invalid"
    assert silence_field_valid, "prepare_silence_field_invalid"
    assert helper_quiet_valid, "prepare_quiet_samples_invalid"
    assert native_messages_valid, "native_monitor_messages_invalid"
    assert native_samples_valid, "native_monitor_samples_invalid"
    assert native_quiet_valid, "native_monitor_quiet_invalid"
    assert _count(helper_chunks, "pre-start monitor chunks") > 0
    assert helper_monitor.get("silenceWitnessed") is True, (
        "prepare_silence_not_witnessed"
    )
    assert _count(helper_quiet, "pre-start quiet samples") >= _GAP_SAMPLES
    assert _count(native_messages, "external native Int16 messages") > 0
    assert _count(native_samples, "external monitor samples") > 0
    assert _count(native_quiet, "external monitor quiet samples") >= _GAP_SAMPLES
    result = _mapping(prepared["result"], "prepared metadata")
    assert result["sourceRate"] == _RATE
    assert result["monitorRate"] == _RATE
    assert result["gapSamples"] == _GAP_SAMPLES
    source_audio = _mapping(
        page.evaluate("() => window.__nativeCaptureSourceAudio()"), "source audio"
    )
    assert set(source_audio) == {
        "a",
        "b",
        "expected",
        "aSamples",
        "bSamples",
        "gapSamples",
        "expectedSamples",
    }
    raw_audio_values = tuple(source_audio[key] for key in ("a", "b", "expected"))
    assert all(isinstance(value, str) and value for value in raw_audio_values)
    source_a = _pcm(source_audio["a"], "source A")
    source_b = _pcm(source_audio["b"], "source B")
    expected = _pcm(source_audio["expected"], "expected source")
    assert any(source_a)
    assert any(source_b)
    assert expected == source_a + bytes(_GAP_SAMPLES * 2) + source_b
    assert _count(source_audio["aSamples"], "source A samples") == len(source_a) // 2
    assert _count(source_audio["bSamples"], "source B samples") == len(source_b) // 2
    assert _count(source_audio["gapSamples"], "gap samples") == _GAP_SAMPLES
    assert (
        _count(source_audio["expectedSamples"], "expected samples")
        == len(expected) // 2
    )
    page.evaluate(
        """() => {
          window.__testHiddenSourcePointerUps = 0;
          document.addEventListener("pointerup", (event) => {
            const mic = document.getElementById("mic");
            if (event.pointerId === 71
                && event.target instanceof HTMLElement
                && event.target.hidden
                && event.target !== mic) {
              window.__testHiddenSourcePointerUps += 1;
            }
          }, true);
        }"""
    )
    page.evaluate("() => window.__nativeCaptureStart()")
    page.wait_for_function(
        """() => {
          const p = window.__nativeCaptureSnapshot();
          return p.scenario.sourceBEnded && p.scenario.pointerReleased;
        }""",
        timeout=_WAIT_MS,
        polling=20,
    )
    snapshot = _snapshot(page)
    scenario = _mapping(snapshot["scenario"], "scenario")
    monitor = _mapping(snapshot["monitor"], "monitor")
    preparation = _mapping(snapshot["preparation"], "preparation")
    serialized_snapshot = json.dumps(snapshot, sort_keys=True)
    raw_audio_absent = all(
        cast("str", value) not in serialized_snapshot for value in raw_audio_values
    )
    assert raw_audio_absent, "raw_source_audio_leaked_into_snapshot"
    assert scenario["sourceAStarted"] is True
    assert scenario["sourceBScheduled"] is True
    assert scenario["sourceBEnded"] is True
    assert scenario["pointerReleased"] is True
    assert scenario["releaseBoundary"] == "monitor_count_drain"
    assert _count(monitor["anchorAt"], "anchor") >= 0
    checks = release_drain_checks(
        scenario,
        monitor,
        _count(source_audio["expectedSamples"], "expected samples"),
    )
    assert all(checks.values()), checks
    assert cast("int", scenario["monitorSamplesAtRelease"]) >= (
        _count(monitor["fullMatchCompletedAt"], "full-match completion")
        + _QUIET_SAMPLES
    )
    assert snapshot["sourceReleasePointerUps"] == 1
    assert page.evaluate("() => window.__testHiddenSourcePointerUps") == 1
    assert isinstance(monitor["fullMatchAt"], int)
    assert not isinstance(monitor["fullMatchAt"], bool)
    assert monitor["gapSamples"] == _GAP_SAMPLES
    assert cast("int", monitor["tailQuietSamples"]) >= _QUIET_SAMPLES
    assert monitor["drainComplete"] is True
    monitor_pcm = _pcm(
        page.evaluate("() => window.__nativeCaptureMonitorPcm()"), "monitor PCM"
    )
    assert len(monitor_pcm) == len(expected) + _QUIET_SAMPLES * 2
    assert monitor_pcm.startswith(expected), {
        "firstDifferentSample": next(
            index // 2 for index, (observed, wanted) in enumerate(zip(monitor_pcm, expected, strict=False))
            if observed != wanted
        ),
        "insertions": monitor["inserts"],
        "anchor": monitor["anchorAt"],
        "fullMatch": monitor["fullMatchAt"],
        "longestPartial": snapshot["monitorBreak"],
    }
    assert preparation["done"] is True
    assert "appAMatchAt" not in scenario
    assert "appBMatchAt" not in scenario


def _glitched_release(
    load_ui: Callable[..., Page], plan: GlitchPlan
) -> tuple[dict[str, object], int, int]:
    """Observe release/failure within 8 s, then allow 8 s for a failure's witness."""
    page = _trusted_page(load_ui, monitor_glitch_injector("native-source-monitor"))
    prepared = _prepare(page, [ramp_wav(2_048, 0), ramp_wav(2_048, 4_000)])
    assert prepared["done"] is True
    assert prepared["error"] is None
    expected_samples = _count(
        _mapping(prepared["result"], "prepared metadata")["expectedSamples"],
        "expected samples",
    )
    page.evaluate(
        """plan => {
          window.__monitorGlitch.plan = plan;
          window.__nativeCaptureStart();
        }""",
        plan,
    )
    page.wait_for_function(
        """() => {
          const p = window.__nativeCaptureSnapshot();
          return p.scenario.pointerReleased || p.scenario.error !== null;
        }""",
        timeout=_WAIT_MS,
        polling=20,
    )
    applied_at = _count(
        page.evaluate("() => window.__monitorGlitch.appliedAt"), "glitch position"
    )
    snapshot = _snapshot(page)
    if _mapping(snapshot["scenario"], "scenario")["error"] is not None:
        snapshot["sourceDeliveryWitness"] = page.evaluate(
            """async (timeoutMs) => {
              let timeout = null;
              try {
                if (typeof window.__sourceDeliveryWitness !== "function") {
                  return { error: "witness_unavailable" };
                }
                return await Promise.race([
                  window.__sourceDeliveryWitness(),
                  new Promise((resolve) => {
                    timeout = setTimeout(
                      () => resolve({ error: "witness_snapshot_deadline" }), timeoutMs,
                    );
                  }),
                ]);
              } catch (error) {
                return { error: "witness_snapshot_failed" };
              } finally {
                if (timeout !== null) clearTimeout(timeout);
              }
            }""",
            _WAIT_MS,
        )
    return snapshot, expected_samples, applied_at


def test_a_zero_buffer_in_the_anchor_window_releases_the_twin_on_the_tolerant_match(
    load_ui: Callable[..., Page],
) -> None:
    """The twin probe takes the same tolerant path as the AC-1 probe."""
    plan: GlitchPlan = {"kind": "insert", "at": 100, "samples": SOURCE_BUFFER_SAMPLES}
    snapshot, expected_samples, applied_at = _glitched_release(load_ui, plan)
    scenario = _mapping(snapshot["scenario"], "scenario")
    monitor = _mapping(snapshot["monitor"], "monitor")
    checks = release_drain_checks(scenario, monitor, expected_samples)

    assert scenario["error"] is None, json.dumps(
        {
            "error": scenario["error"],
            "monitorBreak": snapshot.get("monitorBreak"),
            "monitorSamplesAtStart": snapshot.get("monitorSamplesAtStart"),
            "monitorSamplesAtError": snapshot.get("monitorSamplesAtError"),
            "monitorSamplesAtSnapshot": monitor["samples"],
            "sourceDeliveryWitness": snapshot.get("sourceDeliveryWitness"),
        },
        sort_keys=True,
    )
    assert scenario["releaseBoundary"] == TOLERANT_MATCH_BOUNDARY
    assert all(checks.values()), checks
    assert monitor["anchorAt"] is None
    assert cast("int", scenario["monitorSamplesAtRelease"]) >= (
        _count(monitor["fullMatchCompletedAt"], "full-match completion")
        + _QUIET_SAMPLES
    )
    assert monitor["fullMatchAt"] == applied_at - 100
    assert monitor["inserts"] == [{"buffers": 1, "at": 100}]
    assert snapshot["sourceReleasePointerUps"] == 1


def test_a_twin_monitor_with_neither_match_fails_fast_as_monitor_unmatched(
    load_ui: Callable[..., Page],
) -> None:
    """Three inserted buffers break both matches: a named failure, never a release."""
    plan: GlitchPlan = {
        "kind": "insert",
        "at": 100,
        "samples": 3 * SOURCE_BUFFER_SAMPLES,
    }
    snapshot, _, _ = _glitched_release(load_ui, plan)
    scenario = _mapping(snapshot["scenario"], "scenario")
    monitor = _mapping(snapshot["monitor"], "monitor")

    assert scenario["error"] == MONITOR_UNMATCHED
    assert scenario["pointerReleased"] is False
    assert scenario["releaseBoundary"] is None
    assert monitor["anchorAt"] is None
    assert monitor["fullMatchAt"] is None
    assert monitor["fullMatchCompletedAt"] is None
    assert snapshot["sourceReleasePointerUps"] == 0


@pytest.mark.parametrize("invalid_clip", ["%%%", "bm90LXdhdg=="])
def test_prepare_failure_is_fixed_bounded_and_leaves_installation_complete(
    load_ui: Callable[..., Page], invalid_clip: str
) -> None:
    """Malformed base64 or undecodable WAV completes with fixed safe failure state."""
    page = _trusted_page(load_ui)
    prepared = _prepare(page, [invalid_clip, _clips()[1]])
    assert prepared["done"] is True
    error = _mapping(prepared["error"], "preparation error")
    assert error["code"] == "source_prepare_failed"
    assert isinstance(error["error_type"], str)
    assert 0 < len(error["error_type"]) <= 128
    assert "message" not in error
    assert page.evaluate("() => window.__nativeCaptureProbeInstalled") is True
    snapshot = _snapshot(page)
    assert _mapping(snapshot["preparation"], "preparation")["done"] is True


def test_snapshot_is_bounded_and_cleanup_stops_owned_tracks_and_contexts(
    load_ui: Callable[..., Page],
) -> None:
    """Collection is count/state-only and cleanup owns every browser media resource."""
    page = _trusted_page(load_ui)
    _prepare(page)
    page.evaluate("() => window.__nativeCaptureStart()")
    page.wait_for_function(
        "() => window.__nativeCaptureSnapshot().scenario.sourceBEnded === true",
        timeout=_WAIT_MS,
        polling=20,
    )
    before = _snapshot(page)
    encoded = json.dumps(before, sort_keys=True)
    assert len(encoded.encode()) <= 65_536
    assert "pcm" not in encoded.lower()
    assert "PRIVATE" not in encoded
    overflow = _mapping(before["overflow"], "overflow")
    assert all(value == 0 for value in overflow.values())

    cleanup_raw: object = page.evaluate("() => window.__nativeCaptureCleanup()")
    cleanup = _mapping(cleanup_raw, "cleanup")
    assert cleanup == {
        "sourcesStopped": 2,
        "tracksStopped": 1,
        "contextsClosed": 2,
        "peersClosed": 0,
        "restored": True,
        "errors": 0,
    }
    assert (
        page.evaluate(
            """() => (
              navigator.mediaDevices.getUserMedia
              === window.__testOriginalGetUserMedia
            )"""
        )
        is True
    )
    after = _snapshot(page)
    assert _mapping(after["capture"], "capture")["trackReadyState"] == "ended"
    assert _mapping(after["capture"], "capture")["contextStates"] == [
        "closed",
        "closed",
    ]


def test_native_rtc_wrapper_forces_relay_and_retains_metadata_only(
    load_ui: Callable[..., Page],
) -> None:
    """RTC observation counts peers/channels and relay policy without payload content."""
    page = _trusted_page(load_ui)
    witness: object = page.evaluate(
        """() => {
          const first = new RTCPeerConnection();
          const second = new RTCPeerConnection({ iceTransportPolicy: "all" });
          first.createDataChannel("PRIVATE_CHANNEL_LABEL");
          second.createDataChannel("PRIVATE_CHANNEL_LABEL");
          return {
            first: first.getConfiguration().iceTransportPolicy,
            second: second.getConfiguration().iceTransportPolicy,
            firstNative: first instanceof window.__testNativePeerConnection,
            secondNative: second instanceof window.__testNativePeerConnection,
          };
        }"""
    )
    policies = _mapping(witness, "relay policies")
    assert policies == {
        "first": "relay",
        "second": "relay",
        "firstNative": True,
        "secondNative": True,
    }
    snapshot = _snapshot(page)
    assert snapshot["peers"] == 2
    assert snapshot["channels"] == 2
    rtc = _mapping(snapshot["rtc"], "rtc")
    assert rtc == {
        "peerCount": 2,
        "channelCount": 2,
        "relayPolicyCount": 2,
        "openChannelCount": 0,
    }
    encoded = json.dumps(snapshot, sort_keys=True)
    assert "PRIVATE_CHANNEL_LABEL" not in encoded
    assert "payload" not in encoded.lower()
    cleanup = _mapping(
        page.evaluate("() => window.__nativeCaptureCleanup()"), "cleanup"
    )
    assert cleanup["peersClosed"] == 2


@pytest.mark.parametrize("resource", ["peer", "channel"])
def test_rtc_resource_caps_reject_65th_before_native_allocation(
    load_ui: Callable[..., Page], resource: str
) -> None:
    """Declared RTC ownership caps reject before constructing the 65th native resource."""
    page = _trusted_page(load_ui)
    raw: object = page.evaluate(
        """resource => {
          const peers = [];
          const channels = [];
          let errorCode = null;
          try {
            if (resource === "peer") {
              for (let index = 0; index < 64; index += 1) {
                peers.push(new RTCPeerConnection());
              }
              try { peers.push(new RTCPeerConnection()); }
              catch (error) { errorCode = error?.code ?? null; }
            } else {
              const peer = new RTCPeerConnection();
              peers.push(peer);
              for (let index = 0; index < 64; index += 1) {
                channels.push(peer.createDataChannel("bounded"));
              }
              try { channels.push(peer.createDataChannel("bounded")); }
              catch (error) { errorCode = error?.code ?? null; }
            }
            return {
              errorCode,
              actualPeerConstructions: window.__testNativePeerConstructions,
              actualChannelConstructions: window.__testNativeChannelConstructions,
              trackedPeers: window.__nativeCaptureSnapshot().peers,
              trackedChannels: window.__nativeCaptureSnapshot().channels,
              overflow: window.__nativeCaptureSnapshot().overflow,
            };
          } finally {
            for (const channel of channels) channel.close();
            for (const peer of peers) peer.close();
          }
        }""",
        resource,
    )
    witness = _mapping(raw, "RTC cap witness")
    overflow = _mapping(witness["overflow"], "RTC overflow")
    expected_peers = 64 if resource == "peer" else 1
    expected_channels = 0 if resource == "peer" else 64
    observed_counts: dict[str, int | None] = {}
    count_validity: dict[str, bool] = {}
    for name, value in (
        ("nativePeers", witness.get("actualPeerConstructions")),
        ("nativeChannels", witness.get("actualChannelConstructions")),
        ("trackedPeers", witness.get("trackedPeers")),
        ("trackedChannels", witness.get("trackedChannels")),
        ("peerOverflow", overflow.get("peers")),
        ("channelOverflow", overflow.get("channels")),
    ):
        valid, observed = _observed_count(value)
        count_validity[name] = valid
        observed_counts[name] = observed
    cap_admission = {
        "fixedError": witness.get("errorCode") == "source_observation_overflow",
        "nativePeers": witness.get("actualPeerConstructions") == expected_peers,
        "nativeChannels": witness.get("actualChannelConstructions")
        == expected_channels,
        "trackedPeers": witness.get("trackedPeers") == expected_peers,
        "trackedChannels": witness.get("trackedChannels") == expected_channels,
        "peerOverflow": overflow.get("peers") == (1 if resource == "peer" else 0),
        "channelOverflow": overflow.get("channels")
        == (1 if resource == "channel" else 0),
    }
    print(
        "RTC_CAP_ASSERTION "
        + json.dumps(
            {
                "resource": resource,
                "expectedPeers": expected_peers,
                "expectedChannels": expected_channels,
                "expectedOverflow": 1,
                "observed": observed_counts,
                "valid": count_validity,
                "admission": cap_admission,
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        flush=True,
    )
    for name, valid in count_validity.items():
        assert valid, f"rtc_{name}_invalid"
    assert cap_admission["fixedError"], "rtc_cap_missing_fixed_error"
    assert cap_admission["nativePeers"], "rtc_peer_allocated_past_cap"
    assert cap_admission["nativeChannels"], "rtc_channel_allocated_past_cap"
    assert cap_admission["trackedPeers"], "rtc_peer_admission_count_wrong"
    assert cap_admission["trackedChannels"], "rtc_channel_admission_count_wrong"
    assert cap_admission["peerOverflow"], "rtc_peer_overflow_count_wrong"
    assert cap_admission["channelOverflow"], "rtc_channel_overflow_count_wrong"
