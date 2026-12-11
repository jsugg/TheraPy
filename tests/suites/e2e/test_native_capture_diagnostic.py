"""One nonbinding real-page native capture diagnostic observation."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import math
import stat
from itertools import islice
from pathlib import Path
from typing import Final, Protocol, cast
from uuid import uuid4

import pytest
from playwright.sync_api import Page

from tests.utils.capture_observation_artifact import PersistedCaptureObservation
from tests.utils.native_capture_diagnostic import run_native_capture_diagnostic
from tests.utils.native_trace_artifact import PersistedNativeTrace

pytestmark = pytest.mark.e2e

_AUDIO_DIR: Final = Path(__file__).resolve().parents[2] / "data" / "audio"
_CLIPS: Final = ("como-estas.wav", "dia-largo.wav")
_MAX_ARTIFACT_BYTES: Final = 17 * 1024 * 1024
_MAX_SAFE_OUTPUT_CHARS: Final = 16_384
_MAX_FAILURE_INVENTORY_ENTRIES: Final = 3


class _VersionSession(Protocol):
    def send(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, object]: ...

    def detach(self) -> None: ...


def _controlled_clip(name: str) -> str:
    """Load one allowlisted controlled WAV without importing a binding carrier."""
    assert name in _CLIPS, "native diagnostic clip is not allowlisted"
    path = _AUDIO_DIR / name
    assert path.is_file(), f"native diagnostic fixture is missing: {name}"
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _mapping(value: object, label: str) -> dict[str, object]:
    assert isinstance(value, dict), f"{label} is not an object"
    raw = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in raw), f"{label} has non-string keys"
    return cast("dict[str, object]", raw)


def _count(value: object, label: str) -> int:
    assert isinstance(value, int), f"{label} is not an integer"
    assert not isinstance(value, bool), f"{label} is boolean"
    assert value >= 0, f"{label} is negative"
    return value


def _bounded_text(value: object, label: str) -> str:
    assert isinstance(value, str), f"{label} is not text"
    assert 0 < len(value) <= 256, f"{label} is outside its safe bound"
    return value


def _artifact_facts(
    receipt: PersistedCaptureObservation | PersistedNativeTrace,
    *,
    expected_name: str,
) -> dict[str, object]:
    """Verify only the published envelope's own path, mode, size, and digest."""
    path = receipt.artifact_path
    assert path.name == expected_name
    assert path.is_file()
    assert not path.is_symlink()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert 0 < receipt.compressed_bytes <= _MAX_ARTIFACT_BYTES
    assert receipt.compressed_bytes == path.stat().st_size
    assert 0 < receipt.uncompressed_bytes <= _MAX_ARTIFACT_BYTES
    with path.open("rb") as artifact:
        digest = hashlib.file_digest(artifact, "sha256").hexdigest()
    assert digest == receipt.artifact_sha256
    return {
        "name": expected_name,
        "sha256": receipt.artifact_sha256,
        "compressedBytes": receipt.compressed_bytes,
        "uncompressedBytes": receipt.uncompressed_bytes,
    }


def _reject_nonfinite(value: str) -> object:
    raise ValueError(f"nonfinite native envelope token: {value}")


def _native_envelope(receipt: PersistedNativeTrace) -> dict[str, object]:
    """Read only the privacy-projected native envelope under its verified cap."""
    compressed = receipt.artifact_path.read_bytes()
    assert len(compressed) == receipt.compressed_bytes
    decoded = gzip.decompress(compressed)
    assert len(decoded) == receipt.uncompressed_bytes
    raw: object = json.loads(
        decoded.decode("utf-8"),
        parse_constant=_reject_nonfinite,
    )
    return _mapping(raw, "native artifact envelope")


def _require_diagnostic_ready(page: Page, base_url: str) -> dict[str, str]:
    """Require this dedicated server's actual voice, model and TTS readiness."""
    response = page.request.get(f"{base_url.rstrip('/')}/ready", timeout=10_000)
    assert response.status == 200, "native diagnostic readiness HTTP status is not 200"
    raw: object = response.json()
    envelope = _mapping(raw, "dedicated readiness envelope")
    checks = _mapping(envelope.get("checks"), "dedicated readiness checks")
    facts: dict[str, str] = {}
    for name in ("voice", "models", "tts"):
        value = checks.get(name)
        facts[name] = (
            value
            if isinstance(value, str)
            and value in ("ready", "unavailable", "disabled", "warming")
            else "invalid"
        )
    print("NATIVE_CAPTURE_READINESS " + json.dumps(facts, sort_keys=True), flush=True)
    for name in ("voice", "models", "tts"):
        assert facts[name] == "ready", f"native diagnostic {name} is not ready"
    return facts


def _browser_version(page: Page) -> dict[str, str]:
    """Read bounded public browser provenance through an independently owned CDP session."""
    session = cast("_VersionSession", page.context.new_cdp_session(page))
    try:
        raw = session.send("Browser.getVersion")
    finally:
        session.detach()
    return {
        "product": _bounded_text(raw.get("product"), "browser product"),
        "protocolVersion": _bounded_text(
            raw.get("protocolVersion"), "browser protocol version"
        ),
        "revision": _bounded_text(raw.get("revision"), "browser revision"),
    }


def _liveness(page: Page) -> dict[str, int]:
    """Read only post-cleanup lifecycle counts, never PCM or source/app equality."""
    raw = page.evaluate(
        """() => {
          const boundary = window.__ac1CaptureBoundarySnapshot?.();
          const source = window.__ac1CaptureBoundarySourceSnapshot?.();
          const rtc = window.__nativeCaptureSnapshot?.()?.rtc;
          const runs = Array.isArray(boundary?.runs) ? boundary.runs : [];
          return {
            doneRuns: runs.filter((run) => run?.done === true).length,
            pcmMessages: runs.reduce((sum, run) => sum + (run?.pcmMessages || 0), 0),
            capturedSamples: runs.reduce((sum, run) => sum + (run?.samples || 0), 0),
            linkedReleaseCount: source?.sourceReleasePointerUps === 1
              && boundary?.pointerReleaseOrdinal != null ? 1 : 0,
            peerCount: rtc?.peerCount ?? 0,
            channelCount: rtc?.channelCount ?? 0,
            relayPolicyCount: rtc?.relayPolicyCount ?? 0,
            openChannelCount: rtc?.openChannelCount ?? 0,
          };
        }"""
    )
    values = _mapping(raw, "post-cleanup liveness")
    return {
        name: _count(values.get(name), f"liveness {name}")
        for name in (
            "doneRuns",
            "pcmMessages",
            "capturedSamples",
            "linkedReleaseCount",
            "peerCount",
            "channelCount",
            "relayPolicyCount",
            "openChannelCount",
        )
    }


def _native_window_facts(
    projection: dict[str, object], *, begin_marker: str, end_marker: str
) -> dict[str, object]:
    """Count safe sink records in one owned, ordered page-process marker window."""
    raw_records = projection.get("records")
    assert isinstance(raw_records, list), "native projection records are not a list"
    records = [
        _mapping(record, "native projected record")
        for record in cast("list[object]", raw_records)
    ]
    begin = [
        record
        for record in records
        if record.get("status") == "marker" and record.get("name") == begin_marker
    ]
    end = [
        record
        for record in records
        if record.get("status") == "marker" and record.get("name") == end_marker
    ]
    facts: dict[str, object] = {
        "beginMarkerCount": len(begin),
        "endMarkerCount": len(end),
        "markerWindowValid": False,
        "onDataInWindow": 0,
        "provideInputInWindow": 0,
    }
    if len(begin) != 1 or len(end) != 1:
        return facts
    pid = begin[0].get("pid")
    first = begin[0].get("ts")
    last = end[0].get("ts")
    if (
        not isinstance(pid, int)
        or isinstance(pid, bool)
        or not isinstance(end[0].get("pid"), int)
        or isinstance(end[0].get("pid"), bool)
        or end[0].get("pid") != pid
        or not isinstance(first, (int, float))
        or isinstance(first, bool)
        or not isinstance(last, (int, float))
        or isinstance(last, bool)
        or not math.isfinite(first)
        or not math.isfinite(last)
        or first >= last
    ):
        return facts
    on_data = 0
    provide_input = 0
    for record in records:
        timestamp = record.get("ts")
        if (
            record.get("status") != "valid"
            or record.get("pid") != pid
            or not isinstance(timestamp, (int, float))
            or isinstance(timestamp, bool)
            or not math.isfinite(timestamp)
            or not first <= timestamp <= last
        ):
            continue
        if record.get("name") == "WebAudioMediaStreamAudioSink::OnData":
            on_data += 1
        elif record.get("name") == "WebAudioMediaStreamAudioSink::ProvideInput":
            provide_input += 1
    facts.update(
        markerWindowValid=True,
        onDataInWindow=on_data,
        provideInputInWindow=provide_input,
    )
    return facts


def _held_turn_dump_present(data_dir: Path) -> bool:
    return any(
        path.name == "held-turn-dumps" for path in data_dir.rglob("held-turn-dumps")
    )


def _partial_artifact_facts(path: Path) -> dict[str, object] | None:
    """Describe one fixed artifact file without decoding browser evidence."""
    if not path.is_file() or path.is_symlink():
        return None
    status = path.stat()
    if not 0 < status.st_size <= _MAX_ARTIFACT_BYTES:
        raise ValueError("partial artifact exceeds byte limit")
    with path.open("rb") as artifact:
        digest = hashlib.file_digest(artifact, "sha256").hexdigest()
    return {
        "present": True,
        "mode": stat.S_IMODE(status.st_mode),
        "bytes": status.st_size,
        "sha256": digest,
    }


def _partial_native_metadata(path: Path) -> dict[str, object] | None:
    """Read only curated fields from an actually published safe native envelope."""
    if not path.is_file() or path.is_symlink():
        return None
    status = path.stat()
    if not 0 < status.st_size <= _MAX_ARTIFACT_BYTES:
        raise ValueError("partial artifact exceeds byte limit")
    with gzip.GzipFile(filename=path, mode="rb") as artifact:
        decoded = artifact.read(_MAX_ARTIFACT_BYTES + 1)
    if len(decoded) > _MAX_ARTIFACT_BYTES:
        raise ValueError("partial artifact exceeds byte limit")
    raw: object = json.loads(decoded.decode("utf-8"), parse_constant=_reject_nonfinite)
    envelope = _mapping(raw, "partial native artifact envelope")
    collector = envelope.get("collector")
    projection = envelope.get("projection_metadata")
    safe_collector = _mapping(collector, "partial collector metadata")
    safe_projection = (
        _mapping(projection, "partial projection metadata")
        if projection is not None
        else None
    )
    return {
        "outcome": envelope.get("outcome"),
        "completionCount": safe_collector.get("completion_count"),
        "chunksRead": safe_collector.get("chunks_read"),
        "decodedBytes": safe_collector.get("decoded_bytes"),
        "eofReceived": safe_collector.get("eof_received"),
        "dataLossOccurred": safe_collector.get("data_loss_occurred"),
        "schema": safe_collector.get("schema"),
        "failureCategory": safe_collector.get("failure_category"),
        "cleanupErrorCount": safe_collector.get("cleanup_error_count"),
        "validCount": safe_projection.get("valid_count")
        if safe_projection is not None
        else None,
        "markerCount": safe_projection.get("marker_count")
        if safe_projection is not None
        else None,
        "schemaHoleCount": safe_projection.get("schema_hole_count")
        if safe_projection is not None
        else None,
        "omittedCount": safe_projection.get("omitted_count")
        if safe_projection is not None
        else None,
    }


def _bounded_entry_count(directory: Path) -> tuple[int, bool]:
    entries = tuple(islice(directory.iterdir(), _MAX_FAILURE_INVENTORY_ENTRIES + 1))
    return len(entries), len(entries) > _MAX_FAILURE_INVENTORY_ENTRIES


def _failure_summary(
    *,
    artifact_root: Path,
    run_id: str,
    version: dict[str, str],
    data_dir: Path,
) -> tuple[dict[str, object], bool]:
    """Best-effort safe accounting for artifacts published before a driver failure."""
    browser_dir = artifact_root / f"{run_id}-browser"
    native_dir = artifact_root / f"{run_id}-native"
    browser_path = browser_dir / "capture-observation.json.gz"
    native_path = native_dir / "native-media-trace.safe.json.gz"
    inspection_failed = False
    browser_facts: dict[str, object] | None = None
    native_facts: dict[str, object] | None = None
    native_metadata: dict[str, object] | None = None
    inventory: dict[str, object] = {
        "rootEntryCount": None,
        "rootMode": None,
        "browserDirectoryEntryCount": None,
        "browserDirectoryMode": None,
        "nativeDirectoryEntryCount": None,
        "nativeDirectoryMode": None,
    }
    try:
        root_count, root_overflow = _bounded_entry_count(artifact_root)
        inventory["rootEntryCount"] = root_count
        inventory["rootMode"] = stat.S_IMODE(artifact_root.stat().st_mode)
        if browser_dir.is_dir():
            browser_count, browser_overflow = _bounded_entry_count(browser_dir)
            inventory["browserDirectoryEntryCount"] = browser_count
            inventory["browserDirectoryMode"] = stat.S_IMODE(browser_dir.stat().st_mode)
        else:
            browser_overflow = False
        if native_dir.is_dir():
            native_count, native_overflow = _bounded_entry_count(native_dir)
            inventory["nativeDirectoryEntryCount"] = native_count
            inventory["nativeDirectoryMode"] = stat.S_IMODE(native_dir.stat().st_mode)
        else:
            native_overflow = False
        inspection_failed = root_overflow or browser_overflow or native_overflow
    except BaseException:
        inspection_failed = True
    try:
        browser_facts = _partial_artifact_facts(browser_path)
    except BaseException:
        inspection_failed = True
    try:
        native_facts = _partial_artifact_facts(native_path)
    except BaseException:
        inspection_failed = True
    try:
        native_metadata = _partial_native_metadata(native_path)
    except BaseException:
        inspection_failed = True
    try:
        dump_present: bool | None = _held_turn_dump_present(data_dir)
    except BaseException:
        inspection_failed = True
        dump_present = None
    return (
        {
            "driverSucceeded": False,
            "browserVersion": version,
            "browserArtifact": browser_facts,
            "nativeArtifact": native_facts,
            "nativeMetadata": native_metadata,
            "inventory": inventory,
            "inspectionHole": "partial_artifact_inspection_failed"
            if inspection_failed
            else None,
            "heldTurnDumpDirectoryPresent": dump_present,
        },
        inspection_failed,
    )


def _best_effort_note(primary: BaseException, note: str) -> None:
    try:
        primary.add_note(note)
    except BaseException:
        pass


@pytest.mark.browser_process_isolated
def test_native_capture_diagnostic_retains_safe_nonbinding_evidence(
    webrtc_page: Page,
    native_capture_diagnostic_server: str,
    native_capture_diagnostic_server_data_dir: Path,
) -> None:
    """Retain browser lifecycle and projected native evidence without a content oracle."""
    data_dir = native_capture_diagnostic_server_data_dir
    assert not _held_turn_dump_present(data_dir)
    server_readiness = _require_diagnostic_ready(
        webrtc_page, native_capture_diagnostic_server
    )
    artifact_root = data_dir / f"native-capture-artifacts-{uuid4().hex}"
    artifact_root.mkdir(mode=0o700, exist_ok=False)
    artifact_root.chmod(0o700)
    assert list(artifact_root.iterdir()) == []
    run_id = f"run-{uuid4().hex}"
    version = _browser_version(webrtc_page)

    try:
        receipt = run_native_capture_diagnostic(
            webrtc_page,
            base_url=native_capture_diagnostic_server,
            clips=(_controlled_clip(_CLIPS[0]), _controlled_clip(_CLIPS[1])),
            artifact_root=artifact_root,
            run_id=run_id,
            timeout_ms=120_000,
        )
    except BaseException as primary:
        summary: dict[str, object] | None = None
        inspection_failed = False
        try:
            summary, inspection_failed = _failure_summary(
                artifact_root=artifact_root,
                run_id=run_id,
                version=version,
                data_dir=data_dir,
            )
        except BaseException:
            _best_effort_note(
                primary, "native capture diagnostic failure inspection failed"
            )
        if summary is None:
            raise
        if inspection_failed:
            _best_effort_note(
                primary, "native capture diagnostic failure inspection failed"
            )
        try:
            encoded = json.dumps(summary, sort_keys=True, separators=(",", ":"))
            assert len(encoded) <= _MAX_SAFE_OUTPUT_CHARS
            print("NATIVE_CAPTURE_DIAGNOSTIC " + encoded, flush=True)
        except BaseException:
            _best_effort_note(
                primary, "native capture diagnostic failure reporting failed"
            )
        raise
    browser = receipt.browser_artifact
    native = receipt.native_artifact
    assert browser is not None, "browser observation was not published"
    assert native is not None, "native observation was not published"

    browser_dir = artifact_root / f"{run_id}-browser"
    native_dir = artifact_root / f"{run_id}-native"
    assert sorted(path.name for path in artifact_root.iterdir()) == sorted(
        [browser_dir.name, native_dir.name]
    )
    assert stat.S_IMODE(browser_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(native_dir.stat().st_mode) == 0o700
    assert [path.name for path in browser_dir.iterdir()] == [
        "capture-observation.json.gz"
    ]
    assert [path.name for path in native_dir.iterdir()] == [
        "native-media-trace.safe.json.gz"
    ]
    browser_facts = _artifact_facts(
        browser, expected_name="capture-observation.json.gz"
    )
    native_facts = _artifact_facts(
        native, expected_name="native-media-trace.safe.json.gz"
    )

    statuses = browser.component_statuses
    assert tuple(status.name for status in statuses) == (
        "source_audio",
        "capture_boundary",
        "source_state",
        "app_state",
    )
    status_summary = [
        {
            "name": status.name,
            "available": status.available,
            "reason": status.reason,
            "omittedUnsafeFields": status.omitted_unsafe_fields,
        }
        for status in statuses
    ]

    envelope = _native_envelope(native)
    collector = _mapping(envelope.get("collector"), "native collector metadata")
    projection = _mapping(
        envelope.get("projection_metadata"), "native projection metadata"
    )
    raw_limits = _mapping(projection.get("limits"), "native projection limits")
    limits = {
        name: _count(raw_limits.get(name), f"projection limit {name}")
        for name in (
            "max_input_bytes",
            "max_output_bytes",
            "max_events",
            "max_aliases",
            "max_omission_details",
            "max_id2_depth",
            "max_id2_nodes",
            "max_key_length",
            "max_canonical_id2_bytes",
        )
    }
    safe_projection = _mapping(
        envelope.get("safe_projection"), "native safe projection"
    )
    liveness = _liveness(webrtc_page)
    native_window = _native_window_facts(
        safe_projection,
        begin_marker=f"native-capture-diagnostic:{run_id}:begin",
        end_marker=f"native-capture-diagnostic:{run_id}:end",
    )
    summary = {
        "driverSucceeded": True,
        "serverReadiness": server_readiness,
        "browserArtifact": browser_facts,
        "nativeArtifact": native_facts,
        "browserComponents": status_summary,
        "collector": {
            "completionCount": collector.get("completion_count"),
            "chunksRead": collector.get("chunks_read"),
            "decodedBytes": collector.get("decoded_bytes"),
            "eofReceived": collector.get("eof_received"),
            "dataLossOccurred": collector.get("data_loss_occurred"),
            "schema": collector.get("schema"),
            "cleanupErrorCount": collector.get("cleanup_error_count"),
            "failureCategory": collector.get("failure_category"),
        },
        "projection": {
            "inputCount": projection.get("input_count"),
            "validCount": projection.get("valid_count"),
            "markerCount": projection.get("marker_count"),
            "schemaHoleCount": projection.get("schema_hole_count"),
            "omittedCount": projection.get("omitted_count"),
            "failureCategory": projection.get("failure_category"),
            "limits": limits,
        },
        "safeProjectionKeyCount": len(safe_projection),
        "liveness": liveness,
        "nativeWindow": native_window,
        "browserVersion": version,
        "heldTurnDumpDirectoryPresent": _held_turn_dump_present(data_dir),
    }
    encoded_summary = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    assert len(encoded_summary) <= _MAX_SAFE_OUTPUT_CHARS
    print("NATIVE_CAPTURE_DIAGNOSTIC " + encoded_summary, flush=True)

    assert all(status.available for status in statuses)
    assert all(status.reason is None for status in statuses)
    assert envelope.get("schema") == "native-media-trace-artifact-v1"
    assert envelope.get("outcome") == "projected"
    assert native.available is True
    assert collector.get("admitted") is True
    assert _count(collector.get("completion_count"), "completion count") == 1
    assert _count(collector.get("chunks_read"), "chunks read") > 0
    assert _count(collector.get("decoded_bytes"), "decoded bytes") > 0
    assert collector.get("eof_received") is True
    assert collector.get("data_loss_occurred") is False
    assert collector.get("schema") == "traceEvents"
    assert collector.get("failure_category") is None
    assert collector.get("failure_message") is None
    assert _count(collector.get("cleanup_error_count"), "cleanup errors") == 0
    assert _count(projection.get("valid_count"), "valid projected events") > 0
    assert _count(projection.get("marker_count"), "projected markers") == 2
    assert projection.get("failure_category") is None
    assert projection.get("failure_message") is None
    assert liveness["doneRuns"] > 0
    assert liveness["pcmMessages"] > 0
    assert liveness["capturedSamples"] > 0
    assert liveness["linkedReleaseCount"] == 1
    assert liveness["peerCount"] > 0
    assert liveness["channelCount"] > 0
    assert liveness["openChannelCount"] > 0
    assert liveness["relayPolicyCount"] == liveness["peerCount"]
    assert native_window["beginMarkerCount"] == 1
    assert native_window["endMarkerCount"] == 1
    assert native_window["markerWindowValid"] is True
    assert _count(native_window["onDataInWindow"], "native OnData in window") > 0
    assert (
        _count(native_window["provideInputInWindow"], "native ProvideInput in window")
        > 0
    )
    assert not _held_turn_dump_present(data_dir)
