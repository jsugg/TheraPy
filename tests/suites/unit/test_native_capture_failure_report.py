"""Bounded host-unit contracts for native diagnostic failure reporting."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NoReturn, Protocol, cast

import pytest
from playwright.sync_api import Page

from tests.suites.e2e import test_native_capture_diagnostic as diagnostic_module

_PRIVATE = "PRIVATE_FAILURE_REPORT_SENTINEL"
_BEGIN_MARKER = "native-capture-diagnostic:case:begin"
_END_MARKER = "native-capture-diagnostic:case:end"
_ON_DATA = "WebAudioMediaStreamAudioSink::OnData"
_PROVIDE_INPUT = "WebAudioMediaStreamAudioSink::ProvideInput"
_LIVENESS_FIELDS = (
    "doneRuns",
    "pcmMessages",
    "capturedSamples",
    "linkedReleaseCount",
    "peerCount",
    "channelCount",
    "relayPolicyCount",
    "openChannelCount",
)


class _DiagnosticModule(Protocol):
    def test_native_capture_diagnostic_retains_safe_nonbinding_evidence(
        self,
        webrtc_page: Page,
        native_capture_diagnostic_server: str,
        native_capture_diagnostic_server_data_dir: Path,
    ) -> None: ...


diagnostic = cast("_DiagnosticModule", diagnostic_module)


class _FactsReader(Protocol):
    def __call__(self, path: Path) -> dict[str, object] | None: ...


class _SummaryReader(Protocol):
    def __call__(
        self,
        *,
        artifact_root: Path,
        run_id: str,
        version: dict[str, str],
        data_dir: Path,
    ) -> tuple[dict[str, object], bool]: ...


class _NativeWindowFacts(Protocol):
    def __call__(
        self,
        projection: dict[str, object],
        *,
        begin_marker: str,
        end_marker: str,
    ) -> dict[str, object]: ...


class _LivenessReader(Protocol):
    def __call__(self, page: Page) -> dict[str, int]: ...


class _ReadinessReader(Protocol):
    def __call__(self, page: Page, base_url: str) -> dict[str, str]: ...


raw_artifact_facts: object = getattr(diagnostic_module, "_partial_artifact_facts", None)
raw_native_metadata: object = getattr(
    diagnostic_module, "_partial_native_metadata", None
)
raw_failure_summary: object = getattr(diagnostic_module, "_failure_summary", None)
assert callable(raw_artifact_facts)
assert callable(raw_native_metadata)
assert callable(raw_failure_summary)
partial_artifact_facts = cast("_FactsReader", raw_artifact_facts)
partial_native_metadata = cast("_FactsReader", raw_native_metadata)
failure_summary_reader = cast("_SummaryReader", raw_failure_summary)


def _native_window_reader() -> _NativeWindowFacts:
    raw: object = getattr(diagnostic_module, "_native_window_facts", None)
    assert callable(raw), "missing private helper _native_window_facts"
    return cast("_NativeWindowFacts", raw)


def _liveness_reader() -> _LivenessReader:
    raw: object = getattr(diagnostic_module, "_liveness", None)
    assert callable(raw), "missing private helper _liveness"
    return cast("_LivenessReader", raw)


def _readiness_reader() -> _ReadinessReader:
    raw: object = getattr(diagnostic_module, "_require_diagnostic_ready", None)
    assert callable(raw), "missing private helper _require_diagnostic_ready"
    return cast("_ReadinessReader", raw)


def _native_payload(*, padding: int = 0) -> bytes:
    payload = {
        "outcome": "projected",
        "collector": {
            "completion_count": 1,
            "chunks_read": 2,
            "decoded_bytes": 300,
            "eof_received": True,
            "data_loss_occurred": False,
            "schema": "traceEvents",
            "failure_category": None,
            "cleanup_error_count": 0,
        },
        "projection_metadata": {
            "valid_count": 4,
            "marker_count": 2,
            "schema_hole_count": 1,
            "omitted_count": 3,
        },
        "padding": "x" * padding,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def _write_native(path: Path, *, padding: int = 0) -> bytes:
    encoded = gzip.compress(_native_payload(padding=padding), mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    return encoded


def test_partial_artifact_rejects_compressed_oversize_before_open_or_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fixed file over the cap is rejected before proportional file work."""
    path = tmp_path / "capture-observation.json.gz"
    path.write_bytes(b"x" * 1_025)
    monkeypatch.setattr(diagnostic_module, "_MAX_ARTIFACT_BYTES", 1_024)
    opened: list[Path] = []
    hashed: list[object] = []

    def forbidden_open(target: Path, *_args: object, **_kwargs: object) -> NoReturn:
        opened.append(target)
        raise AssertionError("oversized artifact was opened")

    def forbidden_digest(fileobj: object, digest: str) -> NoReturn:
        hashed.append((fileobj, digest))
        raise AssertionError("oversized artifact was hashed")

    monkeypatch.setattr(Path, "open", forbidden_open)
    monkeypatch.setattr(hashlib, "file_digest", forbidden_digest)
    print("PARTIAL_ARTIFACT_LIMIT observedBytes=1025 thresholdBytes=1024")
    with pytest.raises(ValueError, match="partial artifact exceeds byte limit"):
        partial_artifact_facts(path)
    assert opened == []
    assert hashed == []


def test_partial_native_rejects_compressed_oversize_before_open_or_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An oversized safe-native file is rejected before reading or parsing."""
    path = tmp_path / "native-media-trace.safe.json.gz"
    path.write_bytes(b"x" * 1_025)
    monkeypatch.setattr(diagnostic_module, "_MAX_ARTIFACT_BYTES", 1_024)
    opened: list[Path] = []
    decoded: list[object] = []

    def forbidden_open(target: Path, *_args: object, **_kwargs: object) -> NoReturn:
        opened.append(target)
        raise AssertionError("oversized native artifact was opened")

    def forbidden_loads(value: object, **_kwargs: object) -> NoReturn:
        decoded.append(value)
        raise AssertionError("oversized native artifact reached JSON")

    monkeypatch.setattr(Path, "open", forbidden_open)
    monkeypatch.setattr(json, "loads", forbidden_loads)
    print("PARTIAL_NATIVE_COMPRESSED_LIMIT observedBytes=1025 thresholdBytes=1024")
    with pytest.raises(ValueError, match="partial artifact exceeds byte limit"):
        partial_native_metadata(path)
    assert opened == []
    assert decoded == []


def test_partial_native_rejects_decoded_oversize_before_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The decoded ceiling is checked after gzip but before JSON construction."""
    path = tmp_path / "native-media-trace.safe.json.gz"
    compressed = _write_native(path, padding=2_000)
    assert len(compressed) < 1_024
    assert len(_native_payload(padding=2_000)) > 1_024
    monkeypatch.setattr(diagnostic_module, "_MAX_ARTIFACT_BYTES", 1_024)
    real_loads = json.loads
    calls: list[int] = []
    real_read = gzip.GzipFile.read
    read_sizes: list[int] = []

    def bounded_read(stream: gzip.GzipFile, size: int = -1) -> bytes:
        read_sizes.append(size)
        assert size == 1_025, "gzip read is not bounded to limit plus one"
        return real_read(stream, size)

    def forbidden_decompress(_data: bytes) -> NoReturn:
        raise AssertionError("whole-buffer gzip decompression is forbidden")

    def observed_loads(
        value: str | bytes | bytearray,
        *,
        parse_constant: Callable[[str], object] | None = None,
    ) -> object:
        calls.append(len(value))
        return real_loads(value, parse_constant=parse_constant)

    monkeypatch.setattr(json, "loads", observed_loads)
    monkeypatch.setattr(gzip.GzipFile, "read", bounded_read)
    monkeypatch.setattr(gzip, "decompress", forbidden_decompress)
    print(
        "PARTIAL_NATIVE_DECODED_LIMIT "
        f"observedBytes={len(_native_payload(padding=2_000))} thresholdBytes=1024"
    )
    with pytest.raises(ValueError, match="partial artifact exceeds byte limit"):
        partial_native_metadata(path)
    assert calls == []
    assert read_sizes == [1_025]


def test_bounded_valid_native_envelope_retains_only_safe_fields(tmp_path: Path) -> None:
    """A small projected envelope yields its curated completion/count facts."""
    path = tmp_path / "native-media-trace.safe.json.gz"
    _write_native(path)

    metadata = partial_native_metadata(path)

    assert metadata == {
        "outcome": "projected",
        "completionCount": 1,
        "chunksRead": 2,
        "decodedBytes": 300,
        "eofReceived": True,
        "dataLossOccurred": False,
        "schema": "traceEvents",
        "failureCategory": None,
        "cleanupErrorCount": 0,
        "validCount": 4,
        "markerCount": 2,
        "schemaHoleCount": 1,
        "omittedCount": 3,
    }


def test_failure_inventory_reads_only_cap_plus_one_root_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Five actual entries produce bounded four-entry accounting and a safe hole."""
    root = tmp_path / "artifacts"
    root.mkdir()
    for index in range(5):
        (root / f"entry-{index}").write_text("safe", encoding="utf-8")
    real_iterdir = Path.iterdir
    yielded: list[str] = []

    def observed_iterdir(path: Path) -> Iterator[Path]:
        for child in real_iterdir(path):
            if path == root:
                yielded.append(child.name)
            yield child

    monkeypatch.setattr(Path, "iterdir", observed_iterdir)
    print("PARTIAL_INVENTORY_LIMIT observedEntries=5 thresholdEntries=3 readCeiling=4")
    summary, inspection_failed = failure_summary_reader(
        artifact_root=root,
        run_id="case",
        version={"product": "P", "protocolVersion": "1", "revision": "R"},
        data_dir=tmp_path,
    )
    raw_inventory = summary["inventory"]
    assert isinstance(raw_inventory, dict)
    raw_inventory_mapping = cast("dict[object, object]", raw_inventory)
    assert all(isinstance(key, str) for key in raw_inventory_mapping)
    inventory = cast("dict[str, object]", raw_inventory_mapping)

    assert len(yielded) == 4
    assert inventory["rootEntryCount"] == 4
    assert inspection_failed is True
    assert summary["inspectionHole"] == "partial_artifact_inspection_failed"


def test_failure_inventory_reports_two_actual_fixed_artifacts(tmp_path: Path) -> None:
    """The normal partial layout retains fixed files and safe native metadata."""
    root = tmp_path / "artifacts"
    browser_dir = root / "case-browser"
    native_dir = root / "case-native"
    browser_dir.mkdir(parents=True)
    native_dir.mkdir()
    browser_dir.chmod(0o700)
    native_dir.chmod(0o700)
    (browser_dir / "capture-observation.json.gz").write_bytes(b"safe-browser")
    _write_native(native_dir / "native-media-trace.safe.json.gz")

    summary, inspection_failed = failure_summary_reader(
        artifact_root=root,
        run_id="case",
        version={"product": "P", "protocolVersion": "1", "revision": "R"},
        data_dir=tmp_path,
    )
    raw_inventory = summary["inventory"]
    assert isinstance(raw_inventory, dict)
    raw_inventory_mapping = cast("dict[object, object]", raw_inventory)
    assert all(isinstance(key, str) for key in raw_inventory_mapping)
    inventory = cast("dict[str, object]", raw_inventory_mapping)

    assert inspection_failed is False
    assert summary["inspectionHole"] is None
    assert inventory["rootEntryCount"] == 2
    assert inventory["browserDirectoryEntryCount"] == 1
    assert inventory["nativeDirectoryEntryCount"] == 1
    assert summary["browserArtifact"] is not None
    assert summary["nativeArtifact"] is not None
    assert summary["nativeMetadata"] is not None


class _PrivatePrimary(BaseException):
    """Primary whose hostile note hook must never replace its identity."""

    def add_note(self, note: str) -> None:
        raise ValueError(f"{_PRIVATE}:{note}")


@pytest.mark.parametrize("mode", ["hole", "inspection", "reporting"])
def test_full_callable_preserves_primary_when_failure_reporting_also_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    """Inspection/note/print failures cannot replace or disclose the driver primary."""
    primary = _PrivatePrimary(_PRIVATE)

    def browser_version(_page: object) -> dict[str, str]:
        return {"product": "P", "protocolVersion": "1", "revision": "R"}

    def controlled_clip(_name: str) -> str:
        return "clip"

    def diagnostic_ready(_page: object, _base_url: str) -> dict[str, str]:
        return {"voice": "ready", "models": "ready", "tts": "ready"}

    monkeypatch.setattr(diagnostic_module, "_browser_version", browser_version)
    monkeypatch.setattr(diagnostic_module, "_controlled_clip", controlled_clip)
    monkeypatch.setattr(
        diagnostic_module,
        "_require_diagnostic_ready",
        diagnostic_ready,
        raising=False,
    )

    def fail_driver(*_args: object, **_kwargs: object) -> NoReturn:
        raise primary

    monkeypatch.setattr(diagnostic_module, "run_native_capture_diagnostic", fail_driver)
    safe_summary: dict[str, object] = {
        "driverSucceeded": False,
        "browserVersion": {"product": "P", "protocolVersion": "1", "revision": "R"},
        "inspectionHole": "partial_artifact_inspection_failed"
        if mode == "hole"
        else None,
    }

    def failure_summary(**_kwargs: object) -> tuple[dict[str, object], bool]:
        if mode == "inspection":
            raise RuntimeError(_PRIVATE)
        return safe_summary, mode == "hole"

    monkeypatch.setattr(diagnostic_module, "_failure_summary", failure_summary)
    if mode == "reporting":

        def fail_print(*_args: object, **_kwargs: object) -> NoReturn:
            raise RuntimeError(_PRIVATE)

        monkeypatch.setattr(diagnostic_module, "print", fail_print, raising=False)

    with pytest.raises(_PrivatePrimary) as raised:
        # Every Page-using boundary above is replaced; this object is never touched.
        diagnostic.test_native_capture_diagnostic_retains_safe_nonbinding_evidence(
            cast("Page", object()),
            "http://127.0.0.1:8100",
            tmp_path,
        )

    assert raised.value is primary
    captured = capsys.readouterr()
    assert _PRIVATE not in captured.out
    assert _PRIVATE not in captured.err
    notes = getattr(primary, "__notes__", [])
    assert all(_PRIVATE not in note for note in notes)
    if mode == "hole":
        assert '"driverSucceeded":false' in captured.out
        assert '"inspectionHole":"partial_artifact_inspection_failed"' in captured.out
    else:
        assert captured.out == ""


def _record(status: str, name: str, pid: int, ts: int) -> dict[str, object]:
    return {"status": status, "name": name, "pid": pid, "ts": ts}


def _window_projection(records: list[dict[str, object]]) -> dict[str, object]:
    return {"records": records}


def test_native_window_facts_selects_only_valid_same_pid_records_between_markers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Controlled markers admit only valid native sink records in their window."""
    facts_reader = _native_window_reader()
    projection = _window_projection(
        [
            _record("marker", _BEGIN_MARKER, 7, 10),
            _record("valid", _ON_DATA, 7, 12),
            _record("schema_hole", _ON_DATA, 7, 14),
            _record("valid", _ON_DATA, 8, 15),
            _record("valid", _PROVIDE_INPUT, 7, 18),
            _record("marker", _END_MARKER, 7, 20),
            _record("valid", _PROVIDE_INPUT, 7, 25),
        ]
    )

    facts = facts_reader(projection, begin_marker=_BEGIN_MARKER, end_marker=_END_MARKER)
    expected = {
        "beginMarkerCount": 1,
        "endMarkerCount": 1,
        "markerWindowValid": True,
        "onDataInWindow": 1,
        "provideInputInWindow": 1,
    }
    print(
        "NATIVE_WINDOW_FACTS "
        + json.dumps(
            {"facts": facts, "expectedOnData": 1, "expectedProvideInput": 1},
            sort_keys=True,
        ),
        flush=True,
    )
    assert facts == expected
    assert "NATIVE_WINDOW_FACTS" in capsys.readouterr().out


_INVALID_WINDOWS: list[tuple[str, list[dict[str, object]], int, int]] = [
    (
        "missing_end",
        [
            _record("marker", _BEGIN_MARKER, 7, 10),
            _record("valid", _ON_DATA, 7, 12),
            _record("valid", _PROVIDE_INPUT, 7, 18),
        ],
        1,
        0,
    ),
    (
        "duplicate_end",
        [
            _record("marker", _BEGIN_MARKER, 7, 10),
            _record("valid", _ON_DATA, 7, 12),
            _record("valid", _PROVIDE_INPUT, 7, 18),
            _record("marker", _END_MARKER, 7, 20),
            _record("marker", _END_MARKER, 7, 21),
        ],
        1,
        2,
    ),
    (
        "missing_begin",
        [
            _record("valid", _ON_DATA, 7, 12),
            _record("valid", _PROVIDE_INPUT, 7, 18),
            _record("marker", _END_MARKER, 7, 20),
        ],
        0,
        1,
    ),
    (
        "duplicate_begin",
        [
            _record("marker", _BEGIN_MARKER, 7, 10),
            _record("marker", _BEGIN_MARKER, 7, 11),
            _record("valid", _ON_DATA, 7, 12),
            _record("valid", _PROVIDE_INPUT, 7, 18),
            _record("marker", _END_MARKER, 7, 20),
        ],
        2,
        1,
    ),
    (
        "inverted_times",
        [
            _record("marker", _END_MARKER, 7, 10),
            _record("valid", _ON_DATA, 7, 12),
            _record("valid", _PROVIDE_INPUT, 7, 18),
            _record("marker", _BEGIN_MARKER, 7, 20),
        ],
        1,
        1,
    ),
    (
        "different_end_pid",
        [
            _record("marker", _BEGIN_MARKER, 7, 10),
            _record("valid", _ON_DATA, 7, 12),
            _record("valid", _PROVIDE_INPUT, 7, 18),
            _record("marker", _END_MARKER, 8, 20),
        ],
        1,
        1,
    ),
]


@pytest.mark.parametrize(
    ("case", "records", "begin_count", "end_count"), _INVALID_WINDOWS
)
def test_invalid_native_marker_windows_never_admit_sink_records(
    capsys: pytest.CaptureFixture[str],
    case: str,
    records: list[dict[str, object]],
    begin_count: int,
    end_count: int,
) -> None:
    """Missing, duplicate, inverted, or cross-process markers invalidate the window."""
    facts = _native_window_reader()(
        _window_projection(records),
        begin_marker=_BEGIN_MARKER,
        end_marker=_END_MARKER,
    )
    print(
        "NATIVE_WINDOW_FACTS "
        + json.dumps(
            {
                "case": case,
                "facts": facts,
                "expectedBeginMarkers": begin_count,
                "expectedEndMarkers": end_count,
                "expectedNativeRecords": 0,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    assert facts == {
        "beginMarkerCount": begin_count,
        "endMarkerCount": end_count,
        "markerWindowValid": False,
        "onDataInWindow": 0,
        "provideInputInWindow": 0,
    }
    assert case in capsys.readouterr().out


def test_valid_native_window_excludes_outside_foreign_and_schema_hole_records(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A valid marker window can truthfully contain no admitted native sink record."""
    facts = _native_window_reader()(
        _window_projection(
            [
                _record("valid", _ON_DATA, 7, 5),
                _record("marker", _BEGIN_MARKER, 7, 10),
                _record("schema_hole", _ON_DATA, 7, 12),
                _record("valid", _PROVIDE_INPUT, 8, 18),
                _record("marker", _END_MARKER, 7, 20),
            ]
        ),
        begin_marker=_BEGIN_MARKER,
        end_marker=_END_MARKER,
    )
    print(
        "NATIVE_WINDOW_FACTS "
        + json.dumps(
            {"facts": facts, "expectedOnData": 0, "expectedProvideInput": 0},
            sort_keys=True,
        ),
        flush=True,
    )
    assert facts == {
        "beginMarkerCount": 1,
        "endMarkerCount": 1,
        "markerWindowValid": True,
        "onDataInWindow": 0,
        "provideInputInWindow": 0,
    }
    assert "NATIVE_WINDOW_FACTS" in capsys.readouterr().out


class _FakeLivenessPage:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values
        self.expressions: list[str] = []

    def evaluate(self, expression: str, arg: object | None = None) -> object:
        assert arg is None
        self.expressions.append(expression)
        return self.values


def _liveness_values() -> dict[str, object]:
    return {
        "doneRuns": 1,
        "pcmMessages": 2,
        "capturedSamples": 256,
        "linkedReleaseCount": 1,
        "peerCount": 1,
        "channelCount": 1,
        "relayPolicyCount": 1,
        "openChannelCount": 1,
    }


def test_liveness_maps_all_eight_source_capture_and_relay_counts() -> None:
    """The supporting browser observer exposes all eight bounded scalar witnesses."""
    page = _FakeLivenessPage(_liveness_values())

    facts = _liveness_reader()(cast("Page", page))

    assert facts == _liveness_values()
    assert len(page.expressions) == 1
    for name in _LIVENESS_FIELDS:
        assert name in page.expressions[0]
    assert "__nativeCaptureSnapshot" in page.expressions[0]
    assert ".rtc" in page.expressions[0]


def test_liveness_rejects_boolean_open_channel_count_with_existing_guard() -> None:
    """A boolean cannot masquerade as the integer open-channel witness."""
    values = _liveness_values()
    values["openChannelCount"] = True
    page = _FakeLivenessPage(values)

    with pytest.raises(AssertionError, match="liveness openChannelCount is boolean"):
        _liveness_reader()(cast("Page", page))
    assert len(page.expressions) == 1


class _FakeReadyResponse:
    def __init__(self, checks: dict[str, str]) -> None:
        self._checks = checks
        self.status_reads = 0
        self.json_reads = 0

    @property
    def status(self) -> int:
        self.status_reads += 1
        return 200

    def json(self) -> object:
        self.json_reads += 1
        return {"checks": dict(self._checks)}


class _FakeReadyRequest:
    def __init__(self, response: _FakeReadyResponse) -> None:
        self.response = response
        self.calls: list[tuple[str, float]] = []

    def get(self, url: str, *, timeout: float) -> _FakeReadyResponse:
        self.calls.append((url, timeout))
        return self.response


class _FakeReadyPage:
    def __init__(self, checks: dict[str, str]) -> None:
        self.response = _FakeReadyResponse(checks)
        self.request = _FakeReadyRequest(self.response)


def _readiness_output(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    line = capsys.readouterr().out.strip()
    prefix = "NATIVE_CAPTURE_READINESS "
    assert line.startswith(prefix)
    raw: object = json.loads(line.removeprefix(prefix))
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _assert_ready_request(page: _FakeReadyPage) -> None:
    assert page.request.calls == [("http://127.0.0.1:8100/ready", 10_000)]
    assert page.response.status_reads == 1
    assert page.response.json_reads == 1


def test_diagnostic_readiness_requires_exact_ready_voice_models_and_tts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The dedicated pre-driver guard observes all three exact ready states."""
    page = _FakeReadyPage({"voice": "ready", "models": "ready", "tts": "ready"})

    facts = _readiness_reader()(cast("Page", page), "http://127.0.0.1:8100")

    assert facts == {"voice": "ready", "models": "ready", "tts": "ready"}
    _assert_ready_request(page)
    assert _readiness_output(capsys) == facts


_UNREADY_CASES: list[tuple[str, str, str]] = [
    ("voice", "unavailable", "unavailable"),
    ("models", "unavailable", "unavailable"),
    ("tts", "unavailable", "unavailable"),
    ("models", "disabled", "disabled"),
    ("tts", "warming", "warming"),
    ("models", _PRIVATE, "invalid"),
]


@pytest.mark.parametrize(("name", "state", "reported_state"), _UNREADY_CASES)
def test_diagnostic_readiness_rejects_every_nonready_state(
    capsys: pytest.CaptureFixture[str],
    name: str,
    state: str,
    reported_state: str,
) -> None:
    """Unavailable, disabled, warming, and unknown states fail by component name."""
    checks = {"voice": "ready", "models": "ready", "tts": "ready"}
    checks[name] = state
    page = _FakeReadyPage(checks)

    with pytest.raises(AssertionError, match=f"native diagnostic {name} is not ready"):
        _readiness_reader()(cast("Page", page), "http://127.0.0.1:8100")

    _assert_ready_request(page)
    output = _readiness_output(capsys)
    assert set(output) == {"voice", "models", "tts"}
    assert output[name] == reported_state
    assert _PRIVATE not in json.dumps(output, sort_keys=True)


def test_diagnostic_node_refuses_nonready_models_before_driver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real carrier invokes readiness admission before its diagnostic driver."""
    _readiness_reader()
    page = _FakeReadyPage({"voice": "ready", "models": "unavailable", "tts": "ready"})
    driver_calls: list[bool] = []

    def browser_version(_page: object) -> dict[str, str]:
        return {"product": "P", "protocolVersion": "1", "revision": "R"}

    def controlled_clip(_name: str) -> str:
        return "clip"

    def forbidden_driver(*_args: object, **_kwargs: object) -> NoReturn:
        driver_calls.append(True)
        raise AssertionError("diagnostic driver ran before readiness admission")

    monkeypatch.setattr(diagnostic_module, "_browser_version", browser_version)
    monkeypatch.setattr(diagnostic_module, "_controlled_clip", controlled_clip)
    monkeypatch.setattr(
        diagnostic_module, "run_native_capture_diagnostic", forbidden_driver
    )
    with pytest.raises(AssertionError, match="native diagnostic models is not ready"):
        diagnostic.test_native_capture_diagnostic_retains_safe_nonbinding_evidence(
            cast("Page", page), "http://127.0.0.1:8100", tmp_path
        )
    _assert_ready_request(page)
    assert driver_calls == []
    assert _readiness_output(capsys)["models"] == "unavailable"
